#!/usr/bin/env python3
"""乙模型真机评估 HTTP 服务，仅监听 127.0.0.1。

GET /health 表示存档已加载，首次推理仍需预热。每局先 POST /reset，
JSON 传 episode_id。随后 POST /infer，NPZ 传 episode_id、exec_start_idx、
A、W、state、prompt。A、W 由调用方按训练的 crop_resize_256 预处理。
首批含全部演示帧及首个执行帧，后续每批只含 16 个新执行帧。
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import logging
import os
from pathlib import Path
import signal
import time
from zipfile import BadZipFile

import numpy as np


CONFIG = "rw_yi_swap_e2e8"
IMAGE_SHAPE = (256, 256, 3)
CHUNK_SIZE = 16
ACTION_SHAPE = (20, 8)


def decode_batch(body: bytes) -> tuple[str, int, np.ndarray, np.ndarray, np.ndarray, str]:
    archive = np.load(io.BytesIO(body), allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("请求体须为 NPZ")
    with archive:
        episode_id, exec_start, images, wrist, states, prompt = (
            archive[key] for key in ("episode_id", "exec_start_idx", "A", "W", "state", "prompt")
        )
    if episode_id.shape != () or episode_id.dtype.kind != "U" or not episode_id.item():
        raise ValueError("episode_id 须为非空 Unicode 标量")
    if prompt.shape != () or prompt.dtype.kind != "U":
        raise ValueError("prompt 须为 Unicode 标量")
    if exec_start.shape != () or exec_start.dtype.kind not in "iu":
        raise ValueError("exec_start_idx 须为整数标量")
    if images.ndim != 4 or images.shape[1:] != IMAGE_SHAPE or images.dtype != np.uint8:
        raise ValueError("A 须为 (n,256,256,3) RGB uint8")
    if wrist.shape != IMAGE_SHAPE or wrist.dtype != np.uint8:
        raise ValueError("W 须为 (256,256,3) RGB uint8")
    if states.shape != (len(images), 8) or states.dtype != np.float32 or not np.isfinite(states).all():
        raise ValueError("state 须为有限的 (n,8) float32")
    return episode_id.item(), exec_start.item(), images, wrist, states, prompt.item()


class EpisodeConflict(ValueError):
    """请求不符合当前局的状态。"""


class YiService:
    def __init__(self, policy):
        self.policy = policy
        self.episode_id: str | None = None
        self.exec_start: int | None = None

    def reset(self, episode_id: str) -> None:
        self.episode_id = None
        self.policy.reset()
        self.exec_start = None
        self.episode_id = episode_id

    def infer(self, batch, started: float) -> dict:
        episode_id, exec_start, images, wrist, states, prompt = batch
        if episode_id != self.episode_id:
            raise EpisodeConflict("先 reset 到对应的 episode_id")
        if self.exec_start is None:
            if exec_start <= 0 or len(images) != exec_start + 1:
                raise ValueError("首批须包含完整演示和一个执行帧")
        else:
            if exec_start not in (0, self.exec_start) or len(images) != CHUNK_SIZE:
                raise ValueError("后续批须沿用原演示边界并传入 16 个新执行帧")
            exec_start = self.exec_start

        # 入库或推理若中途失败，下一次请求必须先重置，避免接在部分写入的记忆后。
        self.episode_id = None
        self.policy.add_buffer({"images": images[:, None], "state": states, "exec_start_idx": exec_start})
        output = self.policy.infer({
            "observation/image": images[-1],
            "observation/wrist_image": wrist,
            "observation/state": states[-1],
            "prompt": prompt,
        })
        # 已训练策略的输出变换已用当前 state 还原前七维。第八维是绝对夹爪指令。
        actions = np.asarray(output["actions"])
        infer_time_ms = float(output["infer_time_ms"])
        if actions.shape != ACTION_SHAPE or not np.isfinite(actions).all() or not np.isfinite(infer_time_ms):
            raise RuntimeError("策略返回的动作或耗时无效")
        self.exec_start = exec_start
        self.episode_id = episode_id
        return {"actions": actions.tolist(), "infer_time_ms": infer_time_ms,
                "total_time_ms": (time.perf_counter() - started) * 1000}


class YiHTTPServer(HTTPServer):
    def __init__(self, port: int, service: YiService):
        self.service = service
        # 单客户端顺序推理，避免请求与 reset 并发修改同一份记忆。
        super().__init__(("127.0.0.1", port), YiHandler)


class YiHandler(BaseHTTPRequestHandler):
    def reply(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.reply(HTTPStatus.OK, {"ok": True})
        else:
            self.reply(HTTPStatus.NOT_FOUND, {"error": "未知路径"})

    def do_POST(self) -> None:
        started = time.perf_counter()
        if self.path not in ("/reset", "/infer"):
            self.reply(HTTPStatus.NOT_FOUND, {"error": "未知路径"})
            return
        service = self.server.service
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("必须提供 Content-Length 和请求体")
            body = self.rfile.read(length)
            if self.path == "/reset":
                request = json.loads(body)
                episode_id = request.get("episode_id") if isinstance(request, dict) else None
                if not isinstance(episode_id, str) or not episode_id:
                    raise ValueError("episode_id 须为非空字符串")
                service.reset(episode_id)
                response = {"ok": True, "episode_id": episode_id}
            else:
                response = service.infer(decode_batch(body), started)
        except EpisodeConflict as exc:
            self.reply(HTTPStatus.CONFLICT, {"error": str(exc)})
        except (ValueError, KeyError, EOFError, BadZipFile) as exc:
            self.reply(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception:
            logging.exception("处理 %s 失败", self.path)
            self.reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "推理服务内部错误"})
        else:
            self.reply(HTTPStatus.OK, response)


def stop_server(_signum, _frame) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="乙模型的 25000 步存档目录")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    checkpoint = args.ckpt.expanduser().resolve()
    os.chdir(Path(__file__).resolve().parents[2])

    from mme_vla_suite.policies.policy_config import create_trained_policy
    from mme_vla_suite.training.config import get_config

    policy = create_trained_policy(get_config(CONFIG), checkpoint)
    signal.signal(signal.SIGTERM, stop_server)
    try:
        with YiHTTPServer(args.port, YiService(policy)) as server:
            print(f"YI_SERVE=READY host=127.0.0.1 port={server.server_port} checkpoint={checkpoint}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        policy._motion_client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
