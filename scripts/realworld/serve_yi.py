#!/usr/bin/env python3
"""甲、乙模型真机评估 HTTP 服务，仅监听 127.0.0.1。

启动时用留出录像 RW043 的演示与前三批执行帧预热。每局先 POST /reset，
JSON 传 episode_id。POST /prime 传完整演示，POST /infer 首批传一个执行帧，
后续每批传 16 个新执行帧。两条路径的 NPZ 均传 episode_id、exec_start_idx、
A、W、state、prompt，图像由调用方按训练的 crop_resize_256 预处理。
离线对拍也可把完整演示与首个执行帧合在首次 /infer 请求里。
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
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np


CONFIG = "rw_yi_swap_e2e8"
JIA_CONFIG = "mme_vla_suite_rw_jia"
IMAGE_SHAPE = (256, 256, 3)
CHUNK_SIZE = 16
ACTION_SHAPE = (20, 8)
WARMUP_RW_ID = 43
WARMUP_BATCHES = 3
REPLAY_BATCHES = 12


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
    def __init__(self, policy, config: str = CONFIG, checkpoint: Path | None = None):
        self.policy = policy
        self.config = config
        self.checkpoint = checkpoint
        self.episode_id: str | None = None
        self.exec_start: int | None = None
        self.awaiting_first_exec = False

    def reset(self, episode_id: str | None) -> None:
        self.episode_id = None
        self.policy.reset()
        self.exec_start = None
        self.awaiting_first_exec = False
        self.episode_id = episode_id

    def _add_buffer(self, images: np.ndarray, states: np.ndarray, exec_start: int) -> None:
        # 入库或推理若中途失败，下一次请求必须先重置，避免接在部分写入的记忆后。
        self.episode_id = None
        self.policy.add_buffer({"images": images[:, None], "state": states, "exec_start_idx": exec_start})

    def prime(self, batch, started: float) -> dict:
        episode_id, exec_start, images, _, states, _ = batch
        if episode_id != self.episode_id or self.exec_start is not None:
            raise EpisodeConflict("仅可在对应局 reset 后、首次执行前预编码一次")
        if exec_start <= 0 or len(images) != exec_start:
            raise ValueError("预编码批须恰好包含 exec_start_idx 个演示帧")
        self._add_buffer(images, states, exec_start)
        self.exec_start = exec_start
        self.awaiting_first_exec = True
        self.episode_id = episode_id
        return {"ok": True, "total_time_ms": (time.perf_counter() - started) * 1000}

    def infer(self, batch, started: float) -> dict:
        episode_id, exec_start, images, wrist, states, prompt = batch
        if episode_id != self.episode_id:
            raise EpisodeConflict("先 reset 到对应的 episode_id")
        if self.exec_start is None:
            if exec_start <= 0 or len(images) != exec_start + 1:
                raise ValueError("首批须包含完整演示和一个执行帧")
        else:
            count = 1 if self.awaiting_first_exec else CHUNK_SIZE
            if exec_start not in (0, self.exec_start) or len(images) != count:
                raise ValueError(f"本批须沿用原演示边界并传入 {count} 个新执行帧")
            exec_start = self.exec_start

        self._add_buffer(images, states, exec_start)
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
        self.awaiting_first_exec = False
        self.episode_id = episode_id
        return {"actions": actions.tolist(), "infer_time_ms": infer_time_ms,
                "total_time_ms": (time.perf_counter() - started) * 1000}


def warm_up(service: YiService, root: Path) -> None:
    from check_jia import episode_frames
    from mme_vla_suite.datastore.manifest import load_manifest

    manifest = load_manifest(root / "manifest.json")
    episode = next((row for row in manifest["episodes"] if row["rw_id"] == WARMUP_RW_ID and row["holdout"]), None)
    if episode is None:
        raise ValueError(f"{root} 的清单中缺少留出录像 RW{WARMUP_RW_ID:03d}")
    exec_start = episode["exec_start_idx"]
    offsets = range(0, WARMUP_BATCHES * CHUNK_SIZE, CHUNK_SIZE)
    stop = exec_start + offsets[-1] + 1
    if episode["num_timesteps"] < stop:
        raise ValueError("预热录像缺少第三批执行帧")

    episode_id = f"warmup-RW{WARMUP_RW_ID:03d}"
    print(f"YI_WARMUP=START episode={episode_id} demo_frames={exec_start}", flush=True)
    data = episode_frames(SimpleNamespace(root=root), {**episode, "num_timesteps": stop})
    service.reset(episode_id)
    demo = (episode_id, exec_start, data["A"][:exec_start], data["A"][exec_start - 1],
            data["state"][:exec_start], data["prompt"])
    primed = service.prime(demo, time.perf_counter())
    print(f"YI_WARMUP=PRIME frames={exec_start} total_time_ms={primed['total_time_ms']:.1f}", flush=True)
    first = exec_start
    for offset in offsets:
        last = exec_start + offset
        frames = slice(first, last + 1)
        batch = (episode_id, exec_start, data["A"][frames], data["W"][last], data["state"][frames], data["prompt"])
        output = service.infer(batch, time.perf_counter())
        print(f"YI_WARMUP=BATCH offset={offset} frames={last + 1 - first} "
              f"total_time_ms={output['total_time_ms']:.1f}", flush=True)
        first = last + 1
    service.reset(None)
    print(f"YI_WARMUP=PASS episode={episode_id} batches={len(offsets)}", flush=True)


def replay_check(service: YiService, root: Path) -> bool:
    """用同一采样噪声比较在线记忆和留出样本的持久化离线记忆。"""
    import check_jia
    from mme_vla_suite.datastore.manifest import load_manifest

    manifest = load_manifest(root / "manifest.json")
    episode = next((row for row in manifest["episodes"] if row["rw_id"] == WARMUP_RW_ID and row["holdout"]), None)
    offsets = range(0, REPLAY_BATCHES * CHUNK_SIZE, CHUNK_SIZE)
    if episode is None or episode["exec_samples"] <= offsets[-1]:
        raise ValueError(f"RW{WARMUP_RW_ID:03d} 留出录像不足 {REPLAY_BATCHES} 次决策")
    edge = episode["exec_start_idx"]
    stop = edge + offsets[-1] + 1
    data = check_jia.episode_frames(SimpleNamespace(root=root), {**episode, "num_timesteps": stop})

    exact_keys = ("static_pos_emb", "static_mask")
    if service.config == JIA_CONFIG:
        offline, _ = check_jia.make_dataset(root, "orig")
    else:
        import check_yi

        table = Path(os.environ.get("MMEVLA_MOTION_STORE", root / "motion_wan/store"))
        offline = check_yi.make_dataset(root, "orig", table)
        exact_keys += check_yi.MOTION_KEYS
    # 与 replay_yi43 相同，原视图排除了留出条，评估按原样本号直接读库。
    offline._view = None
    try:
        return replay_episode(service, episode, data, offsets, offline, exact_keys)
    finally:
        offline.close()


def replay_episode(service: YiService, episode, data, offsets, offline, exact_keys) -> bool:
    import jax
    import jax.numpy as jnp

    from check_jia import observe
    from mme_vla_suite.models.integration.history_observation import HistAugObservation

    edge = episode["exec_start_idx"]
    keys = (*exact_keys, "static_state_emb", "static_image_emb")

    episode_id = f"replay-RW{WARMUP_RW_ID:03d}"
    start = edge
    policy = service.policy
    passed = True
    service.reset(episode_id)
    service.prime((episode_id, edge, data["A"][:edge], data["W"][edge - 1],
                   data["state"][:edge], data["prompt"]), time.perf_counter())
    for offset in offsets:
        t = edge + offset
        frames = slice(start, t + 1)
        batch = (episode_id, edge, data["A"][frames], data["W"][t], data["state"][frames], data["prompt"])
        _, sample_rng = jax.random.split(policy._rng)
        output = service.infer(batch, time.perf_counter())
        online = np.asarray(output["actions"], dtype=np.float64)
        history = policy._prepare_history({})
        disk = offline[episode["exec_sample_offset"] + offset]
        mismatches = [key for key in exact_keys if history[key].dtype != disk[key].dtype
                      or not np.array_equal(history[key], disk[key])]
        state_error = float(np.abs(history["static_state_emb"] - disk["static_state_emb"]).max())
        disk_image = np.asarray(disk["static_image_emb"], dtype=np.float64)
        image_norm = float(np.linalg.norm(disk_image))
        image_delta = float(np.linalg.norm(np.asarray(history["static_image_emb"], dtype=np.float64) - disk_image))
        image_error = image_delta / image_norm if image_norm > 0 else float("inf")
        inputs = policy._input_transform({
            **observe(data, t), **{key: disk[key] for key in keys},
        })
        observation = HistAugObservation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], inputs))
        sampled = policy._sample_actions(sample_rng, observation, **policy._sample_kwargs)
        reference = policy._output_transform({"state": np.asarray(observation.state[0]),
                                              "actions": np.asarray(sampled[0])})["actions"]
        labels = np.asarray(disk["actions"])
        if np.shape(reference) != ACTION_SHAPE or labels.shape != ACTION_SHAPE:
            raise ValueError(f"RW{WARMUP_RW_ID:03d} offset={offset} 的离线动作及标签须为 {ACTION_SHAPE}")
        delta = np.abs(online - reference)
        # 离线标签取自执行段 q_des / width_cmd，末尾沿用建库对 20 步动作块的填充。
        label_error = np.abs(online - labels)
        a0_error = np.abs(online[0] - data["state"][t])
        joint_max, grip_max = float(delta[:, :7].max()), float(delta[:, 7].max())
        # replay_yi43 只量差值。特征沿用 check_jia/check_yi，动作给出绝对指令域的容差。
        point_ok = (not mismatches and state_error <= 1e-6 and image_error <= 0.01
                    and joint_max <= 0.01 and grip_max <= 1.0 and bool(np.isfinite(label_error).all()))
        passed &= point_ok
        print(json.dumps(dict(offset=offset, joint_max_rad=joint_max, grip_max_mm=grip_max,
                              label_joint_mae_rad=float(label_error[:, :7].mean()),
                              label_grip_mae_mm=float(label_error[:, 7].mean()),
                              a0_state_abs=a0_error.tolist(), mismatches=mismatches,
                              state_error=state_error, image_rel=image_error,
                              request_ms=round(output["total_time_ms"], 2), ok=point_ok)), flush=True)
        start = t + 1
    service.reset(None)
    return passed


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
            service = self.server.service
            self.reply(HTTPStatus.OK, {"ok": True, "config": service.config,
                                       "ckpt": str(service.checkpoint) if service.checkpoint is not None else None})
        else:
            self.reply(HTTPStatus.NOT_FOUND, {"error": "未知路径"})

    def do_POST(self) -> None:
        started = time.perf_counter()
        if self.path not in ("/reset", "/prime", "/infer"):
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
            elif self.path == "/prime":
                response = service.prime(decode_batch(body), started)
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
    parser.add_argument("--ckpt", type=Path, required=True, help="模型的 25000 步存档目录")
    parser.add_argument("--warmup-root", type=Path, required=True, help="包含留出录像 RW043 的 rw_v1 数据根")
    parser.add_argument("--config", choices=(CONFIG, JIA_CONFIG), default=CONFIG)
    parser.add_argument("--replay-check", action="store_true", help="监听前用 RW043 对拍在线和离线推理")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    checkpoint = args.ckpt.expanduser().resolve()
    warmup_root = args.warmup_root.expanduser().resolve()
    os.chdir(Path(__file__).resolve().parents[2])

    from mme_vla_suite.policies.policy_config import create_trained_policy
    from mme_vla_suite.training.config import get_config

    if args.config == JIA_CONFIG:
        from check_jia import load_policy

        policy = load_policy(SimpleNamespace(ckpt=checkpoint))
    else:
        policy = create_trained_policy(get_config(CONFIG), checkpoint)
    signal.signal(signal.SIGTERM, stop_server)
    try:
        service = YiService(policy, args.config, checkpoint)
        if args.replay_check:
            try:
                passed = replay_check(service, warmup_root)
            except Exception:
                logging.exception("RW043 回放失败")
                passed = False
            print(f"REPLAY={'PASS' if passed else 'FAIL'}", flush=True)
            if not passed:
                return 1
        else:
            warm_up(service, warmup_root)
        with YiHTTPServer(args.port, service) as server:
            print(f"YI_SERVE=READY host=127.0.0.1 port={server.server_port} checkpoint={checkpoint} "
                  f"config={args.config}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if policy._motion_client is not None:
            policy._motion_client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
