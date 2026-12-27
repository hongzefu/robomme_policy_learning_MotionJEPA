"""真机训练视图：从建库清单选出训练样本，并标明哪些样本要换图。

特征库和样本库只有一份，两版训练只差视图：
- ``orig``：训练条的全部执行步；
- ``swap``：每条执行段第 0–8 步的当前画面换成同一条演示段第 0–8 帧，第 9–15 步不进视图。

样本号始终是原始样本号（``source/data/{sample_id}.pkl``），不因视图少了样本而重排。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib

import numpy as np

from mme_vla_suite.datastore import build_exec_lookup

VIEW_NAMES = ("orig", "swap")
SWAP_STEPS = 9           # 执行段第 0–8 步换图
RESUME_STEP = 16         # 第 9–15 步不训，第 16 步起照旧
ROW_KEYS = ("sample_id", "episode", "exec_step", "swap_from")


def is_realworld_manifest(manifest: dict) -> bool:
    return manifest.get("dataset_kind") == "realworld"


def _digest(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _expected_rows(manifest: dict, name: str) -> dict[str, np.ndarray]:
    """按清单和视图名推出应有的行。训练条 = 清单全部条减留出条。"""
    epis_of, step_of, _ = build_exec_lookup(manifest)
    exec_start = np.array([ep["exec_start_idx"] for ep in manifest["episodes"]], np.int64)
    holdout = np.array([bool(ep["holdout"]) for ep in manifest["episodes"]])
    episode = epis_of.astype(np.int64)
    exec_step = step_of.astype(np.int64) - exec_start[episode]
    keep = ~holdout[episode]
    swap_from = np.full(len(episode), -1, np.int64)
    if name == "swap":
        keep &= (exec_step < SWAP_STEPS) | (exec_step >= RESUME_STEP)
        early = exec_step < SWAP_STEPS
        swap_from[early] = exec_step[early]
    sample_id = np.flatnonzero(keep)
    return {"sample_id": sample_id, "episode": episode[sample_id],
            "exec_step": exec_step[sample_id], "swap_from": swap_from[sample_id]}


def build_view(manifest: dict, name: str) -> dict:
    if name not in VIEW_NAMES:
        raise ValueError(f"视图名非法: {name!r}")
    rows = _expected_rows(manifest, name)
    flags = [(ep["global_episode_idx"], bool(ep["holdout"])) for ep in manifest["episodes"]]
    payload = {"version": 1, "name": name, "manifest_sha256": manifest["sha256"],
               "train_episodes": [g for g, h in flags if not h],
               "holdout_episodes": [g for g, h in flags if h],
               "rows": {k: rows[k].tolist() for k in ROW_KEYS}}
    payload["sha256"] = _digest(payload)
    return payload


@dataclasses.dataclass(frozen=True)
class RealworldView:
    path: pathlib.Path
    name: str
    sha256: str
    manifest_sha256: str
    train_episodes: tuple[int, ...]
    sample_id: np.ndarray
    episode: np.ndarray
    exec_step: np.ndarray
    swap_from: np.ndarray
    rw_ids: tuple[int, ...]          # 下标 = global_episode_idx

    def __len__(self) -> int:
        return len(self.sample_id)

    def demo_images(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """换图行对应的演示段两路图（相机 A、腕部），各 u8[256,256,3]。"""
        path = self.path.parent / "demo9" / f"RW{self.rw_ids[self.episode[row]]:03d}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"换帧样本缺演示图: {path}")
        frames = np.load(path, mmap_mode="r")
        if frames.shape != (SWAP_STEPS, 2, 256, 256, 3) or frames.dtype != np.uint8:
            raise ValueError(f"演示图形状不符: {path} {frames.shape} {frames.dtype}")
        pair = np.array(frames[self.swap_from[row]])
        return pair[0], pair[1]


def load_view(path: str | pathlib.Path, manifest: dict) -> RealworldView:
    path = pathlib.Path(path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("sha256") != _digest(raw):
        raise ValueError(f"视图文件摘要不符（被改动？）: {path}")
    if raw["manifest_sha256"] != manifest["sha256"]:
        raise ValueError(f"视图指向的建库清单 {raw['manifest_sha256'][:16]}… 不是当前清单 {manifest['sha256'][:16]}…: {path}")
    if raw["name"] not in VIEW_NAMES:
        raise ValueError(f"视图名非法: {raw['name']!r}")
    rows = {k: np.asarray(raw["rows"][k], np.int64) for k in ROW_KEYS}

    epis_of, step_of, _ = build_exec_lookup(manifest)
    ids = rows["sample_id"]
    if len(ids) and (ids.min() < 0 or ids.max() >= len(epis_of)):
        raise ValueError(f"视图里有越界的原始样本号: {path}")
    exec_start = np.array([ep["exec_start_idx"] for ep in manifest["episodes"]], np.int64)
    if not (np.array_equal(epis_of[ids], rows["episode"])
            and np.array_equal(step_of[ids] - exec_start[epis_of[ids]], rows["exec_step"])):
        raise ValueError(f"视图记的条号、帧号和由原始样本号推出的不符: {path}")
    want = _expected_rows(manifest, raw["name"])
    if any(not np.array_equal(rows[k], want[k]) for k in ROW_KEYS):
        raise ValueError(f"视图内容和名字 {raw['name']!r} 不符: {path}")
    return RealworldView(path=path, name=raw["name"], sha256=raw["sha256"],
                         manifest_sha256=raw["manifest_sha256"],
                         train_episodes=tuple(raw["train_episodes"]),
                         rw_ids=tuple(int(ep["rw_id"]) for ep in manifest["episodes"]), **rows)


def norm_stats_sha256(norm_stats: dict) -> str:
    """归一化数组（state、actions 的 mean、std、q01、q99）的摘要，f64 口径。"""
    h = hashlib.sha256()
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            h.update(f"{key}.{field}".encode())
            h.update(np.asarray(getattr(norm_stats[key], field), np.float64).tobytes())
    return h.hexdigest()
