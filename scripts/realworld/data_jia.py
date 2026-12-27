#!/usr/bin/env python3
"""真机数据建库（一次性脚本）：清点、转换、建清单与视图、合并两片、算统计。接口见同目录 README.md。"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import h5py
import numpy as np

_REPO = pathlib.Path(__file__).resolve().parents[2]
for _p in (_REPO / "src", _REPO / "scripts" / "dataset", _REPO / "scripts" / "training"):
    sys.path.insert(0, str(_p))

SCALES = {"1": [0], "4": [0, 1, 3, 13], "all": list(range(200))}
PROMPT = ("watch the video carefully, identify the cube that was picked up, then pick up and place down "
          "the same cube {}, finally press the button to stop")
WIDTHS = {0.0, 48.0, 80.0}
JOINT_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
SEGMENTS = ("demo", "exec")
NUM_SHARDS = 2
SWAP_FRAMES = 9


# ── 原始数据 ──────────────────────────────────────────────────────────────────

def read_sources(raw_root: pathlib.Path) -> dict[int, dict]:
    """全部正式条的元数据，键是条号。没有 meta.json 的非正式子目录跳过。"""
    paths = sorted(raw_root.glob("g[0-9][0-9]/ep_*/meta.json"))
    with ThreadPoolExecutor(16) as pool:
        metas = list(pool.map(lambda p: json.loads(p.read_text(encoding="utf-8")), paths))
    out = {}
    for path, meta in zip(paths, metas, strict=True):
        rw_id = int(meta["id"])
        if rw_id in out:
            raise SystemExit(f"条号重复: {rw_id}")
        out[rw_id] = {"rw_id": rw_id, "rec_group": path.parts[-3], "source_dir": "/".join(path.parts[-3:-1]),
                      "light_group": int(meta["light_group"]), "target": int(meta["target"]),
                      "count": int(meta["count"]), "has_miss": any(bool(p.get("miss")) for p in meta["picks"])}
    if sorted(out) != list(range(200)):
        raise SystemExit(f"正式条应为 0–199 共 200 条，实得 {len(out)} 条")
    return out


def pick_holdout(sources: dict[int, dict]) -> list[int]:
    """第 i 个录制组（从 0 数）取目标 (i mod 4)+1、次数 (i mod 2)+1 的第一条不含空抓的。"""
    groups = sorted({s["rec_group"] for s in sources.values()})
    return [min(r for r, s in sources.items() if s["rec_group"] == g and s["target"] == i % 4 + 1
                and s["count"] == i % 2 + 1 and not s["has_miss"]) for i, g in enumerate(groups)]


def read_steps(ep_dir: pathlib.Path) -> dict[str, dict]:
    """两段的指令，并核对时间戳、关节限位和夹爪三个值。"""
    out = {}
    with h5py.File(ep_dir / "steps.h5", "r") as f:
        for seg in SEGMENTS:
            q, w, t = f[seg]["q_des"][()], f[seg]["width_cmd"][()], f[seg]["t"][()]
            bad = []
            if q.shape != (len(t), 7) or w.shape != (len(t),):
                bad.append(f"形状 q_des={q.shape} width_cmd={w.shape} t={t.shape}")
            if not (np.diff(t) > 0).all():
                bad.append("t 不单调")
            for cam in "AW":
                ct = f[seg]["cam_times"][cam][()]
                if len(ct) != len(t) or not (np.diff(ct) > 0).all():
                    bad.append(f"cam_times/{cam} 长度不符或不单调")
            if not ((q >= JOINT_LO) & (q <= JOINT_HI)).all():
                bad.append("q_des 超限位")
            if set(w.tolist()) - WIDTHS:
                bad.append(f"夹爪指令有别的值 {sorted(set(w.tolist()) - WIDTHS)}")
            if w[0] != 80:
                bad.append(f"首帧夹爪指令 {w[0]} != 80")
            if bad:
                raise SystemExit(f"{ep_dir} {seg}: " + "；".join(bad))
            out[seg] = {"q": q, "w": w}
    if len(out["demo"]["q"]) < SWAP_FRAMES:
        raise SystemExit(f"{ep_dir}: 演示段不足 {SWAP_FRAMES} 帧")
    return out


def iter_video(path: pathlib.Path):
    """按帧顺序解出 RGB，不补帧不丢帧。"""
    import imageio_ffmpeg
    size = 720 * 1280 * 3
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-threads", "2", "-i", str(path),
           "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=size) as proc:
        while buf := proc.stdout.read(size):
            if len(buf) != size:
                raise SystemExit(f"{path}: 末帧不完整")
            yield np.frombuffer(buf, np.uint8).reshape(720, 1280, 3)
    if proc.returncode:
        raise SystemExit(f"{path}: ffmpeg 退出码 {proc.returncode}")


# ── 转换 ──────────────────────────────────────────────────────────────────────

def convert_one(raw_root: str, out_root: str, src: dict, resume: bool) -> dict:
    import cv2

    from mme_vla_suite.shared.realworld_image import crop_resize_256
    cv2.setNumThreads(1)      # 并行靠多进程
    t0 = time.perf_counter()
    root, name = pathlib.Path(out_root), f"RW{src['rw_id']:03d}"
    h5_path = root / "h5" / f"record_dataset_{name}.h5"
    demo9_path, record_path = root / "demo9" / f"{name}.npy", root / "convert" / f"{name}.json"
    if record_path.exists() and resume:
        return json.loads(record_path.read_text()) | {"skipped": True}
    if not resume and (record_path.exists() or h5_path.exists() or demo9_path.exists()):
        raise SystemExit(f"{name} 已有产物，不覆盖（续跑加 --resume）")

    ep_dir = pathlib.Path(raw_root) / src["source_dir"]
    steps = read_steps(ep_dir)
    text = h5py.string_dtype("utf-8")
    counts, first9 = {}, {}
    tmp = h5_path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        ep = f.create_group("episode_0")
        ep.create_dataset("setup/task_goal", data=[PROMPT.format({1: "once", 2: "twice"}[src["count"]])], dtype=text)
        base = 0
        for seg in SEGMENTS:
            q = steps[seg]["q"].astype(np.float32)
            w = steps[seg]["w"].astype(np.float32)
            for i in range(len(q)):
                ts = ep.create_group(f"timestep_{base + i}")
                ts["obs/joint_state"] = q[i]
                ts["obs/gripper_state"] = np.array([w[i - 1] if i else 80], np.float32)
                ts["action/joint_action"] = np.append(q[i], w[i])
                ts["info/is_video_demo"] = seg == "demo"
                ts["info/is_completed"] = False
                ts["info/is_subgoal_boundary"] = False
                for key in ("simple_subgoal", "grounded_subgoal", "simple_subgoal_online", "grounded_subgoal_online"):
                    ts.create_dataset(f"info/{key}", data="", dtype=text)
            for cam, key in (("A", "front_rgb"), ("W", "wrist_rgb")):
                n = 0
                for frame in iter_video(ep_dir / f"{seg}_{cam}.mkv"):
                    small = crop_resize_256(frame)
                    if n < len(q):
                        ep[f"timestep_{base + n}/obs"].create_dataset(key, data=small)
                    if seg == "demo" and n < SWAP_FRAMES:
                        first9[n, cam] = small
                    n += 1
                if n != len(q):
                    raise SystemExit(f"{name} {seg}_{cam}: 解码 {n} 帧 != steps.h5 {len(q)} 行")
            counts[seg] = len(q)
            base += len(q)
    os.replace(tmp, h5_path)
    np.save(demo9_path, np.stack([[first9[k, "A"], first9[k, "W"]] for k in range(SWAP_FRAMES)]))
    record = {"rw_id": src["rw_id"], "demo": counts["demo"], "exec": counts["exec"],
              "h5_bytes": h5_path.stat().st_size, "seconds": round(time.perf_counter() - t0, 1)}
    record_path.write_text(json.dumps(record) + "\n")
    return record


def cmd_inventory(args) -> None:
    sources = read_sources(args.raw_root)
    with ThreadPoolExecutor(16) as pool:
        steps = list(pool.map(lambda r: read_steps(args.raw_root / sources[r]["source_dir"]), SCALES[args.scale]))
    demo, exec_ = (sum(len(s[seg]["q"]) for s in steps) for seg in SEGMENTS)
    for r in SCALES[args.scale] if args.scale != "all" else []:
        print(sources[r])
    print(f"holdout={pick_holdout(sources)} has_miss={[r for r, s in sorted(sources.items()) if s['has_miss']]}")
    print(f"INVENTORY=PASS episodes={len(steps)} demo={demo} exec={exec_}")


def cmd_convert(args) -> None:
    sources = read_sources(args.raw_root)
    mine = SCALES[args.scale][args.shard_idx::args.num_shards]
    for sub in ("h5", "demo9", "convert"):
        (args.root / sub).mkdir(parents=True, exist_ok=True)
    t0, demo, exec_ = time.perf_counter(), 0, 0
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(convert_one, str(args.raw_root), str(args.root), sources[r], args.resume) for r in mine]
        for job in jobs:
            rec = job.result()
            demo, exec_ = demo + rec["demo"], exec_ + rec["exec"]
            print(f"CONVERTED {json.dumps(rec)}", flush=True)
    seconds = time.perf_counter() - t0
    print(f"CONVERT_DONE shard={args.shard_idx}/{args.num_shards} episodes={len(mine)} demo={demo} exec={exec_} "
          f"seconds={seconds:.1f} frames_per_s={(demo + exec_) / seconds:.1f}")


# ── 清单、留出、视图 ──────────────────────────────────────────────────────────

def cmd_manifest(args) -> None:
    import scan_manifest as sm
    from mme_vla_suite.training.realworld_view import VIEW_NAMES, build_view
    targets = [args.root / n for n in ("manifest.json", "holdout.json", "view_orig.json", "view_swap.json")]
    if any(p.exists() for p in targets):
        raise SystemExit(f"清单或视图已存在，不覆盖: {[p.name for p in targets if p.exists()]}")
    ids, sources = SCALES[args.scale], read_sources(args.raw_root)
    holdout = pick_holdout(sources)
    raw_dir = args.root / "h5"
    order = sm.canonical_h5_order(str(raw_dir))
    if order != [f"record_dataset_RW{r:03d}.h5" for r in ids]:
        raise SystemExit(f"h5 目录里的文件和规模 {args.scale} 不符: {len(order)} 个")
    episodes = sm.scan(str(raw_dir))
    for ep, r in zip(episodes, ids, strict=True):
        rec = json.loads((args.root / "convert" / f"RW{r:03d}.json").read_text())
        if (ep["exec_start_idx"], ep["exec_samples"]) != (rec["demo"], rec["exec"]):
            raise SystemExit(f"RW{r:03d}: 扫描得到的帧数和转换记录不符")
        ep.update(sources[r], holdout=r in holdout)
    loads = sm.assign_shards_lpt(episodes, NUM_SHARDS)
    manifest = {"version": sm.MANIFEST_VERSION, "dataset_kind": "realworld", "raw_dir": str(raw_dir.resolve()),
                "canonical_order": order, "num_shards": NUM_SHARDS,
                "totals": {"episodes": len(episodes), "timesteps": sum(e["num_timesteps"] for e in episodes),
                           "exec_samples": sum(e["exec_samples"] for e in episodes)},
                "shard_load_timesteps": loads, "episodes": episodes}
    manifest["sha256"] = sm.manifest_sha256(manifest)
    targets[0].write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    targets[1].write_text(json.dumps({"rule": "每个录制组一条，见 1226 总览 1.5", "all": holdout,
                                      "in_this_build": [r for r in ids if r in holdout],
                                      "manifest_sha256": manifest["sha256"]}, ensure_ascii=False, indent=1) + "\n")
    lens = {}
    for name in VIEW_NAMES:
        view = build_view(manifest, name)
        (args.root / f"view_{name}.json").write_text(json.dumps(view) + "\n")
        lens[name] = len(view["rows"]["sample_id"])
    print(f"MANIFEST_DONE {manifest['totals']} shard_load={loads} view_orig={lens['orig']} view_swap={lens['swap']} "
          f"sha256={manifest['sha256']}")


# ── 合并、统计 ────────────────────────────────────────────────────────────────

def cmd_merge(args) -> None:
    """两片合成一份 source/：同盘硬链接，不支持就复制。"""
    dst = args.root / "source"
    if dst.exists():
        raise SystemExit(f"{dst} 已存在，不覆盖")
    jobs = []
    for i in range(NUM_SHARDS):
        shard = args.root / f"shard{i}"
        if not (shard / "meta" / f"_shard{i}of{NUM_SHARDS}.json").is_file():
            raise SystemExit(f"{shard} 没跑完（缺分片记录）")
        for sub in ("features", "data", "meta"):
            for dirpath, _, files in os.walk(shard / sub):
                target = dst / pathlib.Path(dirpath).relative_to(shard)
                target.mkdir(parents=True, exist_ok=True)
                jobs += [(os.path.join(dirpath, n), str(target / n)) for n in files]

    def place(job) -> bool:
        if os.path.exists(job[1]):
            raise SystemExit(f"两片重复: {job[1]}")
        try:
            os.link(*job)
            return True
        except FileExistsError:
            raise SystemExit(f"两片重复: {job[1]}") from None
        except OSError:
            shutil.copy2(*job)
            return False

    with ThreadPoolExecutor(16) as pool:
        linked = sum(pool.map(place, jobs))
    print(f"MERGE_DONE files={len(jobs)} linked={linked} copied={len(jobs) - linked}")


def cmd_norm(args) -> None:
    os.chdir(_REPO)
    from compute_norm_stats import main_realworld
    main_realworld(str(args.root / "source"), str(args.root / "manifest.json"), str(args.root / "view_orig.json"),
                   str(args.root / "norm" / "realworld"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, func, needs_raw in (("inventory", cmd_inventory, True), ("convert", cmd_convert, True),
                                  ("manifest", cmd_manifest, True), ("merge", cmd_merge, False),
                                  ("norm", cmd_norm, False)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        if name != "inventory":
            p.add_argument("--root", type=pathlib.Path, required=True, help="输出数据根")
        if needs_raw:
            p.add_argument("--raw-root", type=pathlib.Path, required=True, help="collect200 目录")
            p.add_argument("--scale", choices=tuple(SCALES), required=True)
        if name == "convert":
            p.add_argument("--shard-idx", type=int, default=0)
            p.add_argument("--num-shards", type=int, default=1)
            p.add_argument("--workers", type=int, default=3)
            p.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
