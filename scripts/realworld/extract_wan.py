#!/usr/bin/env python3
"""真机 Wan latent 抽取入口：读转换后的 H5 里相机 A 的 256 方图，按段切 33 帧窗（步长 16），过冻结的 Wan VAE。

数值计算、切窗和落盘全部调 ``scripts/dataset/wan/extract_wan.py::process_segment``，本文件只管选段和起停：

- 按 ``global_episode_idx % num_shards`` 分片，每条的演示段和执行段归同一片；
- 输出目录必须事先不存在。中断后把残片整个目录挪走、原命令整片重抽，不续跑。

产物（每段三件，格式同仿真）：``<out>/<段>.bin``（num_grid × 589,824 B，float32 (9,16,32,32)）、``.bin.sha256``、
``.metadata.json``（窗起点、真实帧数、输入摘要、VAE 与源码指纹、清单摘要）。末行 ``EXTRACT_WAN=DONE …``。

在 Wan 环境里跑（torch 2.9 栈）：
  UV_PROJECT_ENVIRONMENT=<v1-store>/venvs/wan HF_HOME=<v1-store>/cache/hf HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=<卡> \\
  uv run --project scripts/dataset/wan --no-sync python scripts/realworld/extract_wan.py \\
      --manifest <ROOT>/manifest.json --h5-root <ROOT>/h5 --out <ROOT>/motion_wan/shard0 --shard-idx 0
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys
import time

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_WAN_DIR = _REPO_ROOT / "scripts" / "dataset" / "wan"
sys.path.insert(0, str(_WAN_DIR))

import wan_common as wc  # noqa: E402

# 仿真入口与本文件同名，按路径加载
_spec = importlib.util.spec_from_file_location("sim_extract_wan", str(_WAN_DIR / "extract_wan.py"))
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)


def select_segments(manifest: dict, shard_idx: int, num_shards: int, max_episodes: int = 0) -> list[dict]:
    """本片的全部段（清单序）；``max_episodes`` > 0 时只取本片前几条（测速用）。"""
    items = [it for it in wc.list_segments(manifest) if it["g"] % num_shards == shard_idx]
    if max_episodes:
        keep = sorted({it["g"] for it in items})[:max_episodes]
        items = [it for it in items if it["g"] in keep]
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=pathlib.Path, help="建库清单 <ROOT>/manifest.json")
    ap.add_argument("--h5-root", required=True, type=pathlib.Path, help="转换后的 H5 目录 <ROOT>/h5")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="本片输出目录（必须事先不存在）")
    ap.add_argument("--shard-idx", required=True, type=int)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--max-episodes", type=int, default=0, help="只抽本片前几条，测速用；0 为不限")
    args = ap.parse_args()
    if not 0 <= args.shard_idx < args.num_shards:
        raise SystemExit(f"--shard-idx {args.shard_idx} 不在 [0, {args.num_shards})")

    manifest = wc.load_manifest(args.manifest)
    if manifest.get("dataset_kind") != "realworld":     # 只有真机转换器写的 front_rgb 才是相机 A 的裁方图
        raise SystemExit(f"清单 dataset_kind={manifest.get('dataset_kind')!r}，不是真机清单: {args.manifest}")
    items = select_segments(manifest, args.shard_idx, args.num_shards, args.max_episodes)

    import torch
    W = sim.load_infer_module()
    pin = wc.load_source_pin(_WAN_DIR)
    W.check_env()
    W.pin_numerics()
    W.check_versions(strict=True, with_diffusers=True)
    torch.manual_seed(0)
    device = torch.device("cuda")
    vae, vinfo = W.load_vae(sim.VAE_ID, device, expected_state_sha256=W.VAE_STATE_SHA256_EXPECTED)
    fingerprint = wc.worker_fingerprint(_REPO_ROOT, pin["mj_repo_commit"], extra={
        "worker": f"shard{args.shard_idx}/{args.num_shards}", "module_sha256": pin["source_sha256"],
        "manifest_sha256": manifest["sha256"]})
    args.out.mkdir(parents=True)                        # 已存在即报错
    print(f"[extract] shard={args.shard_idx}/{args.num_shards} segments={len(items)} "
          f"windows={sum(it['num_grid'] for it in items)} gpu={fingerprint['gpu_name']}", flush=True)

    prog = wc.Progress("extract")
    for it in items:
        t0 = time.perf_counter()
        sim.process_segment(W, torch, vae, device, it, args.h5_root, args.out, fingerprint, vinfo)
        prog.done(it["key"], it["num_grid"], time.perf_counter() - t0)
    elapsed = time.perf_counter() - prog.t0
    print(f"EXTRACT_WAN=DONE shard={args.shard_idx}/{args.num_shards} episodes={len({it['g'] for it in items})} "
          f"segments={prog.items} windows={prog.windows} elapsed_s={elapsed:.1f} "
          f"s_per_window={elapsed / max(1, prog.windows):.3f} "
          f"peak_mib={torch.cuda.max_memory_allocated(device) / 2**20:.0f} manifest_sha={manifest['sha256'][:16]}", flush=True)


if __name__ == "__main__":
    main()
