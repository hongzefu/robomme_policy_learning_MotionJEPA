#!/usr/bin/env python3
"""乙线核对入口（一次性脚本，主环境）。每个子命令不过就非零退出。

table   转表逐行核对：自己按清单推窗口和行号（不用 motion_store 的索引公式），从源 latent 重算 bf16，与表逐行逐字节比；
        ``--framesamp`` 核表和帧库出自同一份清单；``--ref-table`` 核行号索引与旧 768 表逐条相同（仿真对拍用）。
        ``WAN_TABLE=PASS rows=… mismatches=0``
online  在线离线一致（motion 部分）：把一条 H5 按「演示段一批、执行段每 16 帧一批」喂给在线记忆 FrameSampMemory，窗口经真实的
        Wan sidecar 编码，每批之后比装配结果与离线表：可见窗、掩码、时刻、bf16 字节都逐位相等。显卡型号须与抽取时相同。
        ``ONLINE_MOTION=PASS …``

两份视图的 motion 来源、新旧同机对比、存档与 11 组更新、整条回放依赖训练读取器和训练入口，在第二段加。
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import ml_dtypes
import numpy as np

from mme_vla_suite.datastore import motion_store as ms
from mme_vla_suite.datastore.manifest import load_manifest

ROW = (9, 16, 32, 32)


def windows_of(ep: dict) -> list[tuple[str, int, int]]:
    """一条的全部窗：(段名, 段内窗序号, 整条帧号起点)，先演示段后执行段。演示段末窗至少 17 帧真实画面，执行段须满 33 帧。"""
    es, total = int(ep["exec_start_idx"]), int(ep["num_timesteps"])
    return ([("demo", m, s) for m, s in enumerate(range(0, es - 17 + 1, 16))]
            + [("exec", m, s) for m, s in enumerate(range(es, total - 33 + 1, 16))])


def run_table(args) -> bool:
    manifest = load_manifest(args.manifest)
    store = ms.MotionStore(args.table, manifest_path=str(args.manifest))
    ok = store.meta.status == "verified" and store.meta.manifest_sha256 == manifest["sha256"]
    print(f"[table] status={store.meta.status} manifest_equal={store.meta.manifest_sha256 == manifest['sha256']}")
    if args.framesamp:
        fs = json.loads((args.framesamp / "meta/store_meta.json").read_text())
        same = fs["manifest_sha256"] == manifest["sha256"]
        ok &= same
        print(f"[table] framesamp_manifest_equal={same}")
    if args.ref_table:
        same = ms.MotionMeta.load(args.ref_table).entries == store.meta.entries
        if not same:                                      # 布局契约对象不同也会不等，逐字段再比一次
            key = lambda e: (e.g, e.h5_file, e.raw_ep_idx, e.num_timesteps, e.exec_start_idx, e.demo, e.exec)  # noqa: E731
            same = [key(e) for e in ms.MotionMeta.load(args.ref_table).entries] == [key(e) for e in store.meta.entries]
        ok &= same
        print(f"[table] ref_index_equal={same}")
    row = bad = 0
    for ep in manifest["episodes"]:
        name = ep["h5_file"][len("record_dataset_"):-len(".h5")] + f"_ep{ep['raw_ep_idx']}"
        for seg, m, _ in windows_of(ep):
            if m == 0:
                path = next(p for d in args.latents if (p := d / f"{name}_{seg}.bin").exists())
                src = np.fromfile(path, "<f4").reshape(-1, *ROW)
            want = src[m].astype(ml_dtypes.bfloat16)
            if row >= store.num_rows or store.table[row].tobytes() != want.tobytes() or not np.isfinite(src[m]).all():
                bad += 1
            row += 1
    ok &= bad == 0 and row == store.num_rows
    print(f"WAN_TABLE={'PASS' if ok else 'FAIL'} episodes={len(manifest['episodes'])} rows={row} table_rows={store.num_rows} "
          f"mismatches={bad} row_bytes={store.meta.row_bytes}")
    return ok


def run_online(args) -> bool:
    import h5py
    import jax.numpy as jnp

    from mme_vla_suite.models.representation import percep_mem as pm
    from mme_vla_suite.policies.framesamp_memory import FrameSampMemory
    from mme_vla_suite.policies.motion_client import MotionEncoderClient
    from mme_vla_suite.shared import wan_raw9

    manifest = load_manifest(args.manifest)
    ep = manifest["episodes"][args.episode]
    es, total = int(ep["exec_start_idx"]), int(ep["num_timesteps"])
    with h5py.File(args.h5_root / ep["h5_file"], "r") as f:
        g = f[f"episode_{ep['raw_ep_idx']}"]
        frames = np.stack([g[f"timestep_{t}/obs/front_rgb"][()] for t in range(total)])

    store = ms.MotionStore(args.table, manifest_path=str(args.manifest))
    row0 = sum(len(windows_of(e)) for e in manifest["episodes"][:args.episode])
    starts = [(row0 + i, seg, s) for i, (seg, _, s) in enumerate(windows_of(ep))]
    client = MotionEncoderClient(
        online_gpu=os.environ.get("MMEVLA_MOTION_ONLINE_GPU", "0"), store_provenance=store.meta.provenance,
        encoder_kind=pm.E2E_ENCODER_KIND, readout=pm.E2E_READOUT, expected_raw9_sha256=wan_raw9.source_sha256())
    # 视觉编码与本项无关，给全零
    mem = FrameSampMemory(
        vision_enc_fn=lambda x: jnp.zeros((x.shape[0], 1, 256, 2048), jnp.bfloat16), token_per_image=64, motion_enc_fn=client,
        motion_cfg=dict(stride=16, window_frames=33, budget=160, frame_size=256, pos_dim=256, dim=768, demo_min_real_frames=17,
                        demo_tail_pad="repeat_last", encoder_kind="wan_e2e", latents_per_window=9, raw_dim=16384))
    bad, steps, kmax, t0 = 0, 0, 0, 0
    for t1 in [es + 1, *range(es + 17, total, 16), total]:
        if t1 == t0:
            continue
        mem.add_buffer(frames[t0:t1, None], np.zeros((t1 - t0, 8), np.float32), list(range(t0, t1)), exec_start_idx=es)
        t0, now = t1, t1 - 1
        emb, pos, mask, times = mem._prepare_motion(now)
        vis = [(r, s) for r, seg, s in starts if seg == "demo" or s + 32 <= now]
        k = len(vis)
        want = np.zeros((1440, 16384), ml_dtypes.bfloat16)
        if k:
            want[:9 * k] = np.asarray(store.rows([r for r, _ in vis])).reshape(9 * k, 16384)
        good = (emb.dtype == want.dtype and emb.shape == want.shape and emb.tobytes() == want.tobytes()
                and mask.tolist() == [True] * k + [False] * (160 - k) and pos.shape == (160, 256)
                and list(times[:k]) == [s for _, s in vis])
        bad += not good
        steps += 1
        kmax = max(kmax, k)
    client.close()
    ok = bad == 0 and mem.motion_encode_calls == len(starts)
    print(f"ONLINE_MOTION={'PASS' if ok else 'FAIL'} episode={ep['h5_file']} steps={steps} mismatches={bad} "
          f"windows_encoded={mem.motion_encode_calls} windows_expected={len(starts)} k_max={kmax} "
          f"ms_per_window={mem.motion_encode_s / mem.motion_encode_calls * 1e3:.0f}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--latents", required=True, type=pathlib.Path, nargs="+")
    t.add_argument("--framesamp", type=pathlib.Path)
    t.add_argument("--ref-table", type=pathlib.Path)
    o = sub.add_parser("online")
    o.add_argument("--h5-root", required=True, type=pathlib.Path)
    o.add_argument("--episode", type=int, default=0, help="清单里的第几条")
    for p in (t, o):
        p.add_argument("--manifest", required=True, type=pathlib.Path)
        p.add_argument("--table", required=True, type=pathlib.Path)
    args = ap.parse_args()
    return 0 if {"table": run_table, "online": run_online}[args.cmd](args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
