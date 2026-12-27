#!/usr/bin/env python3
"""转表入口：把 extract_wan.py 各片的 fp32 latent 合成一张 bf16 motion 表（步长 16，训练读取器与 E2E 编码器用）。

  <out>/motion_token.f32.bin           每行 bf16 (9,16,32,32)，294,912 B；行序 = 清单序逐条，先演示段后执行段，段内按窗起点升序
                                       （文件名沿用旧表，dtype 以元数据为准）
  <out>/meta/motion_index.json         由清单重新算出的行号索引
  <out>/meta/row_digests.blake2b.bin   逐行 blake2b-128
  <out>/meta/store_meta.json           布局 motion-raw9bf16-grid16-demopad17-v1；全表读回通过才写 status=verified

fp32→bf16 只经 ``raw_bf16.raw9_f32_to_bf16``（在线路径用同一个函数）。各片是否同源只比 VAE 与源码指纹，主机、显卡只记录。
输出目录必须事先不存在。仿真库也能用（``--latents`` 给仿真 wan-latents 目录，须是演示段末窗补帧的 schema 3 产物）。
末行 ``PACK_WAN=PASS rows=… demo=… exec=… padded=… budget_max=… table_sha256=…``。

在主环境里跑（纯 CPU）：
  uv run python scripts/realworld/pack_wan.py --manifest <ROOT>/manifest.json \\
      --latents <ROOT>/motion_wan/shard0 <ROOT>/motion_wan/shard1 --out <ROOT>/motion_wan/store
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess

import numpy as np

from mme_vla_suite.datastore import motion_store as ms
from mme_vla_suite.datastore.manifest import load_manifest
from mme_vla_suite.shared import raw_bf16
from mme_vla_suite.shared import wan_raw9 as wr

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
LAYOUT = ms.LAYOUT_RAW9BF16
SPEC = ms.LAYOUT_SPECS[LAYOUT]
# 各片之间必须相同的指纹：VAE 权重与口径、抽取源码
SAME_VAE_KEYS = ("vae_id", "vae_state_sha256", "vae_dtype", "latent_mode", "batch", "tf32", "amp", "module_sha256")


def row_digest(row: np.ndarray) -> bytes:
    return hashlib.blake2b(row.tobytes(), digest_size=ms.ROW_DIGEST_BYTES).digest()


def expected_segments(entries: list[ms.IndexEntry]) -> list[dict]:
    """按行序列出全部有窗的段，以及元数据里必须对上的身份与窗口。"""
    out = []
    for e in entries:
        for seg in ms.SEGMENTS:
            info = getattr(e, seg)
            if info.num_grid == 0:
                continue
            start = 0 if seg == "demo" else e.exec_start_idx
            out.append({
                "key": ms.segment_key(e.h5_file, e.raw_ep_idx, seg), "row_base": info.row_base,
                "meta": {"g": e.g, "h5_file": e.h5_file, "raw_ep_idx": e.raw_ep_idx, "segment_kind": seg,
                         "seg_start_global": start, "seg_len": info.seg_len, "num_grid": info.num_grid,
                         "min_real": SPEC.min_real(seg), "grid_stride": SPEC.grid_stride,
                         "latent_shape": list(wr.RAW9_INPUT_SHAPE), "latent_dtype": "float32"},
                "windows": [(start + o, min(ms.WINDOW_FRAMES, info.seg_len - o))
                            for o in ms.segment_grid_starts(info.seg_len, SPEC.min_real(seg), SPEC.grid_stride)],
            })
    return out


def read_segment(root: pathlib.Path, seg: dict, manifest_sha: str) -> tuple[np.ndarray, dict]:
    """读一段 latent 并核身份、窗口与摘要；返回 (fp32 (num_grid,9,16,32,32), 元数据)。"""
    key = seg["key"]
    meta = json.loads((root / f"{key}.metadata.json").read_text(encoding="utf-8"))
    bad = {k: (meta.get(k), v) for k, v in seg["meta"].items() if meta.get(k) != v}
    if bad:
        raise ValueError(f"{key} 元数据与清单推出的不符（实际, 期望）: {bad}")
    if [(r["start_global_frame"], r["real_frames"]) for r in meta["rows"]] != seg["windows"]:
        raise ValueError(f"{key} 窗起点或真实帧数与清单推出的不符")
    if meta["worker"].get("manifest_sha256", manifest_sha) != manifest_sha:      # 仿真入口的产物没有这个键
        raise ValueError(f"{key} 抽取时用的清单不是 --manifest 这一份")
    data = (root / f"{key}.bin").read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError(f"{key}.bin 的 sha256 与元数据不符")
    return np.frombuffer(data, "<f4").reshape(len(seg["windows"]), *wr.RAW9_INPUT_SHAPE), meta


def write_file(path: pathlib.Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_meta(path: pathlib.Path, meta: dict) -> None:
    write_file(path, json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=pathlib.Path)
    ap.add_argument("--latents", required=True, type=pathlib.Path, nargs="+", help="各片的 latent 目录")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="输出目录（必须事先不存在）")
    args = ap.parse_args()

    manifest = load_manifest(args.manifest)
    entries = ms.build_index_entries(manifest, SPEC)
    totals = ms.index_totals(entries)
    segments = expected_segments(entries)

    # 各片的段合起来正好等于清单
    where: dict[str, pathlib.Path] = {}
    for root in args.latents:
        for p in root.glob("*.metadata.json"):
            key = p.name[:-len(".metadata.json")]
            if key in where:
                raise ValueError(f"段 {key} 在 {where[key]} 和 {root} 里都有")
            where[key] = root
    want = {s["key"] for s in segments}
    if set(where) != want:
        raise ValueError(f"各片的段与清单不符：缺 {sorted(want - set(where))[:5]}（共 {len(want - set(where))}），"
                         f"多 {sorted(set(where) - want)[:5]}（共 {len(set(where) - want)}）")

    args.out.mkdir(parents=True)
    (args.out / "meta").mkdir()
    digests, padded, vae, workers = bytearray(), 0, None, {}
    table_sha = hashlib.sha256()
    with open(args.out / ms.MOTION_TABLE_RELPATH, "wb") as f:
        for n, seg in enumerate(segments):
            z, meta = read_segment(where[seg["key"]], seg, manifest["sha256"])
            if vae is None:
                vae = meta["vae"]
            diff = [k for k in SAME_VAE_KEYS if meta["vae"][k] != vae[k]]
            if diff:
                raise ValueError(f"{seg['key']} 与前面的段不同源: {diff}")
            if len(digests) != seg["row_base"] * ms.ROW_DIGEST_BYTES:
                raise RuntimeError(f"{seg['key']} 行号 {seg['row_base']} 与已写行数不符")
            for row in z:
                b = raw_bf16.raw9_f32_to_bf16(row)
                f.write(b.tobytes())
                table_sha.update(b.tobytes())
                digests += row_digest(b)
            padded += sum(real < ms.WINDOW_FRAMES for _, real in seg["windows"])
            w = meta["worker"]
            workers[f"{w['hostname']}/{w['gpu_uuid']}"] = {k: w[k] for k in ("gpu_name", "driver_version", "git_commit")}
            if (n + 1) % 50 == 0:
                print(f"[pack] {n + 1}/{len(segments)} 段", flush=True)
        f.flush()
        os.fsync(f.fileno())

    index = ms.index_payload(manifest, entries, spec=SPEC, layout=LAYOUT, mj_repo_commit=None)
    index_bytes = (json.dumps(index, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    write_file(args.out / ms.INDEX_RELPATH, index_bytes)
    write_file(args.out / ms.ROW_DIGESTS_RELPATH, bytes(digests))
    git_head = subprocess.run(["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    budget_max = max(ms.max_visible_count(e) for e in entries)
    rows = totals["rows"]
    meta = {
        "schema": ms.META_SCHEMA, "layout": LAYOUT, "status": "packed", **SPEC.fields(),
        "byte_order": ms.BYTE_ORDER, "array_order": ms.ARRAY_ORDER, "grid_stride": SPEC.grid_stride,
        "window_frames": ms.WINDOW_FRAMES, "grid_origin": ms.GRID_ORIGIN, "window_direction": ms.WINDOW_DIRECTION,
        "truncation_policy": ms.TRUNCATION_POLICY, "frame_size": ms.FRAME_SIZE,
        "tables": {ms.MOTION_KEY: {"row_shape": list(SPEC.row_shape), "dtype": SPEC.dtype, "row_bytes": SPEC.row_bytes,
                                   "num_rows": rows, "relpath": ms.MOTION_TABLE_RELPATH,
                                   "byte_count": rows * SPEC.row_bytes, "sha256": table_sha.hexdigest()}},
        "num_rows": rows, "totals": totals, "row_order": index["row_order"],
        "manifest_sha256": manifest["sha256"], "manifest_path": str(args.manifest.resolve()),
        "motion_index_relpath": ms.INDEX_RELPATH, "motion_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "provenance": {
            "table_kind": ms.E2E_TABLE_KIND, "table_op": ms.E2E_TABLE_OP, "parameter_count": ms.E2E_PARAMETER_COUNT,
            "raw9_source_sha256": wr.source_sha256(), "raw_bf16_source_sha256": raw_bf16.source_sha256(),
            "vae": vae, "latent_roots": [str(p.resolve()) for p in args.latents], "workers": workers,
            "padded_windows": padded, "budget_max": budget_max, "pack_git_commit": git_head,
        },
        "verify": None,
        "row_digests": {"relpath": ms.ROW_DIGESTS_RELPATH, "algo": "blake2b-128", "covered_rows": rows,
                        "coverage": ms.ROW_DIGEST_COVERAGE, "byte_count": len(digests),
                        "sha256": hashlib.sha256(bytes(digests)).hexdigest()},
    }
    write_meta(args.out / ms.META_RELPATH, meta)

    # 经训练用的读取类全表读回：逐行摘要与有限值都过，才标 verified
    store = ms.MotionStore(args.out, manifest_path=str(args.manifest.resolve()), verify_level="full")
    d = ms.ROW_DIGEST_BYTES
    bad = sum(row_digest(row) != bytes(digests[i * d:(i + 1) * d]) or not np.isfinite(row).all()
              for i, row in enumerate(store.table))
    store.close()
    if bad:
        raise RuntimeError(f"全表读回有 {bad} 行与写入时不符或含非有限值")
    conclusion = (f"PACK_WAN=PASS rows={rows} demo={totals['demo_rows']} exec={totals['exec_rows']} segments={len(segments)} "
                  f"padded={padded} budget_max={budget_max} dtype=bf16 row_bytes={SPEC.row_bytes} mismatches=0 "
                  f"table_sha256={table_sha.hexdigest()}")
    meta["status"] = "verified"
    meta["verify"] = {"scanned": rows, "mismatches": 0, "method": "MotionStore 全表读回，逐行 blake2b 与有限值",
                      "conclusion": conclusion}
    write_meta(args.out / ms.META_RELPATH, meta)
    ms.MotionMeta.load(args.out)
    print(conclusion, flush=True)


if __name__ == "__main__":
    main()
