#!/usr/bin/env python3
"""8 层对旧表：E2E 数据通路对 MotionMEM 离线 768 表（移植自旁支 11d84600 的 G3，拆成两项分别判）。

原脚本一次跑两件事：编码器数值（固定 2,048 窗）和掩码、位置、排序（1,600 条帧库）。帧库约 553 GB，没有下载，
所以拆成两个子命令，各用各的材料、各打各的判定行；两项都过也不等于「原版整项通过」。

encoder（小档材料：P3 权重、源 latent、旧 768 表、s16 bf16 新表）——判据与原脚本相同，不求梯度：
  (a) JAX fp32 对 PyTorch fp32，输入都是源 fp32 latent：``E2E_MEM_FP32=PASS rel_rmse=<x> limit=1e-3``
  (b) ε = rel_rmse(PyTorch fp32 现算, 离线表)；ε_ref = rel_rmse(PyTorch bf16 autocast, PyTorch fp32)；
      JAX 训练精度路径（读 bf16 新表 → 升 fp32 标准化 → bf16 计算）对离线表 ≤ ε + 3·ε_ref：
      ``E2E_MEM_ENCODER=PASS windows=<n> … rel_rmse_bf16=<x> limit=<y>``；floor_diag 只作诊断。
  脚本内把 1 层 YAML 临时配成 8 层，不改 YAML。

layout（40 条小库：它自己的清单、帧库、768 表、bf16 表和样本号；两张表的窗口契约都须是演示段末窗补帧）——每条取末步样本，
  经训练读取器 FrameSampDataset 走 768 与 E2E 两条路径，掩码、位置、排序逐位相等，且 E2E 的 motion_emb 前缀等于新表可见窗行的原字节：
      ``E2E_MEM_LAYOUT=PASS samples=<n> mask_mismatch=0 order_mismatch=0``

blank768：给 layout 生成一张行号索引真实、数值全零的 768 维表。layout 只比掩码、位置、排序，不读 768 维的数值，
  40 条小库现成的 768 表是旧窗口契约（演示段末窗不补帧），行号对不上，不能用。

误差口径：逐窗 rel_L2 = ‖x−y‖₂/‖y‖₂，再对窗取均方根（rel_rmse）。
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
G0 = pathlib.Path(__file__).resolve().parent
REF_TORCH = G0 / "ref_torch" / "wan_latent_encoder_d3213de.py"
WINDOWS_PY = G0 / "e2e_windows_v1.py"
E2E_YAML = REPO / "src/mme_vla_suite/models/config/robomme/perceptual-framesamp-modul-8frame-8x8-e2eenc.yaml"
MOTION_YAML = REPO / "src/mme_vla_suite/models/config/robomme/perceptual-framesamp-modul-8frame-8x8-motion.yaml"
G3_DEPTH = 8
FP32_LIMIT = 1e-3
REF_COEF = 3.0
ROW_SHAPE = (9, 16, 32, 32)


def _load_by_path(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def rel_rmse(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, np.float64).reshape(len(x), -1)
    y = np.asarray(y, np.float64).reshape(len(y), -1)
    r = np.linalg.norm(x - y, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-30)
    return float(np.sqrt(np.mean(r ** 2)))


def torch_ref(ckpt: pathlib.Path, device: str):
    """vendored d3213de 类 depth=8 strict 加载 P3 ckpt["encoder"]（冻结：只前向、不求梯度）。"""
    import torch

    sys.path.insert(0, str(REF_TORCH.parent))
    ref = _load_by_path("wan_latent_encoder_d3213de", REF_TORCH)
    model, missing, unexpected = ref.strict_load_ckpt(ckpt, G3_DEPTH)
    if missing or unexpected:
        raise SystemExit(f"vendored 类 strict 加载失败 missing={missing} unexpected={unexpected}")
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def torch_forward(model, x: np.ndarray, device: str, autocast: bool, chunk: int = 128) -> np.ndarray:
    """x: (n,9,16384) f32 源 latent → (n,768) f32；autocast=True 为 PyTorch bf16 autocast 参考（ε_ref_fwd）。"""
    import torch

    outs = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            z = torch.from_numpy(np.ascontiguousarray(x[i:i + chunk], np.float32)).view(-1, *ROW_SHAPE).to(device)
            if autocast:
                with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16):
                    y = model(z)[:, 0]
            else:
                y = model(z)[:, 0]
            outs.append(y.float().cpu().numpy())
    return np.concatenate(outs)


def jax_encoder(tmodel, dtype):
    """depth=8 的 JAX encoder（脚本内临时覆盖 layers，不改 YAML），经 S1 键映射载入同一份 ckpt 权重。"""
    import jax
    import flax.nnx as nnx
    from omegaconf import OmegaConf
    from mme_vla_suite.models.representation import percep_mem as pm
    from mme_vla_suite.models.representation import wan_e2e_encoder as E

    mcfg = OmegaConf.load(E2E_YAML).motion
    enc = pm.build_e2e_encoder(mcfg, nnx.Rngs(params=jax.random.key(0)), dtype, layers=G3_DEPTH)
    E.load_torch_state_dict(enc, tmodel.state_dict())
    return enc


def jax_forward(enc, x, chunk: int = 128) -> np.ndarray:
    """x: (n,9,16384) bf16 或 f32 → (n,768) f32。"""
    import jax
    import jax.numpy as jnp
    import flax.nnx as nnx

    gd, st = nnx.split(enc)

    @jax.jit
    def f(st, z):
        return nnx.merge(gd, st)(z).astype(jnp.float32)

    outs = []
    for i in range(0, len(x), chunk):
        z = x[i:i + chunk]
        outs.append(np.asarray(f(st, z.reshape(len(z), ROW_SHAPE[0], -1))).reshape(len(z), -1))
    return np.concatenate(outs)


def run_layout(args) -> int:
    import dataclasses

    from omegaconf import OmegaConf
    from mme_vla_suite.datastore import motion_store as ms
    from mme_vla_suite.training import config as _config
    from mme_vla_suite.training.framesamp_dataset import FrameSampDataset

    cfg = _config.get_config("mme_vla_suite_b128_80k")
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, assets=dataclasses.replace(
        cfg.data.assets, assets_dir=str(args.assets_dir))))
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    ds_e = FrameSampDataset(str(args.framesamp), dc, OmegaConf.load(E2E_YAML), 20, motion_root=str(args.table16))
    ds_m = FrameSampDataset(str(args.framesamp), dc, OmegaConf.load(MOTION_YAML), 20, motion_root=str(args.table768))
    mm = om = 0
    gs = sorted(int(g) for g in np.unique(ds_e._epis_of))
    for g in gs:
        cand = np.nonzero(ds_e._epis_of == g)[0]
        idx = int(cand[np.argmax(ds_e._step_of[cand])])
        a, b = ds_e[idx], ds_m[idx]
        mm += int(a["motion_mask"].tobytes() != b["motion_mask"].tobytes()
                  or a["motion_pos"].tobytes() != b["motion_pos"].tobytes())
        om += int(a["mem_order"].tobytes() != b["mem_order"].tobytes())
        k = int(a["motion_mask"].sum())
        rows, _ = ms.visible_motion_rows(ds_e._motion_entries[g], int(ds_e._step_of[idx]))
        buf = np.empty((k,) + ROW_SHAPE, a["motion_emb"].dtype)
        ds_e._ensure_motion_store().rows_into(rows, buf)
        mm += int(a["motion_emb"][:9 * k].tobytes() != buf.tobytes())
    ok = bool(gs) and mm == 0 and om == 0
    print(f"E2E_MEM_LAYOUT={'PASS' if ok else 'FAIL'} samples={len(gs)} mask_mismatch={mm} order_mismatch={om}", flush=True)
    return 0 if ok else 1


def run_blank768(args) -> int:
    import hashlib
    import json

    from mme_vla_suite.datastore import motion_store as ms
    from mme_vla_suite.datastore.manifest import load_manifest

    manifest = load_manifest(args.manifest)
    spec = ms.LAYOUT_SPECS[ms.LAYOUT]
    entries = ms.build_index_entries(manifest, spec)
    index = ms.index_payload(manifest, entries, spec=spec, layout=ms.LAYOUT, mj_repo_commit=None)
    rows = ms.index_totals(entries)["rows"]
    (args.out / "meta").mkdir(parents=True)                             # 已存在即报错
    table = np.zeros((rows,) + ms.MOTION_ROW_SHAPE, np.float32).tobytes()
    index_bytes = (json.dumps(index, ensure_ascii=False, indent=1) + "\n").encode()
    (args.out / ms.MOTION_TABLE_RELPATH).write_bytes(table)
    (args.out / ms.INDEX_RELPATH).write_bytes(index_bytes)
    meta = {"schema": ms.META_SCHEMA, "layout": ms.LAYOUT, "status": "verified", **spec.fields(), "byte_order": ms.BYTE_ORDER,
            "array_order": ms.ARRAY_ORDER, "grid_stride": spec.grid_stride, "window_frames": ms.WINDOW_FRAMES,
            "grid_origin": ms.GRID_ORIGIN, "window_direction": ms.WINDOW_DIRECTION, "truncation_policy": ms.TRUNCATION_POLICY,
            "frame_size": ms.FRAME_SIZE, "num_rows": rows, "totals": ms.index_totals(entries), "row_order": index["row_order"],
            "tables": {ms.MOTION_KEY: {"row_shape": list(ms.MOTION_ROW_SHAPE), "dtype": "float32", "row_bytes": ms.MOTION_ROW_BYTES,
                                       "num_rows": rows, "relpath": ms.MOTION_TABLE_RELPATH, "byte_count": len(table),
                                       "sha256": hashlib.sha256(table).hexdigest()}},
            "manifest_sha256": manifest["sha256"], "manifest_path": str(args.manifest.resolve()),
            "motion_index_relpath": ms.INDEX_RELPATH, "motion_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "provenance": {"note": "数值全零，只供 e2e_mem_vs_motionmem.py layout 比掩码、位置、排序"}}
    (args.out / ms.META_RELPATH).write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    ms.MotionMeta.load(args.out)
    print(f"BLANK768=DONE rows={rows} out={args.out}")
    return 0


def run_encoder(args) -> int:
    import jax
    import jax.numpy as jnp
    import ml_dtypes
    from mme_vla_suite.datastore import motion_store as ms

    W = _load_by_path("e2e_windows_v1_for_g3", WINDOWS_PY)
    manifest, man_sha = W.load_manifest()
    wins = W.select_windows(manifest)
    rows = np.asarray([int(w["table_row"]) for w in wins], np.int64)
    m768 = ms.MotionMeta.load(args.table768)
    m16 = ms.MotionMeta.load(args.table16)
    if m16.raw.get("layout") != ms.LAYOUT_RAW9BF16:
        raise SystemExit(f"--table16 布局不符: {m16.raw.get('layout')}")
    src = W.read_window_latents(args.latents, wins)                     # (n,9,16384) f32
    off = np.asarray(ms.MotionStore(args.table768, meta=m768, manifest_path=args.manifest).rows(rows), np.float32)
    b16 = np.empty((len(rows),) + ROW_SHAPE, np.dtype(ml_dtypes.bfloat16))
    ms.MotionStore(args.table16, meta=m16, manifest_path=args.manifest).rows_into(rows, b16)

    tmodel = torch_ref(args.ckpt, args.torch_device)
    t32 = torch_forward(tmodel, src, args.torch_device, autocast=False)
    tbf = torch_forward(tmodel, src, args.torch_device, autocast=True)
    with jax.default_matmul_precision("highest"):
        j32 = jax_forward(jax_encoder(tmodel, jnp.float32), src)
    jbf = jax_forward(jax_encoder(tmodel, jnp.bfloat16), b16)

    fp32_rel = rel_rmse(j32, t32)
    eps, eps_ref, floor, rel_bf16 = rel_rmse(t32, off), rel_rmse(tbf, t32), rel_rmse(jbf, j32), rel_rmse(jbf, off)
    limit = eps + REF_COEF * eps_ref
    ok_a, ok_b = fp32_rel <= FP32_LIMIT, rel_bf16 <= limit
    print(f"E2E_MEM_FP32={'PASS' if ok_a else 'FAIL'} rel_rmse={fp32_rel:.6g} limit=1e-3", flush=True)
    print(f"E2E_MEM_ENCODER={'PASS' if ok_b else 'FAIL'} windows={len(rows)} manifest_sha={man_sha} eps={eps:.6g} "
          f"eps_ref_fwd={eps_ref:.6g} floor_diag={floor:.6g} rel_rmse_bf16={rel_bf16:.6g} limit={limit:.6g} "
          f"depth={G3_DEPTH}", flush=True)
    return 0 if (ok_a and ok_b) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encoder")
    e.add_argument("--ckpt", required=True, type=pathlib.Path, help="P3 checkpoint_epoch_72.pt")
    e.add_argument("--latents", required=True, type=pathlib.Path, help="源 fp32 latent 目录")
    e.add_argument("--manifest", default=None, help="表搬过目录时指到现在的建库清单；缺省用表里记的路径")
    e.add_argument("--torch-device", default="cpu")
    y = sub.add_parser("layout")
    y.add_argument("--framesamp", required=True, type=pathlib.Path, help="每帧 64 个 token 的帧库")
    y.add_argument("--assets-dir", required=True, type=pathlib.Path, help="归一化统计目录")
    for q in (e, y):
        q.add_argument("--table768", required=True, type=pathlib.Path)
        q.add_argument("--table16", required=True, type=pathlib.Path)
    b = sub.add_parser("blank768")
    b.add_argument("--manifest", required=True, type=pathlib.Path)
    b.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args(argv)
    return {"encoder": run_encoder, "layout": run_layout, "blank768": run_blank768}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
