#!/usr/bin/env python3
"""乙线核对入口（一次性脚本，主环境）。每个子命令不过就非零退出。

table   转表逐行核对：自己按清单推窗口和行号（不用 motion_store 的索引公式），从源 latent 重算 bf16，与表逐行逐字节比；
        ``--framesamp`` 核表和帧库出自同一份清单；``--ref-table`` 核行号索引与旧 768 表逐条相同（仿真对拍用）。
        ``WAN_TABLE=PASS rows=… mismatches=0``
motion-online  在线离线一致（只有 motion）：把一条 H5 按「演示段一批、执行段每 16 帧一批」喂给在线记忆 FrameSampMemory，窗口经
        真实的 Wan sidecar 编码，每批之后和离线表比：可见窗、掩码、时刻、bf16 字节逐位相等。显卡型号须与抽取时相同。
        ``ONLINE_MOTION=PASS …``
views   两份视图下，同一原始样本的四个 motion 字段逐字节相同；motion_emb 等于按条号和整条帧号独立推出的表行；预分配路径
        getitem_into 与 __getitem__ 相同。``MOTION_SOURCE=PASS samples=… motion_diff=0``
batches 用指定代码目录按真机配置读 3 批，逐键记摘要（每个代码目录单独起进程）；两份用 check_jia.py regress --batches 比。
bench   调 g0/bench_train_steps.py 跑几步并记摘要；代码目录由环境变量 BENCH_SOURCE_ROOT 指定。旁支代码的第 0 步固定窗诊断和
        后台取批在这里换掉（前者读 1,600 条库的行号，后者会被记录器替换），训练计算不动。其余参数原样传给它。
regress 新旧同机对比：每组两份 bench 记录，逐步标量（两边都有的键）、输入摘要、训练状态摘要全部逐位相同。
        ``REGRESS_YI=PASS groups=…``
smoke   200 步短测：损失下降；末步存档的逐叶摘要和训练时送进存档的 EMA 相同；同一输入、同一噪声下动作一致；编码器 11 组都有
        非零梯度、训练权重都变了。``SMOKE200_YI=PASS groups=11/11``
online  整条回放：从头在线喂一遍，每次决策的记忆与读取器逐项比，motion 四项逐位相等，并量耗时。``ONLINE_OFFLINE_YI=PASS …``
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import sys
import time

import ml_dtypes
import numpy as np

from mme_vla_suite.datastore import motion_store as ms
from mme_vla_suite.datastore.manifest import load_manifest

ROW = (9, 16, 32, 32)
_REPO = pathlib.Path(__file__).resolve().parents[2]
CONFIG, HISTORY = "rw_yi_swap_e2e8", "perceptual-framesamp-modul-8frame-8x8-e2eenc8-rw.yaml"
MOTION_KEYS = ("motion_emb", "motion_pos", "motion_mask", "mem_order")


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


def run_motion_online(args) -> bool:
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


def make_dataset(root: pathlib.Path, view: str, table: pathlib.Path):
    import mme_vla_suite.training.config as _config
    from mme_vla_suite.models.config.utils import get_history_config
    from mme_vla_suite.training.framesamp_dataset import FrameSampDataset
    base = _config.get_config(CONFIG)
    data = dataclasses.replace(base.data, view_path=str(root / f"view_{view}.json"),
                               assets=dataclasses.replace(base.data.assets, assets_dir=str(root / "norm")))
    dc = data.create(base.assets_dirs, base.model)
    return FrameSampDataset(str(root / "framesamp"), dc, get_history_config(HISTORY), 20, source_root=str(root / "source"),
                            manifest_path=str(root / "manifest.json"), view_path=dc.realworld_view, motion_root=str(table))


def run_views(args) -> bool:
    manifest = load_manifest(args.root / "manifest.json")
    first_row = np.cumsum([0] + [len(windows_of(e)) for e in manifest["episodes"]])
    store = ms.MotionStore(args.table, manifest_path=str(args.root / "manifest.json"))
    ds = {v: make_dataset(args.root, v, args.table) for v in ("orig", "swap")}
    row_of = {v: {int(x): i for i, x in enumerate(d._view.sample_id)} for v, d in ds.items()}
    swapped = [int(x) for x, f in zip(ds["swap"]._view.sample_id, ds["swap"]._view.swap_from) if f >= 0]
    plain = sorted(set(row_of["swap"]) - set(swapped))
    plain = np.random.default_rng(0).choice(plain, min(args.samples, len(plain)), replace=False).tolist()
    rows = json.loads((args.root / "view_swap.json").read_text())["rows"]
    where = {s: (g, k) for s, g, k in zip(rows["sample_id"], rows["episode"], rows["exec_step"], strict=True)}
    bad = 0
    slot = np.full((1440, 16384), 1, ml_dtypes.bfloat16)                    # 预填非零，验尾部确实清零
    for n, sample in enumerate(swapped + plain):
        a, b = ds["orig"][row_of["orig"][sample]], ds["swap"][row_of["swap"][sample]]
        same = all(a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes() for k in MOTION_KEYS)
        g, step = where[sample]
        now = manifest["episodes"][g]["exec_start_idx"] + step
        vis = [first_row[g] + i for i, (seg, _, s) in enumerate(windows_of(manifest["episodes"][g])) if seg == "demo" or s + 32 <= now]
        want = np.zeros((1440, 16384), ml_dtypes.bfloat16)
        if vis:
            want[:9 * len(vis)] = np.asarray(store.rows(vis)).reshape(-1, 16384)
        same &= a["motion_emb"].tobytes() == want.tobytes() and int(a["motion_mask"].sum()) == len(vis)
        same &= sorted(a["mem_order"].tolist()) == list(range(672))
        if n % 10 == 0:
            c = ds["swap"].getitem_into(row_of["swap"][sample], slot)
            same &= c["motion_emb"] is slot and slot.tobytes() == want.tobytes()
        bad += not same
    print(f"MOTION_SOURCE={'FAIL' if bad else 'PASS'} samples={len(swapped) + len(plain)} swapped={len(swapped)} motion_diff={bad}")
    return bad == 0


def run_batches(args) -> bool:
    import hashlib

    import jax
    import mme_vla_suite.training.config as _config
    import mme_vla_suite.training.dataloader as dl
    if not pathlib.Path(dl.__file__).is_relative_to(args.code_root) or args.out.exists():
        raise SystemExit(f"代码来自 {dl.__file__}，不在 {args.code_root}；或 {args.out} 已存在")
    os.chdir(args.code_root)
    os.environ.update(MMEVLA_FRAMESAMP_SOURCE=str(args.root / "source"), MMEVLA_FRAMESAMP_MANIFEST=str(args.root / "manifest.json"))
    base = _config.get_config("mme_vla_suite_rw_jia")
    data = dataclasses.replace(base.data, view_path=str(args.root / f"view_{args.view}.json"),
                               assets=dataclasses.replace(base.data.assets, assets_dir=str(args.root / "norm")))
    dc = data.create(base.assets_dirs, base.model)
    loader = dl.create_data_loader(str(args.root / "framesamp"), dc, "perceptual-framesamp-modul-8frame-8x8.yaml", 20, 8, shuffle=True,
                                   num_batches=3, num_workers=2, seed=42,
                                   sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]))
    out = [{jax.tree_util.keystr(p): [str(v.dtype), list(v.shape), hashlib.sha256(np.asarray(v).tobytes()).hexdigest()]
            for p, v in jax.tree_util.tree_flatten_with_path(batch)[0]} for batch in loader]
    args.out.write_text(json.dumps({"code_root": str(args.code_root), "batches": out}, indent=1) + "\n")
    print(f"RW_BATCHES code={args.code_root} view={args.view} batches={len(out)} keys={len(out[0])}")
    return len(out) == 3


def run_bench(rest: list[str]) -> bool:
    """rest 是给 bench_train_steps.py 的命令行（配置名在最前）。"""
    sys.path.insert(0, str(_REPO / "scripts" / "training" / "g0"))
    import bench_train_steps as bench
    bench._EXPECTED_HISTORY_CONFIGS += ("perceptual-framesamp-modul-8frame-8x8-e2eenc.yaml", HISTORY)
    if hasattr(bench._train, "_e2e_step0_diagnostics"):                    # 旁支代码
        bench._train._e2e_step0_diagnostics = lambda *a: None
        loader_cls = bench._openpi_dl.TorchDataLoader

        def plain_iter(self):                                              # 占位：记录器核完源码特征后会整个换掉它
            num_items = 0
            for batch in self._data_loader:                                # 取完即 StopIteration
                num_items += 1
                yield bench.jax.make_array_from_process_local_data(self._sharding, batch)
        loader_cls.__iter__ = plain_iter
    sys.argv = ["bench_train_steps.py", *rest]
    bench.main()
    return True


def run_regress(args) -> bool:
    def rows(d, name):
        return [json.loads(line) for line in (d / name).read_text().splitlines()]
    errors = []
    for old, new in args.pair:
        m0, m1 = rows(old, "metrics.jsonl"), rows(new, "metrics.jsonl")
        keys = [k for k, v in m0[0].items() if isinstance(v, dict) and k in m1[0]]
        if not {"loss", "grad_norm", "param_norm"} <= set(keys):
            errors.append(f"{new.name} 缺标量，只有 {keys}")
        steps = {}
        for name, pick in (("metrics.jsonl", lambda r: [r[k]["hex"] for k in keys]),
                           ("batch_digests.jsonl", lambda r: (r["step"], r["batch_digest"])),
                           ("param_checksums.jsonl", lambda r: (r["step"], r["state_digest"]))):
            x, y = ([pick(r) for r in rows(d, name)] for d in (old, new))
            steps[name] = len(x)
            diff = [i for i, (p, q) in enumerate(zip(x, y)) if p != q]
            if diff or len(x) != len(y) or not x:
                errors.append(f"{new.name} {name} 行数 {len(x)}/{len(y)}，不同的行 {diff}")
        print(f"[regress] {old.name} 对 {new.name} 行数 {steps} 标量 {keys}")
    for e in errors:
        print(f"  不符: {e}")
    print(f"REGRESS_YI={'FAIL' if errors else 'PASS'} groups={len(args.pair)}")
    return not errors


def run_smoke(args) -> bool:
    import jax
    import flax.nnx as nnx
    import openpi.models.model as _model
    import openpi.training.sharding as sharding
    from omegaconf import OmegaConf
    sys.path.insert(0, str(_REPO / "scripts" / "training"))
    import train
    import mme_vla_suite.training.config as _config
    from mme_vla_suite.models.integration.history_observation import HistAugObservation
    from mme_vla_suite.models.representation import percep_mem as pm
    from mme_vla_suite.policies.policy_config import _assert_param_tree_exact, _load_resolved_snapshot, check_e2e_provenance

    errors = []
    rows = [json.loads(line) for line in (args.record_dir / "metrics.jsonl").read_text().splitlines()]
    loss = [r["loss"]["dec"] for r in rows]
    first, last = float(np.mean(loss[:20])), float(np.mean(loss[-20:]))
    if len(rows) != args.steps or not last < first or not np.isfinite(loss).all():
        errors.append(f"损失 {len(rows)} 步，首 20 步均值 {first:.4f}，末 20 步均值 {last:.4f}")
    groups = sorted(k[len("e2e_grad/"):] for k in rows[0] if k.startswith("e2e_grad/"))
    alive = [g for g in groups if all(r[f"e2e_grad/{g}"]["dec"] > 0 for r in rows)
             and sum(r[f"e2e_delta/{g}"]["dec"] > 0 for r in rows[1:]) > len(rows) // 2]
    print("  各组梯度范数（首步, 末步）与训练权重末步变化：", {g: tuple(f"{x:.2e}" for x in (
        rows[0][f"e2e_grad/{g}"]["dec"], rows[-1][f"e2e_grad/{g}"]["dec"], rows[-1][f"e2e_delta/{g}"]["dec"])) for g in groups})
    if len(groups) != 11 or alive != groups:
        errors.append(f"编码器 {len(groups)} 组里只有 {alive} 有梯度且在变")

    # 读回的存档与训练时送进存档的 EMA：逐叶摘要相同；严格按模型定义装载；固定输入下的动作一致
    params = _model.restore_params(args.ckpt / "params", restore_type=np.ndarray)
    saved = json.loads((args.record_dir / "ema_digests.json").read_text())
    got = train.tree_digests(params)
    diff = sorted(k for k in saved.keys() | got.keys() if saved.get(k) != got.get(k))
    if diff:
        errors.append(f"存档和送存的 EMA 有 {len(diff)} 叶不同: {diff[:3]}")
    history, _ = _load_resolved_snapshot(args.ckpt.parent)
    mc = dataclasses.replace(_config.get_config(CONFIG).model, history_config=history)
    model = mc.load(params, remove_extra_params=False)
    _assert_param_tree_exact(model, params)
    check_e2e_provenance(history.motion, json.loads((args.ckpt.parent / "motion_provenance.json").read_text()),
                         nnx.state(model, nnx.Param), args.ckpt.parent)
    graphdef, state = nnx.split(model)
    fields: dict = {}
    for key, x in np.load(args.record_dir / "ema_input.npz").items():       # 键形如 .state、.images['base_0_rgb']
        name, _, sub = key[1:].partition("['")
        x = x.view(ml_dtypes.bfloat16) if x.dtype == np.uint16 else x
        if sub:
            fields.setdefault(name, {})[sub[:-2]] = x
        else:
            fields[name] = x
    mesh = sharding.make_mesh(jax.device_count())                           # 与训练同样的卡数、同样的切分
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    obs = HistAugObservation(**jax.device_put(fields, data))
    state = jax.device_put(state, sharding.fsdp_sharding(state, mesh))
    now = train.fixed_actions(graphdef, state, obs, mesh)
    action_diff = float(np.abs(now - np.load(args.record_dir / "ema_actions.npy")).max())
    if not action_diff <= args.action_tol:
        errors.append(f"固定输入下动作最大差 {action_diff:.2e} > {args.action_tol}")
    for e in errors:
        print(f"  不符: {e}")
    layers = OmegaConf.select(history, "motion.encoder.layers")
    n_enc = sum(pm.e2e_param_group_counts(nnx.state(model, nnx.Param)).values())
    print(f"SMOKE200_YI={'FAIL' if errors else 'PASS'} groups={len(alive)}/11 steps={len(rows)} first20={first:.4f} last20={last:.4f} "
          f"layers={layers} encoder_params={n_enc} ckpt_leaves={len(got)} leaf_diff={len(diff)} action_max_diff={action_diff:.2e}")
    return not errors


def run_online(args) -> bool:
    import check_jia as cj
    import mme_vla_suite.training.config as _config
    from mme_vla_suite.policies.policy_config import create_trained_policy
    manifest = load_manifest(args.root / "manifest.json")
    e = next(x for x in manifest["episodes"] if not x["holdout"])
    data, es = cj.episode_frames(args, e), e["exec_start_idx"]
    ds = make_dataset(args.root, "orig", args.table)
    policy = create_trained_policy(_config.get_config(CONFIG), args.ckpt)
    errors, rel, times, fed = [], [], [], 0
    policy.reset()
    # 演示段必须和执行段首帧一起整段送：在线记忆按「演示段已全部到货」编演示窗
    for k in range(0, min(e["exec_samples"], 16 * 12), 16):
        t = es + k
        enc0, t0 = policy.mem_buffer.motion_encode_s, time.perf_counter()
        policy.add_buffer({"images": data["A"][fed:t + 1, None], "state": data["state"][fed:t + 1], "exec_start_idx": es})
        t1 = time.perf_counter()
        wan = policy.mem_buffer.motion_encode_s - enc0
        out = policy.infer(cj.observe(data, t))
        times.append((t1 - t0 - wan, wan, time.perf_counter() - t1, out["infer_time_ms"] / 1e3))
        fed = t + 1
        on, off = policy._prepare_history({}), ds[e["exec_sample_offset"] + k]
        for key in (*MOTION_KEYS, "static_pos_emb", "static_mask"):
            x, y = np.asarray(on[key]), np.asarray(off[key])
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                errors.append(f"第 {k} 步 {key} 不同")
        if not np.allclose(on["static_state_emb"], off["static_state_emb"], atol=1e-6):
            errors.append(f"第 {k} 步 static_state_emb 不同")
        x, y = (np.asarray(d["static_image_emb"]).astype(np.float64) for d in (on, off))
        rel.append(float(np.linalg.norm(x - y) / np.linalg.norm(y)))
        if out["actions"].shape != (20, 8) or not np.isfinite(out["actions"]).all():
            errors.append(f"第 {k} 步动作不对 {out['actions'].shape}")
    policy._motion_client.close()
    if max(rel) > 0.01:
        errors.append(f"SigLIP 相对差 {max(rel):.4f} > 1%，先排查")
    steady = np.median(np.array(times[3:]) * 1e3, axis=0)                   # 前几次含编译
    print(f"  耗时中位（毫秒，{len(times) - 3} 次）：SigLIP 16 帧 {steady[0]:.0f}，Wan 新窗 {steady[1]:.0f}，"
          f"推理 {steady[2]:.0f}（其中模型 {steady[3]:.0f}），合计 {steady[:3].sum():.0f}")
    for err in errors:
        print(f"  不符: {err}")
    print(f"ONLINE_OFFLINE_YI={'FAIL' if errors else 'PASS'} ep=RW{e['rw_id']:03d} decisions={len(times)} "
          f"motion_windows={policy.mem_buffer.motion_encode_calls} siglip_rel_diff_max={max(rel):.4%}")
    return not errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--latents", required=True, type=pathlib.Path, nargs="+")
    t.add_argument("--framesamp", type=pathlib.Path)
    t.add_argument("--ref-table", type=pathlib.Path)
    o = sub.add_parser("motion-online")
    o.add_argument("--h5-root", required=True, type=pathlib.Path)
    o.add_argument("--episode", type=int, default=0, help="清单里的第几条")
    for p in (t, o):
        p.add_argument("--manifest", required=True, type=pathlib.Path)
        p.add_argument("--table", required=True, type=pathlib.Path)
    P = pathlib.Path
    v = sub.add_parser("views")
    v.add_argument("--samples", type=int, default=64, help="没换图的样本抽多少个")
    b = sub.add_parser("batches")
    b.add_argument("--code-root", required=True, type=P)
    b.add_argument("--view", choices=("orig", "swap"), required=True)
    b.add_argument("--out", required=True, type=P)
    r = sub.add_parser("regress")
    r.add_argument("--pair", required=True, type=P, nargs=2, action="append", metavar=("旧记录", "新记录"))
    m = sub.add_parser("smoke")
    m.add_argument("--record-dir", required=True, type=P)
    m.add_argument("--steps", type=int, default=200)
    m.add_argument("--action-tol", type=float, default=1e-2, help="固定输入下动作的最大允许差（归一化后的动作）")
    f = sub.add_parser("online")
    for q in (v, b, f):
        q.add_argument("--root", required=True, type=P, help="数据根")
    for q in (v, f):
        q.add_argument("--table", required=True, type=P)
    for q in (m, f):
        q.add_argument("--ckpt", required=True, type=P, help="存档步目录，如 …/199")
    sub.add_parser("bench", add_help=False)
    args, rest = ap.parse_known_args()
    if args.cmd == "bench":
        return 0 if run_bench(rest) else 1
    if rest:
        ap.error(f"不认识的参数 {rest}")
    for name, value in vars(args).items():
        if isinstance(value, P):
            setattr(args, name, value.resolve())
        elif name == "latents":
            args.latents = [x.resolve() for x in value]
    if args.cmd != "batches":
        os.chdir(_REPO)
    run = {"table": run_table, "motion-online": run_motion_online, "views": run_views, "batches": run_batches,
           "regress": run_regress, "smoke": run_smoke, "online": run_online}[args.cmd]
    return 0 if run(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
