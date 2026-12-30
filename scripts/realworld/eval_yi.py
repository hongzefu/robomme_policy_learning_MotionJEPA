#!/usr/bin/env python3
"""按 16 步间隔回放真实观测，评估甲或乙模型的动作预测。"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import pathlib
import time

import h5py
import numpy as np

STRIDE = 16
HORIZON = 20
ACTION_DIM = 32
SCORED_DIM = 8
MANIFEST_SHA = "a63950bbd5c632566c01c85fc0e169019d315183e4a612e8303746bac6343172"
NORM_SHA = "e24dfa6e64f9c2fc0eb775e18833e3072e559ed194b9363b6ef4109bde0baa9e"
CHUNK_FIELDS = ("step", "split", "rw_id", "start", "valid", "action_mse", "read_seconds",
                "inference_seconds")
EPISODE_FIELDS = ("step", "split", "rw_id", "light_group", "target", "count", "chunks",
                  "actions", "action_mse")

PAIRS = ((43, 52), (25, 28), (83, 88), (141, 147), (13, 18),
         (132, 134), (185, 194), (107, 109), (62, 66), (171, 174))
def select(manifest, view, holdout):
    episodes = manifest["episodes"]
    by_id = {e["rw_id"]: e for e in episodes}
    marked = {e["rw_id"] for e in episodes if e["holdout"]}
    view_eps = set(map(int, view.episode))
    pairs = []
    for group, (val, train) in enumerate(PAIRS, 1):
        v, t = by_id[val], by_id[train]
        candidates = [e for e in episodes if not e["holdout"] and not e["has_miss"]
                      and all(e[k] == v[k] for k in ("light_group", "target", "count"))]
        assert v["light_group"] == group and min(e["rw_id"] for e in candidates) == train
        assert t["global_episode_idx"] in view_eps and v["global_episode_idx"] not in view_eps
        pairs.append((v, t))
    assert marked == {v for v, _ in PAIRS} == set(holdout["all"])
    assert len(view_eps) == len(episodes) - len(marked)
    print("SPLIT=PASS pairs=10 overlap=0", flush=True)
    return [("val", p[0]) for p in pairs] + [("train", p[1]) for p in pairs]


def raw_episode(root, e):
    with h5py.File(root / "h5" / e["h5_file"], "r") as f:
        ep = f[f"episode_{e['raw_ep_idx']}"]
        start, n = e["exec_start_idx"], e["exec_samples"]
        actions = np.stack([ep[f"timestep_{start + k}/action/joint_action"][()] for k in range(n)])
    return actions


def input_checks(root, ds, orig_view, by_id, motion_enabled):
    from mme_vla_suite.shared.sampling import even_sampling_indices
    if motion_enabled:
        from mme_vla_suite.datastore import motion_store as ms
    e = by_id[25]
    with h5py.File(root / "h5" / e["h5_file"], "r") as f:
        ep = f[f"episode_{e['raw_ep_idx']}"]
        for k in (0, 8, 9, 15, 16, 544):
            item = ds[e["exec_sample_offset"] + k]
            t = e["exec_start_idx"] + k
            for key, cam in (("image", "front_rgb"), ("wrist_image", "wrist_rgb")):
                assert np.array_equal(item[key], ep[f"timestep_{t}/obs/{cam}"][()])
            assert max(even_sampling_indices(t, ds._max_frames)) <= t
            if motion_enabled:
                _, times = ms.visible_motion_rows(ds._motion_entries[e["global_episode_idx"]], t)
                # 演示窗在执行之前均已知，执行窗须完整到达。
                assert all(x < e["exec_start_idx"] or x + 32 <= t for x in times)
    e = by_id[28]
    idx = e["exec_sample_offset"] + 16
    row = np.flatnonzero(orig_view.sample_id == idx)
    assert len(row) == 1
    raw = ds[idx]
    ds._view = orig_view
    original = ds[int(row[0])]
    ds._view = None
    for key in ("image", "wrist_image", "state", "actions", "static_image_emb", "static_pos_emb",
                "static_state_emb", "static_mask", "motion_emb", "motion_pos", "motion_mask", "mem_order"):
        assert np.array_equal(raw[key], original[key]), key
    print("INPUT=PASS raw=6 future=0 orig28=1", flush=True)


def write_csv(path, fields, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_episode(root, episode, split, step, args, ds, transformed, unnormalize, sample_fn):
    import jax
    import jax.numpy as jnp
    from mme_vla_suite.models.integration.history_observation import HistAugObservation

    rw_id = episode["rw_id"]
    actual = raw_episode(root, episode)
    n = episode["exec_samples"]
    if actual.shape != (n, SCORED_DIM):
        raise ValueError(f"RW{rw_id} 的 H5 动作形状与清单不符: {actual.shape}")
    starts = [0, STRIDE, ((n - 1) // STRIDE) * STRIDE] if args.smoke_id else list(range(0, n, STRIDE))
    chunks, predictions, labels, pred_absolute, true_absolute = [], [], [], [], []
    noise_sha256 = []
    seed = jax.random.key(args.seed)
    output_shape = (HORIZON, ACTION_DIM)
    for k in starts:
        read_start = time.monotonic()
        idx = episode["exec_sample_offset"] + k
        raw = ds[idx]
        expected = actual[np.minimum(k + np.arange(HORIZON), n - 1)]
        if not np.allclose(raw["actions"], expected, atol=1e-5, rtol=0):
            raise ValueError(f"RW{rw_id} 起点 {k} 的源动作与 H5 不符")
        state = np.asarray(raw["state"]).copy()
        item = transformed._transform(raw)
        label = np.asarray(item["actions"], dtype=np.float32)
        batch = jax.tree.map(lambda x: None if x is None else jnp.asarray(x)[None], item,
                             is_leaf=lambda x: x is None)
        obs = HistAugObservation.from_dict(batch)
        read_seconds = time.monotonic() - read_start

        infer_start = time.monotonic()
        key = jax.random.fold_in(seed, rw_id * 100000 + k)
        key = jax.random.fold_in(key, 100)
        noise = jax.random.normal(key, (1, *output_shape), dtype=jnp.float32)
        pred = np.asarray(sample_fn(key, obs, num_steps=10, noise=noise))[0]
        inference_seconds = time.monotonic() - infer_start
        if pred.shape != output_shape or label.shape != output_shape:
            raise ValueError(f"RW{rw_id} 起点 {k} 的预测或标签形状不符")
        if pred.dtype != np.float32 or label.dtype != np.float32:
            raise ValueError(f"RW{rw_id} 起点 {k} 的预测或标签类型不为 float32")
        if not np.isfinite(pred).all() or not np.isfinite(label).all():
            raise ValueError(f"RW{rw_id} 起点 {k} 有非有限动作")

        absolute = unnormalize({"state": state, "actions": pred[:, :SCORED_DIM].copy()})["actions"]
        absolute[:, :7] += state[:7]
        recovered = unnormalize({"state": state, "actions": label[:, :SCORED_DIM].copy()})["actions"]
        recovered[:, :7] += state[:7]
        if not np.isfinite(absolute).all() or not np.allclose(recovered, expected, atol=1e-5, rtol=0):
            raise ValueError(f"RW{rw_id} 起点 {k} 的归一化动作还原不符")

        valid = min(STRIDE, n - k)
        residual = pred[:valid, :SCORED_DIM].astype(np.float64) - label[:valid, :SCORED_DIM]
        mse = float(np.mean(np.square(residual)))
        chunks.append(dict(step=step, split=split, rw_id=rw_id, start=k, valid=valid, action_mse=mse,
                           read_seconds=read_seconds, inference_seconds=inference_seconds))
        predictions.append(pred)
        labels.append(label)
        pred_absolute.append(absolute)
        true_absolute.append(expected)
        if args.smoke_id:
            noise_sha256.append(hashlib.sha256(np.asarray(noise).tobytes()).hexdigest())
        print(f"CHUNK step={step} rw_id={rw_id} start={k} valid={valid} "
              f"read_s={read_seconds:.3f} inference_s={inference_seconds:.3f}", flush=True)

    counts = [row["valid"] for row in chunks]
    if args.smoke_id:
        if starts != [0, 16, 544] or counts != [16, 16, 11]:
            raise ValueError(f"短测起点或有效数不符: {starts}, {counts}")
    elif sum(counts) != n:
        raise ValueError(f"RW{rw_id} 的有效动作没有覆盖全段")
    arrays = dict(starts=starts, valid_counts=counts, predictions=predictions, labels=labels,
                  pred_absolute=pred_absolute, true_absolute=true_absolute)
    if args.smoke_id:
        arrays["noise_sha256"] = noise_sha256
    row = dict(step=step, split=split, rw_id=rw_id, light_group=episode["light_group"],
               target=episode["target"], count=episode["count"], chunks=len(chunks), actions=sum(counts),
               action_mse=float(np.average([r["action_mse"] for r in chunks], weights=counts)))
    return row, chunks, arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("rw_yi_swap_e2e8", "mme_vla_suite_rw_jia"),
                        default="rw_yi_swap_e2e8")
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--ckpt", type=pathlib.Path, required=True)
    parser.add_argument("--steps", type=int, required=True, choices=(5000, 10000, 15000, 20000, 25000, 30000))
    parser.add_argument("--smoke-id", type=int, choices=(25,))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=1, choices=(1,))
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    import jax.numpy as jnp
    import flax.nnx as nnx
    import openpi.models.model as model_lib
    import openpi.transforms as transforms
    from openpi.shared import nnx_utils
    from openpi.training import checkpoints
    from openpi.training.data_loader import transform_dataset
    from mme_vla_suite.datastore.manifest import load_manifest
    from mme_vla_suite.policies.policy_config import (_load_resolved_snapshot, _assert_param_tree_exact,
                                                      check_e2e_provenance)
    from mme_vla_suite.training.config import get_config
    from mme_vla_suite.training.framesamp_dataset import FrameSampDataset
    from mme_vla_suite.training.realworld_view import load_view, norm_stats_sha256

    root, run, step = args.root.resolve(), args.ckpt.resolve(), args.steps
    ckpt = run / str(step)
    manifest = load_manifest(root / "manifest.json")
    if manifest["sha256"] != MANIFEST_SHA:
        raise ValueError("数据清单指纹不同")
    by_id = {e["rw_id"]: e for e in manifest["episodes"]}
    motion_enabled = args.config == "rw_yi_swap_e2e8"
    if motion_enabled:
        history, enabled = _load_resolved_snapshot(run)
        if not enabled:
            raise ValueError("存档未启用 motion")
    else:
        from mme_vla_suite.models.config.utils import get_history_config
        from train_jia import HISTORY_CONFIG
        history = get_history_config(HISTORY_CONFIG[args.config])
    base = get_config(args.config)
    model_cfg = dataclasses.replace(base.model, history_config=history, use_history=True)
    data_factory = dataclasses.replace(base.data, view_path=str(root / "view_orig.json"),
        assets=dataclasses.replace(base.data.assets, assets_dir=str(root / "norm")))
    default_dc = data_factory.create(base.assets_dirs, model_cfg)
    if motion_enabled:
        provenance = json.loads((run / "motion_provenance.json").read_text())
    stats = checkpoints.load_norm_stats(ckpt / "assets", default_dc.asset_id)
    digest = norm_stats_sha256(stats)
    if digest != NORM_SHA or digest != norm_stats_sha256(default_dc.norm_stats):
        raise ValueError("存档统计与固定训练库统计不同")
    dc = dataclasses.replace(default_dc, norm_stats=stats)
    ds = FrameSampDataset(str(root / "framesamp"), dc, history, HORIZON,
        source_root=str(root / "source"), manifest_path=str(root / "manifest.json"),
        view_path=dc.realworld_view, motion_root=str(root / "motion_wan" / "store") if motion_enabled else None)
    try:
        if motion_enabled and ds._motion_meta.provenance.get("vae") != provenance.get("vae"):
            raise ValueError("motion 表和存档 VAE 来源不同")
        orig_view = ds._view
        swap_view = load_view(root / "view_swap.json", manifest)
        selected = select(manifest, swap_view, json.loads((root / "holdout.json").read_text()))
        ds._view = None
        input_checks(root, ds, orig_view, by_id, motion_enabled)
        transformed = transform_dataset(ds, dc)
        unnormalize = transforms.Unnormalize(stats, use_quantiles=dc.use_quantile_norm)
        params = model_lib.restore_params(ckpt / "params", dtype=jnp.bfloat16)
        model = model_cfg.load(params, remove_extra_params=False)
        _assert_param_tree_exact(model, params)
        if motion_enabled:
            check_e2e_provenance(history.motion, provenance, nnx.state(model, nnx.Param), run)
        sample_fn = nnx_utils.module_jit(model.sample_actions)
        print(f"RESTORE=PASS step={step} norm_sha256={digest} manifest_sha256={MANIFEST_SHA} ckpt={ckpt}",
              flush=True)
        out = args.out / str(step)
        out.mkdir(parents=True, exist_ok=False)
        episodes, chunks = [], []
        for split, episode in selected:
            if args.smoke_id and episode["rw_id"] != args.smoke_id:
                continue
            row, detail, arrays = evaluate_episode(root, episode, split, step, args, ds, transformed,
                                                   unnormalize, sample_fn)
            np.savez_compressed(out / f"{split}_{episode['rw_id']}.npz", **arrays)
            episodes.append(row)
            chunks.extend(detail)
        write_csv(out / "episodes.csv", EPISODE_FIELDS, episodes)
        write_csv(out / "chunks.csv", CHUNK_FIELDS, chunks)
        total = (len(episodes), len(chunks), sum(row["valid"] for row in chunks))
        expected = (1, 3, 43) if args.smoke_id else (20, 576, 9026)
        if total != expected:
            raise ValueError(f"计数不符: {total} != {expected}")
        gate = "SAMPLE_SMOKE" if args.smoke_id else "EVAL"
        print(f"{gate}=PASS episodes={total[0]} chunks={total[1]} actions={total[2]}", flush=True)
    finally:
        ds.close()


if __name__ == "__main__":
    main()
