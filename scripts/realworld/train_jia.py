#!/usr/bin/env python3
"""真机训练入口（甲、乙共用，按 --config 选）：定好配置、核对数据和统计，再调用 scripts/training/train.py 的训练主循环。

三个档位：
  first-batch  用同一套配置读出第一批并打印形状，不建模型；
  smoke        短测，步数、批大小、日志间隔自定；
  formal       正式训练，只接受批 128 或批 64 两组配方。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import sys

_REPO = pathlib.Path(__file__).resolve().parents[2]
HISTORY_CONFIG = {"mme_vla_suite_rw_jia": "perceptual-framesamp-modul-8frame-8x8.yaml",
                  "rw_yi_swap_e2e8": "perceptual-framesamp-modul-8frame-8x8-e2eenc8-rw.yaml"}
# (总批, 步数, 预热, 存档间隔)
FORMAL_RECIPES = ((128, 30_001, 5_000, 5_000), (64, 60_001, 10_000, 10_000))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=("first-batch", "smoke", "formal"), required=True)
    ap.add_argument("--config", choices=tuple(HISTORY_CONFIG), default="mme_vla_suite_rw_jia")
    ap.add_argument("--data-root", type=pathlib.Path, required=True, help="数据根（README 第 1 节）")
    ap.add_argument("--view", choices=("orig", "swap"), required=True)
    ap.add_argument("--run-name", default="")
    ap.add_argument("--ckpt-root", type=pathlib.Path, help="存档根，smoke、formal 必填")
    ap.add_argument("--record-dir", type=pathlib.Path, help="逐步指标目录（写 metrics.jsonl）")
    ap.add_argument("--devices", type=int, choices=(2, 4, 8), required=True)
    ap.add_argument("--batch-size", type=int, default=128, help="总批")
    ap.add_argument("--steps", type=int, default=30_001)
    ap.add_argument("--warmup", type=int, default=5_000)
    ap.add_argument("--save-interval", type=int, default=5_000)
    ap.add_argument("--log-interval", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--prefetch", type=int, help="每个 worker 预取几批；不给就用 torch 默认的 2，乙给 1")
    ap.add_argument("--mem-fraction", type=float, help="XLA 显存预占比例，smoke、formal 必填")
    args = ap.parse_args()
    if args.batch_size % args.devices:
        ap.error(f"总批 {args.batch_size} 不能被卡数 {args.devices} 整除")
    if args.tier != "first-batch" and not (args.run_name and args.ckpt_root and args.mem_fraction):
        ap.error("smoke、formal 必须给 --run-name、--ckpt-root、--mem-fraction")
    recipe = (args.batch_size, args.steps, args.warmup, args.save_interval)
    if args.tier == "formal" and recipe not in FORMAL_RECIPES:
        ap.error(f"正式档只接受（总批、步数、预热、存档间隔）{FORMAL_RECIPES}，收到 {recipe}")
    return args


def build_config(args, root: pathlib.Path):
    import mme_vla_suite.training.config as _config
    base = _config.get_config(args.config)
    return dataclasses.replace(
        base,
        exp_name=args.run_name or "first-batch",
        model=dataclasses.replace(base.model, history_config=HISTORY_CONFIG[args.config]),
        data=dataclasses.replace(base.data, view_path=str(root / f"view_{args.view}.json"),
                                 assets=dataclasses.replace(base.data.assets, assets_dir=str(root / "norm"))),
        dataset_path=str(root / "framesamp"),
        checkpoint_base_dir=str(args.ckpt_root.resolve()) if args.ckpt_root else base.checkpoint_base_dir,
        batch_size=args.batch_size, num_workers=args.num_workers, fsdp_devices=args.devices,
        num_train_steps=args.steps, save_interval=args.save_interval, keep_period=args.save_interval,
        log_interval=args.log_interval,
        lr_schedule=dataclasses.replace(base.lr_schedule, warmup_steps=args.warmup,
                                        decay_steps=max(args.steps, args.warmup + 1)))


def check_data(config, args, root: pathlib.Path):
    """视图名和真机统计：缺了、换了都不开训。视图内容由读取器再核。"""
    from mme_vla_suite.training.realworld_view import norm_stats_sha256
    data_config = config.data.create(config.assets_dirs, config.model)
    view = json.loads(pathlib.Path(config.data.view_path).read_text())
    if view["name"] != args.view:
        raise SystemExit(f"视图文件里的名字 {view['name']!r} 不是 {args.view!r}")
    if data_config.norm_stats is None:
        raise SystemExit(f"没有真机统计: {root}/norm/realworld")
    record = json.loads((root / "norm" / "realworld" / "norm_record.json").read_text())
    loaded = norm_stats_sha256(data_config.norm_stats)
    if loaded != record["arrays_sha256"] or record["manifest_sha256"] != view["manifest_sha256"]:
        raise SystemExit(f"实际加载的统计 {loaded[:16]}… 和验收时记的 {record['arrays_sha256'][:16]}… 不符，或不属于这份清单")
    return data_config, loaded


def first_batch(config, data_config, args, stats_sha: str) -> None:
    import jax
    import numpy as np
    from mme_vla_suite.training.dataloader import create_data_loader
    # 和训练主循环同一个加载函数、同一组参数；只在一台设备上收批，不受现场卡数限制
    loader = create_data_loader(
        config.dataset_path, data_config, history_config=config.model.history_config,
        sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]), shuffle=True,
        action_horizon=config.model.action_horizon, batch_size=config.batch_size,
        num_workers=config.num_workers, seed=config.seed, prefetch_factor=args.prefetch)
    obs, actions = next(iter(loader))
    tensors = {**{f"image/{k}": v for k, v in obs.images.items()}, "state": obs.state, "actions": actions,
               **{k: getattr(obs, k) for k in ("static_image_emb", "static_pos_emb", "static_mask", "tokenized_prompt")}}
    for key, value in tensors.items():
        print(f"BATCH {key} {tuple(value.shape)} {value.dtype}")
    b = config.batch_size
    if obs.motion_emb is not None:
        want = {"motion_emb": ((b, 1440, 16384), "bfloat16"), "motion_pos": ((b, 160, 256), "float32"),
                "motion_mask": ((b, 160), "bool"), "mem_order": ((b, 672), "int32")}
        got = {k: (tuple(getattr(obs, k).shape), str(getattr(obs, k).dtype)) for k in want}
        print(f"BATCH motion {got} visible_windows={np.asarray(obs.motion_mask).sum(1).tolist()}")
        if got != want:
            raise SystemExit(f"motion 输入形状不对，应为 {want}")
    ok = (tuple(actions.shape) == (b, 20, 32) and tuple(obs.static_image_emb.shape) == (b, 512, 2048)
          and all(tuple(v.shape) == (b, 224, 224, 3) for v in obs.images.values()) and len(obs.images) == 2
          and bool(np.isfinite(np.asarray(actions)).all()))
    print(f"READ_BATCH={'PASS' if ok else 'FAIL'} host={os.uname().nodename} config={args.config} view={args.view} "
          f"batch={b} workers={config.num_workers} samples={loader._total_samples} norm={stats_sha[:16]}")
    if not ok:
        raise SystemExit(1)


def main() -> None:
    args = parse_args()
    root = args.data_root.resolve()
    if args.mem_fraction:
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.mem_fraction)
    # 库里记的是打包时的绝对路径，换机器后按数据根改指
    os.environ.setdefault("MMEVLA_FRAMESAMP_SOURCE", str(root / "source"))
    os.environ.setdefault("MMEVLA_FRAMESAMP_MANIFEST", str(root / "manifest.json"))
    if args.config == "rw_yi_swap_e2e8":
        os.environ.setdefault("MMEVLA_MOTION_STORE", str(root / "motion_wan" / "store"))
        if args.tier == "smoke" and args.record_dir:      # 末步另记 EMA 摘要和固定输入下的动作，供 check_yi.py smoke 比
            os.environ["TRAIN_EMA_RECORD_DIR"] = str(args.record_dir.resolve())
    if args.prefetch:
        os.environ["TRAIN_PREFETCH_FACTOR"] = str(args.prefetch)
    os.chdir(_REPO)                      # 记忆配置按仓库相对路径读
    sys.path[:0] = [str(_REPO / "src"), str(_REPO / "scripts" / "training")]

    config = build_config(args, root)
    data_config, stats_sha = check_data(config, args, root)
    if args.tier == "first-batch":
        first_batch(config, data_config, args, stats_sha)
        return

    import jax
    if jax.device_count() != args.devices:
        raise SystemExit(f"卡数 {args.devices} 和实际可见的 {jax.device_count()} 张不符")
    import train
    if args.record_dir:
        train._install_metrics_recorder(args.record_dir)
    try:
        train.main(config)
    finally:
        if args.record_dir:
            train._finalize_record(args.record_dir, config)
    print(f"TRAIN_DONE run={args.run_name} steps={args.steps} checkpoint={config.checkpoint_dir}")


if __name__ == "__main__":
    main()
