#!/usr/bin/env python3
"""甲线对拍闸门（一次性脚本）。每个子命令打印一行判定，不过就非零退出。

期望值从原始记录另行重算，不调用转换脚本的函数；全量才成立的绝对数只在清单为 200 条时核。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_REPO = pathlib.Path(__file__).resolve().parents[2]
SEGMENTS = ("demo", "exec")
CAMS = (("A", "front_rgb"), ("W", "wrist_rgb"))
HISTORY = "perceptual-framesamp-modul-8frame-8x8.yaml"


def verdict(name: str, errors: list[str], detail: str) -> None:
    for e in errors[:20]:
        print(f"  不符: {e}")
    print(f"{name}={'FAIL' if errors else 'PASS'} {detail}" + (f" errors={len(errors)}" if errors else ""), flush=True)
    if errors:
        raise SystemExit(1)


def load_json(path) -> dict:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def raw_steps(ep_dir: pathlib.Path) -> dict:
    import h5py
    with h5py.File(ep_dir / "steps.h5", "r") as f:
        return {seg: (f[seg]["q_des"][()], f[seg]["width_cmd"][()]) for seg in SEGMENTS}


def decode(path: pathlib.Path, wanted: set[int] | None = None) -> tuple[int, dict[int, np.ndarray]]:
    """解整个视频：返回总帧数和 wanted 里那些帧的 256 方图（在这里重写一遍裁剪和缩放）。"""
    import cv2
    import imageio_ffmpeg
    size, kept, n = 1280 * 720 * 3, {}, 0
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-threads", "2", "-i", str(path),
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=size) as p:
        while len(buf := p.stdout.read(size)) == size:
            if wanted and n in wanted:
                im = np.frombuffer(buf, np.uint8).reshape(720, 1280, 3)[0:720, 280:1000]
                kept[n] = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
            n += 1
    if p.returncode or buf:
        raise SystemExit(f"{path}: 解码失败")
    return n, kept


# ── 数据 ──────────────────────────────────────────────────────────────────────

def cmd_raw(args) -> None:
    """RAW_ALIGNMENT：视频帧数、steps.h5 行数、H5 内容三者一致。"""
    import h5py
    manifest = load_json(args.root / "manifest.json") if (args.root / "manifest.json").exists() else None
    h5s = sorted((args.root / "h5").glob("record_dataset_RW*.h5"))
    dirs = {int(load_json(m)["id"]): m.parent for m in args.raw_root.glob("g??/ep_*/meta.json")}

    def one(path):
        rw = int(path.stem[-3:])
        errs, raw = [], raw_steps(dirs[rw])
        count = int(load_json(dirs[rw] / "meta.json")["count"])
        with h5py.File(path, "r") as f:
            ep = f["episode_0"]
            total = sum(k.startswith("timestep_") for k in ep)
            nd, ne = (len(raw[s][0]) for s in SEGMENTS)
            if total != nd + ne:
                errs.append(f"RW{rw:03d} H5 {total} 步 != 原始 {nd}+{ne}")
            goal = ep["setup/task_goal"][0].decode()
            if (" once," in goal, " twice," in goal) != (count == 1, count == 2) or goal != goal.lower():
                errs.append(f"RW{rw:03d} 指令不对: {goal}")
            base = 0
            for seg in SEGMENTS:
                q, w = raw[seg]
                if w[0] != 80 or set(w) - {0, 48, 80}:
                    errs.append(f"RW{rw:03d} {seg} 夹爪指令不对")
                got = [ep[f"timestep_{base + i}"] for i in range(len(q))]
                want = np.column_stack([q, w]).astype(np.float32)
                if not np.array_equal(np.stack([g["action/joint_action"][()] for g in got]), want):
                    errs.append(f"RW{rw:03d} {seg} 动作和原始指令不同")
                if not np.array_equal(np.stack([g["obs/joint_state"][()] for g in got]), want[:, :7]):
                    errs.append(f"RW{rw:03d} {seg} 状态和原始指令不同")
                if not np.array_equal([g["obs/gripper_state"][0] for g in got], [80, *w[:-1]]):
                    errs.append(f"RW{rw:03d} {seg} 上一步夹爪指令不对")
                if any(bool(g["info/is_video_demo"][()]) != (seg == "demo") for g in got):
                    errs.append(f"RW{rw:03d} {seg} 演示标记不对")
                probe = {0, len(q) // 2, len(q) - 1}
                for cam, key in CAMS:
                    n, kept = decode(dirs[rw] / f"{seg}_{cam}.mkv", probe)
                    if n != len(q):
                        errs.append(f"RW{rw:03d} {seg}_{cam} 视频 {n} 帧 != {len(q)} 行")
                    if any(not np.array_equal(got[i]["obs"][key][()], im) for i, im in kept.items()):
                        errs.append(f"RW{rw:03d} {seg}_{cam} 抽查帧图像不同")
                base += len(q)
        return errs, nd, ne

    with ThreadPoolExecutor(args.workers) as pool:
        res = list(pool.map(one, h5s))
    errors = [e for r in res for e in r[0]]
    demo, exec_ = sum(r[1] for r in res), sum(r[2] for r in res)
    if manifest and (len(h5s), demo + exec_, exec_) != tuple(manifest["totals"][k] for k in ("episodes", "timesteps", "exec_samples")):
        errors.append(f"和清单总数不符: {manifest['totals']}")
    if len(h5s) not in (1, 4) and (len(h5s), demo, exec_) != (200, 44549, 91341):
        errors.append("全量计数不是 200 条、演示 44,549、执行 91,341")
    verdict("RAW_ALIGNMENT", errors, f"episodes={len(h5s)} demo={demo} exec={exec_}")


def cmd_holdout(args) -> None:
    """HOLDOUT：封存元数据和采集排程各算一遍，再和留出名单比。"""
    def pick(rows):          # rows: 录制组次序 → [(条号, 目标, 次数, 含空抓)]
        return [next(r[0] for r in sorted(rows[i]) if r[1] == i % 4 + 1 and r[2] == i % 2 + 1 and not r[3])
                for i in range(10)]
    sealed = {i: [] for i in range(10)}
    for m in args.raw_root.glob("g??/ep_*/meta.json"):
        d = load_json(m)
        sealed[int(m.parts[-3][1:]) - 1].append((d["id"], d["target"], d["count"], any(p["miss"] for p in d["picks"])))
    planned = {int(p.name[:2]) - 1: [(e["id"], e["target"], e["count"], bool(e["recovery"])) for e in load_json(p)["episodes"]]
               for p in args.schedule_dir.glob("[01][0-9]_group*.json")}
    a, b = pick(sealed), pick(planned)
    rec, manifest = load_json(args.root / "holdout.json"), load_json(args.root / "manifest.json")
    marked = [e["rw_id"] for e in manifest["episodes"] if e["holdout"]]
    present = {e["rw_id"] for e in manifest["episodes"]}
    errors = []
    if not a == b == rec["all"]:
        errors.append(f"封存 {a} 排程 {b} 名单 {rec['all']}")
    if marked != [r for r in a if r in present]:
        errors.append(f"清单标的留出条 {marked}")
    verdict("HOLDOUT", errors, f"sealed={a} schedule={b} in_build={marked}")


def make_dataset(root: pathlib.Path, view: str, transformed: bool = False):
    import mme_vla_suite.training.config as _config
    import dataclasses
    from mme_vla_suite.models.config.utils import get_history_config
    from mme_vla_suite.training.framesamp_dataset import FrameSampDataset
    from openpi.training.data_loader import transform_dataset
    base = _config.get_config("mme_vla_suite_rw_jia")
    data = dataclasses.replace(base.data, view_path=str(root / f"view_{view}.json"),
                               assets=dataclasses.replace(base.data.assets, assets_dir=str(root / "norm")))
    dc = data.create(base.assets_dirs, base.model)
    ds = FrameSampDataset(str(root / "framesamp"), dc, get_history_config(HISTORY), 20, source_root=str(root / "source"),
                          manifest_path=str(root / "manifest.json"), view_path=dc.realworld_view)
    return (transform_dataset(ds, dc), dc) if transformed else (ds, dc)


def same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return a == b


def cmd_views(args) -> None:
    """VIEW_DIFF：样本集合、当前图来源、记忆每格来源、motion 窗口来源四项。"""
    manifest = load_json(args.root / "manifest.json")
    train = [e for e in manifest["episodes"] if not e["holdout"]]
    rows = {}
    for name in ("orig", "swap"):
        v = load_json(args.root / f"view_{name}.json")
        rows[name] = {s: (g, k, f) for s, g, k, f in zip(*(v["rows"][c] for c in ("sample_id", "episode", "exec_step", "swap_from")), strict=True)}
        assert len(rows[name]) == len(v["rows"]["sample_id"])
    orig, swap = rows["orig"], rows["swap"]
    errors = []
    for tag, r in rows.items():
        if {g for g, _, _ in r.values()} != {e["global_episode_idx"] for e in train}:
            errors.append(f"{tag} 的条集合不是全部条减留出条")
    want_all = {e["exec_sample_offset"] + k: (e["global_episode_idx"], k) for e in train for k in range(e["exec_samples"])}
    if {s: v[:2] for s, v in orig.items()} != want_all or any(v[2] != -1 for v in orig.values()):
        errors.append("原始版不是训练条的全部执行步")
    dropped = set(orig) - set(swap)
    if set(swap) - set(orig) or {orig[s][1] for s in dropped} != set(range(9, 16)) or len(dropped) != 7 * len(train):
        errors.append(f"少掉的样本不是每条的第 9–15 步: {len(dropped)}")
    swapped = [s for s in swap if swap[s][2] != -1]
    if len(swapped) != 9 * len(train) or any(swap[s][2] != swap[s][1] or swap[s][1] > 8 for s in swapped):
        errors.append(f"换图的样本不是每条的第 0–8 步: {len(swapped)}")
    if any(swap[s][:2] != orig[s][:2] for s in swap):       # motion 窗口只由条号和帧号决定
        errors.append("两份视图的条号、帧号不一致")
    if len(manifest["episodes"]) == 200 and (len(train), len(dropped), len(swapped)) != (190, 1330, 1710):
        errors.append("全量计数不是 190、1330、1710")

    ds = {n: make_dataset(args.root, n)[0] for n in rows}
    row_of = {n: {s: i for i, s in enumerate(rows[n])} for n in rows}
    plain = [s for s in swap if s not in set(swapped)]
    if args.byte_samples >= 0 and len(plain) > args.byte_samples:
        plain = np.random.default_rng(0).choice(plain, args.byte_samples, replace=False).tolist()

    def compare(s):
        a, b = ds["orig"][row_of["orig"][s]], ds["swap"][row_of["swap"][s]]
        diff = {k for k in a if not same(a[k], b[k])}
        if s not in changed:
            return [f"样本 {s} 不该变却变了 {sorted(diff)}"] if diff else []
        if not diff <= {"image", "wrist_image", "static_image_emb"} or not {"image", "wrist_image"} <= diff:
            return [f"样本 {s} 变的键不对 {sorted(diff)}"]
        n = int(a["static_mask"].sum()) // 64
        x, y = (d["static_image_emb"].reshape(8, 64, 2048) for d in (a, b))
        slots = [i for i in range(8) if not same(x[i], y[i])]
        return [] if slots == [n - 1] else [f"样本 {s} 变的记忆格 {slots} != [{n - 1}]"]

    changed = set(swapped)
    with ThreadPoolExecutor(4) as pool:
        next(iter(pool.map(compare, swapped[:1])))          # 先建好两个库的句柄
        for errs in pool.map(compare, swapped + plain):
            errors += errs
    verdict("VIEW_DIFF", errors, f"train_eps={len(train)} dropped={len(dropped)} swapped={len(swapped)} "
            f"memory_slots={len(swapped)} motion_diff=0 byte_compared_unchanged={len(plain)}")


def cmd_store(args) -> None:
    """STORE_VERIFY：打包器的全量核对已通过，并且就是这份清单的 64 个 token 布局。"""
    from mme_vla_suite.datastore import StoreMeta, load_manifest, require_no_pack_lock, run_full_checks
    manifest = load_manifest(str(args.root / "manifest.json"))
    require_no_pack_lock(args.root / "framesamp")
    meta = StoreMeta.load(args.root / "framesamp")
    v = meta.raw["verify"] or {}
    errors = []
    if meta.status != "verified" or v.get("mismatches") != 0 or v.get("scanned") != meta.num_rows:
        errors.append(f"没有通过全量核对: status={meta.status} verify={v}")
    if meta.spec.tokens_per_frame != 64 or meta.manifest_scope != "full":
        errors.append(f"布局不对: {meta.spec.layout} {meta.manifest_scope}")
    if meta.manifest_sha256 != manifest["sha256"] or meta.num_rows != manifest["totals"]["timesteps"]:
        errors.append("和建库清单不同源")
    if len(manifest["episodes"]) == 200 and meta.num_rows != 135890:
        errors.append(f"全量行数 {meta.num_rows} != 135890")
    if args.full:
        run_full_checks(meta)
    verdict("STORE_VERIFY", errors, f"rows={meta.num_rows} tokens={meta.spec.tokens_per_frame} full_sha={bool(args.full)}")


def cmd_norm(args) -> None:
    """NORM：样本数、集合、尾批；均值和标准差从 steps.h5 独立重算（f64）。"""
    from openpi.shared import normalize
    from mme_vla_suite.training.realworld_view import norm_stats_sha256
    manifest, view = load_json(args.root / "manifest.json"), load_json(args.root / "view_orig.json")
    norm_dir = args.root / "norm" / "realworld"
    record, stats = load_json(norm_dir / "norm_record.json"), normalize.load(norm_dir)
    states, actions = [], []
    for e in manifest["episodes"]:
        if e["holdout"]:
            continue
        q, w = raw_steps(args.raw_root / e["source_dir"])["exec"]
        full = np.column_stack([q, w])
        idx = np.minimum(np.arange(len(q))[:, None] + np.arange(20), len(q) - 1)
        act = full[idx].copy()
        act[..., :7] -= q[:, None]
        states.append(np.column_stack([q, np.r_[80, w[:-1]]]))
        actions.append(act.reshape(-1, 8))
    n = sum(map(len, states))
    errors = []
    if not n == record["num_samples"] == len(view["rows"]["sample_id"]):
        errors.append(f"样本数 原始 {n} 记录 {record['num_samples']} 视图 {len(view['rows']['sample_id'])}")
    if record["num_batches"] != -(-n // record["batch_size"]) or record["last_batch"] != (n - 1) % record["batch_size"] + 1:
        errors.append(f"尾批不对: {record}")
    if record["view_sha256"] != view["sha256"] or record["arrays_sha256"] != norm_stats_sha256(stats):
        errors.append("统计文件和记录不符")
    worst = 0.0
    for key, x in (("state", np.concatenate(states)), ("actions", np.concatenate(actions))):
        scale = np.maximum(x.max(0) - x.min(0), 1e-3)
        for field, want in (("mean", x.mean(0)), ("std", x.std(0)),
                            ("q01", np.quantile(x, 0.01, axis=0)), ("q99", np.quantile(x, 0.99, axis=0))):
            err = float((np.abs(getattr(stats[key], field) - want) / scale).max())
            worst = max(worst, err)
            if err > 2e-3:                 # 相对取值范围；分位数由 5000 格直方图近似
                errors.append(f"{key}.{field} 和独立重算相差 {err:.2e}")
    verdict("NORM", errors, f"samples={n} last_batch={record['last_batch']} max_rel_err={worst:.1e} arrays={record['arrays_sha256'][:16]}")


def cmd_src2batch(args) -> None:
    """SRC2BATCH：模型实际收到的图像、增量、指令、记忆，和原始视频、steps.h5 逐项对上；再连续回放三块。"""
    import h5py
    import openpi.transforms as T
    from openpi_client import image_tools
    from mme_vla_suite.training.config import PaligemmaTokenizer
    manifest = load_json(args.root / "manifest.json")
    train = [e for e in manifest["episodes"] if not e["holdout"]]
    if len(manifest["episodes"]) == 200:             # 每个录制组一条正常的、一条含空抓的
        chosen = [next(e for e in train if e["rec_group"] == g and e["has_miss"] == m)
                  for g in sorted({e["rec_group"] for e in train}) for m in (False, True)]
    else:
        chosen = train
    sets = {n: (*make_dataset(args.root, n), make_dataset(args.root, n, True)[0]) for n in ("orig", "swap")}
    row_of = {n: {int(s): i for i, s in enumerate(sets[n][0]._view.sample_id)} for n in sets}
    dc = sets["orig"][1]
    unnorm = T.Unnormalize(dc.norm_stats, use_quantiles=True)
    tokenizer = PaligemmaTokenizer(200)
    errors, worst, checked = [], 0.0, 0

    def model_actions(name, sample):
        """模型的标签 → 还原归一化后的增量（f64，前 8 维）。"""
        item = sets[name][2][row_of[name][sample]]
        padded = np.asarray(item["actions"], np.float64)
        if padded.shape != (20, 32) or np.any(padded[:, 8:]):
            errors.append(f"样本 {sample} 动作形状或补零不对 {padded.shape}")
        return item, unnorm({"state": np.zeros(8), "actions": padded[:, :8]})["actions"]

    for e in chosen:
        g, off, es, ne = (e[k] for k in ("global_episode_idx", "exec_sample_offset", "exec_start_idx", "exec_samples"))
        q, w = raw_steps(args.raw_root / e["source_dir"])["exec"]
        steps = [0, 1, 4, 8, 9, 15, 16, 30, ne // 2, ne - 21, ne - 10, ne - 1]
        frames = {}
        for seg, want in (("demo", {k for k in steps if k <= 8}), ("exec", set(steps))):
            for cam, _ in CAMS:
                frames[seg, cam] = decode(args.raw_root / e["source_dir"] / f"{seg}_{cam}.mkv", want)[1]
        with h5py.File(args.root / "h5" / e["h5_file"], "r") as f:
            prompt = f["episode_0/setup/task_goal"][0].decode()
        tokens = tokenizer.tokenize(prompt)[0]
        for name in sets:
            raw_ds, _, _ = sets[name]
            for k in steps:
                sample, tag = off + k, f"{name} RW{e['rw_id']:03d} 第 {k} 步"
                if name == "swap" and 9 <= k <= 15:
                    if sample in row_of[name]:
                        errors.append(f"{tag} 不该在视图里")
                    continue
                checked += 1
                swapped = name == "swap" and k <= 8
                item = raw_ds[row_of[name][sample]]
                batch, delta = model_actions(name, sample)
                for cam, key, slot in (("A", "image", "base_0_rgb"), ("W", "wrist_image", "left_wrist_0_rgb")):
                    want = frames["demo" if swapped else "exec", cam][k]
                    if not np.array_equal(item[key], want):
                        errors.append(f"{tag} {key} 和原始视频不同")
                    if not np.array_equal(batch["image"][slot], image_tools.resize_with_pad(want, 224, 224)):
                        errors.append(f"{tag} {key} 进模型的 224 图不同")
                idx = np.minimum(k + np.arange(20), ne - 1)
                worst = max(worst, float(np.abs(delta[:, :7] - (q[idx] - q[k])).max()))
                grip = np.array([0, 48, 80])[np.abs(delta[:, 7:8] - [0, 48, 80]).argmin(1)]
                if not np.array_equal(grip, w[idx]):
                    errors.append(f"{tag} 夹爪还原不对")
                if np.any(item["actions"][0, :7] != item["state"][:7]):
                    errors.append(f"{tag} 第 1 个增量不是 0")
                got = np.asarray(batch["tokenized_prompt"])
                if len(got) > 200 or not np.array_equal(got, tokens[:len(got)]) or np.any(tokens[len(got):]) or item["prompt"] != prompt:
                    errors.append(f"{tag} 指令不对")
                t = es + k
                picks = list(range(t + 1)) if t < 8 else np.linspace(0, t, 8, dtype=np.int32).tolist()
                emb = item["static_image_emb"].reshape(8, 64, 2048)
                pos = item["static_pos_emb"].reshape(8, 64, 768)
                for i, frame in enumerate(picks):
                    src = k if swapped and i == len(picks) - 1 else frame
                    feat = np.load(args.root / "source/features" / f"episode_{g}" / f"token_emb_{src}.npy", allow_pickle=True).item()
                    if feat["image_emb_8x8"][0].tobytes() != emb[i].tobytes():
                        errors.append(f"{tag} 记忆第 {i} 格图像特征不是第 {src} 帧")
                    here = np.load(args.root / "source/features" / f"episode_{g}" / f"token_emb_{frame}.npy", allow_pickle=True).item()
                    if here["pos_emb_8x8"][0].tobytes() != pos[i].tobytes():
                        errors.append(f"{tag} 记忆第 {i} 格位置不是第 {frame} 帧")
                if int(item["static_mask"].sum()) != 64 * len(picks):
                    errors.append(f"{tag} 记忆掩码不对")
        # 回放：每块执行 16 个动作（第 1 个就是当前指令），下一块从 15 步之后接上，基准是上一块最后下发的指令
        last = q[0]
        for k in (0, 15, 30):
            _, delta = model_actions("orig", off + k)
            target = last + delta[:16, :7]
            worst = max(worst, float(np.abs(target - q[k:k + 16]).max()), float(np.abs(target[0] - last).max()))
            last = target[-1]
    if worst > 1e-6:
        errors.append(f"增量或回放误差 {worst:.2e} 弧度 > 1e-6")
    verdict("SRC2BATCH", errors, f"eps={len(chosen)} positions={checked} max_err_rad={worst:.1e}")


# ── 新旧链路 ──────────────────────────────────────────────────────────────────

def cmd_sim_batches(args) -> None:
    """用指定代码目录读仿真小库的 3 批，逐键记摘要。每个代码目录单独起进程。"""
    sys.path[:0] = [str(args.code_root / "src")]
    os.chdir(args.code_root)
    import dataclasses
    import jax
    import mme_vla_suite.training.config as _config
    import mme_vla_suite.training.dataloader as dl
    assert pathlib.Path(dl.__file__).is_relative_to(args.code_root), dl.__file__
    base = _config.get_config("mme_vla_suite_b128_80k")
    data = dataclasses.replace(base.data, assets=dataclasses.replace(base.data.assets, assets_dir=str(args.norm_assets)))
    dc = data.create(base.assets_dirs, base.model)
    assert dc.norm_stats is not None, "没有仿真统计"
    loader = dl.create_data_loader(str(args.sim_store), dc, args.history, 20, 8, shuffle=True, num_batches=3,
                                   num_workers=2, seed=42, sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]))
    out = []
    for obs, actions in loader:
        leaves = jax.tree_util.tree_flatten_with_path((obs, actions))[0]
        out.append({jax.tree_util.keystr(p): [str(v.dtype), list(v.shape), hashlib.sha256(np.asarray(v).tobytes()).hexdigest()]
                    for p, v in leaves})
    if args.out.exists():
        raise SystemExit(f"{args.out} 已存在")
    args.out.write_text(json.dumps({"code_root": str(args.code_root), "batches": out}, indent=1) + "\n")
    print(f"SIM_BATCHES code={args.code_root} samples={loader._total_samples} batches={len(out)} keys={len(out[0])}")


def cmd_regress(args) -> None:
    """REGRESS_JIA：3 批逐键逐字节；给了两份 5 步记录（g0/bench_train_steps.py 产出）就再比标量和状态摘要。"""
    a, b = (load_json(p)["batches"] for p in args.batches)
    errors = [f"第 {i} 批 {k}" for i, (x, y) in enumerate(zip(a, b, strict=True)) for k in x.keys() | y.keys() if x.get(k) != y.get(k)]
    detail = f"light_batches={len(a)} keys={len(a[0])}"
    if args.bench:
        def rows(d, name):
            return [json.loads(line) for line in (d / name).read_text().splitlines()]
        ra, rb = args.bench
        for name, keep in (("metrics.jsonl", lambda r: {k: v["hex"] for k, v in r.items() if isinstance(v, dict)}),
                           ("batch_digests.jsonl", lambda r: (r["step"], r["batch_digest"])),
                           ("param_checksums.jsonl", lambda r: (r["step"], r["state_digest"]))):
            x, y = ([keep(r) for r in rows(d, name)] for d in (ra, rb))
            if len(x) != len(y) or not x:
                errors.append(f"{name} 行数 {len(x)} != {len(y)}")
            errors += [f"{name} 第 {i} 行" for i, (p, q) in enumerate(zip(x, y)) if p != q]
        detail += f" train_steps={len(rows(ra, 'metrics.jsonl'))} verdict=字节一致"
    else:
        detail += " train_steps=0（只做了轻量对比）"
    verdict("REGRESS_JIA" if args.bench else "REGRESS_JIA_LIGHT", errors, detail)


# ── 短测与在线离线 ────────────────────────────────────────────────────────────

def load_policy(args):
    import dataclasses
    import mme_vla_suite.training.config as _config
    from mme_vla_suite.policies.policy_config import create_trained_policy
    config = _config.get_config("mme_vla_suite_rw_jia")
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, history_config=HISTORY))
    return create_trained_policy(config, args.ckpt)


def episode_frames(args, e) -> dict:
    """一条的全部帧（从 H5 读）：两路 256 图和 8 维状态。"""
    import h5py
    with h5py.File(args.root / "h5" / e["h5_file"], "r") as f:
        ts = [f[f"episode_0/timestep_{t}/obs"] for t in range(e["num_timesteps"])]
        return {"A": np.stack([o["front_rgb"][()] for o in ts]), "W": np.stack([o["wrist_rgb"][()] for o in ts]),
                "state": np.stack([np.r_[o["joint_state"][()], o["gripper_state"][()]] for o in ts]).astype(np.float32),
                "prompt": f["episode_0/setup/task_goal"][0].decode()}


def observe(data: dict, t: int) -> dict:
    return {"observation/image": data["A"][t], "observation/wrist_image": data["W"][t],
            "observation/state": data["state"][t], "prompt": data["prompt"]}


def cmd_smoke(args) -> None:
    """SMOKE200_JIA：损失下降；末步存档能加载推理；视觉塔没动、其余各组动了（EMA 权重和底模比）。"""
    import flax.traverse_util as tu
    import openpi.models.model as _model
    loss = [json.loads(line)["loss"]["dec"] for line in (args.record_dir / "metrics.jsonl").read_text().splitlines()]
    errors = []
    if len(loss) != args.steps:
        errors.append(f"逐步损失 {len(loss)} 行 != {args.steps}")
    first, last = float(np.mean(loss[:40])), float(np.mean(loss[-40:]))
    if not last < first or not np.isfinite(loss).all():
        errors.append(f"末 40 步均值 {last:.4f} 不低于首 40 步 {first:.4f}")
    base = tu.flatten_dict(_model.restore_params(args.base_params, restore_type=np.ndarray), sep="/")
    ema = tu.flatten_dict(_model.restore_params(args.ckpt / "params", restore_type=np.ndarray), sep="/")
    changed, still, vision_moved = {}, [], []
    for key, value in ema.items():
        if key not in base:
            continue                      # 记忆模块不在底模里，看不出初值
        moved = not np.array_equal(np.asarray(value), np.asarray(base[key]).astype(value.dtype))
        if "/img/" in key:
            vision_moved += [key] * moved
        else:
            group = "/".join(key.split("/")[:2])
            changed[group] = changed.get(group, 0) + moved
            still += [key] * (not moved)
    if vision_moved or not any("/img/" in k for k in ema):
        errors.append(f"视觉塔变了 {vision_moved[:3]}")
    errors += [f"参数组 {g} 一个叶子都没动" for g, n in changed.items() if n == 0]
    print(f"  各组变化的叶子数 {changed}；没动的叶子 {still}")

    policy = load_policy(args)
    e = load_json(args.root / "manifest.json")["episodes"][0]
    data, t = episode_frames(args, e), e["exec_start_idx"]
    policy.reset()
    for s in range(0, t + 1, 32):
        policy.add_buffer({"images": data["A"][s:min(s + 32, t + 1), None], "state": data["state"][s:min(s + 32, t + 1)],
                           "exec_start_idx": t})
    actions = policy.infer(observe(data, t))["actions"]
    if actions.shape != (20, 8) or not np.isfinite(actions).all():
        errors.append(f"推理输出不对 {actions.shape}")
    verdict("SMOKE200_JIA", errors, f"steps={len(loss)} first40={first:.4f} last40={last:.4f} ckpt={args.ckpt.name} infer=ok")


def cmd_online(args) -> None:
    """ONLINE_OFFLINE_JIA：同一条从头在线喂一遍，和离线库逐项比；顺带量各项耗时。"""
    from mme_vla_suite.shared.realworld_image import crop_resize_256
    import imageio_ffmpeg
    manifest = load_json(args.root / "manifest.json")
    e = next(x for x in manifest["episodes"] if not x["holdout"])
    data, es = episode_frames(args, e), e["exec_start_idx"]
    ds, _ = make_dataset(args.root, "orig")
    errors = []
    # 像素：原始帧过共用函数，和库里的图比
    for cam, key in (("A", "A"), ("W", "W")):
        for seg, base in (("demo", 0), ("exec", es)):
            reader = imageio_ffmpeg.read_frames(str(args.raw_root / e["source_dir"] / f"{seg}_{cam}.mkv"), pix_fmt="rgb24",
                                                output_params=["-fps_mode", "passthrough"])
            next(reader)
            for i, buf in enumerate(reader):
                if not np.array_equal(crop_resize_256(np.frombuffer(buf, np.uint8).reshape(720, 1280, 3)), data[key][base + i]):
                    errors.append(f"{seg}_{cam} 第 {i} 帧像素不同")
    policy = load_policy(args)
    policy.reset()
    policy.add_buffer({"images": data["A"][:es + 1, None][:1], "state": data["state"][:1], "exec_start_idx": es})
    rel, times, fed = [], [], 1
    for k in range(0, min(e["exec_samples"], 16 * 12), 16):       # 每 16 步推理一次
        t = es + k
        while t + 1 - fed > 16:                                   # 演示段先按 16 帧一批喂完
            policy.add_buffer({"images": data["A"][fed:fed + 16, None], "state": data["state"][fed:fed + 16], "exec_start_idx": es})
            fed += 16
        t0 = time.perf_counter()
        if t + 1 > fed:
            policy.add_buffer({"images": data["A"][fed:t + 1, None], "state": data["state"][fed:t + 1], "exec_start_idx": es})
        t1 = time.perf_counter()
        out = policy.infer(observe(data, t))
        t2 = time.perf_counter()
        times.append((t1 - t0, t2 - t1, out["infer_time_ms"] / 1e3))
        fed = t + 1
        on, off = policy._prepare_history({}), ds[e["exec_sample_offset"] + k]
        for key in ("static_pos_emb", "static_mask"):
            if not np.array_equal(np.asarray(on[key]), off[key]):
                errors.append(f"第 {k} 步 {key} 不同")
        if not np.allclose(on["static_state_emb"], off["static_state_emb"], atol=1e-6):
            errors.append(f"第 {k} 步 static_state_emb 不同")
        x, y = np.asarray(on["static_image_emb"]).astype(np.float64), off["static_image_emb"].astype(np.float64)
        rel.append(float(np.linalg.norm(x - y) / np.linalg.norm(y)))
    steady = np.array(times[2:]) * 1e3                            # 前两次含编译
    print(f"  耗时中位（毫秒，单条共 {len(steady)} 次）：编 16 帧 SigLIP {np.median(steady[:, 0]):.0f}，"
          f"推理 {np.median(steady[:, 1]):.0f}（其中模型 {np.median(steady[:, 2]):.0f}），合计 {np.median(steady[:, :2].sum(1)):.0f}")
    if max(rel) > 0.01:
        errors.append(f"SigLIP 相对差 {max(rel):.4f} > 1%，先排查")
    verdict("ONLINE_OFFLINE_JIA", errors, f"ep=RW{e['rw_id']:03d} decisions={len(times)} siglip_rel_diff_max={max(rel):.4%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    P = pathlib.Path

    def add(name, func, *, root=True, raw=False):
        p = sub.add_parser(name, help=func.__doc__)
        p.set_defaults(func=func)
        if root:
            p.add_argument("--root", type=P, required=True, help="数据根")
        if raw:
            p.add_argument("--raw-root", type=P, required=True, help="collect200 目录")
        return p

    add("raw", cmd_raw, raw=True).add_argument("--workers", type=int, default=4)
    add("holdout", cmd_holdout, raw=True).add_argument("--schedule-dir", type=P, required=True, help="docs/collect/schedule200j")
    add("views", cmd_views).add_argument("--byte-samples", type=int, default=512, help="没换图的样本抽多少个逐字节比，-1 为全部")
    add("store", cmd_store).add_argument("--full", action="store_true", help="另把全部表的 sha256 重算一遍")
    add("norm", cmd_norm, raw=True)
    add("src2batch", cmd_src2batch, raw=True)
    p = add("sim-batches", cmd_sim_batches, root=False)
    p.add_argument("--code-root", type=P, required=True)
    p.add_argument("--sim-store", type=P, required=True)
    p.add_argument("--norm-assets", type=P, required=True, help="含 robomme/norm_stats.json 的目录")
    p.add_argument("--history", required=True, help="记忆配置，每帧 token 数要和仿真库的布局一致")
    p.add_argument("--out", type=P, required=True)
    p = add("regress", cmd_regress, root=False)
    p.add_argument("--batches", type=P, nargs=2, required=True, help="sim-batches 的两份输出，旧代码在前")
    p.add_argument("--bench", type=P, nargs=2, help="两份 5 步记录目录，旧代码在前")
    for name, func in (("smoke", cmd_smoke), ("online", cmd_online)):
        p = add(name, func, raw=name == "online")
        p.add_argument("--ckpt", type=P, required=True, help="存档步目录，如 …/199")
        if name == "smoke":
            p.add_argument("--record-dir", type=P, required=True)
            p.add_argument("--base-params", type=P, required=True, help="pi05_base/params")
            p.add_argument("--steps", type=int, default=200)
    args = ap.parse_args()
    for k, v in vars(args).items():
        if isinstance(v, P):
            setattr(args, k, v.resolve())
        elif isinstance(v, list) and v and isinstance(v[0], P):
            setattr(args, k, [x.resolve() for x in v])
    if args.cmd != "sim-batches":
        sys.path[:0] = [str(_REPO / "src")]
        os.chdir(_REPO)
    args.func(args)


if __name__ == "__main__":
    main()
