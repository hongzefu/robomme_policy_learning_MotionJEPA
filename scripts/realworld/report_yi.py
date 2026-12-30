"""从动作数组复算开环验证，生成汇总表和图。"""

import argparse
import csv
import math
import statistics
from pathlib import Path

import numpy as np

RUNS = ((25000, "run25"), (30000, "run30"))
RUN5 = (5000, "run5")
ALL_RUNS = (RUN5, (10000, "run10"), (15000, "run15"), (20000, "run20"), *RUNS)
SPLITS = ("val", "train")
STRIDE = 16
HORIZON = 20
ACTION_DIM = 32
SCORED_DIM = 8
METRICS = (
    "action_mse", "joint_mae_motion", "joint_mae_still", "gripper_accuracy", "gripper_recall_0",
    "gripper_recall_48", "gripper_recall_80", "switch_lag_mean", "switch_abs_lag_mean",
    "switch_matched", "switch_missed", "switch_extra",
)

# 计划的 10 个配对，按灯光 1–10 排列。
# 每行依次为目标、抓取数、验证 ID/执行时刻数、训练 ID/执行时刻数。
PAIRS = (
    (3, 1, 43, 371, 52, 375),
    (2, 2, 25, 555, 28, 552),
    (1, 1, 83, 348, 88, 348),
    (4, 2, 141, 520, 147, 535),
    (1, 1, 13, 364, 18, 355),
    (3, 1, 132, 376, 134, 377),
    (2, 2, 185, 550, 194, 545),
    (2, 2, 107, 548, 109, 546),
    (4, 2, 62, 531, 66, 529),
    (1, 1, 171, 347, 174, 354),
)
GROUPS = range(1, len(PAIRS) + 1)


def read_keyed_csv(path, keys):
    with path.open(newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            key = tuple(int(row[k]) if k != "split" else row[k] for k in keys)
            if key in rows:
                raise ValueError(f"{path} 中的重复主键: {key}")
            rows[key] = row
    return rows


def mean_or_missing(values):
    return float(np.mean(values)) if len(values) else None


def switches(truth, pred):
    def events(values):
        starts = np.flatnonzero(values[1:] != values[:-1]) + 1
        return [(i, values[i - 1], values[i]) for i in starts]

    actual, predicted = events(truth), events(pred)
    last, lags = -1, []
    for i, old, new in actual:
        match = next((j for j, (_, x, y) in enumerate(predicted) if j > last and (x, y) == (old, new)), None)
        if match is not None:
            last = match
            lags.append(predicted[match][0] - i)
    return lags, len(actual) - len(lags), len(predicted) - len(lags)


def episode_metrics(pred, truth):
    classes = np.array([0, 48, 80])
    width = truth[:, 7]
    if not np.isin(width, classes).all():
        raise ValueError("H5 夹爪标签含未知宽度")
    gripper = classes[np.abs(pred[:, 7, None] - classes).argmin(axis=1)]
    correct = gripper == width
    movement = np.max(np.abs(np.diff(truth[:, :7], axis=0)), axis=1) > .001
    joint_mae = np.abs(pred[1:, :7] - truth[1:, :7]).mean(axis=1)
    lags, missed, extra = switches(width, gripper)
    result = dict(joint_mae_motion=mean_or_missing(joint_mae[movement]),
                  joint_mae_still=mean_or_missing(joint_mae[~movement]),
                  gripper_accuracy=float(correct.mean()),
                  switch_lag_mean=mean_or_missing(lags),
                  switch_abs_lag_mean=mean_or_missing(np.abs(lags)),
                  switch_matched=len(lags), switch_missed=missed, switch_extra=extra)
    for c in classes:
        result[f"gripper_recall_{c}"] = mean_or_missing(correct[width == c])
    return result


def recompute_episode(path, step, split, rw_id, n, chunks):
    starts = np.arange(0, n, STRIDE)
    valid = np.minimum(STRIDE, n - starts)
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["starts"], starts) or not np.array_equal(z["valid_counts"], valid):
            raise ValueError(f"{path} 的有效起点未完整覆盖执行段")
        predictions, labels = z["predictions"], z["labels"]
        pred_absolute, true_absolute = z["pred_absolute"], z["true_absolute"]
    count = len(starts)
    for array, dims in ((predictions, ACTION_DIM), (labels, ACTION_DIM),
                        (pred_absolute, SCORED_DIM), (true_absolute, SCORED_DIM)):
        if array.shape != (count, HORIZON, dims) or not np.isfinite(array).all():
            raise ValueError(f"{path} 的动作形状或数值不符")
    mask = np.arange(HORIZON)[None, :] < valid[:, None]
    residual = predictions[:, :, :SCORED_DIM].astype(np.float64) - labels[:, :, :SCORED_DIM]
    squared = np.square(residual)
    for i, (start, size) in enumerate(zip(starts, valid, strict=True)):
        logged = chunks.pop((step, split, rw_id, start))
        mse = float(squared[i, :size].mean())
        if int(logged["valid"]) != size or not math.isclose(float(logged["action_mse"]), mse, rel_tol=1e-10):
            raise ValueError(f"{path} 的第 {start} 步起点与分段 CSV 不符")
    result = episode_metrics(pred_absolute[mask], true_absolute[mask])
    result["action_mse"] = float(squared[mask].mean())
    return result


def load_episodes(root, runs):
    episodes = {}
    chunk_count = 0
    for step, run in runs:
        path = root / run / str(step)
        logged_episodes = read_keyed_csv(path / "episodes.csv", ("step", "split", "rw_id"))
        chunks = read_keyed_csv(path / "chunks.csv", ("step", "split", "rw_id", "start"))
        if len(logged_episodes) != 20 or len(chunks) != 576:
            raise ValueError(f"{path} 的逐集或分段 CSV 行数不符")
        chunk_count += len(chunks)
        for group, (target, count, val, vn, train, tn) in enumerate(PAIRS, start=1):
            for split, rw_id, n in (("val", val, vn), ("train", train, tn)):
                logged = logged_episodes.pop((step, split, rw_id))
                expected = (group, target, count, math.ceil(n / STRIDE), n)
                logged_identity = tuple(int(logged[k]) for k in ("light_group", "target", "count", "chunks", "actions"))
                if logged_identity != expected:
                    raise ValueError(f"{path} 的 RW{rw_id} 身份或动作计数不符")
                values = recompute_episode(path / f"{split}_{rw_id}.npz", step, split, rw_id, n, chunks)
                if not math.isclose(float(logged["action_mse"]), values["action_mse"], rel_tol=1e-10):
                    raise ValueError(f"{path} 的 RW{rw_id} 主指标与逐集 CSV 不符")
                episodes[step, split, group] = dict(rw_id=rw_id, target=target, count=count, **values)
        if chunks:
            raise ValueError(f"{path} 存在未使用的分段记录")
    return episodes, chunk_count


def summarize(episodes, runs):
    results = []
    for step, _ in runs:
        for split in SPLITS:
            rows = [episodes[step, split, group] for group in GROUPS]
            result = dict(step=step, split=split, episodes=len(rows))
            for field in METRICS:
                available = [row[field] for row in rows if row[field] is not None]
                result[field] = statistics.fmean(available) if available else None
                result[f"{field}_episodes"] = len(available)
            results.append(result)
    return results


def summarize_lights(episodes, runs):
    results = []
    steps = {step for step, _ in runs}
    first_step = runs[0][0]
    for group in GROUPS:
        val = episodes[first_step, "val", group]
        train = episodes[first_step, "train", group]
        result = dict(light_group=group, val_rw_id=val["rw_id"], train_rw_id=train["rw_id"],
                      target=val["target"], count=val["count"])
        for split in SPLITS:
            for step, _ in runs:
                result[f"{split}_action_mse_{step}"] = episodes[step, split, group]["action_mse"]
            if {25000, 30000} <= steps:
                result[f"{split}_mse_improvement"] = (result[f"{split}_action_mse_25000"]
                                                       - result[f"{split}_action_mse_30000"])
            if {5000, 25000, 30000} <= steps:
                initial = result[f"{split}_action_mse_5000"]
                for step in (25000, 30000):
                    result[f"{split}_mse_improvement_5000_to_{step}"] = initial - result[f"{split}_action_mse_{step}"]
        results.append(result)
    return results


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_curve(plt, out, summary, runs, model_name):
    means = {(row["split"], row["step"]): row["action_mse"] for row in summary}
    steps = [step for step, _ in runs]
    fig, ax = plt.subplots(figsize=(7, 4))
    for split, label, color, offset in (
        ("val", "Held-out validation", "#087f78", 9),
        ("train", "Training comparison", "#a5522b", -13),
    ):
        values = [means[split, step] for step in steps]
        ax.plot(steps, values, color=color, marker="o", label=label)
        for step, value in zip(steps, values, strict=True):
            ax.annotate(f"{value:.5g}", (step, value), xytext=(0, offset),
                        textcoords="offset points", ha="center", color=color)
    ax.set_xticks(steps, [f"{step // 1000}K" for step in steps])
    ax.set_ylabel("Normalized action MSE")
    ax.set_xlabel("Checkpoint")
    if model_name:
        ax.set_title(model_name)
    ax.margins(x=.18, y=.25)
    ax.grid(axis="y", alpha=.23)
    ax.legend()
    fig.savefig(out / "action_mse_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_lights(plt, out, lights, runs, model_name):
    matrix = [[row[f"val_action_mse_{step}"] for step, _ in runs] for row in lights]
    fig, ax = plt.subplots(figsize=(max(5.5, 1.1 * len(runs) + 2.5), 7))
    image = ax.imshow(matrix, cmap="viridis", interpolation="nearest", aspect="auto")
    ax.set_xticks(range(len(runs)), [f"{step // 1000}K" for step, _ in runs])
    ax.set_yticks(range(len(lights)), [f"{r['light_group']} · #{r['val_rw_id']}" for r in lights])
    ax.set_ylabel("Light group · held-out recording")
    if model_name:
        ax.set_title(model_name)
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            r, g, b, _ = image.cmap(image.norm(value))
            color = "black" if .2126 * r + .7152 * g + .0722 * b > .50 else "white"
            ax.text(x, y, f"{value:.4g}", ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, label="Normalized action MSE")
    fig.savefig(out / "action_mse_by_light.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    sets = parser.add_mutually_exclusive_group()
    sets.add_argument("--include-5k", action="store_true")
    sets.add_argument("--all-checkpoints", action="store_true")
    sets.add_argument("--single-step", type=int, choices=tuple(step for step, _ in ALL_RUNS),
                      help="read <input>/<step> from one evaluation run")
    parser.add_argument("--model-name", help="model name shown in plot titles")
    args = parser.parse_args()
    runs = RUNS
    if args.single_step is not None:
        if not args.model_name:
            parser.error("--single-step requires --model-name")
        runs = ((args.single_step, ""),)
    elif args.all_checkpoints:
        runs = ALL_RUNS
    elif args.include_5k:
        runs = (RUN5, *RUNS)
    episodes, chunk_count = load_episodes(args.input, runs)
    summary, lights = summarize(episodes, runs), summarize_lights(episodes, runs)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "lights.csv", lights)
    plot_curve(plt, args.out, summary, runs, args.model_name)
    plot_lights(plt, args.out, lights, runs, args.model_name)
    print(f"REPORT=PASS rows={len(episodes)} chunks={chunk_count}", flush=True)


if __name__ == "__main__":
    main()
