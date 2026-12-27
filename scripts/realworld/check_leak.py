#!/usr/bin/env python3
"""用最终图像规格（先 256 再 224）重做两项泄漏检验（一次性脚本）。

判别器和置换方法照 docs/train/pretrain-checks-1226/check23_leak.py，改动只有取图：
图从建库的 H5 里读（256 方图），再过训练用的 224 缩放。
判据：三种输入（相机 A、腕部、两路拼接）融合结果的原始准确率，单侧置换检验 p<0.05 就算不过；
判别器在第 16–20 帧自测要高于 90%，达不到先查实现，也不算过。去偏置结果只报告。
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

N = 224
LAMBDA = 0.03
F = np.float32
EXEC_VIEWS = [0, 16, 17, 18, 19, 20]
DEMO_VIEWS = list(range(9))
LUMA = np.array([0.299, 0.587, 0.114], dtype=F)
EYE = np.eye(4)


def unit(x):
    x = np.asarray(x, dtype=F).ravel()
    return x / max(float(np.linalg.norm(x)), 1e-8)


def pool(a, factor):
    h, w = a.shape[:2]
    return a.reshape((h // factor, factor, w // factor, factor) + a.shape[2:]).mean(axis=(1, 3), dtype=F)


def features(z):
    """RGB、梯度、傅里叶幅度三路单图特征，和原脚本相同。"""
    rgb = pool(z, 4)
    rgb -= rgb.mean(axis=(0, 1), keepdims=True)
    rgb /= rgb.std(axis=(0, 1), keepdims=True) + F(0.025)
    gray = z @ LUMA
    gx, gy = np.zeros_like(gray), np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1] = gray[2:] - gray[:-2]
    scale = np.sqrt(pool(gx * gx + gy * gy, 8) + F(0.0004)).repeat(8, 0).repeat(8, 1)
    grad = np.stack([pool(gx / scale, 2), pool(gy / scale, 2)], axis=-1)
    fft = np.fft.rfft2(gray)
    radius = np.hypot(np.fft.fftfreq(N)[:, None], np.fft.rfftfreq(N)[None, :])
    bands = (radius >= 0.015) & (radius <= 0.32)
    amp = np.abs(fft[bands]) * radius[bands]
    amp = np.log1p(amp / (amp.mean() + 1e-8))
    return unit(rgb), unit(grad), unit(amp - amp.mean())


def load_features(job):
    """一条一段一路：返回三路特征，各 (帧数, 维数)。"""
    from openpi import transforms
    path, base, key, views = job
    with h5py.File(path, "r") as f:
        images = np.stack([f[f"episode_0/timestep_{base + v}/obs/{key}"][()] for v in views])
    images = transforms.ResizeImages(N, N)({"image": {"x": images}})["image"]["x"]
    return [np.stack(x) for x in zip(*(features(im.astype(F) * F(1 / 255)) for im in images), strict=True)]


def evaluate(gr, v, train_views, test_views, y, group, yperm):
    """留出整个录制组的核岭分类；返回原始与去偏置的准确率和单侧 p。算法和原脚本相同。"""
    m, trv, tev = len(y), np.asarray(train_views), np.asarray(test_views)
    reps, nt = len(trv), len(tev)
    weights = np.zeros((m * nt, m))
    for g in np.unique(group):
        train_ep, test_ep = np.flatnonzero(group != g), np.flatnonzero(group == g)
        tr = (train_ep[:, None] * v + trv).ravel()
        te = (test_ep[:, None] * v + tev).ravel()
        fa = fc = 0.0
        for k in gr:
            a, c = k[np.ix_(tr, tr)], k[np.ix_(te, tr)]
            col = a.mean(axis=0)
            mean = float(col.mean())
            scale = max(1.0 - mean, 1e-7)
            width = max(float(np.median(np.maximum(1 - a[::4, ::4], 0))), 1e-7)

            def combined(x):
                lin = (x - x.mean(axis=1, keepdims=True) - col + mean) / scale
                return 0.5 * lin + 0.5 * np.exp(-np.maximum(1 - x, 0) / width)

            fa, fc = fa + combined(a), fc + combined(c)
        fa, fc = fa / len(gr), fc / len(gr)
        fa.flat[::len(fa) + 1] += LAMBDA * reps
        w = np.linalg.solve(fa.T, fc.T).T
        w += (1 - w.sum(axis=1, keepdims=True)) / len(tr)
        rows = (test_ep[:, None] * nt + np.arange(nt)).ravel()
        weights[np.ix_(rows, train_ep)] = w.reshape(len(te), len(train_ep), reps).sum(axis=2)

    row_group = np.repeat(group, nt)

    def debias(sc):
        out = sc.copy()
        for g in np.unique(group):
            ix = np.flatnonzero(row_group == g)
            out[..., ix, :] -= out[..., ix, :].mean(axis=-2, keepdims=True)
        return out

    def score(labels, adjust):
        sc = np.einsum("rm,nmc->nrc", weights, EYE[labels])
        pred = (debias(sc) if adjust else sc).argmax(2).reshape(len(labels), m, nt)
        return (pred == labels[:, :, None]).mean(axis=(1, 2))

    result = {}
    for name, adjust in (("raw", False), ("debias", True)):
        acc = float(score(y[None], adjust)[0])
        null = np.concatenate([score(yperm[s:s + 50], adjust) for s in range(0, len(yperm), 50)])
        result[name] = (100 * acc, float((1 + np.sum(null >= acc - 1e-12)) / (len(yperm) + 1)))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, required=True, help="数据根")
    ap.add_argument("--perm", type=int, default=999)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="小规模试转只验能跑：每条自成一组，不给判定")
    args = ap.parse_args()
    eps = json.loads((args.root / "manifest.json").read_text())["episodes"]
    if not args.dry_run and len(eps) != 200:
        raise SystemExit(f"泄漏检验要全部 200 条，清单只有 {len(eps)} 条（试跑加 --dry-run）")
    y = np.array([e["target"] - 1 for e in eps])
    names = sorted({e["rec_group"] for e in eps})
    group = np.arange(len(eps)) if args.dry_run else np.array([names.index(e["rec_group"]) for e in eps])
    rng = np.random.default_rng(12261226)
    yperm = np.tile(y, (args.perm, 1))
    for row in yperm:
        for g in np.unique(group):
            ix = np.flatnonzero(group == g)
            row[ix] = rng.permutation(y[ix])

    failed, invalid = [], []

    def run(tag, gr, v, trv, tev, kind):
        r = evaluate(gr, v, trv, tev, y, group, yperm)
        print(f"RESULT {tag} acc={r['raw'][0]:.2f} p={r['raw'][1]:.4f} debias_acc={r['debias'][0]:.2f} "
              f"debias_p={r['debias'][1]:.4f}" + ("  <- 去偏置显著" if kind == "gate" and r["debias"][1] < 0.05 else ""), flush=True)
        if kind == "gate" and r["raw"][1] < 0.05:
            failed.append(tag)
        if kind == "valid" and r["raw"][0] <= 90:
            invalid.append(tag)

    with ProcessPoolExecutor(args.workers) as procs:
        for seg, views in (("exec", EXEC_VIEWS), ("demo", DEMO_VIEWS)):
            grams = {}
            for cam, key in (("A", "front_rgb"), ("W", "wrist_rgb")):
                jobs = [(str(args.root / "h5" / e["h5_file"]), e["exec_start_idx"] if seg == "exec" else 0, key, views) for e in eps]
                parts = list(procs.map(load_features, jobs))
                grams[cam] = [(a @ a.T).astype(np.float64) for a in (np.concatenate(x) for x in zip(*parts, strict=True))]
            grams["A+W"] = grams["A"] + grams["W"]
            late, v = [1, 2, 3, 4, 5], len(views)
            for cam, gr in grams.items():
                if seg == "exec":
                    run(f"exec {cam} 第16-20帧训_第0帧测", gr, v, late, [0], "gate")
                    run(f"exec {cam} 第16-20帧自测", gr, v, late, late, "valid")
                    run(f"exec {cam} 第0帧自训自测", gr, v, [0], [0], "record")
                else:
                    for j in views:
                        run(f"demo {cam} 第{j}帧", gr, v, [j], [j], "gate")

    if args.dry_run:
        print(f"LEAK_DRY_RUN=DONE episodes={len(eps)}（没有判定意义）")
        return
    ok = not failed and not invalid
    print(f"LEAK_RECHECK={'PASS' if ok else 'FAIL'} episodes={len(eps)} significant={failed} detector_below_90={invalid}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
