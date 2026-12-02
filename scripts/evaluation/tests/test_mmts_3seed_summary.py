"""S2 单测：1202 三训练 × 三评估 seed 汇总 mmts_3seed_summary.py（只读仓库留档、合成新评估目录，不碰 v1-store）。

覆盖：原 run 三 seed 来自仓库留档（seed 7 = primary700 非 BinFill + binfilldemo BinFill 拼接，378/692；seed 0/42 = 387/375）；
6 次新评估齐全 → MMTS_3SEED=PASS rows=3 seeds=3、均值 / 最小 / 最大与 9 格统计按定义算；只有 ts2026 三次 → PARTIAL；
同前缀 -r2 通过而首次失败时取 -r2；progress 与 EVAL692 success 不符视为缺失；原 run 留档被改 → FAIL 退出 1；
14 列逐难度键与 markdown 产出。
"""
from __future__ import annotations

import json
import pathlib
import shutil
import statistics
import subprocess

REPO = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/evaluation/mmts_3seed_summary.py"
DOC = REPO / "docs/training-doc"
SRC_PROG = DOC / "t1s-mm-mod-s0/records/merged/progress.json"   # 692 局、387 成功的真实结构，拿来改造合成数据
GROUPS = ['BinFill/easy', 'BinFill/medium', 'BinFill/hard', 'RouteStick/easy', 'RouteStick/medium', 'RouteStick/hard',
          'RouteStick/xhard', 'VideoRepick/easy', 'VideoRepick/medium', 'VideoRepick/xhard', 'VideoUnmaskSwap/easy',
          'VideoUnmaskSwap/medium', 'VideoUnmaskSwap/hard', 'VideoUnmaskSwap/xhard']


def synth_progress(n_success: int) -> dict:
    """按真实 692 局结构生成恰好 n_success 个 True 的 progress（预标 'error' 保留，其余先置 False 再按序置 True）。"""
    prog = json.loads(SRC_PROG.read_text())
    left = n_success
    for g in prog:
        for k, v in prog[g].items():
            if v == 'error':
                continue
            prog[g][k] = left > 0
            left -= 1 if left > 0 else 0
    assert left == 0
    return prog


def make_eval(root: pathlib.Path, name: str, success: int, eval692_success: int | None = None, passed=True):
    d = root / name / "merged"; d.mkdir(parents=True)
    (d / "progress.json").write_text(json.dumps(synth_progress(success)))
    es = success if eval692_success is None else eval692_success
    head = "EVAL692=PASS" if passed else "EVAL692=FAIL"
    (root / name / "EVAL692.txt").write_text(f"{head} episodes=692 success={es} rate={es / 692:.4f} preseeded_errors=9\n")


def run(out, eval_root, repo=REPO):
    return subprocess.run(["uv", "run", "--no-project", "python", str(SCRIPT), "--out", str(out),
                           "--eval-root", str(eval_root), "--repo", str(repo)], capture_output=True, text=True, timeout=120)


NEW = {("ts2026", 7): 380, ("ts2026", 0): 370, ("ts2026", 42): 390, ("ts100", 7): 360, ("ts100", 0): 365, ("ts100", 42): 371}


def test_full_pass(tmp_path):
    ev = tmp_path / "eval"
    for (ts, s), n in NEW.items():
        make_eval(ev, f"mmts-{ts}-s{s}", n)
    r = run(tmp_path / "out", ev)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.rstrip().splitlines()[-1] == "MMTS_3SEED=PASS rows=3 seeds=3"
    doc = json.loads((tmp_path / "out/mmts_3seed.json").read_text())
    assert doc["groups"] == GROUPS
    o = doc["rows"]["ts42"]["seeds"]
    assert (o["seed7"]["success"], o["seed0"]["success"], o["seed42"]["success"]) == (378, 387, 375)
    assert o["seed7"]["eval_stack"] == "GL" and "40 局差异" in o["seed7"]["note"]
    # seed 7 BinFill 三组来自 binfilldemo（44/49、44/49、23/44）
    g7 = o["seed7"]["groups"]
    assert (g7["BinFill/easy"], g7["BinFill/medium"], g7["BinFill/hard"]) == ([44, 49], [44, 49], [23, 44])
    vals = {"ts42": [378, 387, 375], "ts2026": [380, 370, 390], "ts100": [360, 365, 371]}
    means = {k: round(statistics.mean(x / 692 * 100 for x in v), 2) for k, v in vals.items()}
    assert doc["overall"]["training_means_pct"] == means
    t = doc["overall"]["training_means_overall"]
    assert t["n"] == 3 and t["min_pct"] == min(means.values()) and t["max_pct"] == max(means.values())
    assert t["mean_pct"] == round(statistics.mean(means.values()), 2)
    c9 = doc["overall"]["cells_9"]
    all9 = [round(x / 692 * 100, 2) for v in vals.values() for x in v]
    assert c9["n"] == 9 and c9["min_pct"] == min(all9) and c9["max_pct"] == max(all9)
    agg = doc["rows"]["ts2026"]["sum_over_seeds"]
    assert agg["success"] == 1140 and agg["episodes"] == 3 * 692 and set(agg["groups"]) == set(GROUPS)
    md = (tmp_path / "out/mmts_3seed.md").read_text()
    assert "BinFill/easy" in md and "VideoUnmaskSwap/xhard" in md and "MMTS_3SEED=PASS" in md


def test_partial_only_ts2026(tmp_path):
    ev = tmp_path / "eval"
    for s in (7, 0, 42):
        make_eval(ev, f"mmts-ts2026-s{s}", NEW[("ts2026", s)])
    r = run(tmp_path / "out", ev)
    assert r.returncode == 0, r.stdout + r.stderr
    last = r.stdout.rstrip().splitlines()[-1]
    assert last == "MMTS_3SEED=PARTIAL rows=2 cells=6/9 missing=ts100-s7,ts100-s0,ts100-s42", last
    doc = json.loads((tmp_path / "out/mmts_3seed.json").read_text())
    assert doc["rows"]["ts100"]["mean_pct_3seed"] is None and doc["overall"]["training_means_overall"]["n"] == 2


def test_suffix_and_mismatch(tmp_path):
    ev = tmp_path / "eval"
    for (ts, s), n in NEW.items():
        if (ts, s) == ("ts2026", 7):
            make_eval(ev, "mmts-ts2026-s7", 1, passed=False)          # 首次 FAIL
            make_eval(ev, "mmts-ts2026-s7-r2", n)                     # 重跑 PASS
        elif (ts, s) == ("ts100", 42):
            make_eval(ev, "mmts-ts100-s42", n, eval692_success=n + 1)  # progress 与首行不符
        else:
            make_eval(ev, f"mmts-{ts}-s{s}", n)
    r = run(tmp_path / "out", ev)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.rstrip().splitlines()[-1] == "MMTS_3SEED=PARTIAL rows=2 cells=8/9 missing=ts100-s42"
    doc = json.loads((tmp_path / "out/mmts_3seed.json").read_text())
    assert doc["rows"]["ts2026"]["seeds"]["seed7"]["run"] == "mmts-ts2026-s7-r2"
    assert any("mmts-ts100-s42" in x for x in doc["rows"]["ts100"]["seeds"]["seed42"]["reasons"])


def test_orig_tamper_fails(tmp_path):
    repo = tmp_path / "repo"
    for sub in ("t1s-mm-mod-s0", "t1s-mm-mod-s42", "primary700-motion50k-gl", "binfilldemo-motion50k-gl"):
        dst = repo / "docs/training-doc" / sub / "records/merged"; dst.mkdir(parents=True)
        shutil.copy(DOC / sub / "records/merged/progress.json", dst / "progress.json")
    p = repo / "docs/training-doc/binfilldemo-motion50k-gl/records/merged/progress.json"
    prog = json.loads(p.read_text())
    k = next(k for k, v in prog["BinFill/hard"].items() if v is True)
    prog["BinFill/hard"][k] = False
    p.write_text(json.dumps(prog))
    r = run(tmp_path / "out", tmp_path / "noeval", repo)
    assert r.returncode == 1 and r.stdout.rstrip().splitlines()[-1].startswith("MMTS_3SEED=FAIL reason=")
    assert "seed 7" in r.stdout
