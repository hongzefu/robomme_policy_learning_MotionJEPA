"""S2 单测：1202 触发链 chain_mmmod_ts.sh、上传包装 run_mmts_ckpt_export.sh、check_checkpoint.py 两条新登记
（1202-4task-mmmod-trainseed-50k-plan.md 第二部分二节 S2 行；只跑 CPU、不碰 GPU、不写 v1-store、不连 HF）。

覆盖：
  ① bash -n：链、包装、底层 run_fs4x4_ckpt_export.sh；
  ② 链 --dry-run 步骤顺序（起跑前审查修正版：mm-mod 全部单跑、train_100 前有兜底判断），评估命令带
     PYTHONPATH/POLICY/EVAL_SHARDS=24/EVAL_PER_GPU=3/EVAL_MEM_FRACTION=0.2/MMEVLA_V1_STORE，不重复导出
     local_692_pool.sh 写死的变量、不带配对用的 EVAL_GPU_CAP/EVAL_SHARD_BASE；dry-run 不写任何文件；
  ③ 兜底：MMTS_TS100_DEADLINE_UTC 早于现在 → MMTS_FALLBACK=SKIP_TS100 reason=deadline，ts100 四类步骤 SKIP、
     summary 改要 PARTIAL；train_100 已有 PASS 标记时不触发兜底；
  ④ 状态标记：已有 <步骤>.pass 的步骤 SKIP 且不再打印命令；非 dry-run 不允许 MMTS_CHAIN_STORE；
  ⑤ --env-check：只差 seed 判 PASS；分片字段（SHARDS/PER_GPU/MEM_FRACTION/LOCAL_GPU_SHARE/XLA 显存占比）任一不同判 FAIL；
     真实 s0-r2（16/2 配对）对 s42-r3（24/3）判 FAIL；F2 训练已完成预判 SKIP；F3 上传软告警；F5 兜底 summary 判据收紧；
  ⑥ 上传包装：run/bucket 白名单、--dry-run、假 hf 全流程只传 50000 与根平文件、末行 HF_VERIFY=PASS、不打印 HF_TOKEN、
     不带 --private；fs4x4 原 run 在 worktree 里仍被拒（默认行为不变）；
  ⑦ check_checkpoint.RUNS 两条新登记与 robomme-vla-modul-motion-80k-v1 除 steps 外逐字段相同。
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]
CHAIN = REPO / "scripts/training/chain_mmmod_ts.sh"
WRAP = REPO / "scripts/dataset/hf_export/run_mmts_ckpt_export.sh"
FS4 = REPO / "scripts/dataset/hf_export/run_fs4x4_ckpt_export.sh"
CHECK_CKPT = REPO / "scripts/evaluation/check_checkpoint.py"
MAIN_LOGS = pathlib.Path("/scratch/hongze/robomme_policy_learning_MotionJEPA/v1-store/logs")
RUN = {"2026": "v2-1600ep-m8x8-modul-motion-b128-50k-ts2026", "100": "v2-1600ep-m8x8-modul-motion-b128-50k-ts100"}
BUCKET = {k: f"HongzeFu/robomme-vla-4task-modul-motion-50k-ts{k}-v1" for k in RUN}
STEPS = ["preflight", "train_2026", "g5_2026", "up_2026", "eval_2026_s7", "train_100", "g5_100", "up_100",
         "eval_100_s7", "eval_2026_s0", "eval_2026_s42", "eval_100_s0", "eval_100_s42", "summary"]
CLEAN = ("MMTS_CHAIN_STORE", "MMTS_TS100_DEADLINE_UTC", "MMTS_EVAL_SUFFIX", "FS4X4_EXPORT_FAKE_HF", "FS4X4_EXPORT_STEPS",
         "SRC", "EXPORT_ROOT", "TRAIN_LOG", "POLL_S", "FS4X4_EXPORT_COUNT_RETRY_S", "MMTS_EXPORT_FROM_WORKTREE", "HF_TOKEN")
REF_LINE = ("EVAL_ENV MMEVLA_MOTION_OVERFLOW=resample EXPECT_MOTION_STATS=1 EXPECT_DEMO_INJECT=1 CHUNK_EPISODES=20 "
            "MMEVLA_MOTION_PROV_RELAX=gpu_name,compute_cap,sm_count seed=42 max_steps=2000(run_shard.sh) EPISODE_WALL_S=2400 "
            "EVAL_TIMEOUT=14400 LOCAL_GPU_SHARE=3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 "
            "POLICY=perceptual-framesamp-modul-8frame-8x8-motion POLICY_CONFIG=mme_vla_suite_b128_80k EXPECT_CKPT_ID=50000 "
            "SHARDS=24 PER_GPU=3 MEM_FRACTION=0.2")


def run(cmd, env_extra=None, timeout=120):
    env = {k: v for k, v in os.environ.items() if k not in CLEAN}
    env.update(env_extra or {})
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def store_fixture(tmp_path):
    store = tmp_path / "store"
    (store / "logs").mkdir(parents=True)
    (store / "logs/t1s-mm-mod-s42-r3.log").write_text("LOCAL692_START x\n" + REF_LINE + "\n")
    return store


def chain_dry(tmp_path, store, extra=None):
    env = {"MMTS_CHAIN_STORE": str(store)}
    env.update(extra or {})
    return run(["bash", str(CHAIN), str(tmp_path / "runner.sh"), str(tmp_path / "evalwt"), "--dry-run"], env)


def started(out):
    return re.findall(r"^MMTS_STEP=(\S+) START ", out, flags=re.M)


def snapshot(d: pathlib.Path):
    return sorted((str(p.relative_to(d)), p.stat().st_size) for p in d.rglob("*"))


def test_bash_syntax():
    for f in (CHAIN, WRAP, FS4):
        r = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, (f, r.stderr)


def test_chain_dry_run_order_and_eval_env(tmp_path):
    store = store_fixture(tmp_path)
    before = snapshot(store)
    r = chain_dry(tmp_path, store, {"MMTS_TS100_DEADLINE_UTC": "2999-01-01T00:00:00Z"})
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert started(out) == STEPS
    assert "MMTS_FALLBACK=CONTINUE" in out
    assert out.rstrip().splitlines()[-1].startswith("MMTS_CHAIN=DRY_DONE")
    # 兜底判断在 eval_2026_s7 之后、train_100 之前
    i_fb = out.index("MMTS_FALLBACK="); assert out.index("MMTS_STEP=eval_2026_s7 PASS") < i_fb < out.index("MMTS_STEP=train_100 START")
    # 训练命令：S1 runner --seed，tee -a 到 logs/<run>.log 并追加 EXIT_CODE=
    for ts in RUN:
        assert f"runner.sh --seed {ts} 2>&1 | tee -a {store}/logs/{RUN[ts]}.log" in out
        assert f"tmux new-session -d -s mmts-up{ts} " in out and BUCKET[ts] in out
    # 评估：6 次全部单跑，口径照抄 s42-r3
    evals = re.findall(r"^DRY eval 正式: (.*)$", out, flags=re.M)
    assert len(evals) == 6
    names = [re.search(r"RUN_NAME=(\S+)", e).group(1) for e in evals]
    assert names == ["mmts-ts2026-s7", "mmts-ts100-s7", "mmts-ts2026-s0", "mmts-ts2026-s42", "mmts-ts100-s0", "mmts-ts100-s42"]
    for e in evals:
        assert "MMEVLA_V1_STORE=/scratch/hongze/robomme_policy_learning_MotionJEPA/v1-store" in e
        assert "POLICY=perceptual-framesamp-modul-8frame-8x8-motion" in e
        assert "EVAL_SHARDS=24 EVAL_PER_GPU=3 EVAL_MEM_FRACTION=0.2" in e
        assert f"PYTHONPATH={tmp_path}/evalwt/src:{tmp_path}/evalwt:" in e
        assert "bash scripts/evaluation/local_692_pool.sh /scratch/hongze/robomme_policy_learning_MotionJEPA/v1-store/train-runs/mme_vla_suite_b128_80k/v2-1600ep-m8x8-modul-motion-b128-50k-ts" in e
        assert "env -u EVAL_GPU_CAP -u EVAL_SLOT_DIR -u EVAL_SHARD_BASE -u POLICY_CONFIG " in e
        for bad in ("EVAL_GPU_CAP=", "EVAL_SHARD_BASE=", "EVAL_SLOT_DIR=", "MMEVLA_MOTION_PROV_RELAX", "EPISODE_WALL_S",
                    "EVAL_TIMEOUT", "EXPECT_CKPT_ID", "EXPECT_MOTION_STATS", "POLICY_CONFIG="):
            assert bad not in e, (bad, e)
    # 每个 GPU 步骤前有 gpu_wait，上传与汇总前没有
    for s in STEPS[1:]:
        has = f"DRY gpu_wait before={s}:" in out
        assert has == (s.split("_")[0] in ("train", "g5", "eval")), s
    assert "--out " + str(tmp_path / "evalwt/docs/training-doc/mmts-3seed-1202") in out
    assert "/^MMTS_3SEED=PASS rows=3 seeds=3$/" in out
    # F3：上传日志缺 HF_VERIFY=PASS 只告警、不阻塞
    assert "MMTS_UP_WARN ts=2026" in out and "MMTS_UP_WARN ts=100" in out
    assert snapshot(store) == before, "dry-run 不得写文件"


def test_chain_fallback_skips_ts100(tmp_path):
    store = store_fixture(tmp_path)
    r = chain_dry(tmp_path, store, {"MMTS_TS100_DEADLINE_UTC": "2000-01-01T00:00:00Z"})
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert re.search(r"^MMTS_FALLBACK=SKIP_TS100 reason=deadline ", out, flags=re.M)
    assert started(out) == ["preflight", "train_2026", "g5_2026", "up_2026", "eval_2026_s7",
                            "eval_2026_s0", "eval_2026_s42", "summary"]
    for s in ("train_100", "g5_100", "up_100", "eval_100_s7", "eval_100_s0", "eval_100_s42"):
        assert f"MMTS_STEP={s} SKIP reason=fallback" in out
    assert "--seed 100" not in out and "-s mmts-up100 " not in out
    assert "/^MMTS_3SEED=PARTIAL rows=2 cells=6/9 missing=ts100-s7,ts100-s0,ts100-s42$/" in out
    assert "MMTS_UP_WARN ts=2026" in out and "MMTS_UP_WARN ts=100" not in out


def test_chain_fallback_not_after_train100_pass(tmp_path):
    store = store_fixture(tmp_path)
    st = store / "jobs/mmts-1202/chain-state"; st.mkdir(parents=True)
    (st / "train_100.pass").write_text("step=train_100\nMMTS_TRAIN=PASS run=" + RUN["100"] + "\n")
    r = chain_dry(tmp_path, store, {"MMTS_TS100_DEADLINE_UTC": "2000-01-01T00:00:00Z"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "MMTS_FALLBACK=CONTINUE" in r.stdout and "SKIP_TS100" not in r.stdout
    assert "MMTS_STEP=train_100 SKIP pass_marker=" in r.stdout
    assert "MMTS_STEP=g5_100 START" in r.stdout


def test_chain_markers_skip(tmp_path):
    store = store_fixture(tmp_path)
    st = store / "jobs/mmts-1202/chain-state"; st.mkdir(parents=True)
    for s in ("train_2026", "g5_2026", "up_2026"):
        (st / f"{s}.pass").write_text(f"step={s}\n")
    r = chain_dry(tmp_path, store, {"MMTS_TS100_DEADLINE_UTC": "2999-01-01T00:00:00Z"})
    assert r.returncode == 0, r.stdout + r.stderr
    for s in ("train_2026", "g5_2026", "up_2026"):
        assert f"MMTS_STEP={s} SKIP pass_marker=" in r.stdout
    assert "--seed 2026" not in r.stdout and "-s mmts-up2026 " not in r.stdout
    assert started(r.stdout)[:2] == ["preflight", "eval_2026_s7"]


def test_chain_train_already_done_skips(tmp_path):
    # F2：10 份 ckpt 落盘完成 + 日志 MMTS_TRAIN=PASS 与末个 EXIT_CODE=0 → SKIP，不调 runner；缺一份或 EXIT_CODE≠0 就照常起
    store = store_fixture(tmp_path)
    run_root = store / "train-runs/mme_vla_suite_b128_80k" / RUN["2026"]
    for i in range(1, 11):
        (run_root / str(5000 * i)).mkdir(parents=True)
        (run_root / str(5000 * i) / "_CHECKPOINT_METADATA").write_text("{}")
    log = store / "logs" / f"{RUN['2026']}.log"
    log.write_text(f"MMTS_TRAIN=PASS run={RUN['2026']} seed=2026 steps=50001 ckpts=10\nEXIT_CODE=0\n")
    before = snapshot(store)
    env = {"MMTS_TS100_DEADLINE_UTC": "2999-01-01T00:00:00Z"}
    r = chain_dry(tmp_path, store, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"MMTS_STEP=train_2026 SKIP reason=already_trained run={RUN['2026']}" in r.stdout
    assert "--seed 2026" not in r.stdout and "--seed 100" in r.stdout
    assert snapshot(store) == before, "dry-run 不写标记"
    log.write_text(f"MMTS_TRAIN=PASS run={RUN['2026']}\nEXIT_CODE=1\n")
    r = chain_dry(tmp_path, store, env)
    assert "already_trained" not in r.stdout and "--seed 2026" in r.stdout
    log.write_text(f"MMTS_TRAIN=PASS run={RUN['2026']}\nEXIT_CODE=0\n")
    (run_root / "50000/_CHECKPOINT_METADATA").unlink()
    r = chain_dry(tmp_path, store, env)
    assert "already_trained" not in r.stdout and "--seed 2026" in r.stdout


def test_chain_rejects(tmp_path):
    store = store_fixture(tmp_path)
    r = run(["bash", str(CHAIN), str(tmp_path / "r.sh"), str(tmp_path / "w")], {"MMTS_CHAIN_STORE": str(store)})
    assert r.returncode == 2 and "只允许与 --dry-run 同用" in r.stderr
    assert run(["bash", str(CHAIN)]).returncode == 2
    assert run(["bash", str(CHAIN), "relative/r.sh", str(tmp_path), "--dry-run"]).returncode == 2
    r = chain_dry(tmp_path, store, {"MMTS_TS100_DEADLINE_UTC": "not-a-date"})
    assert r.returncode == 2
    assert run(["bash", str(CHAIN), "--eval", str(tmp_path), "7", "0", "--dry-run"]).returncode == 2


def test_env_check(tmp_path):
    ref = tmp_path / "ref.log"; ref.write_text(REF_LINE + "\n")
    same = tmp_path / "a.log"
    same.write_text("x\n" + REF_LINE.replace("seed=42", "seed=7") + "\n")
    r = run(["bash", str(CHAIN), "--env-check", str(same), str(ref)])
    assert r.returncode == 0 and "MMTS_EVAL_ENV=PASS" in r.stdout, r.stdout
    # F1：分片字段严格比较，任一不同即 FAIL
    for a, b in (("SHARDS=24", "SHARDS=16"), (" PER_GPU=3", " PER_GPU=2"), ("LOCAL_GPU_SHARE=3", "LOCAL_GPU_SHARE=4"),
                 ("XLA_PYTHON_CLIENT_MEM_FRACTION=0.2", "XLA_PYTHON_CLIENT_MEM_FRACTION=0.3"),
                 (" MEM_FRACTION=0.2", " MEM_FRACTION=0.25")):
        assert a in REF_LINE
        sh = tmp_path / "s.log"; sh.write_text(REF_LINE.replace("seed=42", "seed=0").replace(a, b, 1) + "\n")
        r = run(["bash", str(CHAIN), "--env-check", str(sh), str(ref)])
        assert r.returncode == 1 and "MMTS_EVAL_ENV=FAIL" in r.stdout, (a, r.stdout)
    bad = tmp_path / "b.log"; bad.write_text(REF_LINE.replace("EPISODE_WALL_S=2400", "EPISODE_WALL_S=1200") + "\n")
    r = run(["bash", str(CHAIN), "--env-check", str(bad), str(ref)])
    assert r.returncode == 1 and "MMTS_EVAL_ENV=FAIL" in r.stdout
    empty = tmp_path / "c.log"; empty.write_text("nothing\n")
    assert run(["bash", str(CHAIN), "--env-check", str(empty), str(ref)]).returncode == 1


@pytest.mark.skipif(not (MAIN_LOGS / "t1s-mm-mod-s42-r3.log").is_file(), reason="主检出参考日志不在盘")
def test_env_check_real_table1_logs():
    # 参考日志对自己 PASS；s0-r2 是配对跑的 16 片 / 每卡 2 片，分片字段与 s42-r3 不同，严格比较下 FAIL（F1）
    ref = str(MAIN_LOGS / "t1s-mm-mod-s42-r3.log")
    r = run(["bash", str(CHAIN), "--env-check", ref, ref])
    assert r.returncode == 0 and "MMTS_EVAL_ENV=PASS" in r.stdout, r.stdout
    r = run(["bash", str(CHAIN), "--env-check", str(MAIN_LOGS / "t1s-mm-mod-s0-r2.log"), ref])
    assert r.returncode == 1 and "MMTS_EVAL_ENV=FAIL" in r.stdout, r.stdout


# ── 上传包装 ──
FAKE_HF = r"""#!/usr/bin/env bash
set -euo pipefail
B="${FAKE_BUCKETS:?}"
map() { local p="$1"; case "$p" in hf://buckets/*) echo "$B/${p#hf://buckets/}" ;; *) echo "$p" ;; esac; }
echo "$*" >> "$B/../hf_calls.log"
case "$1 ${2:-}" in
  "auth whoami") echo "user=HongzeFu orgs=x" ;;
  "buckets create") mkdir -p "$B/$3" ;;
  "buckets info")
    d="$B/$3"; n=$(find "$d" -type f | wc -l); s=$(find "$d" -type f -printf '%s\n' | awk '{s+=$1} END{print s+0}')
    printf '{"id": "%s", "private": false, "size": %s, "total_files": %s}\n' "$3" "$s" "$n" ;;
  "buckets cp") src=$(map "$3"); dst=$(map "$4"); mkdir -p "$(dirname "$dst")"; cp "$src" "$dst" ;;
  sync*) src=$(map "$2"); dst=$(map "$3"); mkdir -p "$dst"; cp -a "$src/." "$dst/" ;;
  *) echo "fake hf: 未支持 $*" >&2; exit 3 ;;
esac
"""


def export_fixture(tmp_path):
    fake = tmp_path / "bin/hf"; fake.parent.mkdir()
    fake.write_text(FAKE_HF); fake.chmod(0o755)
    buckets = tmp_path / "hfroot/buckets"; buckets.mkdir(parents=True)
    src = tmp_path / "src"
    for s in ("45000", "50000"):
        (src / s / "params").mkdir(parents=True)
        (src / s / "_CHECKPOINT_METADATA").write_text("{}")
        (src / s / "params/shard0").write_bytes(os.urandom(2048))
    (src / "history_config.resolved.yaml").write_text("budget: 512\n")
    (src / "motion_provenance.json").write_text("{}")
    log = tmp_path / "train.log"; log.write_text("EXIT_CODE=0\n")
    env = {"FS4X4_EXPORT_FAKE_HF": str(fake), "FAKE_BUCKETS": str(buckets), "SRC": str(src),
           "EXPORT_ROOT": str(tmp_path / "export"), "TRAIN_LOG": str(log), "POLL_S": "1",
           "HF_TOKEN": "hf_SECRETVALUE_DO_NOT_PRINT"}
    return env, src, buckets


def test_wrapper_rejects_and_dry_run(tmp_path):
    assert run(["bash", str(WRAP)]).returncode == 2
    r = run(["bash", str(WRAP), "v2-1600ep-m32x4x4-modul-b128-50k", BUCKET["2026"]])
    assert r.returncode == 2 and "HF_VERIFY=FAIL reason=bad_run" in r.stdout
    r = run(["bash", str(WRAP), RUN["2026"], BUCKET["100"]])
    assert r.returncode == 2 and "HF_VERIFY=FAIL reason=bad_bucket" in r.stdout
    env, _, _ = export_fixture(tmp_path)
    for ts in RUN:
        r = run(["bash", str(WRAP), RUN[ts], BUCKET[ts], "--dry-run"], env)
        assert r.returncode == 0, r.stdout + r.stderr
        assert f"bucket={BUCKET[ts]}" in r.stdout and "MMTS_EXPORT_DRY=DONE" in r.stdout
        assert "step=50000" in r.stdout and "step=45000" not in r.stdout
    assert not (tmp_path / "hfroot/hf_calls.log").exists() and not (tmp_path / "export").exists()


def test_wrapper_fake_full_flow(tmp_path):
    env, src, buckets = export_fixture(tmp_path)
    r = run(["bash", str(WRAP), RUN["2026"], BUCKET["2026"]], env)
    assert r.returncode == 0, r.stdout + r.stderr
    last = r.stdout.rstrip().splitlines()[-1]
    m = re.fullmatch(r"HF_VERIFY=PASS objects=(\d+) bytes=(\d+) mismatches=0", last)
    assert m, last
    bk = buckets / BUCKET["2026"]
    assert (bk / "50000/params/shard0").read_bytes() == (src / "50000/params/shard0").read_bytes()
    assert not (bk / "45000").exists(), "只传 50000"
    assert (bk / "history_config.resolved.yaml").is_file() and (bk / "motion_provenance.json").is_file()
    assert int(m.group(1)) == 2 + 2   # 50000 两个文件 + 根平文件两个
    calls = (tmp_path / "hfroot/hf_calls.log").read_text()
    assert f"buckets create {BUCKET['2026']} --exist-ok" in calls and "--private" not in calls
    assert "hf_SECRETVALUE_DO_NOT_PRINT" not in r.stdout + r.stderr
    assert (src / "50000/params/shard0").is_file()


def test_fs4x4_default_still_requires_main(tmp_path):
    # worktree 里的 fs4x4 原 run 正式运行仍被拒（MMTS_EXPORT_FROM_WORKTREE 对 fs4x4 run 无效）
    r = run(["bash", str(FS4), "v2-1600ep-m32x4x4-modul-b128-50k"], {"MMTS_EXPORT_FROM_WORKTREE": "1"})
    if REPO == pathlib.Path("/scratch/hongze/robomme_policy_learning_MotionJEPA"):
        pytest.skip("在主检出里跑，不适用")
    assert r.returncode == 1 and "正式上传须从主检出" in r.stdout


# ── check_checkpoint 新登记 ──
def test_check_checkpoint_new_runs():
    pytest.importorskip("flax")
    spec = importlib.util.spec_from_file_location("check_checkpoint_mmts", str(CHECK_CKPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_checkpoint_mmts"] = mod
    spec.loader.exec_module(mod)
    base = dict(mod.RUNS["robomme-vla-modul-motion-80k-v1"])
    steps = tuple(str(5000 * i) for i in range(1, 11))
    for ts in RUN:
        got = dict(mod.RUNS[RUN[ts]])
        assert got.pop("steps") == steps
        want = dict(base); want.pop("steps")
        assert got == want
        assert got["motion"] is True and got["budget"] == 512 and got["motion_budget"] == 160


# ⑧ G5 判据（1202 改）：只判 check_checkpoint 全 PASS 与 EVAL_LOAD_SMOKE 首行 handshake=PASS、episodes=1；
#    share2（local_692_pool.sh 写死的同卡 2 片×0.45）原样记录不判。按函数体从链脚本抽出直接调用，不跑 GPU。
CK_OK = ("PARAM_TREE_EXACT=PASS run=x n_ckpt=65 n_ref=65\n"
         "HISTORY_CONFIG=PASS frames=8 MOTION_ENABLED=PASS\n")
SMOKE_REAL = "EVAL_LOAD_SMOKE=FAIL episodes=1 handshake=PASS share2=FAIL peak_mem_gb=78.8"


def g5_call(call):
    text = CHAIN.read_text()
    funcs = re.findall(r"^(g5_(?:ck|smoke)_judge\(\) \{.*?^\})", text, flags=re.S | re.M)
    assert len(funcs) == 2
    return run(["bash", "-c", "set -uo pipefail\n" + "\n".join(funcs) + "\n" + call])


def test_g5_smoke_share2_fail_passes(tmp_path):
    f = tmp_path / "EVAL_LOAD_SMOKE.txt"
    f.write_text(SMOKE_REAL + "\nmore\n")
    r = g5_call(f"g5_smoke_judge RUNX g6b-r1 {f} /x.log")
    assert r.returncode == 0, r.stdout + r.stderr
    line = r.stdout.strip()
    assert re.match(r"^MMTS_G5=PASS run=RUNX( |$)", line)
    assert "share2=FAIL(不判，正式评估为 24×3×0.2)" in line and SMOKE_REAL in line


@pytest.mark.parametrize("smoke", [
    "EVAL_LOAD_SMOKE=FAIL episodes=1 handshake=FAIL share2=FAIL peak_mem_gb=1",
    "EVAL_LOAD_SMOKE=FAIL episodes=0 handshake=PASS share2=PASS",
    None,
])
def test_g5_smoke_fail(tmp_path, smoke):
    f = tmp_path / "EVAL_LOAD_SMOKE.txt"
    if smoke is not None:
        f.write_text(smoke + "\n")
    r = g5_call(f"g5_smoke_judge RUNX g6b-r1 {f} /x.log")
    assert r.returncode == 1 and r.stdout.startswith("MMTS_G5=FAIL run=RUNX "), r.stdout


def test_g5_ck_judge(tmp_path):
    ok = tmp_path / "ok.log"
    ok.write_text(CK_OK)
    assert g5_call(f"g5_ck_judge RUNX 0 {ok}").returncode == 0
    cases = {
        "rc": ("1", CK_OK),
        "tree": ("0", CK_OK.replace("PARAM_TREE_EXACT=PASS", "PARAM_TREE_EXACT=FAIL")),
        "n65": ("0", CK_OK.replace("n_ckpt=65", "n_ckpt=64")),
        "hist": ("0", CK_OK.replace("HISTORY_CONFIG=PASS", "HISTORY_CONFIG=FAIL")),
        "motion": ("0", CK_OK.replace("MOTION_ENABLED=PASS", "MOTION_ENABLED=FAIL")),
    }
    for k, (rc, body) in cases.items():
        f = tmp_path / f"{k}.log"
        f.write_text(body)
        r = g5_call(f"g5_ck_judge RUNX {rc} {f}")
        assert r.returncode == 1 and r.stdout.startswith("MMTS_G5=FAIL run=RUNX reason=check_checkpoint"), (k, r.stdout)
