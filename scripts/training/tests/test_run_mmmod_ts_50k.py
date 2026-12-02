"""run_mmmod_ts_50k.sh 的 CPU 单测：参数解析、非法 seed 拒绝、单测夹具开关的使用边界、--dry-run 打印的训练 argv。

只调 bash 子进程，不 import 项目包；dry-run 只跑 G0（读主检出 HEAD、df、run 目录是否存在），不起训练、不碰 GPU。
主检出 HEAD 不在 2f104731 时 G0 会 FAIL，因此 argv 用例一律带 MMTS_SKIP_HEAD_CHECK=1 / MMTS_SKIP_GPU_CHECK=1（仅 --dry-run 生效）。
"""
import os
import pathlib
import shlex
import subprocess

import pytest

RUNNER = pathlib.Path(__file__).resolve().parents[1] / "run_mmmod_ts_50k.sh"
MAIN = "/scratch/hongze/robomme_policy_learning_MotionJEPA"
TRAIN_HEAD = "2f10473161b760f16d9240d3c2959ff326cde66b"
V1 = f"{MAIN}/v1-store"
LIB = "4task-v2-1600ep-604f16da"
# 原 launch.actual.json train_argv 去掉解释器、脚本名与 --exp-name 后的部分（逐字）
ORIG_TAIL = [
    "mme_vla_suite_b128_80k",
    "--assets-base-dir", f"{V1}/train-assets",
    "--data.assets.assets-dir", f"{V1}/train-assets/mme_vla_suite/{LIB}",
    "--data.assets.asset-id", "robomme",
    "--checkpoint-base-dir", f"{V1}/train-runs",
    "--dataset-path", f"{V1}/datasets/{LIB}/framesamp-8x8",
    "--model.history-config", "perceptual-framesamp-modul-8frame-8x8-motion.yaml",
]


def run(args, extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MMTS_")}
    env.update(extra_env or {})
    return subprocess.run(["bash", str(RUNNER), *args], capture_output=True, text=True, env=env, timeout=120)


SKIP = {"MMTS_SKIP_HEAD_CHECK": "1", "MMTS_SKIP_GPU_CHECK": "1"}


def train_cmd(out):
    lines = [l for l in out.splitlines() if l.startswith("TRAIN_CMD=")]
    assert len(lines) == 1, out
    toks = shlex.split(lines[0][len("TRAIN_CMD="):])
    i = toks.index("scripts/training/train.py")
    return toks, toks[i + 1:]


@pytest.mark.parametrize("args", [[], ["--seed"], ["--dry-run"], ["--seed", "2026", "--bogus"],
                                  ["--seed", "2026", "--dry-run", "--gates-only"]])
def test_usage_errors(args):
    r = run(args)
    assert r.returncode == 2, (r.stdout, r.stderr)


@pytest.mark.parametrize("seed", ["42", "0", "7", "abc", "2026x", ""])
def test_illegal_seed_rejected(seed):
    r = run(["--seed", seed, "--dry-run"], SKIP)
    assert r.returncode == 2, (r.stdout, r.stderr)
    assert "TRAIN_CMD=" not in r.stdout


@pytest.mark.parametrize("var", ["MMTS_SKIP_HEAD_CHECK", "MMTS_SKIP_GPU_CHECK"])
@pytest.mark.parametrize("mode", [[], ["--gates-only"]])
def test_skip_flags_only_with_dry_run(var, mode):
    r = run(["--seed", "2026", *mode], {var: "1"})
    assert r.returncode == 2, (r.stdout, r.stderr)
    assert "只允许与 --dry-run 同用" in r.stderr


@pytest.mark.parametrize("seed", ["2026", "100"])
def test_dry_run_argv(seed):
    r = run(["--seed", seed, "--dry-run"], SKIP)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "MMTS_G0=PASS" in r.stdout
    run_name = f"v2-1600ep-m8x8-modul-motion-b128-50k-ts{seed}"
    toks, argv = train_cmd(r.stdout)
    # cd 主检出绝对路径，再用 uv run --no-sync
    assert toks[:3] == ["cd", MAIN, "&&"], toks
    assert "PYTHONUNBUFFERED=1" in toks and toks[toks.index("uv"):toks.index("uv") + 4] == ["uv", "run", "--no-sync", "python"]
    # 原参数逐字照抄（exp-name 之外），再追加三项
    assert argv[:len(ORIG_TAIL)] == ORIG_TAIL
    assert argv[len(ORIG_TAIL):] == ["--exp-name", run_name, "--seed", seed, "--num-train-steps", "50001"]
    env_line = next(l for l in r.stdout.splitlines() if l.startswith("MMTS_ENV "))
    # 计时开关照抄原 runner 的 300（G2 实测会改变数值），不得出现在 unset 清单里
    assert "TRAIN_TIMING_STEPS=300" in env_line
    unset = next(t for t in env_line.split() if t.startswith("unset=")).split("=", 1)[1].split(",")
    assert "TRAIN_TIMING_STEPS" not in unset
    assert {"TRAIN_TIMING_PROFILE", "TF_PROFILER_TRACE_VIEWER_MAX_EVENTS", "PYTHONPATH"} <= set(unset)
    assert f"record_dir={V1}/bench/{run_name}" in env_line
    assert f"jax_cache={V1}/cache/jax/{run_name}" in env_line
    assert f"run_root={V1}/train-runs/mme_vla_suite_b128_80k/{run_name}" in env_line


def test_dry_run_independent_of_cwd(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MMTS_")}
    env.update(SKIP)
    r = subprocess.run(["bash", str(RUNNER), "--seed", "2026", "--dry-run"], capture_output=True, text=True,
                       env=env, cwd=tmp_path, timeout=120)
    assert r.returncode == 0, (r.stdout, r.stderr)
    _, argv = train_cmd(r.stdout)
    # 不按脚本位置推仓库根：从 worktree 调起时 argv 里不得出现 worktree 路径
    assert not any(".claude/worktrees" in a for a in r.stdout.split())
    assert argv[:len(ORIG_TAIL)] == ORIG_TAIL


def _main_head():
    head = pathlib.Path(MAIN, ".git/HEAD")
    return head.read_text().strip() if head.is_file() else ""


@pytest.mark.skipif(_main_head() == TRAIN_HEAD, reason="主检出已在 2f104731，HEAD 断言不会 FAIL")
def test_head_check_fails_without_skip():
    r = run(["--seed", "2026", "--dry-run"], {"MMTS_SKIP_GPU_CHECK": "1"})
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert "MMTS_G0=FAIL" in r.stdout and "head=" in r.stdout
    assert "TRAIN_CMD=" not in r.stdout
