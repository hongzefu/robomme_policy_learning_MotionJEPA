"""check_4task_fs4x4_launch.py（1127 计划 G3 启动合同）正例与反例。

全部用 --skip-dataset 与 tmp 目录里的假 store_meta；反例在 tmp 仓库副本（三份 yaml + runner）上改一处：
改 lr（训练配置 / runner 额外覆盖）、改 pool_type、budget 不整除、步数不是 50001、meta 不符，各自 FAIL。
1128 计划 C/D（2048/4096）：正例、C/D yaml 相对 A 多差一键 / budget 写错 / 只改注释（sha 钉死）/ 缺文件各自 FAIL，
另在本机真实 4×4 表上 CPU 实例化 FrameSampDataset 核 128/256 帧。
运行：``JAX_PLATFORMS=cpu uv run --no-sync python -m pytest scripts/training/tests/test_check_4task_fs4x4_launch.py -q``
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import pathlib
import shutil
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

WT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "src"))
_spec = importlib.util.spec_from_file_location("check_4task_fs4x4_launch", WT / "scripts/training/check_4task_fs4x4_launch.py")
CL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CL)

need_ds = pytest.mark.skipif(not (CL.DS / "source").is_dir() or not (CL.DS / "meta/episode_manifest.json").is_file(),
                             reason="本机无 4task-v2-1600ep 库的 source/ 与 manifest")


@pytest.fixture(scope="module")
def real_cfg():
    return CL.get_train_config(CL.TRAIN_CONFIG)


@pytest.fixture
def store(tmp_path):
    def make(**over):
        meta = dict(layout=CL.LAYOUT, status="verified", num_rows=CL.NUM_ROWS, manifest_sha256=CL.MANIFEST_ID)
        meta.update(over)
        root = tmp_path / f"store-{len(list(tmp_path.glob('store-*')))}"
        (root / "meta").mkdir(parents=True)
        (root / "meta/store_meta.json").write_text(json.dumps(meta))
        return root
    return make


@pytest.fixture
def fake_repo(tmp_path):
    """tmp 仓库副本：五份 yaml（8x8 + A/B/C/D）+ runner；返回 (repo, yaml_dir, runner)。"""
    repo = tmp_path / "repo"
    yd = repo / CL.YAML_REL
    yd.mkdir(parents=True)
    for n in (CL.BASE_8X8, CL.YAML_A, CL.YAML_B, CL.YAML_C, CL.YAML_D):
        shutil.copy(WT / CL.YAML_REL / n, yd / n)
    rd = repo / "scripts/training"
    rd.mkdir(parents=True)
    runner = rd / "run_4task_fs4x4_50k.sh"
    shutil.copy(WT / "scripts/training/run_4task_fs4x4_50k.sh", runner)
    return repo, yd, runner


def _run(argv, capsys, cfg):
    rc = CL.main([str(x) for x in argv], train_config_getter=lambda name: cfg)
    out = capsys.readouterr().out
    last = out.strip().splitlines()[-1]
    return rc, last


def _sub(p: pathlib.Path, old: str, new: str):
    t = p.read_text()
    assert t.count(old) == 1, (p, old)
    p.write_text(t.replace(old, new))


@need_ds
@pytest.mark.parametrize("budget,frames", [(512, 32), (1024, 64)])
def test_pass(budget, frames, store, capsys, real_cfg):
    rc, last = _run(["--budget", budget, "--store", store(), "--skip-dataset"], capsys, real_cfg)
    assert rc == 0 and last == f"LAUNCH_CONTRACT=PASS budget={budget} frames={frames} dataset=skipped", last


@need_ds
def test_pass_on_fake_repo_copy(fake_repo, store, capsys, real_cfg):
    repo, _, runner = fake_repo
    rc, last = _run(["--budget", 1024, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 0, last


@need_ds
def test_fail_lr_in_train_config(store, capsys, real_cfg):
    bad = dataclasses.replace(real_cfg, lr_schedule=dataclasses.replace(real_cfg.lr_schedule, peak_lr=1e-4))
    rc, last = _run(["--budget", 512, "--store", store(), "--skip-dataset"], capsys, bad)
    assert rc == 1 and last.startswith("LAUNCH_CONTRACT=FAIL") and "train_config_fields" in last, last


@need_ds
def test_fail_lr_override_in_runner(fake_repo, store, capsys, real_cfg):
    repo, _, runner = fake_repo
    _sub(runner, '  "--num_train_steps=$STEPS"\n', '  "--num_train_steps=$STEPS"\n  --lr-schedule.peak-lr=1e-4\n')
    rc, last = _run(["--budget", 512, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 1 and "train_args_mismatch" in last, last


@need_ds
def test_fail_pool_type(fake_repo, store, capsys, real_cfg):
    repo, yd, runner = fake_repo
    _sub(yd / CL.YAML_A, "pool_type: mean\n", "pool_type: max\n")
    rc, last = _run(["--budget", 512, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 1 and "yaml_A_vs_8x8_diff" in last and "pool_type" in last, last


@need_ds
def test_fail_budget_not_divisible(fake_repo, store, capsys, real_cfg):
    repo, yd, runner = fake_repo
    _sub(yd / CL.YAML_B, "budget: 1024\n", "budget: 1000\n")
    rc, last = _run(["--budget", 1024, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 1 and "budget_not_divisible" in last, last


@need_ds
def test_fail_steps_not_50001(fake_repo, store, capsys, real_cfg):
    repo, _, runner = fake_repo
    _sub(runner, "STEPS=50001\n", "STEPS=50000\n")
    rc, last = _run(["--budget", 512, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 1 and "steps_not_50001" in last, last


@need_ds
def test_fail_yaml_sha_pin(fake_repo, store, capsys, real_cfg):
    repo, yd, runner = fake_repo
    _sub(yd / CL.YAML_A, "（1127 计划 A 组）", "（1127 计划 A 组，改注释）")   # 只改注释：diff 判据放行，sha 钉死拦下
    rc, last = _run(["--budget", 512, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 1 and "yaml_sha_pin_mismatch" in last and "yaml_A_vs_8x8" not in last, last


@need_ds
@pytest.mark.parametrize("over", [dict(layout="framesamp-8x8-v1"), dict(status="packed"),
                                  dict(num_rows=1192917), dict(manifest_sha256="0" * 64)])
def test_fail_store_meta(over, store, capsys, real_cfg):
    rc, last = _run(["--budget", 512, "--store", store(**over), "--skip-dataset"], capsys, real_cfg)
    assert rc == 1 and "store_meta=" in last, last


def test_fail_missing_store(tmp_path, capsys, real_cfg):
    rc, last = _run(["--budget", 512, "--store", tmp_path / "none", "--skip-dataset"], capsys, real_cfg)
    assert rc == 1 and "store_meta_missing" in last, last


# ───────────── 1128 计划 C/D（2048 = 128 帧、4096 = 256 帧，每帧 4×4）─────────────

@need_ds
@pytest.mark.parametrize("budget,frames", [(2048, 128), (4096, 256)])
def test_pass_cd(budget, frames, store, capsys, real_cfg):
    rc, last = _run(["--budget", budget, "--store", store(), "--skip-dataset"], capsys, real_cfg)
    assert rc == 0 and last == f"LAUNCH_CONTRACT=PASS budget={budget} frames={frames} dataset=skipped", last


@need_ds
@pytest.mark.parametrize("budget", [2048, 4096])
def test_pass_cd_on_fake_repo_copy(budget, fake_repo, store, capsys, real_cfg):
    repo, _, runner = fake_repo
    rc, last = _run(["--budget", budget, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 0, last


@need_ds
@pytest.mark.parametrize("budget,name,lab", [(2048, "YAML_C", "C"), (4096, "YAML_D", "D")])
def test_fail_cd_pool_type(budget, name, lab, fake_repo, store, capsys, real_cfg):
    repo, yd, runner = fake_repo
    _sub(yd / getattr(CL, name), "pool_type: mean\n", "pool_type: max\n")
    rc, last = _run(["--budget", budget, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 1 and f"yaml_{lab}_vs_A_diff" in last and "pool_type" in last, last


@need_ds
@pytest.mark.parametrize("budget,name,wrong", [(2048, "YAML_C", 4096), (4096, "YAML_D", 2048)])
def test_fail_cd_yaml_budget_wrong(budget, name, wrong, fake_repo, store, capsys, real_cfg):
    repo, yd, runner = fake_repo
    _sub(yd / getattr(CL, name), f"budget: {budget}\n", f"budget: {wrong}\n")
    rc, last = _run(["--budget", budget, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 1 and f"yaml_budget={wrong}!={budget}" in last, last


@need_ds
@pytest.mark.parametrize("budget,name,tag", [(2048, "YAML_C", "（1128 计划 C 组）"), (4096, "YAML_D", "（1128 计划 D 组）")])
def test_fail_cd_yaml_sha_pin(budget, name, tag, fake_repo, store, capsys, real_cfg):
    repo, yd, runner = fake_repo
    _sub(yd / getattr(CL, name), tag, tag + "改注释")   # 只改注释：diff 判据放行，sha 钉死拦下
    rc, last = _run(["--budget", budget, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 1 and "yaml_sha_pin_mismatch" in last and "_vs_A" not in last, last


@need_ds
def test_fail_cd_yaml_missing(fake_repo, store, capsys, real_cfg):
    repo, yd, runner = fake_repo
    (yd / CL.YAML_D).unlink()
    rc, last = _run(["--budget", 4096, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 1 and f"yaml_missing:{CL.YAML_D}" in last, last
    # 缺 D 不影响 512（A/B 判据不读 C/D）
    rc, last = _run(["--budget", 512, "--store", store(), "--skip-dataset", "--repo", repo, "--runner", runner],
                    capsys, real_cfg)
    assert rc == 0, last


def test_fail_budget_not_allowed(capsys):
    with pytest.raises(SystemExit):
        CL.main(["--budget", "8192", "--skip-dataset"])


need_store = pytest.mark.skipif(not (CL.DS / "framesamp-4x4/meta/store_meta.json").is_file(),
                                reason="本机无 framesamp-4x4 表")


@need_ds
@need_store
@pytest.mark.parametrize("budget,frames", [(2048, 128), (4096, 256)])
def test_pass_cd_real_dataset(budget, frames, capsys, real_cfg):
    """真实 4×4 表（只读）上 CPU 实例化 FrameSampDataset 取样本：帧数 128/256、每帧 16 token。"""
    rc = CL.main(["--budget", str(budget)], train_config_getter=lambda name: real_cfg)
    out = capsys.readouterr().out
    assert rc == 0 and out.strip().splitlines()[-1] == f"LAUNCH_CONTRACT=PASS budget={budget} frames={frames}", out
    assert f"DATASET_SAMPLE=PASS" in out and f"frames={frames} tokens_per_frame=16" in out, out
