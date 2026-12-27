"""真机 8 层 E2E 编码器的单测：参数分组、掩码外 latent 不生效、来源校验、在线装配、转表守卫。纯 CPU。

  JAX_PLATFORMS=cpu uv run --no-sync python -m pytest scripts/training/tests/test_rw_e2e.py -q
"""

import hashlib
import json
import pathlib
import subprocess
import sys

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from omegaconf import OmegaConf
import pytest

from mme_vla_suite.datastore import motion_store as ms
from mme_vla_suite.datastore.manifest import load_manifest, manifest_sha256
from mme_vla_suite.models.representation import percep_mem as pm
from mme_vla_suite.policies.framesamp_memory import FrameSampMemory
from mme_vla_suite.policies.policy_config import check_e2e_provenance
from mme_vla_suite.shared import wan_raw9

REPO = pathlib.Path(__file__).resolve().parents[3]
YAMLS = REPO / "src/mme_vla_suite/models/config/robomme"
CFG8 = OmegaConf.load(YAMLS / "perceptual-framesamp-modul-8frame-8x8-e2eenc8-rw.yaml")
CFG1 = OmegaConf.load(YAMLS / "perceptual-framesamp-modul-8frame-8x8-e2eenc.yaml")
OFF = OmegaConf.load(YAMLS / "perceptual-framesamp-modul-8frame-8x8.yaml")
BF16 = np.dtype(ml_dtypes.bfloat16)


def params_of(cfg):
    return jax.eval_shape(lambda: nnx.state(pm.PerceptualMemory(cfg, nnx.Rngs(0), jnp.float32), nnx.Param))


def test_param_groups_from_model():
    g8, g1 = pm.e2e_param_group_counts(params_of(CFG8)), pm.e2e_param_group_counts(params_of(CFG1))
    assert set(g8) == {"input_proj", "final_norm", "output_proj"} | {f"blocks/block_{i}" for i in range(8)}
    assert sum(g8.values()) == 69_808_896
    assert len(g1) == 4 and sum(g1.values()) == 20_252_928
    assert pm.e2e_param_group_counts(params_of(OFF)) == {}


def test_rw_yaml_differs_from_1layer_only_in_depth_and_store():
    a, b = (OmegaConf.to_container(c) for c in (CFG8, CFG1))
    assert (a["motion"]["encoder"].pop("layers"), b["motion"]["encoder"].pop("layers")) == (8, 1)
    a["motion"].pop("store_path"), b["motion"].pop("store_path")
    assert a == b


def test_provenance_uses_actual_model():
    params = params_of(CFG8)
    good = {"vae": {"x": 1}, "encoder_kind": "wan_e2e", "readout": pm.E2E_READOUT, "table_kind": ms.E2E_TABLE_KIND,
            "raw9_source_sha256": wan_raw9.source_sha256(), "policy_encoder": {"layers": 8, "parameter_count": 69_808_896}}
    check_e2e_provenance(CFG8.motion, good, params, "run")
    for bad in ({"layers": 1, "parameter_count": 69_808_896}, {"layers": 8, "parameter_count": 20_252_928}):
        with pytest.raises(ValueError, match="policy_encoder"):
            check_e2e_provenance(CFG8.motion, {**good, "policy_encoder": bad}, params, "run")
    with pytest.raises(ValueError, match="table_kind"):
        check_e2e_provenance(CFG8.motion, {**good, "table_kind": "x"}, params, "run")


def make_memory(enc):
    m = CFG8.motion
    cfg = {k: m[k] for k in ("stride", "window_frames", "budget", "frame_size", "pos_dim", "dim", "demo_min_real_frames",
                             "demo_tail_pad", "encoder_kind", "latents_per_window", "raw_dim")}
    return FrameSampMemory(vision_enc_fn=lambda x: jnp.zeros((x.shape[0], 1, 256, 2048), jnp.bfloat16),
                           token_per_image=64, motion_enc_fn=enc, motion_cfg=cfg)


def feed(mem, t0, t1, es):
    images = np.zeros((t1 - t0, 1, 256, 256, 3), np.uint8)
    images[:, 0, 0, 0, 0] = np.arange(t0, t1) % 256
    mem.add_buffer(images, np.zeros((t1 - t0, 8), np.float32), list(range(t0, t1)), exec_start_idx=es)


def test_online_windows_do_not_cross_segments_and_wait_for_last_frame():
    seen = []

    def enc(window, start):
        seen.append((start, window[:, 0, 0, 0].tolist()))
        return np.full((9, 16384), float(start), BF16)

    es = 50                                             # 演示段窗起点 0、16、32；末窗 18 帧真实画面，补 15 帧
    mem = make_memory(enc)
    feed(mem, 0, es + 32, es)
    assert [s for s, _ in seen] == [0, 16, 32]          # 执行段只到 32 帧，窗还没满
    assert seen[-1][1] == list(range(32, 50)) + [49] * 15
    feed(mem, es + 32, es + 33, es)
    assert seen[-1] == (50, list(range(50, 83)))
    emb, pos, mask, times = mem._prepare_motion(es + 32)
    assert emb.shape == (1440, 16384) and emb.dtype == BF16 and pos.shape == (160, 256)
    assert [float(emb[9 * i, 0]) for i in range(4)] == [0, 16, 32, 50] and not emb[36:].any()
    assert mask.sum() == 4 and list(times[:4]) == [0, 16, 32, 50]


def test_online_rejects_f32():
    mem = make_memory(lambda w, s: np.zeros((9, 16384), np.float32))
    with pytest.raises(RuntimeError, match="bfloat16"):
        feed(mem, 0, 40, 40)


# ── 转表 ──
def make_library(root, *, es=40, total=90, episodes=2):
    eps, off = [], 0
    for g in range(episodes):
        eps.append(dict(global_episode_idx=g, h5_file=f"record_dataset_RW{g:03d}.h5", raw_ep_idx=0, num_timesteps=total,
                        exec_start_idx=es, exec_samples=total - es, exec_sample_offset=g * (total - es),
                        total_sample_offset=off, shard_idx=0))
        off += total
    man = dict(version=1, raw_dir="x", canonical_order=[e["h5_file"] for e in eps], num_shards=1, episodes=eps)
    man["sha256"] = manifest_sha256(man)
    path = root / "manifest.json"
    path.write_text(json.dumps(man))
    rng = np.random.default_rng(0)
    vae = dict(vae_id="v", vae_state_sha256="s", vae_dtype="float32", latent_mode="mode", batch=1, tf32="off", amp="off",
               module_sha256="m")
    for g in range(episodes):
        d = root / f"shard{g % 2}"
        d.mkdir(exist_ok=True)
        for seg, start, length, least in (("demo", 0, es, 17), ("exec", es, total - es, 33)):
            starts = list(range(0, length - least + 1, 16))
            z = rng.standard_normal((len(starts), 9, 16, 32, 32)).astype(np.float32)
            key = f"RW{g:03d}_ep0_{seg}"
            (d / f"{key}.bin").write_bytes(z.tobytes())
            (d / f"{key}.metadata.json").write_text(json.dumps(dict(
                g=g, h5_file=f"record_dataset_RW{g:03d}.h5", raw_ep_idx=0, segment_kind=seg, seg_start_global=start,
                seg_len=length, num_grid=len(starts), min_real=least, grid_stride=16, latent_shape=[9, 16, 32, 32],
                latent_dtype="float32", sha256=hashlib.sha256(z.tobytes()).hexdigest(), vae=vae,
                rows=[dict(start_global_frame=start + s, real_frames=min(33, length - s)) for s in starts],
                worker=dict(hostname="h", gpu_uuid="u", gpu_name="n", driver_version="1", git_commit="c",
                            manifest_sha256=man["sha256"]))))
    return path


def pack(root, out="table"):
    return subprocess.run([sys.executable, str(REPO / "scripts/realworld/pack_wan.py"), "--manifest", str(root / "manifest.json"),
                           "--latents", str(root / "shard0"), str(root / "shard1"), "--out", str(root / out)],
                          capture_output=True, text=True)


def edit_meta(root, key, **kw):
    p = next(root.glob(f"shard*/{key}.metadata.json"))
    m = json.loads(p.read_text())
    for k, v in kw.items():
        if isinstance(v, dict):
            m[k].update(v)
        else:
            m[k] = v
    p.write_text(json.dumps(m))


def test_pack_roundtrip(tmp_path):
    path = make_library(tmp_path)
    r = pack(tmp_path)
    assert r.returncode == 0 and "PACK_WAN=PASS rows=8 " in r.stdout, r.stderr
    meta = ms.MotionMeta.load(tmp_path / "table")
    assert meta.status == "verified" and meta.manifest_sha256 == load_manifest(path)["sha256"]
    r = subprocess.run([sys.executable, str(REPO / "scripts/realworld/check_yi.py"), "table", "--manifest", str(path), "--latents",
                        str(tmp_path / "shard0"), str(tmp_path / "shard1"), "--table", str(tmp_path / "table")],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "WAN_TABLE=PASS" in r.stdout, r.stdout + r.stderr
    assert pack(tmp_path).returncode != 0                # 已有输出不覆盖


@pytest.mark.parametrize(("case", "message"), [
    ("missing", "与清单不符"), ("window", "窗起点"), ("bytes", "sha256"), ("vae", "不同源"), ("manifest", "清单不是")])
def test_pack_rejects(tmp_path, case, message):
    make_library(tmp_path)
    if case == "missing":
        (tmp_path / "shard1/RW001_ep0_exec.metadata.json").unlink()
    elif case == "window":
        m = json.loads((tmp_path / "shard0/RW000_ep0_demo.metadata.json").read_text())
        m["rows"][1]["start_global_frame"] += 1
        edit_meta(tmp_path, "RW000_ep0_demo", rows=m["rows"])
    elif case == "bytes":
        p = tmp_path / "shard0/RW000_ep0_demo.bin"
        p.write_bytes(p.read_bytes()[:-4] + b"\0\0\0\0")
    elif case == "vae":
        edit_meta(tmp_path, "RW001_ep0_demo", vae={"vae_state_sha256": "other"})
    else:
        edit_meta(tmp_path, "RW001_ep0_demo", worker={"manifest_sha256": "other"})
    r = pack(tmp_path)
    assert r.returncode != 0 and message in r.stderr, r.stderr[-500:]


# ── 数据加载：E2E 的预分配、后台取批 ──
class FakeMotionDataset:
    motion_emb_shape, motion_emb_dtype = (4, 8), BF16

    def __len__(self):
        return 12

    def getitem_into(self, i, out):
        out[:] = np.arange(32, dtype=np.float32).reshape(4, 8).astype(BF16) + BF16.type(i)
        return {"motion_emb": out, "x": np.full(3, i, np.float32), "none": None}

    def __getitem__(self, i):
        return self.getitem_into(i, np.empty((4, 8), BF16))


class PlainDataset(FakeMotionDataset):
    """没有 motion_emb_shape：走原来的同步路径。"""

    motion_emb_shape = property(lambda self: (_ for _ in ()).throw(AttributeError()))


def identity(x):
    return x


@pytest.mark.parametrize("workers", [0, 2])
def test_prealloc_loader_equals_plain_loader(workers):
    import openpi.training.data_loader as dl

    def batches(dataset, num):
        loader = dl.TorchDataLoader(dl.TransformedDataset(dataset, [identity]), 4, shuffle=True, num_batches=num, num_workers=workers,
                                    seed=3, sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]),
                                    prefetch_factor=1)
        return loader, [jax.tree.map(np.asarray, b) for b in loader]

    (fast, a), (slow, b) = batches(FakeMotionDataset(), 7), batches(PlainDataset(), 7)     # 跨两轮多
    assert fast._prealloc and not slow._prealloc and len(a) == len(b) == 7
    for x, y in zip(a, b):
        assert x["motion_emb"].dtype == BF16 and x["motion_emb"].tobytes() == y["motion_emb"].tobytes()
        assert x["x"].tobytes() == y["x"].tobytes() and x["none"] is None


def test_prealloc_loader_stops_midway_and_reports_errors():
    import threading

    import openpi.training.data_loader as dl

    class Broken(FakeMotionDataset):
        def getitem_into(self, i, out):
            raise RuntimeError("坏样本")

    def loader(d):
        return dl.TorchDataLoader(dl.TransformedDataset(d, [identity]), 4, sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]))

    it = iter(loader(FakeMotionDataset()))
    next(it)
    it.close()
    with pytest.raises(RuntimeError, match="坏样本"):
        next(iter(loader(Broken())))
    assert not [t for t in threading.enumerate() if t.name.startswith("motion-")]
