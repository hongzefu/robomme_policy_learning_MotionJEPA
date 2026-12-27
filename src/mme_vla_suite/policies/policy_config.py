import json
import logging
import os
import pathlib
from typing import Any

from flax import nnx
import jax.numpy as jnp

import dataclasses

import openpi.models.model as _model
from openpi.training import checkpoints as _checkpoints
import openpi.transforms as transforms

import mme_vla_suite.policies.policy as _policy
import mme_vla_suite.training.config as _config
from mme_vla_suite.models.representation.percep_mem import is_e2e



def _params_have_motion(params) -> bool:
    import jax
    paths = ["/".join(str(getattr(k, "key", getattr(k, "name", k))) for k in kp)
             for kp, _ in jax.tree_util.tree_flatten_with_path(params)[0]]
    return any("motion_pos_proj" in p or "motion_encoder_static" in p for p in paths)


def _load_resolved_snapshot(run_root: pathlib.Path):
    """读 run 内 history_config.resolved.yaml，核 sha256 与 motion_provenance.json；返回 (DictConfig, motion_enabled)。"""
    import hashlib
    import json
    from omegaconf import OmegaConf
    raw = (run_root / "history_config.resolved.yaml").read_bytes()
    want = (run_root / "history_config.resolved.sha256").read_text().split()[0]
    got = hashlib.sha256(raw).hexdigest()
    if got != want:
        raise ValueError(f"history_config.resolved.yaml sha256 {got[:16]}… != 记录 {want[:16]}…: {run_root}")
    prov_path = run_root / "motion_provenance.json"
    if not prov_path.is_file():
        raise ValueError(f"缺 motion_provenance.json: {run_root}")
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    if prov.get("resolved_sha256") != got:
        raise ValueError("motion_provenance.json 的 resolved_sha256 与快照不符")
    cfg = OmegaConf.create(raw.decode("utf-8"))
    mcfg = cfg.get("motion", None)
    enabled = bool(mcfg is not None and mcfg.get("enabled", False))
    if bool(prov.get("motion_enabled")) != enabled:
        raise ValueError("motion_provenance.json 的 motion_enabled 与快照不符")
    return cfg, enabled


def _assert_param_tree_exact(model, params) -> None:
    """checkpoint 参数树与模型定义逐路径相等：missing / extra 任一非空即 raise（motion checkpoint 严格恢复）。"""
    import jax
    from flax import nnx

    def paths_of(tree):
        return {"/".join(str(getattr(k, "key", getattr(k, "name", k))) for k in kp)
                for kp, _ in jax.tree_util.tree_flatten_with_path(tree)[0]}
    model_paths = paths_of(nnx.state(model, nnx.Param).to_pure_dict())
    ckpt_paths = paths_of(params)
    missing = sorted(model_paths - ckpt_paths)
    extra = sorted(ckpt_paths - model_paths)
    if missing or extra:
        raise ValueError(f"严格恢复失败：模型有而 checkpoint 缺 {missing[:5]}…（{len(missing)}），checkpoint 多出 {extra[:5]}…（{len(extra)}）")


# E2E run 的 motion_provenance.json 必备字段；policy_encoder 由训练入口按实际模型写（层数、参数量）
E2E_PROV_KEYS = ("vae", "encoder_kind", "readout", "table_kind", "raw9_source_sha256", "policy_encoder")


def check_e2e_provenance(mcfg, prov: dict, params, run_root) -> None:
    """E2E run 的来源校验：身份字段与快照、本仓实现一致；policy_encoder 记录的层数与参数量等于实际加载的模型。

    ``params`` 为已加载模型的参数（nnx.State 或纯 dict）。
    """
    from mme_vla_suite.datastore import motion_store as ms
    from mme_vla_suite.models.representation import percep_mem as pm
    from mme_vla_suite.shared import wan_raw9

    missing = [k for k in E2E_PROV_KEYS if prov.get(k) is None]
    if missing:
        raise ValueError(f"E2E run 的 motion_provenance.json 缺字段 {missing}: {run_root}")
    groups = pm.e2e_param_group_counts(params)
    pe = prov["policy_encoder"]
    diffs = [f"{name}: 记录={got!r} 期望={want!r}" for name, got, want in (
        ("encoder_kind", prov["encoder_kind"], pm.E2E_ENCODER_KIND),
        ("readout", prov["readout"], pm.E2E_READOUT),
        ("快照 motion.readout", mcfg.get("readout", None), pm.E2E_READOUT),
        ("table_kind", prov["table_kind"], ms.E2E_TABLE_KIND),
        ("raw9_source_sha256", prov["raw9_source_sha256"], wan_raw9.source_sha256()),
        ("policy_encoder.layers", pe.get("layers"), sum(g.startswith("blocks/") for g in groups)),
        ("policy_encoder.parameter_count", pe.get("parameter_count"), sum(groups.values())),
    ) if got != want]
    if diffs:
        raise ValueError(f"E2E run 来源不符: {run_root}\n  " + "\n  ".join(diffs))


def _make_e2e_motion_client(mcfg, run_root: pathlib.Path, params, motion_stub: bool):
    """E2E 的在线 sidecar 句柄：sidecar 只跑 Wan VAE、回 fp32 raw latent，客户端转 bf16；可训练编码器在模型内。"""
    from mme_vla_suite.models.representation import percep_mem as pm
    from mme_vla_suite.policies.motion_client import MotionEncoderClient
    from mme_vla_suite.shared import wan_raw9

    prov_path = run_root / "motion_provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
    if not motion_stub:
        check_e2e_provenance(mcfg, prov, params, run_root)
    # sidecar 卡号：环境变量优先（异机、按所选卡运行），否则用快照里的 motion.online_gpu
    online_gpu = os.environ.get("MMEVLA_MOTION_ONLINE_GPU") or mcfg.get("online_gpu", 1)
    return MotionEncoderClient(
        online_gpu=online_gpu, stub=motion_stub, store_provenance={"vae": prov.get("vae")},
        encoder_kind=pm.E2E_ENCODER_KIND, readout=pm.E2E_READOUT, expected_raw9_sha256=wan_raw9.source_sha256())


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    seed: int = 42,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    motion_stub: bool = False,
) -> _policy.MME_VLA_Policy:
    
    repack_transforms = repack_transforms or transforms.Group()
    
    logging.info(f"Checking history config")
    run_root = pathlib.Path(checkpoint_dir).parent
    history_config = None
    history_config_path = run_root / "history_config.txt"
    if history_config_path.exists():
        with open(history_config_path, "r") as f:
            history_config = f.read()

    # ── run 内配置快照（0901-motion-memory-plan.md 2.1，红线 16）──────────────────────────────
    # 带 history_config.resolved.yaml 的新 run：只从快照恢复（先核 sha 与 motion_provenance.json），
    # 并要求 checkpoint 参数树与模型定义 missing / extra 集合均为空（禁止 remove_extra_params 静默裁掉）。
    # 旧的不含快照的非 motion checkpoint 保留 history_config.txt 兼容路径；任何带 motion 参数的 checkpoint
    # 缺快照 / provenance，或快照声称关闭但 checkpoint 带 motion 参数，均拒绝加载。
    resolved_path = run_root / "history_config.resolved.yaml"
    params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    ckpt_has_motion = _params_have_motion(params)
    if resolved_path.exists():
        resolved_history_config, snapshot_enabled = _load_resolved_snapshot(run_root)
        if snapshot_enabled != ckpt_has_motion:
            raise ValueError(
                f"run 快照 motion.enabled={snapshot_enabled} 与 checkpoint 参数树含 motion 参数={ckpt_has_motion} 不符: {run_root}")
        train_config = dataclasses.replace(
            train_config,
            model=dataclasses.replace(train_config.model, history_config=resolved_history_config, use_history=True))
        strict = True
    else:
        if ckpt_has_motion:
            raise ValueError(f"checkpoint 含 motion 参数但 run 缺 history_config.resolved.yaml / motion_provenance.json: {run_root}")
        if train_config.model.history_config != history_config:
            print(f" == You are using {train_config.model.history_config}, changing to {history_config} ==")
            train_config = dataclasses.replace(
                train_config,
                model=dataclasses.replace(train_config.model, history_config=history_config, use_history=history_config is not None)
            )
        strict = False

    logging.info("Loading model...")
    if strict:
        model = train_config.model.load(params, remove_extra_params=False)
        _assert_param_tree_exact(model, params)
    else:
        model = train_config.model.load(params)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    
    if norm_stats is None:
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    print("Training config: ", train_config)
    print("Data config: ", data_config)

    # ── motion memory 在线编码句柄（S3）：开启态建 MotionEncoderClient（sidecar），provenance 与 run 内 motion_provenance.json 同源核对；
    #    motion_stub=True 时用 stub 档（P1–P4 测试）；关闭态为 None
    motion_enc_fn = None
    mcfg = getattr(train_config.model.history_config, "motion", None) if not isinstance(train_config.model.history_config, str) else None
    if mcfg is not None and mcfg.get("enabled", False) and is_e2e(mcfg):
        motion_enc_fn = _make_e2e_motion_client(mcfg, run_root, nnx.state(model, nnx.Param), motion_stub)
    elif mcfg is not None and mcfg.get("enabled", False):
        from mme_vla_suite.policies.motion_client import MotionEncoderClient
        prov_path = run_root / "motion_provenance.json"
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
        store_prov = {"vae": prov.get("vae"), "encoder": prov.get("encoder")}
        if not motion_stub and (store_prov["vae"] is None or store_prov["encoder"] is None):
            raise ValueError(f"开启态 run 缺 motion_provenance.json 的 vae / encoder 字段，无法核对 sidecar 同源: {run_root}")
        motion_enc_fn = MotionEncoderClient(
            source_run=str(mcfg.source_run),
            online_gpu=mcfg.get("online_gpu", 1), stub=motion_stub, store_provenance=store_prov,
            expected_ckpt_sha256=(store_prov["encoder"] or {}).get("checkpoint_sha256") if not motion_stub else None)

    return _policy.MME_VLA_Policy(
        model,
        seed=seed,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        norm_stats=norm_stats,
        use_quantiles=data_config.use_quantile_norm,
        motion_enc_fn=motion_enc_fn,
    )
