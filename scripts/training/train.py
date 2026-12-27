import dataclasses
from contextlib import nullcontext
import functools
import json
import logging
import os
import pathlib
import platform
import sys
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
import time

from typing import Any
import tqdm_loggable.auto as tqdm
import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util

import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


import mme_vla_suite.models.integration.history_pi0 as _model
from mme_vla_suite.models.integration.history_observation import (
    HistAugObservation,
)
import mme_vla_suite.training.config as _config
import mme_vla_suite.training.dataloader as _data_loader
from mme_vla_suite.models.config.utils import get_history_config
from mme_vla_suite.models.representation import percep_mem as _percep_mem


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {
        "DEBUG": "D",
        "INFO": "I",
        "WARNING": "W",
        "ERROR": "E",
        "CRITICAL": "C",
    }

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(
    config: _config.TrainConfig,
    *,
    resuming: bool,
    log_code: bool = False,
    enabled: bool = True,
):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
            # 2026-08-30 实测：本组 API key 写 daiyp_umich 报 403，写
            # hongzefu-university-of-michigan PASS；经 WANDB_ENTITY 覆盖、默认保持上游值
            entity=os.environ.get("WANDB_ENTITY", "daiyp_umich"),
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        # train.py 位于 scripts/training/，归档仓库根须上跳三层（V4.6 搬移修正）
        wandb.run.log_code(epath.Path(__file__).parent.parent.parent)

def init_history_config(config: _config.TrainConfig, resolved_history_config=None, framesamp_root=None):
    """run 根写三样（0901-motion-memory-plan.md 2.1，红线 16）：
    - history_config.txt：只作源文件名标签（旧口径，评估侧兼容路径仍读它）；
    - history_config.resolved.yaml + .sha256：训练实际使用的完整解析结果与原始字节 sha256；
    - motion_provenance.json：motion.enabled、framesamp manifest sha256；open run 另填 motion 侧 manifest / index sha / store meta sha /
      VAE 与 encoder provenance，closed run 对这些 motion-only 字段写 null，禁止省键。
    """
    if config.model.history_config is None:
        return
    name = config.model.history_config
    if not isinstance(name, str):
        raise ValueError("init_history_config 须收到 CLI 字符串 history_config_name（DictConfig 请走 resolved_history_config）")
    ckpt_root = config.checkpoint_dir
    with open(ckpt_root / "history_config.txt", "w") as f:
        f.write(name)
    if resolved_history_config is None:
        return
    import hashlib
    import json as _json
    from omegaconf import OmegaConf
    from mme_vla_suite.datastore import StoreMeta
    from mme_vla_suite.datastore import motion_store as _ms
    from mme_vla_suite.training.dataloader import _motion_gates
    resolved_bytes = OmegaConf.to_yaml(resolved_history_config, resolve=True).encode("utf-8")
    (ckpt_root / "history_config.resolved.yaml").write_bytes(resolved_bytes)
    (ckpt_root / "history_config.resolved.sha256").write_text(hashlib.sha256(resolved_bytes).hexdigest() + "\n")
    mcfg = getattr(resolved_history_config, "motion", None)
    enabled = bool(mcfg is not None and mcfg.get("enabled", False))
    prov = {"history_config_name": name, "motion_enabled": enabled,
            "resolved_sha256": hashlib.sha256(resolved_bytes).hexdigest(),
            "framesamp_root": str(framesamp_root) if framesamp_root else None,
            "framesamp_manifest_sha256": None, "framesamp_store_meta_sha256": None,
            "motion_root": None, "motion_manifest_sha256": None, "motion_index_sha256": None,
            "motion_store_meta_sha256": None, "motion_table_sha256": None, "vae": None, "encoder": None}
    if framesamp_root is not None:
        fm = StoreMeta.load(framesamp_root)
        prov["framesamp_manifest_sha256"] = fm.manifest_sha256
        prov["framesamp_store_meta_sha256"] = hashlib.sha256((pathlib.Path(framesamp_root) / "meta" / "store_meta.json").read_bytes()).hexdigest()
        if enabled:
            motion_root = _motion_gates(resolved_history_config, fm)
            mm = _ms.MotionMeta.load(motion_root)
            prov.update({
                "motion_root": str(motion_root), "motion_manifest_sha256": mm.manifest_sha256,
                "motion_index_sha256": mm.motion_index_sha256,
                "motion_store_meta_sha256": hashlib.sha256((pathlib.Path(motion_root) / "meta" / "store_meta.json").read_bytes()).hexdigest(),
                "motion_table_sha256": mm.table_sha256,
                "vae": mm.provenance.get("vae"), "encoder": mm.provenance.get("encoder"),
            })
            if _percep_mem.is_e2e(mcfg):
                # 表没有 encoder；策略内编码器的层数与参数量等模型建好后由 record_policy_encoder 补写
                prov.update({"encoder_kind": _percep_mem.E2E_ENCODER_KIND, "readout": mcfg.readout,
                             "table_kind": mm.provenance["table_kind"],
                             "raw9_source_sha256": mm.provenance["raw9_source_sha256"], "policy_encoder": None})
    (ckpt_root / "motion_provenance.json").write_text(_json.dumps(prov, ensure_ascii=False, indent=1, default=str) + "\n")

def record_realworld_source(config: _config.TrainConfig, data_config, num_samples: int):
    """真机训练的来源记录：写进存档目录和日志。"""
    from mme_vla_suite.training.realworld_view import norm_stats_sha256
    view = json.loads(pathlib.Path(data_config.realworld_view).read_text())
    record = {"view": view["name"], "view_path": str(data_config.realworld_view), "view_sha256": view["sha256"],
              "manifest_sha256": view["manifest_sha256"], "episodes": len(view["train_episodes"]),
              "samples": num_samples, "norm_stats_sha256": norm_stats_sha256(data_config.norm_stats),
              "batch_size": config.batch_size, "devices": jax.device_count(),
              "num_train_steps": config.num_train_steps, "seed": config.seed}
    (config.checkpoint_dir / "realworld_source.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    logging.info("REALWORLD_SOURCE %s", json.dumps(record, ensure_ascii=False))


def e2e_enabled(config) -> bool:
    """本次训练是否带 E2E 编码器。为假时下面几个函数都不调用，训练步的计算图和记录与没有它们时相同。"""
    mcfg = getattr(config.model.history_config, "motion", None)
    return bool(mcfg is not None and mcfg.get("enabled", False) and _percep_mem.is_e2e(mcfg))


def record_policy_encoder(config: _config.TrainConfig, params) -> None:
    """按实际建出的模型数编码器的层数和参数量，核全部可训练，补写进 motion_provenance.json。"""
    groups = _percep_mem.e2e_param_group_counts(params)
    if _percep_mem.e2e_param_group_counts(params.filter(config.trainable_filter)) != groups:
        raise ValueError("E2E 编码器有参数不在可训练集合里")
    path = config.checkpoint_dir / "motion_provenance.json"
    prov = json.loads(path.read_text())
    prov["policy_encoder"] = {"init": "random", "trainable": True, "layers": sum(g.startswith("blocks/") for g in groups),
                              "parameter_count": sum(groups.values()), "groups": groups, "spec_src": _percep_mem.E2E_SPEC_SRC}
    path.write_text(json.dumps(prov, ensure_ascii=False, indent=1, default=str) + "\n")
    logging.info("E2E_ENCODER layers=%d parameter_count=%d groups=%d", prov["policy_encoder"]["layers"],
                 prov["policy_encoder"]["parameter_count"], len(groups))


def _e2e_group_norms(state, prefix: str) -> dict:
    """编码器子树按组求范数：输入投影、每个块、末层归一化、输出投影（8 层时共 11 组）。"""
    tree = state["mem_encoder"][_percep_mem.E2E_ENCODER_ATTR]
    parts = {name: tree[name] for name in tree if name != "blocks"}
    parts.update({f"blocks/{name}": tree["blocks"][name] for name in tree["blocks"]})
    return {f"{prefix}/{name}": optax.global_norm(part) for name, part in parts.items()}


def fixed_actions(model_def, params, observation, mesh) -> np.ndarray:
    """固定推理噪声（种子 0）下的动作；训练末步和核对脚本用同一个函数、同样的输入和切分。"""
    with sharding.set_mesh(mesh):
        actions = jax.jit(lambda p, o: nnx.merge(model_def, p).sample_actions(jax.random.key(0), o))(params, observation)
    return np.asarray(jax.device_get(actions), np.float32)


def tree_digests(params) -> dict[str, str]:
    """逐叶 sha256（dtype、形状、字节）；键是用 / 连起来的参数路径。"""
    import hashlib
    pure = params.to_pure_dict() if hasattr(params, "to_pure_dict") else params
    out = {}
    for path, leaf in traverse_util.flatten_dict(pure).items():
        if leaf is not None:
            a = np.asarray(jax.device_get(leaf))
            out["/".join(map(str, path))] = f"{a.dtype}:{a.shape}:" + hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    return out


def record_saved_ema(train_state, observation, mesh, record_dir: pathlib.Path) -> None:
    """末步存档的对照：送进存档的 EMA 权重逐叶摘要，和用它在固定输入（末批观测）上算出的动作。"""
    record_dir.mkdir(parents=True, exist_ok=True)
    actions = fixed_actions(train_state.model_def, train_state.ema_params, observation, mesh)
    leaves = jax.tree_util.tree_flatten_with_path(observation)[0]
    arrays = {jax.tree_util.keystr(p): np.asarray(jax.device_get(v)) for p, v in leaves}
    # npz 存不了 bf16，按 uint16 存位模式
    np.savez(record_dir / "ema_input.npz", **{k: v.view(np.uint16) if v.dtype == jnp.bfloat16 else v for k, v in arrays.items()})
    np.save(record_dir / "ema_actions.npy", actions)
    (record_dir / "ema_digests.json").write_text(json.dumps(tree_digests(train_state.ema_params), indent=1) + "\n")
    print(f"EMA_RECORD dir={record_dir}", flush=True)


def _load_weights_and_validate(
    loader: _weight_loaders.WeightLoader, params_shape: at.Params
) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(
        expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True
    )

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {
            k: v
            for k, v in traverse_util.flatten_dict(loaded_params).items()
            if not isinstance(v, jax.ShapeDtypeStruct)
        }
    )


def params_split(params, trainable_filter):
    memory_filter = params.filter(trainable_filter).filter(
        nnx.All(nnx.Param, nnx_utils.PathRegex(".*mem.*"))
    )
    non_memory_filter = params.filter(trainable_filter).filter(
        nnx.All(nnx.Param, nnx.Not(nnx_utils.PathRegex(".*mem.*")))
    )
    return memory_filter, non_memory_filter


@at.typecheck
def init_train_state(
    config: _config.TrainConfig,
    init_rng: at.KeyArrayLike,
    mesh: jax.sharding.Mesh,
    *,
    resume: bool,
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(
        config.optimizer, config.lr_schedule, weight_decay_mask=None
    )

    def init(
        rng: at.KeyArrayLike, partial_params: at.Params | None = None
    ) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(
            params,
            config.freeze_filter,
            lambda p: p.replace(p.value.astype(jnp.bfloat16)),
        )

        logging.info(
            f"Total Model Size: {sum(x.size for x in jax.tree_util.tree_leaves(params)) / 1024 / 1024} MB"
        )
        logging.info(
            f"Trainable Model Size: {sum(x.size for x in jax.tree_util.tree_leaves(params.filter(config.trainable_filter))) / 1024 / 1024} MB"
        )

        memory_params, non_memory_params = params_split(params, config.trainable_filter)
        logging.info(
            f"Memory-related  Size: {sum(x.size for x in jax.tree_util.tree_leaves(memory_params))/1024/1024} MB"
        )
        logging.info(
            f"Non-Memory Size: {sum(x.size for x in jax.tree_util.tree_leaves(non_memory_params))/1024/1024} MB"
        )

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        # replace pi05_base with the checkpoint id
        ckpt_epath = config.checkpoint_dir / str(config.resum_ckpt_id) / "params"
        weight_loader = _weight_loaders.CheckpointWeightLoader(str(ckpt_epath))
        partial_params = _load_weights_and_validate(weight_loader, train_state_shape.params.to_pure_dict())
    else:
        partial_params = _load_weights_and_validate(
            config.weight_loader, train_state_shape.params.to_pure_dict()
        )
        
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[HistAugObservation, _model.Actions],
) -> tuple[
    training_utils.TrainState, dict[str, at.Array]
]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.HistoryPi0,
        rng: at.KeyArrayLike,
        observation: HistAugObservation,
        actions: _model.Actions,
    ):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        return jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    loss, grads = nnx.value_and_grad(
        loss_fn, argnums=diff_state
    )(model, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(
        state, step=state.step + 1, params=new_params, opt_state=new_opt_state
    )

    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new,
                state.ema_params,
                new_params,
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(
                nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")
            ),
            lambda _, x: x.value.ndim > 1,
        ),
    )

    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
        "llm_grad_norm": optax.global_norm(grads.PaliGemma.llm),
    }
    if config.model.use_history and hasattr(grads, "mem_encoder"):
        info["mem_enc_norm"] = optax.global_norm(grads.mem_encoder)
    if e2e_enabled(config):
        info.update(_e2e_group_norms(grads, "e2e_grad"))
        # 训练权重这一步实际变了多少（更新量小于 f32 分辨率时是 0，和梯度非零是两回事）
        info.update(_e2e_group_norms(jax.tree.map(jnp.subtract, new_params.filter(config.trainable_filter), params), "e2e_delta"))

    return new_state, info


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}")
    logging.info(f"TrainConfig: {config}")

    # ── fail-loud 护栏（早于权重加载与 JIT）─────────────────────────────
    # checkpoint 只存 EMA 权重、不存优化器状态，续跑会丢 AdamW 动量并把 warmup
    # 从头再爬一遍，故一律禁用两个开关（沿袭 prod_train_once.py 的护栏，v5.0 迁入）。
    if config.overwrite or config.resume:
        raise ValueError("本入口禁用 --overwrite / --resume：续跑语义有损"
                         "（checkpoint 只存 EMA，丢 AdamW 动量与 warmup 计数）")
    # HistoryPi0.__init__ 的 else 分支（# safe setting）会静默训出不含记忆分支的
    # 模型且全链路零告警，这是唯一的「静默」失败模式，必须 fail-loud。
    if not config.model.use_history:
        raise ValueError("正式训练必须启用 --model.use-history")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update(
        "jax_compilation_cache_dir",
        str(epath.Path(os.environ.get("MMEVLA_JAX_CACHE_DIR") or f"~/.cache/jax_{config.exp_name}").expanduser()),
    )

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    mesh_shape = {str(axis): int(size) for axis, size in mesh.shape.items()}
    print(f"TRAIN_MESH shape={tuple(mesh_shape.values())} devices={jax.device_count()} "
          f"fsdp_devices={config.fsdp_devices} batch_size={config.batch_size} num_workers={config.num_workers}", flush=True)
    if os.environ.get("TRAIN_RECORD_DIR"):
        runtime_path = pathlib.Path(os.environ["TRAIN_RECORD_DIR"]) / "runtime.json"
        runtime_path.parent.mkdir(parents=True, exist_ok=True)
        with runtime_path.open("x") as file:
            json.dump({"mesh": mesh_shape, "device_count": jax.device_count(),
                       "fsdp_devices": config.fsdp_devices, "batch_size": config.batch_size,
                       "num_workers": config.num_workers, "seed": config.seed,
                       "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                       "config_name": config.name, "exp_name": config.exp_name,
                       "devices": [str(d) for d in mesh.devices.flat]}, file, indent=2)
    data_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS)
    )
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)
    final_record_handle = None
    if os.environ.get("TRAIN_FINAL_RECORD_DIR"):
        import final_record
        final_record_handle = final_record.begin(config, wandb)
    # 两侧 enabled 同源（0901-motion-memory-plan.md 2.1 / 2.9）：只按 CLI 文件名解析一次，同一个 DictConfig 对象装入
    # model config 并直接传给 dataloader，禁止两侧再次按文件名重读（数据侧给了、模型侧不消费会让 n_keys 悄悄变而训练照跑）
    history_config_name = config.model.history_config
    resolved_history_config = get_history_config(history_config_name)
    init_history_config(config, resolved_history_config, framesamp_root=config.dataset_path)
    history_config = resolved_history_config
    if history_config is not None:
        config = dataclasses.replace(config, model=dataclasses.replace(config.model, history_config=resolved_history_config))
    
    if history_config:
        if history_config.streaming_obs_horizon == 16:
            assert config.model.action_horizon == 20, "action_horizon must be 20 when streaming_obs_horizon is 16"
        else:
            raise ValueError(f"Unsupported streaming_obs_horizon: {history_config.streaming_obs_horizon}")

    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    data_loader = _data_loader.create_data_loader(
        config.dataset_path,
        data_config,
        history_config=resolved_history_config,
        sharding=data_sharding,
        shuffle=True,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed,
        prefetch_factor=int(os.environ["TRAIN_PREFETCH_FACTOR"]) if os.environ.get("TRAIN_PREFETCH_FACTOR") else None,
    )
    if getattr(data_config, "realworld_view", None) is not None:
        record_realworld_source(config, data_config, data_loader._total_samples)
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(
        f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}"
    )

    # Log images from first batch to sanity check.
    images_to_log = [
        wandb.Image(
            np.concatenate(
                [np.array(img[i]) for img in batch[0].images.values()], axis=1
            )
        )
        for i in range(min(1, len(next(iter(batch[0].images.values())))))
    ]
    wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(
        config, init_rng, mesh, resume=resuming
    )
    jax.block_until_ready(train_state)
    logging.info(
        f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params.filter(nnx.All(nnx.Param)))}"
    )

    if e2e_enabled(config):
        record_policy_encoder(config, train_state.params)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start_step = int(train_state.step)

    if config.resum_ckpt_id is not None:
        start_step += config.resum_ckpt_id

    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    # 默认关闭；只记录主线程阶段与设备 trace，不将异步提交时间当成 GPU 计算时间。
    timing = None
    timing_steps = int(os.environ.get("TRAIN_TIMING_STEPS", "0"))
    if timing_steps < 0:
        raise ValueError("TRAIN_TIMING_STEPS 不能为负数")
    if timing_steps:
        from step_timing import StepTiming
        record_root = os.environ.get("TRAIN_RECORD_DIR")
        if not record_root:
            raise ValueError("开启计时必须同时指定 TRAIN_RECORD_DIR")
        timing = StepTiming(record_root, min(timing_steps, config.num_train_steps - start_step))

    infos = []
    try:
        for step in pbar:
            with timing.step(step, flush=lambda: jax.block_until_ready(train_state)) if timing else nullcontext():
                with timing.phase("train_dispatch") if timing else nullcontext():
                    with sharding.set_mesh(mesh):
                        train_state, info = ptrain_step(train_rng, train_state, batch)
                infos.append(info)
                if step % config.log_interval == 0:
                    with timing.phase("logging") if timing else nullcontext():
                        stacked_infos = common_utils.stack_forest(infos)
                        reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))

                        info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
                        pbar.write(f"Step {step}: {info_str}")
                        wandb.log(reduced_info, step=step)
                        infos = []

                with timing.phase("data_next") if timing else nullcontext():
                    batch = next(data_iter)

                if (
                    step % config.save_interval == 0 and step > start_step
                ) or step == config.num_train_steps - 1:
                    with timing.phase("checkpoint") if timing else nullcontext():
                        _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
                        if final_record_handle is not None and step == config.num_train_steps - 1:
                            final_record.finish(final_record_handle, train_state, infos, step)
                        if step == config.num_train_steps - 1 and os.environ.get("TRAIN_EMA_RECORD_DIR"):
                            record_saved_ema(train_state, batch[0], mesh, pathlib.Path(os.environ["TRAIN_EMA_RECORD_DIR"]))
    finally:
        if timing:
            timing.close()

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()
    if final_record_handle is not None:
        final_record.committed(final_record_handle)


# ── 可选 metrics 记录器（仅 __main__ 路径、设 TRAIN_RECORD_DIR 时装载）───────────
# 供集群收尾判读：util/analyze_gpu_util.py 以 metrics.jsonl 为唯一硬依赖，
# prod_train_once.py 删除后由本记录器自产（v5.0）。未设 TRAIN_RECORD_DIR 时零行为差异。
# 记录目录经环境变量传入、不走命令行——_config.cli()（tyro）会吃掉整个 sys.argv[1:]
# 且对未知参数直接报错退出。


class _MetricsProxy:
    """替换本模块全局名 `wandb` 的代理：log 先记录再转发，其余属性透传。

    ⚠ 不能直接 patch `wandb.log`：main 里的 `wandb.init(mode="disabled")` 会把
    wandb 模块级的 `log` 重新赋值成 run 的 stub，把 patch 盖掉（2026-08-24 实测）。
    行 schema 与 g0/bench_train_steps.py::_WandbProxy 逐字段相同。
    """

    def __init__(self, real_wandb, metrics_path: pathlib.Path):
        self._real = real_wandb
        self._metrics_path = metrics_path

    def log(self, data, step=None, **kwargs):
        # main 两处调用：step 0 的 camera_views（wandb.Image 列表，非标量，跳过）
        # 与每个 log_interval 的 reduced_info（全标量，逐键记录）
        row: dict = {"step": int(step) if step is not None else None,
                     "wall_time": time.time()}
        n_scalar = 0
        for k, v in data.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            row[k] = {"dec": fv, "hex": fv.hex()}
            n_scalar += 1
        if n_scalar:
            with self._metrics_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        return self._real.log(data, step=step, **kwargs)   # disabled 模式下是 no-op

    def __getattr__(self, name):
        return getattr(self._real, name)


def _install_metrics_recorder(record_dir: pathlib.Path) -> None:
    # ⚠ 不能用「目录非空即拒」做护栏：驱动 sbatch 会先 mkdir、写 env.json、起五路
    # 采样器之后才起训练——那时目录里已有 6 个文件（2026-08-28 job 59092143 实测被
    # 自己的护栏打死）。「该目录是否已被某次训练用过」的正确信号是 metrics.jsonl。
    record_dir.mkdir(parents=True, exist_ok=True)
    metrics = record_dir / "metrics.jsonl"
    if metrics.exists():
        raise FileExistsError(f"记录目录已有 metrics.jsonl（该目录已被某次训练用过），"
                              f"拒绝覆盖: {metrics}")
    globals()["wandb"] = _MetricsProxy(wandb, metrics)


def _finalize_record(record_dir: pathlib.Path, config: _config.TrainConfig) -> None:
    meta = {
        "argv": list(sys.argv),
        "entry": "scripts/training/train.py",
        "checkpoint_dir": str(config.checkpoint_dir),
        "num_train_steps": config.num_train_steps,
        "log_interval": config.log_interval,
        "save_interval": config.save_interval,
    }
    with (record_dir / "run_meta.json").open("w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    try:
        wandb.finish()
    except Exception as e:  # 收尾失败不掩盖训练本身的结果
        print(f"[train] wandb.finish() 失败（忽略）: {e}", flush=True)


if __name__ == "__main__":
    _record_dir = os.environ.get("TRAIN_RECORD_DIR")
    _cfg = _config.cli()
    if _record_dir:
        _install_metrics_recorder(pathlib.Path(_record_dir))
    try:
        main(_cfg)
    finally:
        if _record_dir:
            _finalize_record(pathlib.Path(_record_dir), _cfg)
