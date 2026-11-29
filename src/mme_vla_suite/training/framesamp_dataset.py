"""FrameSampDataset：packed 特征库上的装配层（v2 计划 B.3）。

（本文件注释中的「旧路径」均指已删除的 legacy 数据链 RoboMMEDataset +
散 npy + MemoryBuffer——commitV4.1 删除，见 git 历史；对齐结论在删除前逐字核对固化。）

共享装配路径，支持成对的 context/2048 与 modulation/1024 配置：
① 清单查表得 (g, step)（O(1) 数组，含 exec_start_idx 换算，不读目录）；
② pickle.load 源库 data/{idx}.pkl（与旧路径同源同字节）＋ pkl 内身份互校
   （不符显式 raise——行号错位的最后一道闸，禁 assert，R6）；
③ even_sampling_indices 复用同一函数（R4），选帧逐位不变；
④ FrameSampStore gather：常驻 fd 游程合并 pread + 进程内小表——0 open、0 线程池、
   0 pickle；
⑤ _pad 预分配、填充区清零，交付 dtype 逐键与旧路径一致（image bf16 / pos f32 /
   stt f32）；
⑥ 拼装与 _normalize_state 与旧路径逐字同式（norm stats q01/q99 为 f64，输出恒 f64）。

spawn 生命周期契约（B.2）：__init__（主进程）只做读 meta + fail-loud 静态校验
（fast 档）+ 清单派生查表数组，不打开任何 part fd、不建任何 mmap；__getstate__
剔除 store 句柄；每进程首次 __getitem__ 懒构造 FrameSampStore 并记 owner pid，
pid 失配先显式 close() 旧句柄再重建；close() + atexit 兜底。
"""

from __future__ import annotations

import atexit
import logging
import os
import pathlib
import pickle

import numpy as np
from omegaconf import DictConfig

from openpi.training import config as _config
from openpi.training.data_loader import Dataset

from mme_vla_suite.datastore import (
    FrameSampStore,
    StoreMeta,
    build_exec_lookup,
    load_manifest,
    run_fast_checks,
    run_full_checks,
)
from mme_vla_suite.datastore import motion_store as ms
from mme_vla_suite.shared import wan_raw9 as wr
from mme_vla_suite.models.representation import percep_mem as _pm
from mme_vla_suite.shared.sampling import MEM_ORDER_SENTINEL, even_sampling_indices, memory_order, pad_times

logger = logging.getLogger(__name__)

# 与旧 RoboMMEDataset.__getitem__（commitV4.1 已删，见 git 历史）尾部补空键列表逐字一致（recur_* / subgoal 等
# 下游 transforms 会索引的键）
_NONE_KEYS = (
    "static_image_emb",
    "static_pos_emb",
    "static_state_emb",
    "static_mask",
    "prompt",
    # motion memory 四键（0901-motion-memory-plan.md 2.6；关闭态恒 None，与 compute_norm_stats._NONE_KEYS 同 commit 同步）
    "motion_emb",
    "motion_pos",
    "motion_mask",
    "mem_order",
)


class FrameSampDataset(Dataset):
    def __init__(
        self,
        dataset_path: str,
        data_config: _config.DataConfig,
        history_config: DictConfig | None,
        action_horizon: int,
        *,
        source_root: str | None = None,
        manifest_path: str | None = None,
        verify_level: str = "fast",
        motion_root: str | None = None,
    ):
        # ―― 形制断言即文档（G13 成对白名单，拒绝 expert 与错配；显式 raise 不用 assert）――
        hc = history_config

        def _req(cond: bool, msg: str) -> None:
            if not cond:
                raise ValueError(f"FrameSampDataset 形制断言失败: {msg}")

        _req(hc is not None, "history_config 不能为 None")
        _req(hc.representation_type == "perceptual",
             f"representation_type={hc.representation_type!r} != 'perceptual'")
        _req(hc.perceptual_memory.type == "frame_sampling",
             f"perceptual_memory.type={hc.perceptual_memory.type!r} != 'frame_sampling'")
        _req((str(hc.integration_type), int(hc.memory_token_dim)) in {("context", 2048), ("modulation", 1024)},
             f"(integration_type, memory_token_dim)=({hc.integration_type!r}, {hc.memory_token_dim}) "
             f"不在支持的 (context,2048)/(modulation,1024) 档位中")
        _req((int(hc.budget), int(hc.token_per_image), int(hc.num_views)) in {(512, 16, 1), (512, 64, 1), (1024, 16, 1),
                                                                                 (2048, 16, 1), (4096, 16, 1)},
             f"(budget,token_per_image,num_views)=({hc.budget},{hc.token_per_image},"
             f"{hc.num_views}) 不在支持的 (512,16,1)/(512,64,1)/(1024,16,1)/(2048,16,1)/(4096,16,1) 档位中")
        _req(int(hc.memory_feature.img.input_dim) == 2048,
             f"memory_feature.img.input_dim={hc.memory_feature.img.input_dim} != 2048")
        _req(int(hc.memory_feature.pos.input_dim) == 768,
             f"memory_feature.pos.input_dim={hc.memory_feature.pos.input_dim} != 768")
        _req(hc.use_state_emb is False, f"use_state_emb={hc.use_state_emb!r} 必须为 False")

        # ── motion memory（0901-motion-memory-plan.md 2.1 / 2.6）：关闭态只判 enabled、不判子键（旧 yaml 缺整节照跑）──
        mcfg = getattr(hc, "motion", None)
        self._motion_enabled = bool(mcfg is not None and mcfg.get("enabled", False))
        # wan_raw9 分支（计划 1112 §3.2）：每窗 9 个 token、行形状 (9,16,32,32)、步长由表 meta 给出；
        # 旧两 kind（未写 encoder_kind / wan_fixedpool768）走下面原语句，逐字不变
        self._motion_raw9 = bool(self._motion_enabled and mcfg.get("encoder_kind", None) == wr.RAW9_ENCODER_KIND)
        # E2E 分支（1117 计划一节 framesamp_dataset 行）：判定排在 768 分支之前——e2e YAML 也是 dim 768 / stride 16，
        # 不先分出来会静默通过 768 分支校验并按 768 表取数
        self._motion_e2e = bool(self._motion_enabled and _pm.is_e2e(mcfg))
        if self._motion_e2e:
            _req(int(mcfg.dim) == ms.MOTION_ROW_SHAPE[0], f"motion.dim={mcfg.dim} != {ms.MOTION_ROW_SHAPE[0]}（wan_e2e encoder 输出维）")
            _req(int(mcfg.get("raw_dim", -1)) == _pm.E2E_RAW_DIM, f"motion.raw_dim={mcfg.get('raw_dim')} != {_pm.E2E_RAW_DIM}（wan_e2e）")
            _req(int(mcfg.get("latents_per_window", -1)) == _pm.E2E_LATENTS_PER_WINDOW,
                 f"motion.latents_per_window={mcfg.get('latents_per_window')} != {_pm.E2E_LATENTS_PER_WINDOW}（wan_e2e）")
            _req(mcfg.get("tokens_per_window", None) is None, "wan_e2e 不得写 motion.tokens_per_window（槽数 = budget）")
        if self._motion_raw9:
            _req(int(mcfg.dim) == wr.RAW9_TOKEN_DIM, f"motion.dim={mcfg.dim} != {wr.RAW9_TOKEN_DIM}（wan_raw9）")
            _req(int(mcfg.get("tokens_per_window", 1)) == wr.RAW9_TOKENS_PER_WINDOW,
                 f"motion.tokens_per_window={mcfg.get('tokens_per_window', 1)} != {wr.RAW9_TOKENS_PER_WINDOW}（wan_raw9）")
        if self._motion_enabled and not self._motion_raw9 and not self._motion_e2e:
            _req(int(mcfg.dim) == ms.MOTION_ROW_SHAPE[0], f"motion.dim={mcfg.dim} != {ms.MOTION_ROW_SHAPE[0]}")
        if self._motion_enabled:
            _req(int(mcfg.budget) >= 16 and int(mcfg.budget) % 16 == 0,
                 f"motion.budget={mcfg.budget} 必须为至少 16 的 16 倍数")
            _req(int(mcfg.pos_dim) == int(hc.memory_feature.pos.input_dim) // 3,
                 f"motion.pos_dim={mcfg.pos_dim} != pos.input_dim // 3 = {int(hc.memory_feature.pos.input_dim) // 3}")
            _req(int(mcfg.stride) >= 1, f"motion.stride={mcfg.stride} < 1")
            if not (self._motion_raw9 or self._motion_e2e):   # raw9 / e2e 的步长闸在 MotionMeta.load 之后对表 meta 比
                _req(int(mcfg.stride) == ms.GRID_STRIDE, f"motion.stride={mcfg.stride} != motion store GRID_STRIDE {ms.GRID_STRIDE}")
            _req(int(mcfg.window_frames) == ms.WINDOW_FRAMES, f"motion.window_frames={mcfg.window_frames} != {ms.WINDOW_FRAMES}")
            _req(str(mcfg.window_direction) == ms.WINDOW_DIRECTION, f"motion.window_direction={mcfg.window_direction!r}")
            _req(str(mcfg.grid_origin) == ms.GRID_ORIGIN, f"motion.grid_origin={mcfg.grid_origin!r}")
            _req(int(mcfg.frame_size) == ms.FRAME_SIZE, f"motion.frame_size={mcfg.frame_size} != {ms.FRAME_SIZE}")
            _req(motion_root is not None, "motion.enabled=true 但未给 motion_root")

        if verify_level not in ("fast", "full"):
            raise ValueError(f"verify_level 非法: {verify_level!r}（∈ fast|full）")

        # ―― 主进程静态校验（fast 档；不开任何 fd/mmap，B.2）――
        self._root = pathlib.Path(dataset_path)
        self._meta = StoreMeta.load(self._root)
        _req(self._meta.spec.tokens_per_frame == int(hc.token_per_image) * int(hc.num_views),
             f"配置 token_per_image={hc.token_per_image} 与库布局 {self._meta.spec.layout} 不符")
        self._manifest_path = str(manifest_path or self._meta.manifest_path)
        self._source_root = str(source_root or self._meta.source_dataset_root)
        run_fast_checks(self._meta, manifest_path=self._manifest_path,
                        source_root=self._source_root)
        if verify_level == "full":
            # full 档只允许独立 preflight 场景（禁性能 allocation，B.2）；worker 侧恒 fast
            run_full_checks(self._meta)

        # ―― 清单派生查表数组（唯一身份来源，R6）――
        manifest = load_manifest(self._manifest_path)
        num_eps = len(self._meta.subset_episodes) \
            if self._meta.manifest_scope == "subset" else None
        self._epis_of, self._step_of, self._row_base = \
            build_exec_lookup(manifest, num_episodes=num_eps)
        if len(self._epis_of) != self._meta.num_exec_samples:
            raise ValueError(
                f"清单派生样本数 {len(self._epis_of)} != meta.num_exec_samples "
                f"{self._meta.num_exec_samples}")

        self.action_horizon = action_horizon
        self.state_norm_stats = data_config.norm_stats["state"]
        self.use_quantiles = data_config.use_quantile_norm
        self._max_frames = int(hc.budget) // (int(hc.token_per_image) * int(hc.num_views))
        self._tokens_per_frame = int(hc.token_per_image) * int(hc.num_views)

        self._store: FrameSampStore | None = None
        self._atexit_registered = False

        # ── motion store（主进程只读 meta 与静态校验；整表 np.fromfile 在 worker 内懒构造）──
        self._mstore = None
        self._motion_root = None
        self._motion_meta = None
        self._motion_entries = None
        if self._motion_enabled:
            self._motion_root = pathlib.Path(motion_root)
            self._motion_meta = ms.MotionMeta.load(self._motion_root)
            if self._motion_raw9 or self._motion_e2e:
                # 步长与行形状以表 meta 为准（S1：LayoutSpec.grid_stride / row_shape），与 yaml 互校
                got_spec = self._motion_meta.spec
                _req(int(mcfg.stride) == int(got_spec.grid_stride),
                     f"motion.stride={mcfg.stride} != motion 表 grid_stride {got_spec.grid_stride}")
                _req(tuple(got_spec.row_shape) == wr.RAW9_INPUT_SHAPE,
                     f"motion 表 row_shape={tuple(got_spec.row_shape)} != {wr.RAW9_INPUT_SHAPE}（wan_raw9）")
            has_min, has_pad = "demo_min_real_frames" in mcfg, "demo_tail_pad" in mcfg
            _req(has_min == has_pad, "demo_min_real_frames 与 demo_tail_pad 必须同时提供或同时缺省")
            got_min = mcfg.get("demo_min_real_frames", 33)
            got_pad = mcfg.get("demo_tail_pad", "none")
            want = self._motion_meta.spec
            _req(type(got_min) is int and (got_min, got_pad) == (want.demo_min_real, want.demo_tail_pad),
                 f"motion demo 契约 {(got_min, got_pad)} 与表 {(want.demo_min_real, want.demo_tail_pad)} 不符")
            ms.run_fast_checks(self._motion_meta, manifest_path=self._manifest_path)
            # 双 store 同源硬闸：同一份清单 + 逐 episode 身份互校（R23）
            ms.check_same_source(self._meta.manifest_sha256, self._motion_meta, manifest)
            if num_eps is not None:
                raise ValueError("motion memory 不支持 subset 迷你库（motion_index 覆盖全清单）")
            self._motion_entries = self._motion_meta.entries
            self._motion_budget = int(mcfg.budget)                      # 窗数（C-B 契约）
            self._motion_pos_dim = int(mcfg.pos_dim)
            self._motion_tokens = wr.motion_token_budget(mcfg)          # token 数 T = budget × tokens_per_window
            self._motion_dim = int(mcfg.dim)
            if self._motion_e2e:
                # L1 预分配与 getitem_into 用：(budget·9, 16384)，dtype 随表（bf16；R9：数据集内不做 dtype 转换）。
                # _motion_tokens / _motion_dim 仍为 160 / 768，用于槽数、pos 与 mask
                self._motion_lpw = int(mcfg.latents_per_window)
                self._motion_raw_dim = int(mcfg.raw_dim)
                self.raw9_motion_shape = (self._motion_budget * self._motion_lpw, self._motion_raw_dim)
                self.raw9_motion_dtype = self._motion_meta.spec.np_dtype           # 布局 dtype（S2：bf16）
            if self._motion_raw9:
                # S5-L1：TransformedDataset.__getitems__ 据此在共享内存里整批预分配 motion_emb、逐样本 getitem_into 直接填
                self.raw9_motion_shape = (self._motion_tokens, self._motion_dim)
            # 零截断契约的预检：每 episode 的最大合法起点数 ≤ 预算，超过即报 episode 身份（禁止静默裁剪）
            for e in self._motion_entries:
                mx = ms.max_visible_count(e)
                if mx > self._motion_budget:
                    raise ValueError(
                        f"episode g={e.g} ({e.h5_file}#{e.raw_ep_idx}) 最大合法起点数 {mx} > motion.budget "
                        f"{self._motion_budget}——零截断契约要求按全集重新定标，不做最近 N 裁剪")

    # ―― spawn 生命周期（B.2）――
    def __getstate__(self):
        d = dict(self.__dict__)
        d["_store"] = None              # 不携带任何 fd/小表进 spawn worker
        d["_mstore"] = None             # motion 整表同样不跨进程携带
        d["_atexit_registered"] = False
        return d

    def _ensure_motion_store(self):
        pid = os.getpid()
        s = self._mstore
        if s is not None and s.owner_pid == pid:
            return s
        if s is not None:
            s.close()
            self._mstore = None
        s = ms.MotionStore(self._motion_root, meta=self._motion_meta, manifest_path=self._manifest_path)
        self._mstore = s
        if not self._atexit_registered:
            atexit.register(self.close)
            self._atexit_registered = True
        return s

    def _ensure_store(self) -> FrameSampStore:
        pid = os.getpid()
        s = self._store
        if s is not None and s.owner_pid == pid:
            return s                    # 同 pid 复用（含 w0 重复建 loader 场景）
        if s is not None:
            s.close()                   # pid 失配：先显式关旧句柄再替换引用（B.2 ①）
            self._store = None
        s = FrameSampStore(self._root, meta=self._meta,
                           manifest_path=self._manifest_path,
                           source_root=self._source_root)
        self._store = s
        if not self._atexit_registered:
            atexit.register(self.close)  # 兜底（B.2 ②）
            self._atexit_registered = True
        return s

    def close(self) -> None:
        s = self._store
        self._store = None
        if s is not None:
            s.close()
        m = self._mstore
        self._mstore = None
        if m is not None:
            m.close()

    def __len__(self) -> int:
        return len(self._epis_of)

    # ―― 装配（与旧路径逐字对齐处已注明）――
    def _normalize_state(self, state):
        # 与旧 RoboMMEDataset._normalize_state（commitV4.1 已删）逐字同式（q01/q99 为 f64，输出恒 f64）
        if self.use_quantiles:
            return (state - self.state_norm_stats.q01) / (
                self.state_norm_stats.q99 - self.state_norm_stats.q01 + 1e-6) * 2.0 - 1.0
        else:
            return (state - self.state_norm_stats.mean) / (self.state_norm_stats.std + 1e-6)

    def _pad(self, img, pos, stt, n: int):
        """单一实现（B.3）：按最终形状一次性预分配，填充区清零，全程零 concatenate。

        交付 dtype 与旧路径 right_padding_token_emb 逐键一致（image bf16 / pos f32 /
        stt f32——填充零的 bf16/f32 位型同为全零字节）；n = 实际帧数，目标长度
        _max_frames 由配置的总预算与每帧 token 数推导。
        """
        m = self._max_frames
        if n > m:
            raise ValueError(f"实际帧数 {n} > 目标长度 {m}（even_sampling 契约被破坏）")
        out_img = np.empty((m,) + img.shape[1:], dtype=img.dtype)
        out_pos = np.empty((m,) + pos.shape[1:], dtype=pos.dtype)
        out_stt = np.empty((m,) + stt.shape[1:], dtype=stt.dtype)
        out_img[:n] = img
        out_pos[:n] = pos
        out_stt[:n] = stt
        out_img[n:] = 0
        out_pos[n:] = 0
        out_stt[n:] = 0
        mask = np.zeros(m, dtype=np.bool_)
        mask[:n] = True
        return out_img, out_pos, out_stt, mask

    def _pad_motion(self, emb, pos, frames, k: int):
        """运动路右填充（另写、不复用 _pad：目标长度是 motion.budget、签名是 emb/pos 两键并附带每行全域时刻）。

        只负责 padding、绝不裁剪：k > 预算即 raise（__init__ 已按 index 预检，此处是防御性 overflow 闸）。
        返回 (emb (B,768) f32, pos (B,256) f32, mask (B,) bool, times (B,) int64 padding 记哨兵)。
        """
        B = self._motion_budget
        if k > B:
            raise ValueError(f"合法 motion 起点数 {k} > motion.budget {B}（零截断契约被破坏）")
        out_emb = np.zeros((B,) + emb.shape[1:], dtype=np.float32)
        out_pos = np.zeros((B,) + pos.shape[1:], dtype=np.float32)
        out_emb[:k] = emb
        out_pos[:k] = pos
        mask = np.zeros(B, dtype=np.bool_)
        mask[:k] = True
        times = pad_times(frames, B)
        return out_emb, out_pos, mask, times

    def _pad_motion_meta(self, pos, frames, k: int):
        """运动路右填充的不含 emb 部分（与 ``_pad_motion`` 同一规则：k > 预算即 raise；pos f32 零填充、mask、哨兵时刻）。"""
        B = self._motion_budget
        if k > B:
            raise ValueError(f"合法 motion 起点数 {k} > motion.budget {B}（零截断契约被破坏）")
        out_pos = np.zeros((B,) + pos.shape[1:], dtype=np.float32)
        out_pos[:k] = pos
        mask = np.zeros(B, dtype=np.bool_)
        mask[:k] = True
        times = pad_times(frames, B)
        return out_pos, mask, times

    def _fill_motion_e2e(self, entry, step: int, mstore, store, frames_arr: np.ndarray, out_emb=None):
        """wan_e2e 运动路（1117 计划一节 framesamp_dataset 行）。

        可见窗、pos 起始帧、mask、排序与 768 路径同式（visible_motion_rows、pos 取窗起点帧第 0 行前 pos_dim 维、
        memory_order），但不经 ``_pad_motion``（它固定 float32）：k 个可见窗的表行 (k,9,16,32,32) 由 ``mstore.rows_into``
        按布局 dtype（bf16）原样写进 (budget·9, 16384) 的前 k·9 行，尾部显式清零——数据集内不做任何 dtype 转换（R9）。
        返回 (motion_emb (budget·9,16384) 表 dtype, motion_pos (budget,pos_dim) f32, motion_mask (budget,) bool,
        mem_order (512+budget,) int32)。``out_emb`` 给定时直接写进它（L1 预分配槽位），并以它交付。
        """
        rows_m, f_m = ms.visible_motion_rows(entry, step)
        k = int(len(rows_m))
        if k > self._motion_budget:     # 零截断契约按窗计（__init__ 已按全量 index 预检）
            raise ValueError(
                f"g={entry.g} t={step} 合法 motion 窗数 {k} > motion.budget {self._motion_budget}（零截断契约被破坏）")
        shape = tuple(self.raw9_motion_shape)
        dt = self.raw9_motion_dtype
        n = k * self._motion_lpw
        if out_emb is None:
            out_emb = np.zeros(shape, dtype=dt)
        else:
            if (out_emb.shape != shape or out_emb.dtype != dt
                    or not out_emb.flags["C_CONTIGUOUS"] or not out_emb.flags["WRITEABLE"]):
                raise ValueError(f"out_emb 须为 C 连续可写 {shape} {dt}，得到 "
                                 f"{out_emb.shape} {out_emb.dtype} flags={out_emb.flags}")
            out_emb[n:] = 0                              # 尾部 padding 显式清零（不依赖缓冲初值）
        if k:
            mstore.rows_into(rows_m, out_emb[:n].reshape((k,) + tuple(_pm.E2E_RAW_ROW_SHAPE)))
            mpos = np.ascontiguousarray(store.pos_rows(f_m)[:, 0, : self._motion_pos_dim])
        else:
            mpos = np.zeros((0, self._motion_pos_dim), np.float32)
        mpos, mmask, mtimes = self._pad_motion_meta(mpos, f_m, k)
        ftimes = pad_times(frames_arr, self._max_frames)
        return out_emb, mpos, mmask, memory_order(ftimes, self._tokens_per_frame, mtimes)

    def _fill_motion_raw9(self, entry, step: int, mstore, store, frames_arr: np.ndarray, out_emb=None):
        """wan_raw9 运动路（计划 1112 §3.2、§1.0 C-B / C-τ；L0 预分配实现）。

        k 个可见窗 → 表行 (k,9,16,32,32) 由 ``mstore.rows_into`` 直接写进预分配的 (T,16384) 数组前 k·9 行
        （不经 ``rows()`` 副本与 concat）；每 token 时刻 τ_j = min(f+4j, last_real)，demo 窗 last_real = es−1、
        exec 窗 last_real = f+32；pos 取帧路 pos 表 τ 行第 0 行前 pos_dim 维；右填充到 T；mem_order 按 (τ, 类型) 交错。
        返回 (motion_emb (T,16384) f32, motion_pos (T,pos_dim) f32, motion_mask (T,) bool, mem_order (512+T,) int32)。

        S5-L1：给 ``out_emb``（调用方预分配的 (T,16384) f32、C 连续、可写槽位，例如整批共享内存缓冲的第 i 行）时
        motion_emb 直接写进它（前 k·9 行由 rows_into 写表行、其余行显式写 0），不再另分配 47 MB 数组；
        字节与 out_emb=None 时的 np.zeros + rows_into 逐位相同。
        """
        rows_m, f_m = ms.visible_motion_rows(entry, step)
        k = int(len(rows_m))
        if k > self._motion_budget:     # 零截断契约按窗计（__init__ 已按全量 index 预检，此处是防御性 overflow 闸）
            raise ValueError(
                f"g={entry.g} t={step} 合法 motion 窗数 {k} > motion.budget {self._motion_budget}（零截断契约被破坏）")
        tpw = wr.RAW9_TOKENS_PER_WINDOW
        T = self._motion_tokens
        n = k * tpw
        if out_emb is None:
            out_emb = np.zeros((T, self._motion_dim), dtype=np.float32)
        else:
            if (out_emb.shape != (T, self._motion_dim) or out_emb.dtype != np.float32
                    or not out_emb.flags["C_CONTIGUOUS"] or not out_emb.flags["WRITEABLE"]):
                raise ValueError(f"out_emb 须为 C 连续可写 {(T, self._motion_dim)} float32，得到 "
                                 f"{out_emb.shape} {out_emb.dtype} flags={out_emb.flags}")
            out_emb[n:] = 0                              # 尾部 padding 显式清零（不依赖缓冲初值）
        out_pos = np.zeros((T, self._motion_pos_dim), dtype=np.float32)
        mask = np.zeros(T, dtype=np.bool_)
        if k:
            # out_emb[:n] 是 C 连续前缀，reshape 得到视图，rows_into 原地写入
            mstore.rows_into(rows_m, out_emb[:n].reshape((k,) + tuple(wr.RAW9_INPUT_SHAPE)))
            es = int(entry.exec_start_idx)
            tau = np.concatenate([
                wr.token_times(int(f), es - 1 if int(f) < es else int(f) + ms.WINDOW_FRAMES - 1) for f in f_m
            ]).astype(np.int64)
            out_pos[:n] = store.pos_rows(tau)[:, 0, : self._motion_pos_dim]
            mask[:n] = True
        else:
            tau = np.zeros((0,), dtype=np.int64)
        mtimes = pad_times(tau, T)
        ftimes = pad_times(frames_arr, self._max_frames)
        return out_emb, out_pos, mask, memory_order(ftimes, self._tokens_per_frame, mtimes)

    def __getitem__(self, idx):
        return self._getitem(idx, None)

    def getitem_into(self, idx, motion_emb_out: np.ndarray):
        """S5-L1：同 ``__getitem__``，但 raw9 的 motion_emb 直接写进调用方给的 (T,16384) f32 槽位并以它交付。"""
        if not (self._motion_raw9 or self._motion_e2e):
            raise ValueError("getitem_into 只用于 wan_raw9 / wan_e2e 配置")
        return self._getitem(idx, motion_emb_out)

    def _getitem(self, idx, motion_emb_out):
        idx = int(idx)
        if not 0 <= idx < len(self._epis_of):
            raise IndexError(f"样本 idx 越界: {idx} ∉ [0, {len(self._epis_of)})")
        store = self._ensure_store()
        g = int(self._epis_of[idx])
        step = int(self._step_of[idx])

        with open(os.path.join(self._source_root, "data", f"{idx}.pkl"), "rb") as f:
            data = pickle.load(f)
        pkl_g = int(data["epis_idx"].item())
        pkl_step = int(data["step_idx"].item())
        if pkl_g != g or pkl_step != step:
            # 行号错位的最后一道闸；显式 raise（PYTHONOPTIMIZE=1 会剥离 assert，R6）
            raise RuntimeError(
                f"身份互校失败: data/{idx}.pkl 记 (epis={pkl_g}, step={pkl_step}) != "
                f"清单推导 ({g}, {step})——行号错位或清单/源库不配套")

        data["actions"] = data["actions"][: self.action_horizon]   # 与旧路径逐字相同
        data.pop("simple_subgoal_online")
        data.pop("grounded_subgoal_online")

        frames = even_sampling_indices(step, self._max_frames)     # 同一函数 import（R4）
        frames_arr = np.asarray(frames, dtype=np.int64)
        rows = self._row_base[g] + frames_arr
        img = store.read_image_rows(rows)          # (n,tokens_per_frame,2048) bf16
        pos = store.pos_rows(frames_arr)           # (n,tokens_per_frame,768) f32
        stt = store.state_rows(rows)               # (n,8) f32
        n = len(frames)
        img, pos, stt, mask = self._pad(img, pos, stt, n)

        # 与旧路径 _prepare_frame_sampling 的 reshape/repeat 逐字对齐：
        # (max_frames,tokens_per_frame,2048)→(512,2048)，C-order 保留原始字节。
        data["static_image_emb"] = img.reshape(-1, img.shape[-1])
        data["static_pos_emb"] = pos.reshape(-1, pos.shape[-1])
        data["static_state_emb"] = self._normalize_state(
            np.repeat(stt, self._tokens_per_frame, axis=0))
        data["static_mask"] = np.repeat(mask, self._tokens_per_frame)

        if self._motion_raw9:
            # wan_raw9：k 窗 → (k·9,16384)，τ 逐 token，右填充到 budget·9（_fill_motion_raw9）
            mstore = self._ensure_motion_store()
            (data["motion_emb"], data["motion_pos"], data["motion_mask"],
             data["mem_order"]) = self._fill_motion_raw9(self._motion_entries[g], step, mstore, store, frames_arr,
                                                        out_emb=motion_emb_out)
        elif self._motion_e2e:
            # wan_e2e：k 窗 → (k·9,16384) bf16 原字节，右填充到 budget·9；pos/mask/mem_order 按 160 槽（_fill_motion_e2e）
            mstore = self._ensure_motion_store()
            (data["motion_emb"], data["motion_pos"], data["motion_mask"],
             data["mem_order"]) = self._fill_motion_e2e(self._motion_entries[g], step, mstore, store, frames_arr,
                                                       out_emb=motion_emb_out)
        elif self._motion_enabled:
            # ①′ 起点集合（段内绝对网格、前视 33 帧、尾端 ≤ 当前帧；三侧同式 visible_motion_rows）
            entry = self._motion_entries[g]
            rows_m, f_m = ms.visible_motion_rows(entry, step)
            k = int(len(rows_m))
            if k > self._motion_budget:
                raise ValueError(
                    f"样本 idx={idx} (g={g}, t={step}) 合法 motion 起点数 {k} > motion.budget {self._motion_budget}")
            mstore = self._ensure_motion_store()
            # ②′ 查表：motion 行 (k,768) f32；起点帧 pos 行第 0 行前 pos_dim 维（时间码，纯切片）
            memb = mstore.rows(rows_m) if k else np.zeros((0, ms.MOTION_ROW_SHAPE[0]), np.float32)
            mpos = (np.ascontiguousarray(store.pos_rows(f_m)[:, 0, : self._motion_pos_dim])
                    if k else np.zeros((0, self._motion_pos_dim), np.float32))
            # ③′ 右填充 + ④′ 两路按 (全域时刻, 类型) 交错
            memb, mpos, mmask, mtimes = self._pad_motion(memb, mpos, f_m, k)
            ftimes = pad_times(frames_arr, self._max_frames)
            data["motion_emb"] = memb
            data["motion_pos"] = mpos
            data["motion_mask"] = mmask
            data["mem_order"] = memory_order(ftimes, self._tokens_per_frame, mtimes)

        for key in _NONE_KEYS:                     # 与旧路径尾部补空键逐字一致
            if key not in data:
                data[key] = None
        return data
