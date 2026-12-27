from collections.abc import Iterator, Sequence
import atexit
import ctypes
import errno
import logging
import multiprocessing
import os
import queue
import sys
import threading
import typing
import weakref
from typing import Literal, Protocol, SupportsIndex, TypeVar
import time

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms
import time

T_co = TypeVar("T_co", covariant=True)


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class PreallocMotionDataset(Dataset):
    """E2E 专用的批取数外壳（移植自旁支 11d84600）：整批 motion_emb（批 128 时约 6 GB）先在共享内存里一次分配，
    逐样本 ``getitem_into`` 把表行直接写进第 j 行，省掉逐样本分配、整批 stack 和送进队列时的三遍拷贝；字节不变。
    返回 (其余键的逐样本列表, motion_emb 整批 tensor)，由 ``_collate_prealloc`` 拼成批。"""

    def __init__(self, transformed: TransformedDataset):
        self._transformed = transformed

    def __len__(self) -> int:
        return len(self._transformed)

    def __getitem__(self, index):
        return self._transformed[index]

    def __getitems__(self, indices):                     # torch 的批取数钩子
        source, transform = self._transformed._dataset, self._transformed._transform
        tensor, buf = _shared_empty((len(indices), *source.motion_emb_shape), source.motion_emb_dtype)
        items = []
        for j, i in enumerate(indices):
            item = transform(source.getitem_into(i, buf[j]))
            if not np.shares_memory(item["motion_emb"], buf[j]):
                raise RuntimeError("transforms 换掉了预分配的 motion_emb")
            item["motion_emb"] = None
            items.append(item)
        return items, tensor


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
) -> Dataset:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)
    
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
    
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
    )

    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    return dataset


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        filter_dict_path=data_config.filter_dict_path,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    dataset = create_torch_dataset(data_config, action_horizon, model_config)
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
        prefetch_factor: int | None = None,
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
            prefetch_factor: Batches prefetched per worker; None keeps the torch default.
        """
        # 只有 E2E 数据集带 motion_emb_shape；其余数据集下面每一项都和原来相同
        self._prealloc = hasattr(getattr(dataset, "_dataset", None), "motion_emb_shape")
        if self._prealloc:
            dataset = PreallocMotionDataset(dataset)
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
            sampler=sampler,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_prealloc if self._prealloc else _collate_fn_shm,
            worker_init_fn=_worker_init_prealloc if self._prealloc else _worker_init_fn,
            drop_last=True,
            generator=generator,
            **({} if prefetch_factor is None or num_workers == 0 else {"prefetch_factor": prefetch_factor}),
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        if self._prealloc:
            background = _BackgroundBatches(self)
            try:
                yield from background
            finally:
                background.close()
            return
        num_items = 0
        while True:
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                    batch = _from_shared_torch(batch)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)


_END = object()
_JOIN_TIMEOUT_S = 60.0


class _BackgroundBatches:
    """E2E 的批迭代器（移植自旁支 11d84600）：取批和预建页表放后台线程，主线程只做送显卡；用完的主机批交给释放线程。

    批的顺序与字节和同步取批相同。``close()`` 先等取批线程收完手上这一批，再关底层 torch 迭代器：
    反过来（旁支的次序）时 torch 已把 worker 标成不可用，取批线程会在 next 里一直空等。耗尽、异常、生成器关闭和进程退出都走它。
    """

    def __init__(self, loader: "TorchDataLoader"):
        self._loader = loader
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._torch_iter = None
        self._closed = False
        self._releaser = _Releaser()
        self._thread = threading.Thread(target=self._run, name="motion-prefetch", daemon=True)
        self._thread.start()
        ref = weakref.ref(self)                              # 弱引用，不延长迭代器寿命
        self._atexit = lambda: (it := ref()) is not None and it.close()
        atexit.register(self._atexit)

    def _put(self, x) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(x, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self):
        loader, num_items = self._loader, 0
        try:
            while not self._stop.is_set():
                self._torch_iter = iter(loader._data_loader)
                while not self._stop.is_set():
                    if loader._num_batches is not None and num_items >= loader._num_batches:
                        self._put(_END)
                        return
                    try:
                        batch = next(self._torch_iter)
                    except StopIteration:
                        break                                # 一轮取完，重开
                    batch = _from_shared_torch(batch)
                    num_items += 1
                    _madvise(batch["motion_emb"], _MADV_POPULATE_READ)
                    if not self._put(batch):
                        return
                    del batch
        except BaseException as e:  # noqa: BLE001  交给主线程抛出
            self._put(e)

    def __iter__(self):
        return self

    def __next__(self):
        x = self._q.get()
        if x is _END:
            raise StopIteration
        if isinstance(x, BaseException):
            raise x
        sharding = self._loader._sharding
        if sharding is not None:
            out = jax.tree.map(lambda a: jax.make_array_from_process_local_data(sharding, a), x)
        else:
            out = jax.tree.map(torch.as_tensor, x)
        self._releaser.hand_over(x)
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._thread.join(_JOIN_TIMEOUT_S)
        it = self._torch_iter
        if it is not None and hasattr(it, "_shutdown_workers"):
            it._shutdown_workers()
            if self._loader._data_loader._iterator is it:    # persistent_workers：下次重建，不复用已关的迭代器
                self._loader._data_loader._iterator = None
        self._releaser.close()
        atexit.unregister(self._atexit)


class _Releaser:
    """释放线程：收到第 N 批时才丢掉第 N−1 批的引用，把约 6 GB 共享内存的归还挪出主线程。

    队列容量必须为 1：旁支用无界队列时，释放稍慢于取批，待释放的批就一直堆积，训到约 7,560 步撑满 /dev/shm。
    """

    def __init__(self):
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._t = threading.Thread(target=self._run, name="motion-release", daemon=True)
        self._t.start()

    def _run(self):
        held = None
        while held is not _END:
            nxt = self._q.get()
            held = nxt                                       # 上一批在这里释放
            del nxt

    def hand_over(self, batch) -> None:
        self._q.put(batch)

    def close(self) -> None:
        self._q.put(_END)
        self._t.join(_JOIN_TIMEOUT_S)


_MADV_POPULATE_READ, _MADV_POPULATE_WRITE = 22, 23           # Linux 5.14 起


def _madvise(a: np.ndarray, advice: int) -> None:
    """对数组所在页整段预建页表，只为省缺页时间，不改字节；内核不认识这个参数（EINVAL）就跳过，按需缺页照样正确。"""
    page = os.sysconf("SC_PAGE_SIZE")
    addr = a.__array_interface__["data"][0]
    start = addr - addr % page
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(addr + a.nbytes - start), advice) != 0:
        err = ctypes.get_errno()
        if err != errno.EINVAL:
            raise OSError(err, f"madvise({advice}) 失败: {os.strerror(err)}")


def _shared_empty(shape, dtype) -> tuple[torch.Tensor, np.ndarray]:
    """在共享内存里直接分配 bf16 数组，返回 (torch tensor, 同一内存的 numpy 视图)；送进队列时不再拷贝。"""
    if dtype != ml_dtypes.bfloat16:
        raise ValueError(f"只支持 bfloat16，得到 {dtype}")
    n = int(np.prod(shape, dtype=np.int64))
    storage = torch.UntypedStorage._new_shared(n * 2)
    t = torch.empty((0,), dtype=torch.uint16).set_(storage, 0, tuple(shape))
    view = t.numpy()
    _madvise(view, _MADV_POPULATE_WRITE)
    return t.view(torch.bfloat16), view.view(ml_dtypes.bfloat16)


def _collate_prealloc(fetched):
    items, motion_emb = fetched
    batch = _collate_fn_shm(items)
    batch["motion_emb"] = motion_emb
    return batch


def _worker_init_prealloc(worker_id: int) -> None:
    _worker_init_fn(worker_id)
    # worker 正常收尾后，解释器退出时的 C 层静态析构会 SIGABRT（旁支实测）；此时已无待交付数据，刷完输出直接退出
    atexit.register(_worker_exit_now)


def _worker_exit_now() -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _to_shared_torch(batch):
    """worker 侧转为零拷贝 tensor 视图，让 DataLoader 队列通过共享内存传递。

    numpy 的 bf16 先按 uint16 查看，再还原 torch bf16；全程保持位模式。
    """
    def convert(x):
        if x is None:
            return None
        x = np.asarray(x)
        if x.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(x.view(np.uint16)).view(torch.bfloat16)
        return torch.from_numpy(x)

    return jax.tree.map(convert, batch, is_leaf=lambda x: x is None)


def _from_shared_torch(batch):
    """主进程还原共享内存上的 numpy 视图，bf16 反向查看且不改字节。"""
    def convert(t):
        if t is None:
            return None
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return t.numpy()

    return jax.tree.map(convert, batch, is_leaf=lambda x: x is None)


def _collate_fn_shm(items):
    return _to_shared_torch(_collate_fn(items))


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]
