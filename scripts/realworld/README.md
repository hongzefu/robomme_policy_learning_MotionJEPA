# scripts/realworld：真机数据链的接口与命令

## 1. 目录约定

一次建库的全部产物在一个数据根 `<ROOT>` 下（vail 试转 `/data/hongzefu/rw_v1_smoke/a1-4ep/`；全量在 Turbo `rw_v1/`）：

```
<ROOT>/
  h5/record_dataset_RW{条号:03d}.h5   每条一个，内部固定 episode_0
  demo9/RW{条号:03d}.npy              演示段第 0–8 帧两路图，u8[9,2,256,256,3]，第 2 维 0=相机 A、1=腕部
  convert/RW{条号:03d}.json           单条转换记录（该条最后写出，存在即转换完成）
  manifest.json                       建库清单（唯一）
  holdout.json                        留出名单
  view_orig.json  view_swap.json      两份训练视图
  shard0/  shard1/                    build_shard.py 的两片输出（合并后不再需要）
  source/                             两片合并后的样本库（features/ data/ meta/）
  framesamp/                          打包后的特征库（framesamp-8x8-v1，每帧 64 个 token）
  norm/realworld/norm_stats.json      归一化统计；同目录 norm_record.json 记样本数与摘要
  motion_wan/                         乙线产物，甲线脚本不读不写
```

## 2. H5 约定（乙线 Wan 抽取按此读）

- 文件名 `record_dataset_RW{条号:03d}.h5`，条号 = `meta.json` 的 `id`（0–199）。
- `wan_common.task_of_h5` 取到的任务名是 `RW{条号:03d}`，段键是 `RW{条号:03d}_ep0_demo`、`RW{条号:03d}_ep0_exec`。
- 演示段和执行段首尾相接成一条，`timestep_0 … timestep_{T-1}`；`[0, exec_start_idx)` 是演示段，`[exec_start_idx, T)` 是执行段。`raw_ep_idx` 恒为 0。
- 图像是 RGB、不压缩、连续存放，`wan_common.read_segment_frames(h5, 0, seg_start, seg_len)` 可直接读。

| 键（在 `episode_0/` 下） | 形状与类型 | 内容 |
|---|---|---|
| `setup/task_goal` | bytes `[1]` | 小写指令，只差 once、twice |
| `timestep_{t}/obs/front_rgb` | u8 `[256,256,3]` | 相机 A：裁中间 720×720 后缩到 256 |
| `timestep_{t}/obs/wrist_rgb` | u8 `[256,256,3]` | 腕部，处理相同 |
| `timestep_{t}/obs/joint_state` | f32 `[7]` | 当前这一步下发的关节指令 `q_des[t]`（弧度） |
| `timestep_{t}/obs/gripper_state` | f32 `[1]` | 上一步的夹爪宽度指令；每段第 0 步取 80 |
| `timestep_{t}/action/joint_action` | f32 `[8]` | `q_des[t]` 接 `width_cmd[t]`（80、48、0） |
| `timestep_{t}/info/is_video_demo` | bool | 演示段为真 |
| `timestep_{t}/info/is_completed`、`is_subgoal_boundary` | bool | 占位，恒为假 |
| `timestep_{t}/info/{simple,grounded}_subgoal{,_online}` | bytes | 占位，空串 |

## 3. 建库清单 `manifest.json`

格式与 `scripts/dataset/scan_manifest.py` 相同，`load_manifest` 可直接读；`sha256` 覆盖下列全部字段。换目录后路径由命令行参数或环境变量改指，不改清单内容。

- 顶层：`version`、`raw_dir`（h5 目录）、`canonical_order`、`num_shards`（2）、`totals`、`shard_load_timesteps`、`episodes`、`sha256`；真机另加 `dataset_kind`，恒为 `"realworld"`。
- `episodes[]` 原有字段：`global_episode_idx`、`h5_file`、`raw_ep_idx`（0）、`num_timesteps`、`exec_start_idx`、`exec_samples`、`exec_sample_offset`、`total_sample_offset`、`shard_idx`。
- `episodes[]` 真机字段：`rw_id`（条号）、`rec_group`（`g01`–`g10`）、`source_dir`（如 `g01/ep_000`）、`light_group`、`target`（1–4）、`count`（1、2）、`has_miss`（含空抓）、`holdout`（是否留出）。
- 按条号升序编 `global_episode_idx`。全量时它等于条号；小规模试转时不等，两者不可混用。
- `shard_idx` 是 SigLIP 抽取的分片（按帧数装箱）。Wan 抽取按 `global_episode_idx` 的奇偶另分两片，不用这个字段。

## 4. 训练视图 `view_{orig,swap}.json`

- 顶层：`version`、`name`（`orig`、`swap`）、`manifest_sha256`、`train_episodes`、`holdout_episodes`（都是 `global_episode_idx`）、`rows`、`sha256`。
- `rows` 按列存，四列等长：`sample_id`（原始样本号 = `source/data/{sample_id}.pkl`）、`episode`（`global_episode_idx`）、`exec_step`（执行段内帧号，从 0 起）、`swap_from`（换图来源的演示段帧号，不换为 -1）。
- 整条帧号 = `exec_start_idx + exec_step`。motion 窗口始终用 `episode` 和整条帧号查，与 `swap_from` 无关。
- 演示段的替换图从视图文件同目录的 `demo9/` 读。

## 5. 命令

下面用 `$RAW` 表示 `collect200/`，`$ROOT` 表示数据根，`$PY` 表示主环境的 python（`PYTHONPATH` 指到本检出的 `src`，`OPENPI_DATA_HOME` 指到权重根下的 `models/`）。都在代码检出根目录跑。

建库（`--scale` 取 `1`、`4`、`all`；同一次建库从抽特征到打包之间不要换提交，收尾核对会比对两片的提交号）：

```
$PY scripts/realworld/data_jia.py inventory --raw-root $RAW --scale 4
$PY scripts/realworld/data_jia.py convert   --raw-root $RAW --root $ROOT --scale 4 --shard-idx 0 --num-shards 2 --workers 3   # 片 1 同理；续跑加 --resume
$PY scripts/realworld/data_jia.py manifest  --raw-root $RAW --root $ROOT --scale 4
$PY scripts/dataset/build_shard.py --manifest $ROOT/manifest.json --raw_dir $ROOT/h5 --out $ROOT/shard0 --shard_idx 0 --num_shards 2 --require_empty_output   # 片 1 同理；续跑把末项换成 --resume
$PY scripts/realworld/data_jia.py merge     --root $ROOT
$PY scripts/dataset/finalize_checks.py check --manifest $ROOT/manifest.json --out $ROOT/source --raw_dir $ROOT/h5 --spot_check 256
$PY scripts/dataset/pack_framesamp_store.py pack   --layout framesamp-8x8-v1 --source $ROOT/source --manifest $ROOT/manifest.json --out $ROOT/framesamp --procs 8
$PY scripts/dataset/pack_framesamp_store.py verify --store $ROOT/framesamp --procs 8 --resume
$PY scripts/realworld/data_jia.py norm      --root $ROOT
```

集群作业里用 `bash scripts/realworld/build_gl.sh <阶段> <片号> <提交号>`，阶段见脚本开头。

核对（每条打印一行判定，不过则非零退出）：

```
$PY scripts/realworld/check_jia.py raw       --root $ROOT --raw-root $RAW                 # RAW_ALIGNMENT
$PY scripts/realworld/check_jia.py holdout   --root $ROOT --raw-root $RAW --schedule-dir <本仓库>/docs/collect/schedule200j   # HOLDOUT
$PY scripts/realworld/check_jia.py views     --root $ROOT --byte-samples 512              # VIEW_DIFF
$PY scripts/realworld/check_jia.py store     --root $ROOT                                 # STORE_VERIFY
$PY scripts/realworld/check_jia.py norm      --root $ROOT --raw-root $RAW                 # NORM
$PY scripts/realworld/check_jia.py src2batch --root $ROOT --raw-root $RAW                 # SRC2BATCH
$PY scripts/realworld/check_leak.py          --root $ROOT                                 # LEAK_RECHECK，全量才有判定；试跑加 --dry-run --perm 19
```

训练：

```
$PY scripts/realworld/train_jia.py --tier first-batch --data-root $ROOT --view swap --devices 8 --batch-size 128 --num-workers 2   # READ_BATCH
$PY scripts/realworld/train_jia.py --tier smoke  --data-root $ROOT --view swap --run-name <名> --ckpt-root <存档根> --record-dir <记录目录> \
    --devices 2 --batch-size 8 --steps 200 --save-interval 100 --log-interval 1 --num-workers 2 --mem-fraction 0.95
$PY scripts/realworld/train_jia.py --tier formal --data-root $ROOT --view orig --run-name rw-jia-orig-b128-30k --ckpt-root <存档根> \
    --devices 4 --batch-size 128 --steps 30001 --warmup 5000 --save-interval 5000 --num-workers 8 --mem-fraction 0.95
```

存档落在 `<存档根>/<配置名>/<运行名>/<步号>/`；同目录 `realworld_source.json` 记视图、样本数、统计摘要。

短测之后和新旧链路：

```
$PY scripts/realworld/check_jia.py smoke  --root $ROOT --ckpt <存档目录>/199 --record-dir <记录目录> --base-params $OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base/params   # SMOKE200_JIA
$PY scripts/realworld/check_jia.py online --root $ROOT --raw-root $RAW --ckpt <存档目录>/199                          # ONLINE_OFFLINE_JIA
PYTHONPATH=<代码目录>/src $PY scripts/realworld/check_jia.py sim-batches --code-root <代码目录> --sim-store <仿真库>/framesamp \
    --norm-assets <含 robomme/norm_stats.json 的目录> --history perceptual-framesamp-modul.yaml --out <新旧各一份>.json
$PY scripts/realworld/check_jia.py regress --batches 旧.json 新.json --bench <旧记录目录> <新记录目录>              # REGRESS_JIA；不给 --bench 只判轻量那一半
```

`--bench` 的两份 5 步记录由 `scripts/training/g0/bench_train_steps.py` 产出：旧代码用 `BENCH_SOURCE_ROOT` 指到旧检出，两次都设 `XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"`。

## 6. 启动脚本 `run.sh`

只把 `run.sh` 复制到控制目录 `<CTRL>`（Turbo `train_logs/rw-A-both/`、Delta `delta_jobs/rw-A-both/`），从那里起；环境脚本取自代码检出。

```
bash <CTRL>/run.sh <gl|delta> first-batch <orig|swap|yi> <提交号>        # READ_BATCH：批 128、2 个 worker
bash <CTRL>/run.sh <gl|delta> smoke       <swap|yi>      <提交号>        # PAIR_SMOKE：2 卡、总批 8；默认读 4 条小库 rw_v1_4ep/，用 RW_DATA 改
bash <CTRL>/run.sh gl         formal      <orig|swap|yi> <提交号> [-r2]  # HEAD_SMOKE 过了接正式段
bash <CTRL>/run.sh                                                       # Delta 作业脚本这样调用：按顺序清单逐段跑正式档
```

控制目录里的文件：

- `sequence.txt`：顺序清单，每行 `训练键 [-r2]`，`#` 开头的行不算。`swap` 必须排在 `yi` 前面。
- `READY.orig`、`READY.swap`、`READY.yi`：各段的就绪标记，内容是这一段的提交号（一行）。正式档都要有；命令行给的提交号须和它一字不差。没有后缀的 `READY` 归 Delta 的 `queue_train.sbatch` 看，最后放。
- `logs/<时间-作业号>/`：每个子进程一份日志；`records/<运行名>/`：逐步指标。

决策都打印成 `DECISION …` 行。退出码：0 全部完成，1 有一段失败、没就绪或被跳过，2 参数或清单不合规，3 单段调用时没就绪。

## 7. 乙线命令

抽取在 Wan 环境里跑（`$WANPY` 是它的 python，另需 `HF_HOME` 指到权重根下的 `cache/hf`、`HF_HUB_OFFLINE=1`、一张卡）；其余在主环境。集群作业里用 `build_gl.sh` 的 `wan`、`wanpack` 两个阶段。

```
$WANPY scripts/realworld/extract_wan.py --manifest $ROOT/manifest.json --h5-root $ROOT/h5 --out $ROOT/motion_wan/shard0 --shard-idx 0   # 片 1 同理；测速加 --max-episodes 2；残片挪走后整片重抽
$PY scripts/realworld/pack_wan.py --manifest $ROOT/manifest.json --latents $ROOT/motion_wan/shard0 $ROOT/motion_wan/shard1 --out $ROOT/motion_wan/store   # PACK_WAN
$PY scripts/realworld/check_yi.py table --manifest $ROOT/manifest.json --latents $ROOT/motion_wan/shard0 $ROOT/motion_wan/shard1 --table $ROOT/motion_wan/store --framesamp $ROOT/framesamp   # WAN_TABLE
$PY scripts/realworld/check_yi.py views --root $ROOT --table $ROOT/motion_wan/store                                                  # MOTION_SOURCE
```

训练和甲共用入口，只换配置名；motion 表默认取 `$ROOT/motion_wan/store`，`MMEVLA_MOTION_STORE` 可改指。worker 和预取按主机内存给：

```
$PY scripts/realworld/train_jia.py --tier first-batch --config rw_yi_swap_e2e8 --data-root $ROOT --view swap --devices 2 --batch-size 8 --num-workers 2 --prefetch 1
$PY scripts/realworld/train_jia.py --tier smoke --config rw_yi_swap_e2e8 --data-root $ROOT --view swap --run-name <名> --ckpt-root <存档根> --record-dir <记录目录> \
    --devices 2 --batch-size 8 --steps 200 --warmup 20 --save-interval 100 --log-interval 1 --num-workers 2 --prefetch 1 --mem-fraction 0.95
$PY scripts/realworld/check_yi.py smoke  --ckpt <存档目录>/199 --record-dir <记录目录>                                    # SMOKE200_YI，可见卡数要和训练时相同
$PY scripts/realworld/check_yi.py online --root $ROOT --table $ROOT/motion_wan/store --ckpt <存档目录>/199               # ONLINE_OFFLINE_YI，Wan 编码进程的卡由 MMEVLA_MOTION_ONLINE_GPU 指定，权重根由 MMEVLA_V1_STORE 指定
```

在线使用时，演示段必须整段在第一批送给策略：演示窗按「演示段已全部到货」编码。
内存碎片多的机器上（vail 实测过）numpy 的大页会让每次新分配 47 MB 花 1–3 秒，跑乙的核对和训练前设 `NUMPY_MADVISE_HUGEPAGE=0`。
