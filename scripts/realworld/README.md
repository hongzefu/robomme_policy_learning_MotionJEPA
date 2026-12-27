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
