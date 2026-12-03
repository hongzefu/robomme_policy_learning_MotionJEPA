# 1202 计划：4task MotionMEM modulation 补 2 个训练 seed（50k，三评估 seed）

- 状态：**planned，等开工令**。分支 `v21-4task-mmmod-trainseed-50k`（基于 commitV20.8Beta `3048da09`），本文件位于分支根目录。
- 来源：MacBook 论文会话（RSS 2027 Stage 1 稿件）转来的补训方案，经用户在本会话认可后起草（美东 12-01 22:00 前后）。
- 截稿：美东 **12-05 06:59**。
- 只交结果，不做显著性判读。

---

# 第一部分（给人看）

## 1. 目的

RSS 稿 Table I 每一行只训练过一次，表里的 ± 来自同一 checkpoint 的三个评估 seed（7/0/42）。本计划给 4task、modulation 注入的 MotionMEM（预算 512+160）补训 2 次，凑成 3 个训练 seed，用来回应「每行只训一次」的质疑。context 那行和所有基线都不补。

## 2. 前提核实（a–d）

### a. Table I 那行对应的训练

| 项 | 实测 | 出处 |
|---|---|---|
| Table I 行 | MotionMEM 512+160 modulation，行键 `mm-mod` | v18 `docs/training-doc/t1s-3seed-1120/final.md` |
| run_name | **`v2-1600ep-m8x8-modul-motion-b128-80k`** | ckpt 桶 README；`launch.actual.json` |
| 起跑 commit | **`2f10473161b760f16d9240d3c2959ff326cde66b`**（commitV10.2Beta），clean | `launch.actual.json` `train_head` |
| 结论提交 | `5a66e4e0`（commitV10.2） | git log |
| 训练配置名 | **`mme_vla_suite_b128_80k`**（`src/mme_vla_suite/training/config.py`） | 同上 |
| history config | `perceptual-framesamp-modul-8frame-8x8-motion.yaml`，resolved sha256 `9650f225…d73110` | 桶根 `history_config.resolved.sha256` |
| 关键超参 | b128，8 卡 FSDP8，workers 16，AdamW clip 1.0，EMA 0.999，warmup 5k，peak_lr = decay_lr = 5e-5（warmup 后恒定），save 每 5000 步；初始权重 `pi05_base` | config.py 第 576–611 行 |
| 第一次的 seed | **42**（配置缺省值，未覆盖） | 结论提交 body「seed42」；train_argv 无 `--seed` |
| seed 键名 | `TrainConfig.seed: int = 42`（config.py 第 387 行），CLI 写作 `--seed N` | 2f104731 |
| seed 落点 | `scripts/training/train.py:365` `rng = jax.random.key(config.seed)`，拆成 `train_rng`（每步 `fold_in(step)`，用于训练噪声）和 `init_rng`（新参数初始化）；`train.py:422` 数据加载器 `seed=config.seed`（决定 batch 组成与顺序） | 2f104731 |
| 原训练长度 | 训满 80k（79999 为末份），Table I 评估取 **step 50000** | t1s 评估日志 `ckpt=…/50000` |
| 数据 | 4task 1600ep 库 `v1-store/datasets/4task-v2-1600ep-604f16da`：framesamp-8x8 store_meta `f7677e69…`；motion 表 `03fb46e1…`、index `d68696a0…`、store_meta `d3a51801…`；norm `856c75ea…` | 12-01 美东 22:1x 本机逐项 sha256 复算，与原训练 `motion_provenance.json` **全部一致** |
| motion encoder | 训练时读预计算 motion 表（由 `wan-full1600-filter2-b176x4-72ep-a/checkpoint_epoch_72.pt#encoder` 编码），表 sha 一致即 encoder 权重一致；评估时 sidecar 在线用同一份 encoder | check_checkpoint 登记 `motion_source_run` |
| 原始启动参数 | `train.py mme_vla_suite_b128_80k --exp-name <run> --assets-base-dir v1-store/train-assets --data.assets.assets-dir …/4task-v2-1600ep-604f16da --data.assets.asset-id robomme --checkpoint-base-dir v1-store/train-runs --dataset-path …/framesamp-8x8 --model.history-config perceptual-framesamp-modul-8frame-8x8-motion.yaml` | `launch.actual.json` `train_argv` |

**与稿件数值不一致，需论文会话确认**：本仓留档的三 seed 是 378/387/375 → **54.91 ± 0.90**（seed 7 为 GreatLakes 评，seed 0/42 为本机 v18 栈）。稿件写的是 54.3 ± 0.9。本计划只交新数，不改旧数，请论文会话核对 54.3 的出处。

### b. 实测步时与预计完成时间

- 原训练全程墙钟 77,850 s / 80,000 步，合 **0.973 s/步**（含初始化、一次 3 分钟 trace 导出和存盘）；稳态窗口 step 100–299 为 **0.987 s/步**。本计划不开 trace。
- 每次 50k 训练估 **约 13.6 h**（50,001 步 × 0.973 s 加约 5 min 初始化）。参考估计 14–15.5 h 偏保守。
- 带 motion 的 692 局评估实测（Table I 那批，v18 栈）：同卡配对两次约 **3 h 28 min**（E2E、Wan-1 两对），单跑一次约 **1 h 56 min**（`t1s-mm-mod-s42-r3`）。比参考估计的「三对约 3.5 h」多得多，因为 motion sidecar 让每局更慢；不带 motion 的 4×4 一对是 70 分钟。
- 按用户指定的顺序（见 §3），总时长约 **38.9 h**：闸门 0.5 h → 训练 1 13.6 h → 评估 1 次 2.1 h → 训练 2 13.6 h → 评估 1 次 2.1 h → 2 对 7.0 h。

| 起跑时刻 T0（美东） | 训练 1 完 | 训练 1 的 seed 7 完 | 训练 2 完 | 训练 2 的 seed 7 完 | 训练 1 三 seed 齐 | 全部完成 |
|---|---|---|---|---|---|---|
| 12-02 00:00 | 12-02 14:06 | 12-02 16:12 | 12-03 05:48 | 12-03 07:54 | 12-03 11:24 | **12-03 14:54** |
| 12-02 09:00 | 12-02 23:06 | 12-03 01:12 | 12-03 14:48 | 12-03 16:54 | 12-03 20:24 | **12-03 23:54** |

- 截稿前能全部做完的最晚 T0 约为 **12-03 16:00 美东**。按上表，在 12-02 白天起跑的余量约 30 h。

### c. 机器现状

美东 12-01 22:07 实查：8×A100 显存全部 0 MiB、利用率 0%。没有本项目的 tmux 会话、训练或评估在跑（tmux 里只有用户 9–10 月的旧交互会话）。上一个任务 `4t-fs4x4-cd-50k` 已经 closed，也没有排队的任务。`/scratch` 剩余 1.1 TB，两次训练的 ckpt 共约 238 GB，放得下。**拿到开工令即可起跑。**

### d. 训练结束自动触发评估的链路能否复用

- 可以复用骨架：`scripts/training/chain_4task_fs4x4.sh`（1127/1128 两轮已跑通的「训练 → G5 → 评估对 → 汇总」状态机，步骤幂等，状态落 `v1-store/jobs/<名>/`）。评估调用沿用 Table I 那批的 `v1-store/jobs/t1s-1120/t1s-lib.sh` 的 `mm-mod` 口径。
- 需要新写或改动的只有：
  1. 训练 runner：原始 argv，加 `--seed`、`--num-train-steps 50001`，换新 exp-name；
  2. `check_checkpoint.py` 增加两条 run 登记；
  3. 按 §3 顺序编排的新链脚本；
  4. 汇总脚本：按 Table I 列出逐任务逐难度。
- 评估代码：从 Table I 评估时的 v18 主检出 `7e9b144f` 到当前 Beta `3048da09`，`scripts/evaluation`、`third_party` 没有改动；`src` 只多了 4 份 4×4 yaml 和 framesamp 白名单 5 行，都不在本模型路径上。所以评估在 `3048da09` + 两条登记上进行，口径等同 Table I 的 v18 栈。
- **发现的阻塞项**：motion sidecar 共用的 `v1-store/venvs/wan` 现在装的 MotionJEPA 是 `ee719fb`，而 `scripts/dataset/wan/pyproject.toml` 钉的是 `2a484ad`。这正是 Table I 那批第一次评估 `EVAL692=FAIL reason=infra`（encoder state_dict 结构不符）的原因，当时同步到 `2a484ad` 后重跑才通过。评估前必须按锁文件重新同步（闸门 G3）。

## 3. 方案

1. **训练代码**：在主检出 `git checkout --detach 2f104731`（原起跑提交，clean）后训练，用 `uv run --no-sync` 和现有 `.venv`。`uv.lock` 与 `pyproject.toml` 在 `2f104731` 与 `3048da09` 之间没有差异，环境不变。这样除训练 seed 外，代码与第一次逐字节相同。全部完成后主检出切回 `3048da09`。
2. **只换 seed**：两次分别用 `--seed 2026` 和 `--seed 100`（D1，用户 12-01 美东指定「seed用2026 100」）。
3. **训练长度**：`--num-train-steps 50001`，最后一份 ckpt 正好是 50000，与 Table I 评估位置相同，不多训一步。学习率调度由配置里的 `decay_steps=80000` 决定，与 `num_train_steps` 无关（train.py 只把它用在循环范围和末步保存上）；而且 peak 等于 decay，warmup 后恒为 5e-5。所以前 50k 步的训练语义与原 80k run 的前 50k 步相同。
4. **run_name**（全新，不覆盖原 run）：`v2-1600ep-m8x8-modul-motion-b128-50k-ts2026`、`v2-1600ep-m8x8-modul-motion-b128-50k-ts100`。产物落 `v1-store/train-runs/mme_vla_suite_b128_80k/<run>/{5000,…,50000}`，10 份 ckpt 本地全留。
5. **串行、各 8 卡**：两次训练串行，各用 8 卡 FSDP8、b128，与第一次相同。
6. **顺序（用户 12-01 美东 22:2x 指定）**：
   1. 训练 1（ts2026）
   2. ts2026 用 seed 7 单跑一次评估
   3. 训练 2（ts100）
   4. ts100 用 seed 7 单跑一次评估
   5. 第 1 对：ts2026 的 seed 0 与 seed 42 同卡配对
   6. 第 2 对：ts100 的 seed 0 与 seed 42 同卡配对
7. **评估口径**：4task 测试集 692 局，每局最多 2000 步；`POLICY=perceptual-framesamp-modul-8frame-8x8-motion`、`POLICY_CONFIG=mme_vla_suite_b128_80k`；`EXPECT_MOTION_STATS=1`、`MMEVLA_MOTION_OVERFLOW=resample`、`EXPECT_DEMO_INJECT=1`、`CHUNK_EPISODES=20`；9 局预标 error 计入分母；本机 demo 前缀库 `binfill-3b4de03a0b46`。单跑用 16 片，与 `t1s-mm-mod-s42-r3` 相同；配对时每次 16 片、每卡 2 片、`EVAL_GPU_CAP=4`、第二次 `EVAL_SHARD_BASE=16`，与 Table I 那批相同。
8. **上传**：每次训练只把 step 50000 上传到新公开桶（D3）。HF 公开存储上次已撞过 403 配额，全量 20 份约 238 GB 大概率再撞；只传 50000 约需 24 GB。其余 ckpt 本地全留，以后再决定是否补传。
9. **兜底**：时间只够一次时，照样交回那一次的完整结果；按顺序，ts2026 的三个 seed 在「第 1 对」结束时就齐了。

## 4. 待用户裁决（括号内为默认）

| 编号 | 事项 | 默认 |
|---|---|---|
| D1 | 两个新训练 seed 的取值 | **已定：2026 和 100**（用户原话「seed用2026 100」） |
| D2 | 训练代码用哪个版本 | **原起跑提交 `2f104731`**；备选是当前 Beta `3048da09`，它在训练路径上多了 6 个文件、约 1300 行（e2e/Wan/4×4 分支） |
| D3 | ckpt 上传范围 | **每次只传 step 50000**；备选全量 10 份，可能撞配额 |
| D4 | 两次单跑评估用哪个评估 seed | **7**（Table I 第一列） |

## 5. 风险与已知差异（只标注，不归因）

- 原 run 的 seed 7 在 GreatLakes 评，新 run 的三个 seed 全在本机评。原 run 的 seed 0/42 与新 run 是同一本机栈。
- 新 run 训满 50001 步就停，原 run 训满 80k 后取 50000。学习率逐步相同，训练状态的唯一差别来自 seed。
- 原 run 前 300 步开了计时 trace（第 300 步停顿 3 分钟），新 run 不开。这不影响数值。
- `venvs/wan` 是多个工作共用的环境，G3 同步会改动它。同步前确认没有其他进程在用。

---

# 第二部分（技术细节，供 agent 追踪）

## 1. 闸门（开工令后依次执行）

| 闸门 | 内容 | 判定行 |
|---|---|---|
| G0 | 主检出 `git status` 干净，切到 `2f104731`；8 卡显存为 0；两个目标 run 目录不存在；`/scratch` 剩余空间 ≥ 400 G | `MMTS_G0=PASS` |
| G1 | 静态 sha 复核：framesamp store_meta、motion 表/index/store_meta、norm、resolved yaml（`9650f225…`，由 2f104731 解析） | `MMTS_G1=PASS` |
| G1′ | **P-LINEAGE**：比对 encoder `wan-full1600-filter2-b176x4-72ep-a` 训练源 H5 的 sha256 集合与 VLA 库 `meta/input_manifest.json` 的 sha256 集合，两者须完全相等。比对写法照抄 `scripts/training/run_4task_e2eenc_50k.sh` 的 G0。两次 run 用同一个库，另须输出同库判定。FAIL 即停，不得 WAIVE | `DATA_LINEAGE=PASS … mismatches=0`，`PAIRED_RUNS_SAME_LIB=PASS` |
| G2 | **等价性冒烟**：在 2f104731 上用 `--seed 42 --num-train-steps 2` 起一次（exp-name `mmts-eq42`，用后删），把 step 0 的 loss 和 grad_norm 与原训练 `records/metrics.full.jsonl` 对比：原值 loss hex `0x1.6bb5180000000p-4`（0.0887957513），grad_norm hex `0x1.1d1abc0000000p+0`。逐位一致，或相对差 ≤ 1e-5 才算通过（GPU 归约可能有非确定性）。用来确认环境与数据没有漂移。之后再用 `--seed 2026` 起 2 步，确认 step 0 loss 与 seed 42 不同，即 seed 生效。 | `MMTS_EQ=PASS rel=<数>`，`MMTS_SEED_EFFECT=PASS` |
| G3 | `venvs/wan` 按 `scripts/dataset/wan/uv.lock` 用 `uv sync --frozen` 同步到 MotionJEPA `2a484ad`，同步后读回 `direct_url.json` 的 commit。纯 CPU 操作，与训练并行执行 | `WAN_PIN=PASS commit=2a484ad…` |
| G5 | 每次训练结束后对新 ckpt 50000 跑 `check_checkpoint.py`（resolved sha、norm、motion 预算 160、`motion_source_run`、65 叶参数树），再跑一次评估加载冒烟 | `MMTS_G5=PASS run=<run>` |

G2 失败就停下报告，不起正式训练。

## 2. 代码改动（子代理分配）

| 编号 | 职责 | 模型 | 写集 | 交付 |
|---|---|---|---|---|
| S1 | 训练 runner `scripts/training/run_mmmod_ts_50k.sh --seed N [--eq-smoke] [--dry-run]`：cd 到主检出，断言 HEAD 为 `2f104731` 且 clean，执行 G0/G1，用原 argv 加 `--seed N --num-train-steps 50001 --exp-name …` 起训练；结束时核 10 份 ckpt 与 loss 有限，输出 `MMTS_TRAIN=PASS`。`--eq-smoke` 执行 G2。另含测试。 | opus，worktree | 新文件 | 提交 `sub/S1: …` |
| S2 | `check_checkpoint.py` 增加两条登记（字段照抄 `robomme-vla-modul-motion-80k-v1`，steps 为 5000…50000）；新链 `scripts/training/chain_mmmod_ts.sh`（按 §3.6 顺序，状态目录 `v1-store/jobs/mmts-1202`，评估在 worktree `/scratch/hongze/worktrees/mmts-ev` 下用 `PYTHONPATH` 指向该 worktree 的 src）；汇总 `scripts/evaluation/mmts_3seed_summary.py`；另含测试 | opus，worktree | 上列文件 | 提交 `sub/S2: …` |
| R | 合入前审查与合入后审查 | sonnet | 只读 | `PRE_MERGE_REVIEW` / `POST_MERGE_REVIEW` |

S1 与 S2 并发。各自合入 v21（`--no-ff`），合入前后各审查一次，然后推送。

## 3. 起跑与监控

- 链：tmux `mmts-chain`，日志 `v1-store/logs/mmts-chain.log`；训练日志 `v1-store/logs/<run>.log`；评估日志 `v1-store/logs/mmts-<ts>-s<seed>.log`。
- 每份日志各挂一个 Monitor，过滤词：`FAIL|拒绝|失败|错误|找不到|Traceback|out of memory|RESOURCE_EXHAUSTED|EXIT_CODE=|PASS|EVAL692=`。
- CronCreate 每小时巡检一次（避开 :00/:30），跑只读脚本 `v1-store/jobs/mmts-1202/health.sh`：核 tmux 存活、日志报错、训练日志静默超过 15 分钟、训练期 GPU 空转。
- ckpt 上传：每次训练完成后在 tmux `mmts-up<n>` 上传 50000 并读回校验 sha（`HF_VERIFY=PASS`）。桶名为 `HongzeFu/robomme-vla-4task-modul-motion-50k-ts{2026,100}-v1`，公开。
- 状态机：v21 `docs/handoff/current.json` 登记任务 `4t-mmmod-ts-50k`，状态从 planned 依次到 running、done。

## 4. 交接顺序与状态机登记

- 任务 id：`4t-mmmod-ts-50k`。上游依赖：无，`4t-fs4x4-cd-50k` 已 closed，机器空闲。
- 交接前必须完成：两次 `MMTS_TRAIN=PASS`、两次 `MMTS_G5=PASS`、6 次 `EVAL692=PASS`、`MMTS_3SEED=PASS`（汇总），以及主检出切回 `3048da09`。
- 长尾：两份 ckpt 50000 的上传与读回校验（tmux `mmts-up100026`、`mmts-up100`，完成行 `HF_VERIFY=PASS`）。
- 下游：论文会话读取 `final.md` 的数据。
- **是否登记进状态机，待用户回答（默认登记）。**

## 5. 交付

`docs/training-doc/mmts-3seed-1202/final.md`，附 json 与 `records/`（每次评估的 `progress.json` 和 `EVAL692.txt`），内容如下：

1. 每次训练 × 每个评估 seed 的成功局数 / 692。
2. 逐任务逐难度成功率，列与 Table I 相同：BinFill E/M/H、RouteStick E/M/H/XH、VideoRepick E/M/XH、VideoUnmaskSwap E/M/H/XH。每次训练给三 seed 合计，也给逐 seed。
3. 三次训练（原 seed 42 + ts2026 + ts100）的总体均值、最小值、最大值。每次训练的值取它三个评估 seed 的均值。原 run 用 Table I 留档的 378/387/375。另附 9 个（训练 × 评估 seed）数值的均值与范围。
4. 两次新训练各自的 `result.md`（步速、loss、ckpt、上传），放在 `docs/training-doc/v2-1600ep-m8x8-modul-motion-b128-50k-ts{2026,100}/`。
5. 所有提交 sha 与留档路径。

---

# 实施中调整（开工后，起跑前 Workflow 审查 `wf_52e5ff11-34c` 之后）

开工令（美东 12-01）：「seed用2026 100」「同意开始」「起跑前启动workflow 审查有没有问题」「尽可能一口气做到底 有问题提醒用户 但尽可能不要停」。

起跑前 Workflow 审查共 5 个 sonnet agent，按四个维度审查后汇总：前提事实全部核实为真；阻塞 2 条、重要 5 条、次要 7 条。处置如下，均为同规模调整，不改训练语义：

| 编号 | 旧 | 新 | 理由 |
|---|---|---|---|
| B1 | 主检出 `git checkout --detach 2f104731` | 加 `--recurse-submodules`，子模块回到 `856bc3a1`；`/.agentmetarules/` 写进 `.git/info/exclude`；写 `AGENTMETARULES_HOLD`。实测切换后 `git status --porcelain` 为空 | 两份提交的子模块指针不同，不处理会让工作区变脏，原 runner 和 preflight 的 clean 检查会失败 |
| B2 | 第 1 对、第 2 对同卡配对（每次 16 片） | 6 次评估**全部单跑**，`EVAL_SHARDS=24 EVAL_PER_GPU=3 EVAL_MEM_FRACTION=0.2`，与 Table I 的 `t1s-mm-mod-s42-r3` 相同；顺序改为 s7(ts2026) → 训 ts100 → s7(ts100) → ts2026 s0 → ts2026 s42 → ts100 s0 → ts100 s42 | Table I 那批 mm-mod 同卡配对时 SAPIEN 渲染 OOM，seed 42 最终靠单跑 24×3 完成。评估总时长从约 11.2 h 变为约 12 h |
| M1 | runner 和链放在仓库 scripts/ 下 | 仍放在 v21 分支；从 v21 的 worktree 用绝对路径调用，训练时 `cd` 进主检出 | 主检出停在 2f104731，看不到 v21 的文件 |
| M2 | runner 只照抄 argv | 逐条照抄原 runner 的环境：`source $MAIN/scripts/training/paths.sh`（提供 `OPENPI_DATA_HOME`）、`unset PYTHONPATH`、`MMEVLA_FRAMESAMP_SOURCE`/`MANIFEST`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`、wandb.env，以及 preflight 全参数；每个 run 用独立的 `TRAIN_RECORD_DIR`（`v1-store/bench/<run>`）和 JAX 缓存目录 | 缺任何一项都会偏离第一次的口径，或者直接起跑失败 |
| M3 | 评估沿用 t1s-lib 的 mm-mod 配置 | CWD 改为评估 worktree `/scratch/hongze/worktrees/mmts-ev`（基于 v21，`v1-store` 软链到主检出），`PYTHONPATH=pp(该 worktree)`，`MMEVLA_V1_STORE=<主检出>/v1-store`，CKPT 指向新 run 目录；每次评估把 EVAL_ENV 头行与 s42-r3 比对 | t1s-lib 的 mm-mod 配置 CWD 是主检出，训练期间主检出停在旧提交 |
| M4 | 汇总时原 run 的 seed 7 取自 v13 分支 | 改为拼接 `primary700-motion50k-gl`（非 BinFill 11 组）和 `binfilldemo-motion50k-gl`（BinFill 3 组）的 `merged/progress.json`，断言合计 378/692 | v13 分支里没有 4task 的逐局记录 |
| M5 | 兜底：ts2026 三个 seed「在第 1 对结束时就齐了」 | 链在起 train_100 之前判断：时刻晚于美东 12-04 03:00 就跳过 ts100，直接补评 ts2026 的 s0 和 s42（`MMTS_FALLBACK=SKIP_TS100`） | 原写法与用户指定的顺序矛盾 |
| 次要 | G3 写的是「需要同步 venvs/wan」 | G3 实测同步完成，`ee719fb` 换成 `2a484ad`，`WAN_PIN=PASS`（审查读到时已同步）；稳态步时取 0.967 s/步；单跑评估实测 1.9–2.8 h；总时长上限约 41 h | 次要条目按事实更正 |

时间重估（T0 约为美东 12-02 01:30）：训练 13.5 h → s7 约 2 h → 训练 13.5 h → s7 约 2 h → 4 次单跑约 8 h。全部完成约在美东 **12-03 16:00–19:00**，距截稿余量约 36 h。

## 实施中调整（续）：计时开关会改变数值，改为照抄 `TRAIN_TIMING_STEPS=300`

- **G2 实测**：在 2f104731 上用 seed 42 跑 2 步，比对 step 0 指标。记录在 `v1-store/jobs/mmts-1202/g2/rec-*`。

  | 运行 | loss | grad_norm | mem_enc_norm | param_norm |
  |---|---|---|---|---|
  | 原 run（v1-store/bench/v2-1600ep-m8x8-modul-motion-b128-80k） | 0x1.6bb518p-4 | 0x1.1d1abcp+0 | 0.0938076 | 1815.741577 |
  | 不设计时（rec-42） | 相对差 9.9e-5 | 相对差 4.7e-3 | 相对差 4.8e-3 | 逐位相同 |
  | 不设计时复跑（rec-42b） | 与 rec-42 差 4.4e-4 | 差 7.5e-4 | 差 9.7e-4 | 逐位相同 |
  | **`TRAIN_TIMING_STEPS=300`（rec-42t）** | **逐位相同** | **逐位相同** | **逐位相同** | **逐位相同** |

- **结论**：计划原写「新 run 不开 trace，不影响数值」，被证伪。计时开关（`jax.profiler` trace 加每步 TraceAnnotation）会改变 step 0 数值，机理未定位。为保证「除 seed 外完全一致」，runner 改为照抄原 runner `export TRAIN_TIMING_STEPS=300`，第 300 步导出 trace，停顿约 3 分钟，与原 run 相同。`MMTS_EQ` 不再需要放宽，按 rec-42t 判 PASS（逐位）。
- **处理过程**：第一次起链（美东 22:40）停在等 GPU，训练尚未起跑就停链（`mmts-chain.try0.log`），没有产物。S1 续改 `bc8418c7`，`ADJUST_REVIEW=PASS scale=same`，`PRE_MERGE_REVIEW=PASS`，合入 `d71bf73d`；美东 22:46 重新起链。
- **盲区**：只验证了 step 0 逐位一致，后续各步未验证。
- **数据同源（P-LINEAGE）口径说明**：`DATA_LINEAGE=PASS` 比对的是 motion 表 provenance 中的 `input_manifest_sha256`（655e64b4…），它与库 `meta/input_manifest.json` 是同一份字节，另核了 encoder run 名与 ckpt sha。encoder 训练根记的是按难度拆开的归档成员，无法与库的 4 个整任务 H5 直接逐文件比较。此口径与 e2eenc run 相同，且本次 motion 表与库同第一次训练，已告知用户。

## 实施中调整（续）：G5 评估加载冒烟不再判 share2

- **现象**：美东 12-02 12:18，ts2026 训满 50k（`MMTS_TRAIN=PASS steps=50001 ckpts=10`，`EXIT_CODE=0`，0.965 s/步）。G5 结果：
  - check_checkpoint 全部 PASS：`PARAM_TREE_EXACT=PASS n_ckpt=65 motion_leaves=4`，`HISTORY_CONFIG/NORM_STATS/MOTION_ENABLED=PASS`。
  - g6b 冒烟报 `EVAL_LOAD_SMOKE=FAIL episodes=1 handshake=PASS share2=FAIL peak_mem_gb=78.8`。share2 是 `local_692_pool.sh` 写死的同卡 2 片×0.45 测试：g2a 片 SAPIEN Vulkan OOM；g2b 用同一 ckpt 推理成功，退出码 0。
- **判断**：share2 与正式口径（24 片×每卡 3 片×0.2，即 Table I 的 s42-r3）无关；Table I 的 mm-mod 评估从未跑过 g6b；正式评估另有 EVAL_ENV 头行严格比对和 `EVAL692=PASS` 两道判据。放宽 share2 不影响结论。`ADJUST_REVIEW=PASS scale=same`。
- **处置**：
  1. 为 ts2026 人工写入 `chain-state/g5_2026.pass`，内容为 `MMTS_G5=MANUAL_PASS` 并附证据，然后重启链（`mmts-chain.try1.log` 保留了失败那次）。训练与 G5 按标记跳过，美东 12:26 起评 seed 7。
  2. S3 将 G5 判据正式改为「check_checkpoint 全 PASS 且 handshake=PASS、episodes=1」，share2 只记录。`PRE_MERGE_REVIEW=PASS findings=0`，合入 `af3bcfca`。
  3. 链运行期间把 mmts-ev 切到新提交。git 写出的是新 inode，正在运行的链进程不受影响；之后 ts100 的 `--g5` 子命令使用新判据。
- **合入后测试**：38 passed、1 skipped、2 failed。2 项失败是 S1 审查已提示的 F1：ts2026 的 run 目录和记录目录已存在，runner dry-run 的 G0 按设计拒绝。属于测试对运行环境的依赖，不是代码缺陷，留作待办。

# 实施结果

- 美东 12-03 13:40 全部完成：`MMTS_CHAIN=DONE`、`MMTS_3SEED=PASS rows=3 seeds=3`。汇总见 `docs/training-doc/mmts-3seed-1202/final.md`。
- 三个训练 seed（原 42 / 2026 / 100）各自的三评估 seed 均值为 54.91 / 51.64 / 51.64，总体均值 52.73，最小 51.64，最大 54.91。逐格：ts2026 = 358/357/357，ts100 = 355/365/352。
- 主检出已切回 `3048da09`（带子模块），HOLD 标记与临时 exclude 已删除，`git status` 为空。
- 未完成项：ts100 的 ckpt 因 HF 公开配额未上传，按用户裁决只留本地；S1 runner 的 2 项 dry-run 单测在 run 目录存在后按设计失败（F1，环境依赖）。
