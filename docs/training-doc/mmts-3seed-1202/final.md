# mmts-3seed-1202 最终汇总：4task MotionMEM 512+160 modulation 三个训练 seed

`MMTS_3SEED=PASS rows=3 seeds=3`（数据见 [`mmts_3seed.json`](mmts_3seed.json)，逐任务表见 [`mmts_3seed.md`](mmts_3seed.md)；逐局记录 `records/mmts-ts{2026,100}-s{7,0,42}/progress.json`，判定行原文在 `records/*/EVAL692.txt`）

- 计划：v21 分支根目录 `1202-4task-mmmod-trainseed-50k-plan.md`（含「实施中调整」三节与「实施结果」）。
- 训练代码：原 Table I run 的起跑提交 `2f104731`（commitV10.2Beta），只换 `--seed`，训到 `--num-train-steps 50001`，评 ckpt 50000。环境照抄原 runner，含 `TRAIN_TIMING_STEPS=300`：G2 实测 seed 42 的 step 0 与原 run 四项指标逐位相同。
- 评估：Table I mm-mod 口径（v18 栈等价代码 `d71bf73d`/`af3bcfca` 上的 mmts-ev worktree），4task 测试集 692 局，每局最多 2000 步；9 局预标 error 计入分母；6 次评估全部单跑，24 片、每卡 3 片、显存比例 0.2（同 Table I s42-r3）；6 次均为 `new_errors=0 retried=0`。
- 只交结果，不做显著性判读。

## 每次训练 × 每个评估 seed（成功局数 / 692）

| 训练 seed | run | seed 7 | seed 0 | seed 42 | 三 seed 均值（%） |
|---|---|---|---|---|---|
| 42（原 run，Table I） | v2-1600ep-m8x8-modul-motion-b128-80k | 378 (54.62)* | 387 (55.92) | 375 (54.19) | 54.91 |
| 2026 | v2-1600ep-m8x8-modul-motion-b128-50k-ts2026 | 358 (51.73) | 357 (51.59) | 357 (51.59) | 51.64 |
| 100 | v2-1600ep-m8x8-modul-motion-b128-50k-ts100 | 355 (51.30) | 365 (52.75) | 352 (50.87) | 51.64 |

\* 原 run 的 seed 7 是在 GreatLakes 评估的，BinFill 的 demo 前缀库与本机库有 40 局差异；其余 8 格都在本机评估。

**三次训练总体**：三个训练均值为 54.91 / 51.64 / 51.64，总体均值 **52.73**，最小 **51.64**，最大 **54.91**。9 个（训练 × 评估 seed）数值的均值 52.73，范围 50.87–55.92。

逐任务逐难度（BinFill E/M/H，RouteStick E/M/H/XH，VideoRepick E/M/XH，VideoUnmaskSwap E/M/H/XH）的每格成功率见 [`mmts_3seed.md`](mmts_3seed.md)。

## 训练与运行记录

| 项 | ts2026 | ts100 |
|---|---|---|
| 起止（美东） | 12-01 22:46 → 12-02 12:18 | 12-02 14:21 → 12-03 03:53 |
| 判定 | `MMTS_TRAIN=PASS steps=50001 ckpts=10`，`EXIT_CODE=0` | 同左 |
| 步速 | 约 0.965 s/步（原 run 0.967） | 约 0.965 s/步 |
| 闸门 | G0/G1/`DATA_LINEAGE`/`PREFLIGHT n=30` 全 PASS；G5 `MANUAL_PASS`（share2 放宽，见计划） | 同左；G5 `PASS`（新判据） |
| ckpt | `v1-store/train-runs/mme_vla_suite_b128_80k/<run>/{5000…50000}`，本地全留 | 同左 |
| 上传 | 公开桶 `HongzeFu/robomme-vla-4task-modul-motion-50k-ts2026-v1`（step 50000），`HF_VERIFY=PASS objects=26 bytes=11884910473 mismatches=0` | 首次撞 HF 公开存储配额 403；12-03 用户同意删除两个桶的 step 5000（`orig100-ctx32x4x4-wan-timepool8x8-60k-v1/5000/` 与 `gl-orig100-ctx-s2split-nostate-b64-80k-v1/5000/`，共 23.17 GB，清单留档 `/scratch/hongze/logs/hf-bucket-cleanup-20261203/`）后续传：公开桶 `HongzeFu/robomme-vla-4task-modul-motion-50k-ts100-v1`（step 50000），`HF_VERIFY=PASS objects=26 bytes=11884977122 mismatches=0` |

评估逐次：ts2026-s7 美东 12-02 12:26→14:21；ts100-s7 12-03 04:00→05:54；ts2026-s0 05:54→07:50；ts2026-s42 07:50→09:47；ts100-s0 09:47→11:43；ts100-s42 11:43→13:40。触发链 `MMTS_CHAIN=DONE 2026-12-03T18:40:25Z`。

## 补充：原 run 的 seed 7 在本机重评（美东 12-03 16:42–18:4x）

用户 12-03 要求「这个原来的run在本机也重新跑一下」。原 run 的 seed 0/42 原本就在本机评，只有 seed 7 是 GreatLakes 的结果，因此只补评 seed 7。ckpt 用 Table I 那份 `v1-store/models/t1s-1120/robomme-vla-modul-motion-80k-v1/50000`，口径与两次补训完全相同：mmts-ev worktree @ `af3bcfca`，24 片、每卡 3 片、显存比例 0.2；EVAL_ENV 头行与 `t1s-mm-mod-s42-r3` 比对通过（`MMTS_EVAL_ENV=PASS`）。

- 判定：`EVAL692=PASS episodes=692 success=379 rate=0.5477 preseeded_errors=9 new_errors=0 retried=0`，run 名 `mmts-ts42-s7-r2`，记录在 `records/mmts-ts42-s7-r2/`。
- 第一次启动（`mmts-ts42-s7`）24 片全部报「必须从 clean HEAD 启动」，一局都没跑。原因是链的 summary 步骤把汇总文件写进了 mmts-ev 工作区。这两份文件与已提交版本逐字节相同，已移出，工作区恢复干净后以 `-r2` 重跑。此前 6 次补训评估都在汇总写入之前完成，不受影响。

**全本机口径（9 格全部在本机同一评估栈评）**

| 训练 seed | seed 7 | seed 0 | seed 42 | 三 seed 均值（%） |
|---|---|---|---|---|
| 42（原 run） | **379 (54.77)** | 387 (55.92) | 375 (54.19) | **54.96** |
| 2026 | 358 (51.73) | 357 (51.59) | 357 (51.59) | 51.64 |
| 100 | 355 (51.30) | 365 (52.75) | 352 (50.87) | 51.64 |

三次训练总体均值 **52.75**，最小 **51.64**，最大 **54.96**；9 格均值 52.75，范围 50.87–55.92。（上文含 GreatLakes seed 7 的口径为 52.73 / 51.64 / 54.91。）

原 run 逐任务逐难度（%）：

| 评估 seed | BinFill E/M/H | RouteStick E/M/H/XH | VideoRepick E/M/XH | VideoUnmaskSwap E/M/H/XH | 合计 |
|---|---|---|---|---|---|
| seed 7（本机） | 93.9 / 81.6 / 52.3 | 100.0 / 94.0 / 84.0 / 56.0 | 50.0 / 36.0 / 44.0 | 20.0 / 34.0 / 12.0 / 10.0 | 54.77 |
| 三 seed 合计（全本机） | 95.9 / 85.7 / 43.9 | 100.0 / 94.7 / 85.3 / 55.3 | 50.7 / 36.0 / 49.3 | 17.3 / 31.3 / 14.0 / 10.0 | 54.96 |
