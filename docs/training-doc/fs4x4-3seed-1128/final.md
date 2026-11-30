# fs4x4-3seed-1128 最终汇总（1128 计划：4task FrameSamp modulation 每帧 4×4，预算 2048/4096，ckpt 50000，三 seed）

`FS4X4_3SEED=PASS rows=2 seeds=3`（数据 [`fs4x4_3seed_cd.json`](fs4x4_3seed_cd.json)；逐局 `records/fs4x4-{c,d}-s{7,0,42}/progress.json`，判定行原文 `records/*/EVAL692.txt`）

- 计划：v20 分支根目录 `1128-4task-modul-fs4x4-2048-4096-50k-plan.md`；训练起跑锚点 commitV20.8Beta `3048da09`；评估栈 `v20-evalstack-fs4x4@c4bceef6`，worktree `/scratch/hongze/worktrees/fs4x4-ev`；触发链 `--set cd`，状态目录 `v1-store/jobs/fs4x4-1128`。
- 口径与 1127（[`../fs4x4-3seed-1127/final.md`](../fs4x4-3seed-1127/final.md)）完全相同：4task 测试集 692 局，每局最多 2000 步；训到 step 50000 即停，评 ckpt `50000`；本机 8×A100 同卡双评估配对；9 局预标 error 计入分母；6 次均 `new_errors=0 retried=0`。
- 只交结果，不做显著性判读。

## 4×4 与 8×8 四档预算总表（ckpt 50000，seed 7/0/42，均值 ± 样本标准差，%）

| 预算 | 4×4（每帧 16 token） | 帧数 | 8×8（每帧 64 token，Table I） | 帧数 |
|---|---|---|---|---|
| 512 | 44.94 ± 0.95（312/317/304） | 32 | 32.03 ± 1.45（211/231/223） | 8 |
| 1024 | 47.11 ± 0.95（319/332/327） | 64 | 40.90 ± 1.00（291/279/279） | 16 |
| **2048** | **47.21 ± 0.60（322/328/330）** | **128** | 44.85 ± 0.96（312/303/316） | 32 |
| **4096** | **44.17 ± 0.82（312/301/304）** | **256** | 45.13 ± 1.59（313/323/301） | 64 |

括号内依次为 seed 7 / 0 / 42 成功局数。512/1024 两行 4×4 来自 1127（A/B），2048/4096 两行 4×4 为本方案（C/D）；8×8 四行取自 v18 `docs/training-doc/t1s-3seed-1120/final.md`。对照差异只标注、不归因：8×8 的 seed 7 在 GreatLakes 评，其余 seed 与全部 4×4 在本机同一 v42 评估栈评；8×8 的 512 档为 4 卡 FSDP4 训练，其余为 8 卡 FSDP8；8×8 各档训练总步数 60k/80k，评估均取 step 50000。

## 逐任务（seed 0 与 42 合计，八行同平台同评估栈）

| 任务（局数） | 4×4 512 | 4×4 1024 | 4×4 2048 | 4×4 4096 | 8×8 512 | 8×8 1024 | 8×8 2048 | 8×8 4096 |
|---|---|---|---|---|---|---|---|---|
| BinFill（284） | 64.79 | 60.92 | 74.30 | 60.56 | 55.63 | 52.82 | 60.92 | 63.38 |
| RouteStick（400） | 71.75 | 78.50 | 69.50 | 73.50 | 37.50 | 61.75 | 76.00 | 76.75 |
| VideoRepick（300） | 26.33 | 32.33 | 33.67 | 26.33 | 24.33 | 30.00 | 27.00 | 26.00 |
| VideoUnmaskSwap（400） | 17.75 | 18.75 | 17.00 | 15.00 | 18.25 | 17.75 | 15.25 | 14.75 |

C/D 三 seed 合计逐任务：C（2048）— BinFill 313/426 (73.47)、RouteStick 419/600 (69.83)、VideoRepick 152/450 (33.78)、VideoUnmaskSwap 96/600 (16.00)；D（4096）— BinFill 257/426 (60.33)、RouteStick 446/600 (74.33)、VideoRepick 123/450 (27.33)、VideoUnmaskSwap 91/600 (15.17)。

## 运行记录

| 评估 | 起 → 止（美东 11-30） | 成功 / 692 |
|---|---|---|
| fs4x4-c-s0 / c-s42（第 1 对） | 04:44 → 05:54 | 328 / 330 |
| fs4x4-d-s0 / d-s42（第 2 对） | 05:54 → 07:05 | 301 / 304 |
| fs4x4-c-s7 / d-s7（第 3 对） | 07:05 → 08:14 | 322 / 312 |

每对约 69–71 分钟；`FS4X4_EVAL_PAIRS=PASS done=6`，`FS4X4_CHAIN=DONE 2026-11-30T13:14:45Z`，链 `EXIT_CODE=0`。

训练见 [`../v2-1600ep-m128x4x4-modul-b128-50k/result.md`](../v2-1600ep-m128x4x4-modul-b128-50k/result.md)（1.0275 s/步）与 [`../v2-1600ep-m256x4x4-modul-b128-50k/result.md`](../v2-1600ep-m256x4x4-modul-b128-50k/result.md)（1.1132 s/步）。ckpt：C 公开桶 `HongzeFu/robomme-vla-4task-modul-m128x4x4-50k-v1`（`HF_VERIFY=PASS objects=217 bytes=118787436460 mismatches=0`）；D 公开桶 `HongzeFu/robomme-vla-4task-modul-m256x4x4-50k-v1`（首轮在 step 15000 遇 HF 公开存储配额 403，`records/incD-blocked.txt`；用户同意删 5 桶腾出约 98.4 GB 后续传，`HF_VERIFY=PASS objects=215 bytes=118787582619 mismatches=0`）。评估视频与逐片产物留在 `v1-store/evaluation/fs4x4-{c,d}-s{7,0,42}/`。
