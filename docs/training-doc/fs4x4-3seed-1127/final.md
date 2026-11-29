# fs4x4-3seed-1127 最终汇总（1127 计划：4task FrameSamp modulation 每帧 4×4，预算 512/1024，ckpt 50000，三 seed）

`FS4X4_3SEED=PASS rows=2 seeds=3`（数据 [`fs4x4_3seed.json`](fs4x4_3seed.json)；逐局 `records/fs4x4-{a,b}-s{7,0,42}/progress.json`，判定行原文 `records/*/EVAL692.txt`）

- 计划：v20 分支根目录 `1127-4task-modul-fs4x4-512-1024-60k-plan.md`；训练起跑锚点 commitV20.6Beta `6184ff03`；评估栈 `v20-evalstack-fs4x4@65b04c70`（Table I fs 行所用 v42 栈 `c3876b9f` + 4×4 登记），worktree `/scratch/hongze/worktrees/fs4x4-ev`。
- 口径：4task 测试集 692 局，每局最多 2000 步；两组都训到 step 50000 即停（`--num_train_steps=50001`），评估 ckpt `50000`，与 Table I 两行同位；全部在本机 8×A100 评，同卡双评估配对（各 16 片、每卡 2 片、每卡上限 4、每份 0.2 显存）。9 局预标 reset 卡死 error 计入分母按失败处理，6 次均 `new_errors=0 retried=0`。
- 只交结果，不做显著性判读。

## 三 seed（成功局数，括号为 %）

| 行 | seed 7 | seed 0 | seed 42 | 均值 ± 样本标准差（%） |
|---|---|---|---|---|
| **A：FrameSamp 512，32 帧 × 4×4，modulation（本方案）** | 312 (45.09) | 317 (45.81) | 304 (43.93) | **44.94 ± 0.95** |
| **B：FrameSamp 1024，64 帧 × 4×4，modulation（本方案）** | 319 (46.10) | 332 (47.98) | 327 (47.25) | **47.11 ± 0.95** |
| A′：FrameSamp 512，8 帧 × 8×8（Table I，seed 7 为 GL） | 211 (30.49) | 231 (33.38) | 223 (32.23) | 32.03 ± 1.45 |
| B′：FrameSamp 1024，16 帧 × 8×8（Table I，seed 7 为 GL） | 291 (42.05) | 279 (40.32) | 279 (40.32) | 40.90 ± 1.00 |
| 参考：FrameSamp 2048，32 帧 × 8×8（Table I） | 312 (45.09) | 303 (43.79) | 316 (45.66) | 44.85 ± 0.96 |
| 参考：FrameSamp 4096，64 帧 × 8×8（Table I） | 313 (45.23) | 323 (46.68) | 301 (43.50) | 45.13 ± 1.59 |

A′、B′ 与 2048/4096 四行取自 v18 `docs/training-doc/t1s-3seed-1120/final.md`（同为 ckpt 50k、seed 7/0/42、692 局）。对照差异只标注、不归因：
- 平台：A′/B′ 等的 seed 7 在 GreatLakes 评，seed 0/42 与 A/B 的三个 seed 都在本机评。
- 训练卡数：A′ 为 4 卡 FSDP4、workers 8（`mme_vla_suite_b128_60k`），A/B/B′ 为 8 卡 FSDP8、workers 16（`mme_vla_suite_b128_80k`）；global batch 128、预热 5k、lr 5e-5 恒定、EMA 0.999、seed 42 相同。
- 训练总步数：A/B 训 50k，A′ 训 60k、B′ 训 80k，评估都取 step 50000。

## 逐任务（seed 0 与 42 两局合计，四行同平台同评估栈口径）

Table I 的 seed 7 是 GL 结果、本机没有逐局记录，所以逐任务只比 seed 0/42。

| 任务（局数） | A 32×4×4 | B 64×4×4 | A′ 8×8×8 | B′ 16×8×8 |
|---|---|---|---|---|
| BinFill（284） | 184 (64.79) | 173 (60.92) | 158 (55.63) | 150 (52.82) |
| RouteStick（400） | 287 (71.75) | 314 (78.50) | 150 (37.50) | 247 (61.75) |
| VideoRepick（300） | 79 (26.33) | 97 (32.33) | 73 (24.33) | 90 (30.00) |
| VideoUnmaskSwap（400） | 71 (17.75) | 75 (18.75) | 73 (18.25) | 71 (17.75) |

A/B 三 seed 合计逐任务：A — BinFill 272/426 (63.85)、RouteStick 434/600 (72.33)、VideoRepick 123/450 (27.33)、VideoUnmaskSwap 104/600 (17.33)；B — BinFill 253/426 (59.39)、RouteStick 471/600 (78.50)、VideoRepick 142/450 (31.56)、VideoUnmaskSwap 112/600 (18.67)。

## 运行记录

| 评估 | 起 → 止（美东 11-28/29） | 判定行 |
|---|---|---|
| fs4x4-a-s0 / a-s42（第 1 对） | 18:12 → 19:25 | `EVAL692=PASS episodes=692 success=317` / `success=304` |
| fs4x4-b-s0 / b-s42（第 2 对） | 19:25 → 20:34 | `success=332` / `success=327` |
| fs4x4-a-s7 / b-s7（第 3 对） | 20:33 → 21:44 | `success=312` / `success=319` |

每对约 69–72 分钟，与 Table I fs 行的约 70 分钟一致；`FS4X4_EVAL_PAIRS=PASS done=6`，`FS4X4_CHAIN=DONE 2026-11-29T02:44:46Z`，链 `EXIT_CODE=0`。

训练见 [`../v2-1600ep-m32x4x4-modul-b128-50k/result.md`](../v2-1600ep-m32x4x4-modul-b128-50k/result.md)（0.964 s/步）与 [`../v2-1600ep-m64x4x4-modul-b128-50k/result.md`](../v2-1600ep-m64x4x4-modul-b128-50k/result.md)（0.9835 s/步）。ckpt 公开桶：A `HongzeFu/robomme-vla-4task-modul-m32x4x4-50k-v1`（`HF_VERIFY=PASS objects=209 bytes=118786711674 mismatches=0`），B `HongzeFu/robomme-vla-4task-modul-m64x4x4-50k-v1`（`HF_VERIFY_RECHECK=PASS objects=205 bytes=118786907601 path_size_mismatches=0`，见 `records/incB-hf-verify-recheck.txt`；原 `HF_VERIFY=FAIL` 为桶 `total_files` 统计滞后 204→205，10 份 ckpt 逐文件 sha 读回均 `STEP_VERIFY=PASS`）。评估视频与逐片产物留在 `v1-store/evaluation/fs4x4-{a,b}-s{7,0,42}/`。
