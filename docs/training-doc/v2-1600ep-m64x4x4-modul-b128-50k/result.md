# v2-1600ep-m64x4x4-modul-b128-50k 训练结果（1127 计划 B 组）

**一句话**：64 帧 × 4×4（预算 1024）modulation 帧记忆在 4task 1600ep 库上训满 50k 步，正常结束，10 份 ckpt（5000…50000）齐全；触发链随即进入 3 对 6 次评估（ckpt 50000，seed 7/0/42）。

- **起跑版本**：`TRAIN_HEAD=6184ff031e4c5c26a28a2bc86fcb5cb659d5cd62`（commitV20.6Beta），与 A 组同一提交；由触发链在 A 组 `FS4X4_STEP=train_512 PASS` 后调起 `run_4task_fs4x4_50k.sh <Beta> --budget 1024`。
- **起止**：`START_UTC=2026-11-28T09:27:50Z`（美东 11-28 04:27）→ 链记 `FS4X4_STEP=eval_pairs START 2026-11-28T23:12:26Z`（美东 11-28 18:12）；tqdm 总计 `elapsed:13:41:33`。
- **步速**：metrics.jsonl 记录的 step 0→50000 墙钟 49,173 s，均 0.9835 s/步（A 组 0.964 s/步；参照 8×8 的 1024 档 0.986 s/步）。
- **GPU**：15 s 采样 26,375 条，8 卡 utilization 均值 98.0%（含启动段）。
- **loss**（每 100 步一条，共 501 条，全部有限）：step 0 = 0.0894，100 = 0.0563，1000 = 0.0146，10000 = 0.00413，25000 = 0.00216，49900 = 0.00152，50000 = 0.00138；grad_norm 1.278 → 0.0218。
- **判定行**：`FS4X4_TRAIN=PASS run=v2-1600ep-m64x4x4-modul-b128-50k steps=50001 ckpts=10`，`EXIT_CODE=0`，`FS4X4_STEP=train_1024 PASS rc=0`。
- **ckpt**：`v1-store/train-runs/mme_vla_suite_b128_80k/v2-1600ep-m64x4x4-modul-b128-50k/{5000,…,50000}`，共 111 G；本地全部保留。
- **上传**：tmux `fs4-incB` → 公开桶 `HongzeFu/robomme-vla-4task-modul-m64x4x4-50k-v1`，5000…45000 均 `STEP_VERIFY=PASS`；50000 与末行 `HF_VERIFY` 见 `v1-store/logs/fs4x4-incB.log`。
- **记录**：`v1-store/bench/v2-1600ep-m64x4x4-modul-b128-50k/`；训练日志 `v1-store/logs/v2-1600ep-m64x4x4-modul-b128-50k.log`。
- **计划外事件**：无。
