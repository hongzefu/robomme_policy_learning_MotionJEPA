# v2-1600ep-m128x4x4-modul-b128-50k 训练结果（1128 计划 C 组）

**一句话**：128 帧 × 4×4（预算 2048）modulation 帧记忆在 4task 1600ep 库上训满 50k 步，正常结束，10 份 ckpt（5000…50000）齐全；触发链随即起 D 组训练，评估排在 D 训完之后。

- **起跑版本**：`TRAIN_HEAD=3048da09bdfb377f41137a27710d1d4ce8845759`（commitV20.8Beta）；触发链 `chain_4task_fs4x4.sh <Beta> /scratch/hongze/worktrees/fs4x4-ev --set cd`（tmux `fs4-chain2`）调起 `run_4task_fs4x4_50k.sh <Beta> --budget 2048`。
- **起止**：`START_UTC=2026-11-29T03:49:46Z`（美东 11-28 22:49）→ 链记 `FS4X4_STEP=train_4096 START 2026-11-29T18:11:06Z`（美东 11-29 13:11）；tqdm `elapsed:14:18:17`。
- **步速**：metrics.jsonl step 0→50000 墙钟 51,376 s，均 1.0275 s/步（参照 8×8 的 2048 档 1.0306 s/步）。
- **GPU**：15 s 采样 27,551 条，8 卡 utilization 均值 98.0%（含启动段）。
- **loss**（501 条，全部有限）：step 0 = 0.0894，100 = 0.0563，1000 = 0.0147，10000 = 0.00400，25000 = 0.00204，49900 = 0.00134，50000 = 0.00127；grad_norm 1.278 → 0.0211。
- **判定行**：`FS4X4_TRAIN=PASS run=v2-1600ep-m128x4x4-modul-b128-50k steps=50001 ckpts=10`，`EXIT_CODE=0`，`FS4X4_STEP=train_2048 PASS rc=0`。
- **闸门**：G4 `SMOKE20=PASS steps=20 save_load=PASS`（fs4c-smoke20）；G5 `FS4X4_G5=PASS … EVAL_LOAD_SMOKE=PASS peak_mem_gb=73.8`。
- **ckpt**：`v1-store/train-runs/mme_vla_suite_b128_80k/v2-1600ep-m128x4x4-modul-b128-50k/{5000,…,50000}`，共 111 G，本地全留。
- **上传**：tmux `fs4-incC` → 公开桶 `HongzeFu/robomme-vla-4task-modul-m128x4x4-50k-v1`，5000…45000 均 `STEP_VERIFY=PASS`；50000 与末行 `HF_VERIFY` 见 `v1-store/logs/fs4x4-incC.log`。
- **记录**：`v1-store/bench/v2-1600ep-m128x4x4-modul-b128-50k/`；训练日志 `v1-store/logs/v2-1600ep-m128x4x4-modul-b128-50k.log`。
- **计划外事件**：无。
