# v2-1600ep-m256x4x4-modul-b128-50k 起跑记录（1128 计划 D 组）

- 计划：`1128-4task-modul-fs4x4-2048-4096-50k-plan.md`（v20 分支根目录）；用户开工令「预算 2048 4096都做 4*4的分辨率 给出最high level的方案 然后直接开始」「把方案记录在md 然后做一次workflow对抗审查 然后直接开始」「不再额外授权」（2026-11-28 美东）。
- 配方：4task 1600ep 库，modulation，帧记忆 256 帧 × 4×4（`token_per_image` 16，`budget` 4096），motion 关闭；`mme_vla_suite_b128_80k`（8 卡 FSDP8，b128，预热 5k，lr 5e-5 恒定，EMA 0.999，seed 42），`--num_train_steps=50001`，ckpt 5000…50000，评估只用 `50000`（与 Table I 同位）。
- history yaml：`perceptual-framesamp-modul-256frame-4x4.yaml`，sha256 `d82d4afa8e80a448ec359dae4b776ca0d383b2a06b6b65d81a615cf5182eeef9`（训练分支与评估分支逐字节一致）。
- 帧表：沿用 `framesamp-4x4`（1127 G1/G2 `FS4X4_CHECK=PASS failed=none`）。
- G0：训练分支定向 pytest 90 passed、评估分支 66 passed；G3：`LAUNCH_CONTRACT=PASS budget=4096 frames=256`（主检出 9bd7e8d6 CPU 实例化 `DATASET_SAMPLE=PASS frames=256 tokens_per_frame=16`）。
- 入口：触发链 `scripts/training/chain_4task_fs4x4.sh <Beta> /scratch/hongze/worktrees/fs4x4-ev --set cd`（tmux `fs4-chain2`，状态目录 `v1-store/jobs/fs4x4-1128`）调起 `run_4task_fs4x4_50k.sh <Beta> --budget 4096`。
- 日志 `v1-store/logs/v2-1600ep-m256x4x4-modul-b128-50k.log`；ckpt `v1-store/train-runs/mme_vla_suite_b128_80k/v2-1600ep-m256x4x4-modul-b128-50k/`。
- 上传：tmux `fs4-incD` → 公开桶 `HongzeFu/robomme-vla-4task-modul-m256x4x4-50k-v1`。
- 评估栈：`v20-evalstack-fs4x4@c4bceef6`。实际起止与步速在训练结束后写入同目录 `result.md`。
