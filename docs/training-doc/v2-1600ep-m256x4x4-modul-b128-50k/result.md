# v2-1600ep-m256x4x4-modul-b128-50k 训练结果（1128 计划 D 组）

**一句话**：256 帧 × 4×4（预算 4096）modulation 帧记忆在 4task 1600ep 库上训满 50k 步，正常结束，10 份 ckpt（5000…50000）齐全；触发链随即进入 3 对 6 次评估（ckpt 50000，seed 7/0/42）。

- **起跑版本**：`TRAIN_HEAD=3048da09bdfb377f41137a27710d1d4ce8845759`（commitV20.8Beta），与 C 组同一提交；由触发链在 `FS4X4_STEP=train_2048 PASS` 后调起 `run_4task_fs4x4_50k.sh <Beta> --budget 4096`。
- **起止**：`START_UTC=2026-11-29T18:11:06Z`（美东 11-29 13:11）→ 链记 `FS4X4_STEP=eval_pairs_cd START 2026-11-30T09:44:10Z`（美东 11-30 04:44）；tqdm `elapsed:15:29:39`。
- **步速**：metrics.jsonl step 0→50000 墙钟 55,659 s，均 1.1132 s/步（参照 8×8 的 4096 档 1.236 s/步；计划估 17.2 h，实际约 15.5 h）。
- **GPU**：15 s 采样 29,847 条，8 卡 utilization 均值 98.1%（含启动段）。
- **loss**（501 条，全部有限）：step 0 = 0.0894，100 = 0.0563，1000 = 0.0147，10000 = 0.00395，25000 = 0.00202，49900 = 0.00141，50000 = 0.00128；grad_norm 1.278 → 0.0223。
- **判定行**：`FS4X4_TRAIN=PASS run=v2-1600ep-m256x4x4-modul-b128-50k steps=50001 ckpts=10`，`EXIT_CODE=0`，`FS4X4_STEP=train_4096 PASS rc=0`。
- **闸门**：G4 `SMOKE20=PASS steps=20 save_load=PASS`（fs4d-smoke20，256 帧 b128 FSDP8 未 OOM）；G5 `FS4X4_G5=PASS … EVAL_LOAD_SMOKE=PASS peak_mem_gb=73.8`。
- **ckpt**：`v1-store/train-runs/mme_vla_suite_b128_80k/v2-1600ep-m256x4x4-modul-b128-50k/{5000,…,50000}`，共 111 G，本地全留。
- **上传**：公开桶 `HongzeFu/robomme-vla-4task-modul-m256x4x4-50k-v1`。首轮（tmux `fs4-incD`）传完 5000/10000（均 `STEP_VERIFY=PASS`）后，在 step 15000 遇 HF `403 Forbidden: You have exceeded your public storage space`，`EXIT_CODE=1`。美东 11-30 用户同意删除 5 个未完成/已放弃 run 的桶（约 98.4 GB，`HF_CLEANUP=PASS deleted=5 before=55 after=50`，禁删桶 8/8 完好，留档 `/scratch/hongze/logs/hf-bucket-cleanup-20261130/`），以 tmux `fs4-incD2` 续传（已校验部分跳过），15000…50000 均 `STEP_VERIFY=PASS`，末行 `HF_VERIFY=PASS objects=215 bytes=118787582619 mismatches=0`、`INC_END 2026-11-30T16:24:27Z`、`EXIT_CODE=0`（日志 `v1-store/logs/fs4x4-incD-r2.log`）。
- **记录**：`v1-store/bench/v2-1600ep-m256x4x4-modul-b128-50k/`；训练日志 `v1-store/logs/v2-1600ep-m256x4x4-modul-b128-50k.log`。
- **计划外事件**：上传配额阻塞，经用户裁决清理后续传完成（上条），不影响训练与评估。
