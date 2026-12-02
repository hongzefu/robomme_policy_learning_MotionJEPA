#!/usr/bin/env bash
# 1202 计划（1202-4task-mmmod-trainseed-50k-plan.md 第一部分 §3.8、第二部分三节）的 ckpt 上传包装：
# 每次训练只把 step 50000 与 run 根目录下的平文件上传到新的 HF **公开** bucket，本机读回逐文件 sha256 对照。
#   bash scripts/dataset/hf_export/run_mmts_ckpt_export.sh <RUN_NAME> <BUCKET_ID> [--dry-run]
#   只接受两对：
#     v2-1600ep-m8x8-modul-motion-b128-50k-ts2026  HongzeFu/robomme-vla-4task-modul-motion-50k-ts2026-v1
#     v2-1600ep-m8x8-modul-motion-b128-50k-ts100   HongzeFu/robomme-vla-4task-modul-motion-50k-ts100-v1
# 实现复用 run_fs4x4_ckpt_export.sh（硬链接 stage、上传前 / 读回后两遍 sha256 逐行 diff、源侧第三遍 sha256、
#   建桶不带 --private 并断言 private=false、续传标记、bucket total_files 有限重试）：
#   FS4X4_EXPORT_STEPS=50000 只传 50000（其余 step 目录被它的 run 根扫描正则 [0-9]+ 排除，不上传）；
#   MMTS_EXPORT_FROM_WORKTREE=1 允许从评估 worktree 运行（训练期间主检出 detach 在 2f104731，没有这两个脚本）。
# 凭据：export HF_HOME=/scratch/hongze/.cache/huggingface-hongzefu（HongzeFu 令牌所在目录）并 unset HF_TOKEN；
#   不打印任何凭据（只打印 hf auth whoami 的用户名）。
# 末行：HF_VERIFY=PASS objects=<n> bytes=<n> mismatches=0（取自底层脚本） | HF_VERIFY=FAIL rc=<n> …；非 0 退出码不吞。
# 由主会话 / 触发链在 tmux mmts-up2026 / mmts-up100 里运行；不删任何本地 ckpt、不删桶。
set -uo pipefail

usage() { echo "用法: $0 <RUN_NAME> <BUCKET_ID> [--dry-run]" >&2; exit 2; }
RUN_NAME="${1:-}"; BUCKET_ID="${2:-}"
[ -n "$RUN_NAME" ] && [ -n "$BUCKET_ID" ] || usage
DRY_ARG=()
if [ $# -eq 3 ]; then [ "$3" = "--dry-run" ] || usage; DRY_ARG=(--dry-run); elif [ $# -ne 2 ]; then usage; fi
case "$RUN_NAME" in
  v2-1600ep-m8x8-modul-motion-b128-50k-ts2026) WANT="HongzeFu/robomme-vla-4task-modul-motion-50k-ts2026-v1" ;;
  v2-1600ep-m8x8-modul-motion-b128-50k-ts100)  WANT="HongzeFu/robomme-vla-4task-modul-motion-50k-ts100-v1" ;;
  *) echo "错误: RUN_NAME 只接受两个 1202 ts run，收到 $RUN_NAME"; echo "HF_VERIFY=FAIL reason=bad_run"; exit 2 ;;
esac
[ "$BUCKET_ID" = "$WANT" ] || { echo "错误: $RUN_NAME 的 bucket 须为 $WANT，收到 $BUCKET_ID"; echo "HF_VERIFY=FAIL reason=bad_bucket"; exit 2; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME=/scratch/hongze/.cache/huggingface-hongzefu
unset HF_TOKEN || true
export FS4X4_EXPORT_STEPS=50000 MMTS_EXPORT_FROM_WORKTREE=1
# 单测钩子：底层脚本的 FS4X4_EXPORT_FAKE_HF 设了时它会把 HF_HOME 改到夹具目录，这里不另处理

TMP_OUT="$(mktemp /tmp/mmts-export.XXXXXX)"
trap 'rm -f "$TMP_OUT"' EXIT
echo "MMTS_EXPORT_START run=$RUN_NAME bucket=$BUCKET_ID steps=$FS4X4_EXPORT_STEPS $(date -u +%FT%TZ)"
bash "$HERE/run_fs4x4_ckpt_export.sh" "$RUN_NAME" "${DRY_ARG[@]}" 2>&1 | tee "$TMP_OUT"
rc=${PIPESTATUS[0]}
if [ ${#DRY_ARG[@]} -eq 1 ]; then
  [ "$rc" = 0 ] && echo "MMTS_EXPORT_DRY=DONE" || echo "MMTS_EXPORT_DRY=FAIL rc=$rc"
  exit "$rc"
fi
line="$(grep -E '^HF_VERIFY=PASS objects=[0-9]+ bytes=[0-9]+ mismatches=0$' "$TMP_OUT" | tail -n 1)"
if [ "$rc" = 0 ] && [ -n "$line" ]; then echo "$line"; exit 0; fi
echo "HF_VERIFY=FAIL rc=$rc run=$RUN_NAME bucket=$BUCKET_ID"
[ "$rc" = 0 ] && exit 1
exit "$rc"
