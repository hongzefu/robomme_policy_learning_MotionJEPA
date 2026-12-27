#!/bin/bash
# 三次真机训练的启动脚本，Great Lakes 和 Delta 共用。部署时只把本文件放进控制目录。
#   bash run.sh <gl|delta> <first-batch|smoke|formal> <orig|swap|yi> <提交号> [-r2]   # Great Lakes 用 srun 起
#   bash run.sh                                                                      # Delta 作业脚本这样调用，按顺序清单接力
# 档位：first-batch 只读首批（批 128、2 个 worker）；smoke 2 卡小批短训，存末步并加载；
#       formal 先读首批、再按两档预占做正式卡数短跑，过了的那一档进正式段；两档都是显卡显存不足才退批 64。
# 控制目录（本文件所在目录，或 RW_CTRL）：sequence.txt 每行「训练键 [-r2]」；READY.orig、READY.swap、READY.yi 内容是提交号；
#   日志写 logs/，逐步指标写 records/。
# 可用环境变量：RW_DATA、RW_CODE（见 rw_env.sh）、RW_WORKERS（改正式档的 worker 数）、RW_ENV_SH（换掉环境脚本，模拟用）。
set -uo pipefail

CTRL=${RW_CTRL:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
STAMP=$(TZ=America/Detroit date +%m%d-%H%M%S)-${SLURM_JOB_ID:-$$}
LOGS=$CTRL/logs/$STAMP
OOM=10 SKIP=3                         # 返回值：确认显卡显存不足、本段没开

decide() { echo "DECISION $(TZ=America/Detroit date '+%F %T %Z') $*"; }
die() { echo "RUN_SH=FAIL $*" >&2; exit 2; }
check_key() { [[ $1 == orig || $1 == swap || $1 == yi ]] || die "训练键只能是 orig、swap、yi：'$1'"; }
check_suffix() { [[ -z $1 || $1 =~ ^-r([2-9]|[1-9][0-9]+)$ ]] || die "重跑后缀只能是 -r2、-r3 这一类：'$1'"; }

# 本段的固定参数和环境。只在子 shell 里调用，两条线的环境互不影响
setup() {                             # setup <集群> <档位> <键> <提交号>
  SITE=$1 KEY=$3
  local line=jia base
  CONFIG=mme_vla_suite_rw_jia VIEW=$KEY NAME=rw-jia-$KEY SHORT_STEPS=20 EXTRA=()
  if [ "$KEY" = yi ]; then
    line=yi CONFIG=rw_yi_swap_e2e8 VIEW=swap NAME=rw-yi-swap-e2e8 SHORT_STEPS=32 EXTRA=(--prefetch 1)
  fi
  # 预占比例按卡型：A40（48 GB）、A100（40 GB），前一个先试
  case $SITE.$line in
    gl.jia) DEVICES=4 WORKERS=8 FRACS=(0.95 0.90) ;;
    gl.yi) DEVICES=4 WORKERS=8 FRACS=(0.90 0.95) ;;
    delta.jia) DEVICES=8 WORKERS=16 FRACS=(0.90 0.80) ;;
    delta.yi) DEVICES=8 WORKERS=8 FRACS=(0.80 0.90) ;;
  esac
  WORKERS=${RW_WORKERS:-$WORKERS}
  case $SITE in
    gl) base=/nfs/turbo/coe-chaijy-unreplicated/hongzefu/motionmem-data-collect ;;
    delta) base=/work/nvme/bkev/hfu5 ;;
  esac
  [ "$2" = smoke ] && RW_DATA=${RW_DATA:-$base/rw_v1_4ep}     # 短训用 4 条小库
  local code=$base/rw_env/policy_learning
  [ "$line" = yi ] && code=${code}_yi
  source "${RW_ENV_SH:-${RW_CODE:-$code}/scripts/realworld/rw_env.sh}" "$SITE" "$line" "$4" || return 1
  export WANDB_MODE=disabled MMEVLA_JAX_CACHE_DIR=$RW_CACHE/jax
  cd "$RW_CODE" && mkdir -p "$LOGS"
}

wait_gpu_idle() {                     # 等旧进程的显存回落，最多 5 分钟
  local used i
  for i in {1..60}; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${used:-99999}" -lt 1000 ] && return 0
    sleep 5
  done
  decide "key=$KEY action=stop reason=gpu_busy used_mib=${used:-unknown}"
  return 1
}

# 日志里有没有致命的显卡显存分配失败。只认异常行和执行失败行：分配器的警告不一定致命，不算。
# 同时有主机内存或共享内存不足的痕迹就不算
gpu_oom() {                           # gpu_oom <退出码> <日志>
  [ "$1" -ne 137 ] || return 1
  grep -qaE '(Error: |Execution of replica [0-9]+ failed: ).*(RESOURCE_EXHAUSTED: (Out of memory while trying to allocate|Failed to allocate request for .* on device ordinal)|CUDA_ERROR_OUT_OF_MEMORY|Cuda failure 2 )' "$2" || return 1
  ! grep -qaE 'killed by signal: (Killed|Bus error)|Cannot allocate memory|(^|[^A-Za-z])MemoryError|No space left on device' "$2"
}

read_batch() {                        # read_batch <总批> <worker 数>
  local log=$LOGS/$NAME-b$1-first-batch.log rc
  "$RW_PY" scripts/realworld/train_jia.py --tier first-batch --config "$CONFIG" --data-root "$RW_DATA" --view "$VIEW" \
    --devices "$DEVICES" --batch-size "$1" --num-workers "$2" "${EXTRA[@]}" </dev/null 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ] && grep -qa '^READ_BATCH=PASS' "$log"; then
    decide "key=$KEY step=first-batch batch=$1 workers=$2 result=pass"
  else
    decide "key=$KEY step=first-batch batch=$1 workers=$2 result=fail rc=$rc log=$log"
    return 1
  fi
}

train() {                             # train <档位> <运行名> <总批> <预占比例> <其余参数...>；每次一个独立进程
  local tier=$1 run=$2 batch=$3 frac=$4 log=$LOGS/$2.log rc; shift 4
  wait_gpu_idle || return 1
  decide "key=$KEY step=$tier run=$run batch=$batch frac=$frac action=start"
  "$RW_PY" scripts/realworld/train_jia.py --tier "$tier" --config "$CONFIG" --data-root "$RW_DATA" --view "$VIEW" \
    --run-name "$run" --ckpt-root "$RW_CKPT" --record-dir "$CTRL/records/$run" --batch-size "$batch" --mem-fraction "$frac" \
    "${EXTRA[@]}" "$@" </dev/null 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ] && grep -qa '^TRAIN_DONE ' "$log"; then
    decide "key=$KEY step=$tier run=$run batch=$batch frac=$frac result=pass"
  elif [ "$rc" -ne 0 ] && gpu_oom "$rc" "$log"; then
    decide "key=$KEY step=$tier run=$run batch=$batch frac=$frac result=gpu_oom rc=$rc log=$log"
    return $OOM
  else
    decide "key=$KEY step=$tier run=$run batch=$batch frac=$frac result=fail rc=$rc log=$log"
    return 1
  fi
}

short_train() {                       # short_train <判定名> <运行名> <总批> <预占比例> <卡数> <worker 数> <预热>
  local csv=$LOGS/$2.usage.csv sampler rc
  mkdir -p "$LOGS"
  # 每 5 秒记一次：整卡已用显存最大值、整机已用内存、/dev/shm 已用（都是 MiB）
  while sleep 5; do
    echo "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1),$(free -m | awk '/^Mem/{print $3}'),$(df -m /dev/shm | awk 'END{print $3}')"
  done >"$csv" &
  sampler=$!
  train smoke "$2" "$3" "$4" --devices "$5" --num-workers "$6" --steps "$SHORT_STEPS" --warmup "$7" \
    --save-interval "$SHORT_STEPS" --log-interval 1
  rc=$?
  kill "$sampler"; wait "$sampler" 2>/dev/null
  [ $rc -eq 0 ] || return $rc
  if [ "$1" = PAIR_SMOKE ]; then      # 只恢复参数，不占显卡
    JAX_PLATFORMS=cpu "$RW_PY" -c 'import sys, jax, numpy as np
from openpi.models.model import restore_params
print("CKPT_LOAD=PASS leaves=%d" % len(jax.tree.leaves(restore_params(sys.argv[1], restore_type=np.ndarray))))' \
      "$RW_CKPT/$CONFIG/$2/$((SHORT_STEPS - 1))/params" </dev/null 2>&1 | tee "$LOGS/$2.load.log"
    grep -qa '^CKPT_LOAD=PASS' "$LOGS/$2.load.log" || { decide "key=$KEY run=$2 result=ckpt_load_fail"; return 1; }
  fi
  # 每步耗时从第 6 步算起，跳过编译
  echo "$1=PASS site=$SITE key=$KEY batch=$3 frac=$4 devices=$5 workers=$6 sec_per_step=$(
    awk 'match($0, /"wall_time": [0-9.]+/) {t = substr($0, RSTART + 13, RLENGTH - 13); if (NR == 6) a = t}
      END {if (NR > 6) printf "%.2f", (t - a) / (NR - 6)}' "$CTRL/records/$2/metrics.jsonl"
  ) $(awk -F, '{for (i = 1; i <= 3; i++) if ($i > m[i]) m[i] = $i}
    END {printf "card_mib_max=%d host_mib_max=%d shm_mib_max=%d", m[1], m[2], m[3]}' "$csv")"
}

smoke() {                             # 2 卡短训：两档预占都放不下，总批再降到 4、2（短训的批不是配方）
  local batch frac rc
  for batch in 8 4 2; do
    for frac in "${FRACS[@]}"; do
      short_train PAIR_SMOKE "$NAME-pair-$SITE-b$batch-f$frac-$STAMP" "$batch" "$frac" 2 2 5000; rc=$?
      [ $rc -eq $OOM ] || return $rc
    done
    decide "key=$KEY step=smoke batch=$batch result=gpu_oom_both_fracs"
  done
  decide "key=$KEY action=stop reason=pair_smoke_does_not_fit"
  return 1
}

next_suffix() {                       # 正式段中途显存不足、换另一档重来时用的下一个后缀
  local n=${1#-r}
  echo "-r$((${n:-1} + 1))"
}

formal() {                            # formal <重跑后缀>
  local batch frac tag steps every sfx rc
  for tag in b128-30k b64-60k; do     # 旧目录不动：任一名字用过就要换后缀
    [ ! -e "$RW_CKPT/$CONFIG/$NAME-$tag$1" ] ||
      { decide "key=$KEY action=refuse reason=run_exists dir=$RW_CKPT/$CONFIG/$NAME-$tag$1"; return 1; }
  done
  for batch in 128 64; do
    case $batch in
      128) tag=b128-30k steps=30001 every=5000 ;;
      64) tag=b64-60k steps=60001 every=10000 ;;
    esac
    sfx=$1
    wait_gpu_idle && read_batch "$batch" "$WORKERS" || return 1
    for frac in "${FRACS[@]}"; do
      short_train HEAD_SMOKE "$NAME-b$batch-head-f$frac-$STAMP" "$batch" "$frac" "$DEVICES" "$WORKERS" "$every"; rc=$?
      [ $rc -eq $OOM ] && continue
      [ $rc -eq 0 ] || return 1
      train formal "$NAME-$tag$sfx" "$batch" "$frac" --devices "$DEVICES" --num-workers "$WORKERS" \
        --steps "$steps" --warmup "$every" --save-interval "$every"; rc=$?
      [ $rc -eq $OOM ] || return $rc
      sfx=$(next_suffix "$sfx")
    done
    [ $batch -eq 128 ] && decide "key=$KEY action=fallback from=128 to=64 steps=60001 reason=gpu_oom_both_fracs"
  done
  decide "key=$KEY action=stop reason=batch64_gpu_oom_both_fracs"
  return 1
}

run_formal() {                        # run_formal <集群> <键> <重跑后缀> [提交号]；不给提交号就用就绪标记里的
  local marker=$CTRL/READY.$2 commit=
  [ -f "$marker" ] && read -r commit <"$marker"
  if [ -z "$commit" ] || [ "${4:-$commit}" != "$commit" ]; then
    decide "key=$2 action=skip reason=not_ready marker=$marker marker_commit=${commit:-none} want=${4:-any}"
    return $SKIP
  fi
  decide "key=$2 action=begin commit=$commit suffix=${3:-none}"
  (setup "$1" formal "$2" "$commit" && formal "$3")
}

run_sequence() {                      # Delta：按顺序清单接力
  local list=$CTRL/sequence.txt key sfx rest i rc all=0 seen=" " swap=ok summary=
  local keys=() sfxs=()
  [ -f "$list" ] || die "缺顺序清单 $list"
  while read -r key sfx rest || [ -n "$key" ]; do
    [[ -z $key || $key == \#* ]] && continue
    check_key "$key"; check_suffix "$sfx"
    [ -z "$rest" ] || die "顺序清单每行只能是「训练键 [-r2]」：$key $sfx $rest"
    [[ $seen != *" $key "* ]] || die "顺序清单里 $key 重复"
    [[ $key != swap || $seen != *" yi "* ]] || die "顺序清单里换帧版必须排在乙前面"
    seen+="$key "; keys+=("$key"); sfxs+=("$sfx")
  done <"$list"
  [ ${#keys[@]} -gt 0 ] || die "顺序清单是空的"
  decide "sequence=$(IFS=,; echo "${keys[*]}")"
  for i in "${!keys[@]}"; do
    key=${keys[i]}
    if [ "$key" = yi ] && [ "$swap" != ok ]; then
      decide "key=yi action=skip reason=swap_not_finished"
      rc=$SKIP
    else
      run_formal delta "$key" "${sfxs[i]}"; rc=$?
    fi
    [ "$key" = swap ] && [ $rc -ne 0 ] && swap=bad
    case $rc in 0) summary+=" $key=ok" ;; "$SKIP") summary+=" $key=skipped" ;; *) summary+=" $key=failed" ;; esac
    [ $rc -eq 0 ] || all=1
  done
  decide "summary$summary"
  return $all
}

main() {
  [ $# -eq 0 ] && { run_sequence; return; }
  [ $# -eq 4 ] || [ $# -eq 5 ] || die "用法：run.sh <gl|delta> <first-batch|smoke|formal> <orig|swap|yi> <提交号> [-r2]"
  [[ $1 == gl || $1 == delta ]] || die "集群只能是 gl、delta：'$1'"
  check_key "$3"; check_suffix "${5:-}"
  case $2 in
    first-batch) (setup "$@" && read_batch 128 2) ;;
    smoke) (setup "$@" && smoke) ;;
    formal) run_formal "$1" "$3" "${5:-}" "$4" ;;
    *) die "档位只能是 first-batch、smoke、formal：'$2'" ;;
  esac
}

main "$@"; exit                       # 写在一行：运行期间不再回头读本文件
