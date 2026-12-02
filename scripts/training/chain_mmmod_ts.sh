#!/usr/bin/env bash
# 1202 计划（1202-4task-mmmod-trainseed-50k-plan.md 第一部分 §3.6–3.9、第二部分一节 G5 / 三节）的触发链：
# MotionMEM 512+160 modulation 只换训练 seed 重训两次（ts2026、ts100），训练 → G5 → 上传（后台）→ 评估 → 汇总。
#
# 用法（由主会话在 tmux mmts-chain 里、从评估 worktree 运行；训练期间主检出 detach 在 2f104731，没有本脚本）：
#   bash <EVAL_WT>/scripts/training/chain_mmmod_ts.sh <S1_RUNNER 绝对路径> <EVAL_WT 绝对路径> [--dry-run]
# 内部子命令（链自己调用，也可单独用于补跑；都在 EVAL_WT 内执行）：
#   chain_mmmod_ts.sh --g5   <EVAL_WT> <2026|100> [--dry-run]       G5：check_checkpoint + 评估加载冒烟 → MMTS_G5=PASS run=…
#   chain_mmmod_ts.sh --eval <EVAL_WT> <2026|100> <seed> [--dry-run] 单跑一次 692 局评估 → MMTS_EVAL=PASS run=…
#   chain_mmmod_ts.sh --env-check <日志> <参考日志>               只读：两份日志首个 EVAL_ENV 头行比对（除 seed）
#
# 步骤（严格按序；用户 12-01 指定顺序 + 起跑前审查修正：mm-mod 不做同卡配对，6 次评估全部单跑）：
#   preflight（每次都跑）→ train_2026 → g5_2026 → up_2026 → eval_2026_s7 → fallback（兜底判断）→ train_100 → g5_100
#   → up_100 → eval_100_s7 → eval_2026_s0 → eval_2026_s42 → eval_100_s0 → eval_100_s42 → summary
#   train_<ts>   S1 runner --seed <ts>，输出 tee -a 到 v1-store/logs/<run>.log，末尾追加 EXIT_CODE=；
#                判据 rc=0、输出含 MMTS_TRAIN=PASS run=<run>、日志末个 EXIT_CODE=0、10 份 ckpt（5000…50000）落盘完成
#   g5_<ts>      本脚本 --g5（check_checkpoint.py 须 PARAM_TREE_EXACT=PASS n_ckpt=65 且 HISTORY_CONFIG=PASS … MOTION_ENABLED=PASS；
#                再 local_692_pool.sh --g6b <ckpt 50000> 7 → EVAL_LOAD_SMOKE.txt 首行含 handshake=PASS 与 episodes=1；
#                share2（写死的同卡 2 片×0.45）只记录不判，正式评估为 24×3×0.2）→ MMTS_G5=PASS run=<run>
#   up_<ts>      起后台 tmux mmts-up2026 / mmts-up100 跑 run_mmts_ckpt_export.sh（只传 50000），不阻塞链；
#                日志 v1-store/logs/mmts-up<ts>.log，完成行 HF_VERIFY=PASS（由主会话 Monitor，链不等它）
#   eval_<ts>_s<seed>  本脚本 --eval：Table I mm-mod 口径单跑（照抄 t1s-lib.sh 的 run() 与 t1s-fix2.sh 的 s42-r3 取值
#                EVAL_SHARDS=24 EVAL_PER_GPU=3 EVAL_MEM_FRACTION=0.2），起跑前用 DRY_RUN=1 取 EVAL_ENV 头行、
#                结束后再取正式日志头行，两次都与 t1s-mm-mod-s42-r3.log 头行比对（只除 seed，分片字段严格比较），不一致即 FAIL；
#                判据 EVAL692.txt 首行 EVAL692=PASS 且 episodes=692
#   fallback     train_100 尚未 PASS 且当前时刻晚于 MMTS_TS100_DEADLINE_UTC（缺省 2026-12-04T08:00:00Z = 美东 12-04 03:00）时，
#                打印 MMTS_FALLBACK=SKIP_TS100 reason=deadline，跳过 train_100 / g5_100 / up_100 / eval_100_*，
#                summary 只接受 MMTS_3SEED=PARTIAL rows=2 cells=6/9 missing=ts100 三格（且不写 summary.pass）；
#                否则打印 MMTS_FALLBACK=CONTINUE
#   train_<ts> 起跑前只读预判：10 份 ckpt 落盘完成且日志有 MMTS_TRAIN=PASS 与末个 EXIT_CODE=0 → 写标记 SKIP，不再调 runner
#   summary 前对 mmts-up<ts>.log 做软检查，缺 HF_VERIFY=PASS 只打印 MMTS_UP_WARN、不阻塞
#   summary      mmts_3seed_summary.py --out <EVAL_WT>/docs/training-doc/mmts-3seed-1202 → MMTS_3SEED=PASS（或兜底 PARTIAL）
# 状态目录 $MAIN/v1-store/jobs/mmts-1202/chain-state：每步 PASS 后写 <步骤>.pass（内含判定行），重跑时已有标记的步骤跳过；
#   每步输出另 tee 一份到 chain-state/<步骤>.<UTC>.out。
# 日志行：MMTS_STEP=<名> START|PASS|FAIL|SKIP <UTC>；任一步 FAIL 打印 MMTS_CHAIN=FAIL step=<名> 并非 0 退出；
#   全部完成打印 MMTS_CHAIN=DONE <UTC>。
# 每个 GPU 步骤（train / g5 / eval）前等 8 卡显存都为 0 MiB（每 60 s 查一次、至多 30 次，照抄 chain_4task_fs4x4.sh）。
# --dry-run：只打印步骤与将执行的命令（评估 / G5 另以子命令 --dry-run 打印含完整环境变量的内层命令），
#   不跑 runner / 评估 / 上传、不查 GPU、不写任何文件；已有状态标记照常只读判定 SKIP。
#   测试钩子（只允许与 --dry-run 同用）：MMTS_CHAIN_STORE=<目录> 替换 $MAIN/v1-store。
# 评估复跑：local_692_pool.sh 拒绝覆盖已存在的评估目录；某次评估 FAIL 后要重跑时，主会话设 MMTS_EVAL_SUFFIX=-r2
#   （照抄 t1s-lib.sh 的 T1S_SUFFIX）再起链，RUN_NAME 变为 mmts-ts<ts>-s<seed>-r2；汇总脚本按同前缀取通过的那次。
# 不吞退出码：不用 || true / set +e。
set -uo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
MAIN=/scratch/hongze/robomme_policy_learning_MotionJEPA
POLICY=perceptual-framesamp-modul-8frame-8x8-motion
EVAL_SHARDS_V=24; EVAL_PER_GPU_V=3; EVAL_MEM_FRACTION_V=0.2   # 以 t1s-fix2.sh 与 t1s-mm-mod-s42-r3.log 的实际取值为准
ENTRY=scripts/evaluation/local_692_pool.sh
FILT='LOCAL692_START|LOCAL692_DONE|EVAL692=|EVAL_LOAD_SMOKE=|SHARD_EXIT_CODE=[1-9]|SLOT_REFUSED|拒绝|停止起跑|未在占位文件登记|不属于已登记分片|Traceback|out of memory|RESOURCE_EXHAUSTED|E0_GATE=FAIL'
FORMAL_CKPTS=(5000 10000 15000 20000 25000 30000 35000 40000 45000 50000)
DEADLINE_UTC="${MMTS_TS100_DEADLINE_UTC:-2026-12-04T08:00:00Z}"
GPU_LIMIT_MIB=1; GPU_POLL_S=60; GPU_POLL_N=30

utc() { date -u +%FT%TZ; }
q() { printf '%q' "$1"; }
run_of() { echo "v2-1600ep-m8x8-modul-motion-b128-50k-ts$1"; }
bucket_of() { echo "HongzeFu/robomme-vla-4task-modul-motion-50k-ts$1-v1"; }
pp(){ echo "$1/src:$1:$1/third_party/robomme_benchmark/src:$1/packages/openpi-client/src"; }   # 照抄 t1s-lib.sh

set_store() {  # $1 = DRY
  STORE_ROOT="$MAIN/v1-store"
  if [ -n "${MMTS_CHAIN_STORE:-}" ]; then
    [ "$1" = 1 ] || { echo "错误: MMTS_CHAIN_STORE 只允许与 --dry-run 同用" >&2; exit 2; }
    STORE_ROOT="$MMTS_CHAIN_STORE"
  fi
  TR="$STORE_ROOT/train-runs/mme_vla_suite_b128_80k"
  LOGS="$STORE_ROOT/logs"
  JOBS="$STORE_ROOT/jobs/mmts-1202"
  STATE="$JOBS/chain-state"
  REF_LOG="$STORE_ROOT/logs/t1s-mm-mod-s42-r3.log"
}

check_ts() { case "$1" in 2026|100) : ;; *) echo "错误: ts 只接受 2026|100，收到 $1" >&2; exit 2 ;; esac; }

# EVAL_ENV 头行归一化：只去掉 seed=（头行里不含 run 名与日志路径）；分片字段 SHARDS / PER_GPU / MEM_FRACTION /
# LOCAL_GPU_SHARE / XLA_PYTHON_CLIENT_MEM_FRACTION 严格比较——参考头行 s42-r3 本身就是 24/3/0.2（合入前审查 F1）
env_norm() {
  tr ' ' '\n' <<< "$1" | grep -vE '^seed=' \
    | grep -v '^$' | tr '\n' ' '
}
first_eval_env() { grep -m1 '^EVAL_ENV ' "$1" 2>/dev/null; }
env_compare() {  # $1 本次头行 $2 标签；与参考头行比对，打印判定，返回 0/1
  local ref got_n ref_n
  ref="$(first_eval_env "$REF_LOG")"
  [ -n "$ref" ] || { echo "MMTS_EVAL_ENV=FAIL $2 reason=ref_missing ref=$REF_LOG"; return 1; }
  [ -n "$1" ] || { echo "MMTS_EVAL_ENV=FAIL $2 reason=eval_env_missing"; return 1; }
  got_n="$(env_norm "$1")"; ref_n="$(env_norm "$ref")"
  if [ "$got_n" = "$ref_n" ]; then echo "MMTS_EVAL_ENV=PASS $2 ref=$REF_LOG"; return 0; fi
  echo "MMTS_EVAL_ENV=FAIL $2 reason=mismatch"
  echo "  本次: $got_n"
  echo "  参考: $ref_n"
  return 1
}

check_v1store() {  # $1 = EVAL_WT
  local got; got="$(readlink -f "$1/v1-store" 2>/dev/null)"
  [ "$got" = "$(readlink -f "$MAIN/v1-store")" ] || { echo "拒绝：$1/v1-store 未指向主检出 v1-store（readlink=$got）"; return 1; }
}

eval_first_line() { local f="$1/EVAL692.txt"; [ -f "$f" ] && head -1 "$f" || echo missing; }
is_pass() { local l; l="$(eval_first_line "$1")"; [[ "$l" == EVAL692=PASS* && " $l " == *" episodes=692 "* ]]; }

# ════════ 子命令 --eval <EVAL_WT> <ts> <seed> [--dry-run] ════════
sub_eval() {
  local W="$1" ts="$2" seed="$3" dry="${4:-0}" run ck nm evroot envlog line
  check_ts "$ts"; [[ "$seed" =~ ^[0-9]+$ ]] || { echo "错误: seed 须为非负整数 $seed" >&2; exit 2; }
  set_store "$dry"
  run="$(run_of "$ts")"; ck="$MAIN/v1-store/train-runs/mme_vla_suite_b128_80k/$run/50000"
  nm="mmts-ts$ts-s$seed${MMTS_EVAL_SUFFIX:-}"
  evroot="$W/v1-store/evaluation/$nm"
  # 配对用变量与 POLICY_CONFIG 从调用环境里清掉，防止外部残留改变口径（合入前审查 F1）
  local UNSET=(-u EVAL_GPU_CAP -u EVAL_SLOT_DIR -u EVAL_SHARD_BASE -u POLICY_CONFIG)
  local ENVV=(PYTHONPATH="$(pp "$W")" POLICY=$POLICY EVAL_SHARDS=$EVAL_SHARDS_V EVAL_PER_GPU=$EVAL_PER_GPU_V EVAL_MEM_FRACTION=$EVAL_MEM_FRACTION_V)
  local cmd_env="cd $(q "$W") && MMEVLA_V1_STORE=$MAIN/v1-store env ${UNSET[*]} ${ENVV[*]} RUN_NAME=$nm PYTHONUNBUFFERED=1 bash $ENTRY $ck $seed"
  if [ "$dry" = 1 ]; then
    echo "DRY eval run=$nm ts=$ts seed=$seed ckpt=$ck（父目录名 = RUNS 键 $run）"
    echo "DRY eval 预检: ${cmd_env/PYTHONUNBUFFERED=1/DRY_RUN=1} > $LOGS/$nm.envcheck.log；取 EVAL_ENV 头行与 $REF_LOG 头行比对（除 seed）"
    echo "DRY eval 正式: $cmd_env 2>&1 | tee $LOGS/$nm.log | grep --line-buffered -E <FILT> | sed -u 's|^|[$nm] |'"
    echo "DRY eval 判据: $evroot/EVAL692.txt 首行 EVAL692=PASS episodes=692；正式日志 EVAL_ENV 头行再比对一次"
    echo "MMTS_EVAL=DRY run=$nm"
    return 0
  fi
  export MMEVLA_V1_STORE="$MAIN/v1-store"
  check_v1store "$W" || { echo "MMTS_EVAL=FAIL run=$nm reason=v1store_link"; return 1; }
  if is_pass "$evroot"; then   # 已通过的评估：仍对其正式日志头行再比一次（合入前审查 F4）
    env_compare "$(first_eval_env "$LOGS/$nm.log")" "run=$nm phase=skip" \
      || { echo "MMTS_EVAL=FAIL run=$nm reason=eval_env_mismatch phase=skip"; return 1; }
    echo "MMTS_EVAL=PASS run=$nm skipped=already_pass $(eval_first_line "$evroot")"; return 0
  fi
  [ -d "$ck/params" ] || { echo "MMTS_EVAL=FAIL run=$nm reason=ckpt_missing ckpt=$ck"; return 1; }
  mkdir -p "$LOGS"
  envlog="$LOGS/$nm.envcheck.log"
  echo "MMTS_EVAL_START run=$nm ts=$ts seed=$seed ckpt=$ck $(utc)"
  ( cd "$W" && env "${UNSET[@]}" "${ENVV[@]}" RUN_NAME="$nm" DRY_RUN=1 bash "$ENTRY" "$ck" "$seed" ) > "$envlog" 2>&1
  local drc=$?
  [ "$drc" = 0 ] || { echo "MMTS_EVAL=FAIL run=$nm reason=dry_run_rc=$drc log=$envlog"; return 1; }
  env_compare "$(first_eval_env "$envlog")" "run=$nm phase=dry" || { echo "MMTS_EVAL=FAIL run=$nm reason=eval_env_mismatch phase=dry"; return 1; }
  ( cd "$W" && env "${UNSET[@]}" "${ENVV[@]}" RUN_NAME="$nm" PYTHONUNBUFFERED=1 bash "$ENTRY" "$ck" "$seed" 2>&1 \
      | tee "$LOGS/$nm.log" | grep --line-buffered -E "$FILT" | sed -u "s|^|[$nm] |" )
  env_compare "$(first_eval_env "$LOGS/$nm.log")" "run=$nm phase=run" || { echo "MMTS_EVAL=FAIL run=$nm reason=eval_env_mismatch phase=run"; return 1; }
  line="$(eval_first_line "$evroot")"
  if is_pass "$evroot"; then echo "MMTS_EVAL=PASS run=$nm $line"; return 0; fi
  echo "MMTS_EVAL=FAIL run=$nm eval692=$line log=$LOGS/$nm.log"; return 1
}

# G5 两处判据（单测按函数体抽出直接调用）
g5_ck_judge() {  # $1 run $2 rc $3 check_checkpoint 日志
  if [ "$2" != 0 ] || ! grep -qE '^PARAM_TREE_EXACT=PASS .*n_ckpt=65 ' "$3" \
     || ! grep -qE '^HISTORY_CONFIG=PASS .*MOTION_ENABLED=PASS' "$3"; then
    echo "MMTS_G5=FAIL run=$1 reason=check_checkpoint rc=$2 log=$3"; return 1
  fi
}
# share2 是 local_692_pool.sh --g6b 写死的同卡 2 片 × 显存 0.45，mm-mod 在此配置 SAPIEN OOM；
# 正式评估为 24 片×每卡 3 片×0.2，故只判 handshake=PASS 与 episodes=1，share2 原样记录不判
g5_smoke_judge() {  # $1 run $2 g6b 名 $3 EVAL_LOAD_SMOKE.txt $4 日志
  local line s2
  line="$( [ -f "$3" ] && head -1 "$3" || echo missing)"
  if [[ " $line " == *" handshake=PASS "* && " $line " == *" episodes=1 "* ]]; then
    s2="$(tr ' ' '\n' <<< "$line" | grep -m1 '^share2=' | cut -d= -f2-)"
    echo "MMTS_G5=PASS run=$1 g6b=$2 share2=${s2:-missing}(不判，正式评估为 24×3×0.2) eval_load_smoke=[$line]"; return 0
  fi
  echo "MMTS_G5=FAIL run=$1 g6b=$2 eval_load_smoke=$line log=$4"; return 1
}

# ════════ 子命令 --g5 <EVAL_WT> <ts> [--dry-run] ════════
sub_g5() {
  local W="$1" ts="$2" dry="${3:-0}" run ck base n nm cklog f
  check_ts "$ts"; set_store "$dry"
  run="$(run_of "$ts")"; ck="$MAIN/v1-store/train-runs/mme_vla_suite_b128_80k/$run/50000"
  local ENVV=(PYTHONPATH="$(pp "$W")" POLICY=$POLICY)
  base="mmts-g6b-ts$ts"
  if [ "$dry" = 1 ]; then
    echo "DRY g5 ① cd $(q "$W") && source scripts/evaluation/env.sh && MMEVLA_V1_STORE=$MAIN/v1-store env ${ENVV[*]} JAX_PLATFORMS=cpu \"\${SERVER_UV[@]}\" scripts/evaluation/check_checkpoint.py $ck"
    echo "DRY g5   判据: PARAM_TREE_EXACT=PASS（n_ckpt=65）与 HISTORY_CONFIG=PASS … MOTION_ENABLED=PASS"
    echo "DRY g5 ② cd $(q "$W") && MMEVLA_V1_STORE=$MAIN/v1-store env ${ENVV[*]} RUN_NAME=$base-r<n> PYTHONUNBUFFERED=1 bash $ENTRY --g6b $ck 7"
    echo "DRY g5   判据: <EVAL_WT>/v1-store/evaluation/$base-r<n>/EVAL_LOAD_SMOKE.txt 首行含 handshake=PASS 与 episodes=1（share2 只记录不判）"
    echo "MMTS_G5=DRY run=$run"
    return 0
  fi
  export MMEVLA_V1_STORE="$MAIN/v1-store"
  check_v1store "$W" || { echo "MMTS_G5=FAIL run=$run reason=v1store_link"; return 1; }
  [ -d "$ck/params" ] || { echo "MMTS_G5=FAIL run=$run reason=ckpt_missing ckpt=$ck"; return 1; }
  n=1
  while [ -e "$W/v1-store/evaluation/$base-r$n" ] || [ -e "$LOGS/$base-r$n.log" ]; do n=$((n + 1)); done
  nm="$base-r$n"; cklog="$LOGS/$nm-check_checkpoint.log"
  mkdir -p "$LOGS"
  echo "MMTS_G5_START run=$run g6b=$nm ckpt=$ck $(utc)"
  ( cd "$W" && source scripts/evaluation/env.sh && env "${ENVV[@]}" JAX_PLATFORMS=cpu "${SERVER_UV[@]}" \
      scripts/evaluation/check_checkpoint.py "$ck" ) 2>&1 | tee "$cklog"
  local rc=${PIPESTATUS[0]}
  g5_ck_judge "$run" "$rc" "$cklog" || return 1
  ( cd "$W" && env "${ENVV[@]}" RUN_NAME="$nm" PYTHONUNBUFFERED=1 bash "$ENTRY" --g6b "$ck" 7 2>&1 \
      | tee "$LOGS/$nm.log" | grep --line-buffered -E "$FILT" | sed -u "s|^|[$nm] |" )
  f="$W/v1-store/evaluation/$nm/EVAL_LOAD_SMOKE.txt"
  g5_smoke_judge "$run" "$nm" "$f" "$LOGS/$nm.log"
}

case "${1:-}" in
  --env-check)   # 只读：<日志> <参考日志>，比对两者首个 EVAL_ENV 头行（除 seed）
    [ $# -eq 3 ] || { echo "用法: $0 --env-check <日志> <参考日志>" >&2; exit 2; }
    REF_LOG="$3"; env_compare "$(first_eval_env "$2")" "log=$2"; exit $? ;;
  --eval)
    [ $# -ge 4 ] || { echo "用法: $0 --eval <EVAL_WT> <2026|100> <seed> [--dry-run]" >&2; exit 2; }
    d=0; [ "${5:-}" = --dry-run ] && d=1
    sub_eval "$2" "$3" "$4" "$d"; exit $? ;;
  --g5)
    [ $# -ge 3 ] || { echo "用法: $0 --g5 <EVAL_WT> <2026|100> [--dry-run]" >&2; exit 2; }
    d=0; [ "${4:-}" = --dry-run ] && d=1
    sub_g5 "$2" "$3" "$d"; exit $? ;;
esac

# ════════ 主链 ════════
usage() { printf '用法: %s <S1_RUNNER 绝对路径> <EVAL_WT 绝对路径> [--dry-run]\n' "$0" >&2; exit 2; }
RUNNER="${1:-}"; EVAL_WT="${2:-}"
[ -n "$RUNNER" ] && [ -n "$EVAL_WT" ] || usage
shift 2
DRY=0
while [ $# -gt 0 ]; do case "$1" in --dry-run) DRY=1; shift ;; *) usage ;; esac; done
[[ "$RUNNER" == /* && "$EVAL_WT" == /* ]] || { echo "错误: RUNNER 与 EVAL_WT 须为绝对路径" >&2; exit 2; }
DEADLINE_EPOCH="$(date -u -d "$DEADLINE_UTC" +%s 2>/dev/null)" || { echo "错误: MMTS_TS100_DEADLINE_UTC 无法解析: $DEADLINE_UTC" >&2; exit 2; }
set_store "$DRY"
STEPS=(preflight train_2026 g5_2026 up_2026 eval_2026_s7 fallback train_100 g5_100 up_100 eval_100_s7
       eval_2026_s0 eval_2026_s42 eval_100_s0 eval_100_s42 summary)
SUMMARY_OUT="$EVAL_WT/docs/training-doc/mmts-3seed-1202"

chain_fail() { echo "MMTS_CHAIN=FAIL step=$1 ${2:-}"; exit 1; }
log_exit() { local v; v="$(sed -n 's/^EXIT_CODE=\([0-9][0-9]*\)$/\1/p' "$1" 2>/dev/null | tail -n 1)"; echo "${v:-missing}"; }
ckpt_ready() { [ -f "$1/$2/_CHECKPOINT_METADATA" ] && ! compgen -G "$1/$2.orbax-checkpoint-tmp*" > /dev/null; }

gpu_wait() {  # 照抄 chain_4task_fs4x4.sh
  if [ "$DRY" = 1 ]; then
    echo "DRY gpu_wait before=$1: nvidia-smi --query-gpu=memory.used（8 卡都 < ${GPU_LIMIT_MIB} MiB；每 ${GPU_POLL_S}s 一次，至多 ${GPU_POLL_N} 次）"
    return 0
  fi
  local n used ngpu busy
  for n in $(seq 1 "$GPU_POLL_N"); do
    if used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; then
      ngpu="$(printf '%s\n' "$used" | grep -cE '^[[:space:]]*[0-9]+[[:space:]]*$')"
      busy="$(printf '%s\n' "$used" | awk -v L="$GPU_LIMIT_MIB" '$1+0 >= L {c++} END {print c+0}')"
      if [ "$ngpu" = 8 ] && [ "$busy" = 0 ]; then echo "MMTS_GPU_IDLE before=$1 $(utc)"; return 0; fi
      echo "  GPU 未空闲（before=$1 第 $n/$GPU_POLL_N 次 ngpu=$ngpu busy=$busy used_mib=$(printf '%s' "$used" | tr -s '[:space:]' ',')）"
    else
      echo "  nvidia-smi 失败（before=$1 第 $n/$GPU_POLL_N 次）"
    fi
    [ "$n" -lt "$GPU_POLL_N" ] && sleep "$GPU_POLL_S"
  done
  echo "MMTS_STEP=$1 FAIL $(utc)"
  chain_fail "$1" "gpu_wait 8 卡 ${GPU_POLL_N} 分钟内未全部空闲"
}

OUT=""
run_cmd() {  # $1 = 已转义好的命令串
  if [ "$DRY" = 1 ]; then echo "DRY cmd: $1"; return 0; fi
  echo "MMTS_CMD $1"
  bash -c "$1" 2>&1 | tee -a "$OUT"
  return "${PIPESTATUS[0]}"
}
# 已有 PASS 标记的步骤跳过（返回 0 = 已跳过）
skip_if_pass() {
  if [ -f "$STATE/$1.pass" ]; then echo "MMTS_STEP=$1 SKIP pass_marker=$STATE/$1.pass $(utc)"; return 0; fi
  return 1
}
step_begin() {
  echo "MMTS_STEP=$1 START $(utc)"
  if [ "$DRY" = 0 ]; then mkdir -p "$STATE"; OUT="$STATE/$1.$(date -u +%Y%m%dT%H%M%SZ).out"; : > "$OUT"; fi
}
step_end() {  # $1 名 $2 rc $3 判定行 [$4=nomark 不写 .pass]
  if [ "$2" = 0 ]; then
    echo "MMTS_STEP=$1 PASS $(utc)"
    [ "$DRY" = 0 ] && [ "${4:-}" != nomark ] && printf 'step=%s utc=%s out=%s\n%s\n' "$1" "$(utc)" "$OUT" "${3:-}" > "$STATE/$1.pass"
    return 0
  fi
  echo "MMTS_STEP=$1 FAIL $(utc)"
  chain_fail "$1" "rc=$2${OUT:+ out=$OUT}"
}

trained_done() {  # $1 run $2 日志：只读
  local s
  [ -f "$2" ] && grep -qE "^MMTS_TRAIN=PASS run=$1( |$)" "$2" && [ "$(log_exit "$2")" = 0 ] || return 1
  for s in "${FORMAL_CKPTS[@]}"; do ckpt_ready "$TR/$1" "$s" || return 1; done
  return 0
}
do_train() {  # $1 ts
  local name="train_$1" run log cmd rc pass_line="" s
  skip_if_pass "$name" && return 0
  run="$(run_of "$1")"; log="$LOGS/$run.log"
  # 只读预判（合入前审查 F2）：10 份 ckpt 落盘完成、日志含 MMTS_TRAIN=PASS run=<run> 且末个 EXIT_CODE=0 → 直接写标记并 SKIP
  if trained_done "$run" "$log"; then
    pass_line="$(grep -E "^MMTS_TRAIN=PASS run=$run( |$)" "$log" | tail -n 1)"
    echo "MMTS_STEP=$name SKIP reason=already_trained run=$run $(utc)"
    if [ "$DRY" = 0 ]; then mkdir -p "$STATE"; printf 'step=%s utc=%s out=%s\n%s\n' "$name" "$(utc)" "$log" "$pass_line" > "$STATE/$name.pass"; fi
    return 0
  fi
  gpu_wait "$name"; step_begin "$name"
  cmd="set -o pipefail; mkdir -p $(q "$LOGS"); echo \"MMTS_TRAIN_LOG_BEGIN \$(date -u +%FT%TZ)\" >> $(q "$log"); PYTHONUNBUFFERED=1 bash $(q "$RUNNER") --seed $1 2>&1 | tee -a $(q "$log"); rc=\${PIPESTATUS[0]}; echo \"EXIT_CODE=\$rc\" >> $(q "$log"); exit \$rc"
  if run_cmd "$cmd"; then rc=0; else rc=$?; fi
  if [ "$DRY" = 1 ]; then
    echo "DRY verify: 输出含 MMTS_TRAIN=PASS run=$run；$log 末个 EXIT_CODE=0；$TR/$run/{5000…50000} 共 10 份落盘完成"
  elif [ "$rc" = 0 ]; then
    pass_line="$(grep -E "^MMTS_TRAIN=PASS run=$run( |$)" "$OUT" | tail -n 1)"
    [ -n "$pass_line" ] || { echo "  runner 输出缺 MMTS_TRAIN=PASS run=$run"; rc=90; }
    [ "$rc" = 0 ] && [ "$(log_exit "$log")" != 0 ] && { echo "  $log 末个 EXIT_CODE=$(log_exit "$log")"; rc=91; }
    if [ "$rc" = 0 ]; then
      for s in "${FORMAL_CKPTS[@]}"; do ckpt_ready "$TR/$run" "$s" || { echo "  $TR/$run/$s 未落盘完成"; rc=92; break; }; done
    fi
  fi
  step_end "$name" "$rc" "$pass_line"
}

do_judged() {  # $1 名 $2 命令 $3 判定正则 $4 gpu|cpu [$5 dry 时额外打印内层命令的命令] [$6=nomark]
  local name="$1" cmd="$2" re="$3" pass_line="" rc
  skip_if_pass "$name" && return 0
  [ "$4" = gpu ] && gpu_wait "$name"
  step_begin "$name"
  if run_cmd "$cmd"; then rc=0; else rc=$?; fi
  if [ "$DRY" = 1 ]; then
    [ -n "${5:-}" ] && bash -c "$5"
    echo "DRY verify: 输出须含 /$re/"
  elif [ "$rc" = 0 ]; then
    pass_line="$(grep -E "$re" "$OUT" | tail -n 1)"
    [ -n "$pass_line" ] || { echo "  输出缺判定行 /$re/"; rc=93; }
  fi
  step_end "$name" "$rc" "$pass_line" "${6:-}"
}

do_upload() {  # $1 ts：起后台 tmux，不等
  local name="up_$1" run bucket sess log cmd rc=0
  skip_if_pass "$name" && return 0
  run="$(run_of "$1")"; bucket="$(bucket_of "$1")"; sess="mmts-up$1"; log="$LOGS/mmts-up$1.log"
  step_begin "$name"
  cmd="set -o pipefail; PYTHONUNBUFFERED=1 bash $(q "$EVAL_WT/scripts/dataset/hf_export/run_mmts_ckpt_export.sh") $run $bucket 2>&1 | tee -a $(q "$log"); echo \"EXIT_CODE=\$?\" >> $(q "$log")"
  if [ "$DRY" = 1 ]; then
    echo "DRY cmd: tmux new-session -d -s $sess $(q "$cmd")"
    echo "DRY verify: tmux has-session -t '=$sess'；完成行 HF_VERIFY=PASS 由主会话 Monitor $log，链不等"
  elif tmux has-session -t "=$sess" 2>/dev/null; then
    echo "  tmux $sess 已在运行（视为已启动）"
  else
    tmux new-session -d -s "$sess" "$cmd"; rc=$?
    [ "$rc" = 0 ] && { tmux has-session -t "=$sess" 2>/dev/null || grep -q '^EXIT_CODE=' "$log" 2>/dev/null || rc=94; }
  fi
  step_end "$name" "$rc" "MMTS_UP=STARTED tmux=$sess log=$log run=$run bucket=$bucket"
}

do_eval() {  # $1 ts $2 seed
  local inner="bash $(q "$SELF") --eval $(q "$EVAL_WT") $1 $2"
  do_judged "eval_$1_s$2" "$inner" "^MMTS_EVAL=PASS run=mmts-ts$1-s$2" gpu "$inner --dry-run"
}

echo "MMTS_CHAIN_START dry=$DRY runner=$RUNNER eval_wt=$EVAL_WT store=$STORE_ROOT state=$STATE deadline=$DEADLINE_UTC $(utc)"
echo "MMTS_CHAIN_PLAN ${STEPS[*]}"

# preflight（每次都跑）
echo "MMTS_STEP=preflight START $(utc)"
pf_ok=yes
[ -f "$RUNNER" ] || { echo "  缺 S1 runner: $RUNNER"; pf_ok=no; }
for f in scripts/evaluation/local_692_pool.sh scripts/evaluation/check_checkpoint.py scripts/evaluation/mmts_3seed_summary.py \
         scripts/dataset/hf_export/run_mmts_ckpt_export.sh scripts/dataset/hf_export/run_fs4x4_ckpt_export.sh; do
  [ -f "$EVAL_WT/$f" ] || { echo "  EVAL_WT 缺 $f"; pf_ok=no; }
done
check_v1store "$EVAL_WT" > /dev/null || { echo "  $EVAL_WT/v1-store 不是指向主检出 v1-store 的软链"; pf_ok=no; }
[ -n "$(first_eval_env "$REF_LOG")" ] || { echo "  参考日志缺 EVAL_ENV 头行: $REF_LOG"; pf_ok=no; }
if [ "$DRY" = 1 ]; then
  echo "MMTS_PREFLIGHT_DRY ok=$pf_ok（dry-run 只报告不拦）"
  echo "MMTS_STEP=preflight PASS $(utc)"
elif [ "$pf_ok" = yes ]; then
  echo "MMTS_STEP=preflight PASS $(utc)"
else
  echo "MMTS_STEP=preflight FAIL $(utc)"; chain_fail preflight
fi

SKIP100=0
for s in "${STEPS[@]:1}"; do
  case "$s" in
    train_2026) do_train 2026 ;;
    g5_2026)    do_judged g5_2026 "bash $(q "$SELF") --g5 $(q "$EVAL_WT") 2026" "^MMTS_G5=PASS run=$(run_of 2026)( |$)" gpu \
                  "bash $(q "$SELF") --g5 $(q "$EVAL_WT") 2026 --dry-run" ;;
    up_2026)    do_upload 2026 ;;
    eval_2026_s7) do_eval 2026 7 ;;
    fallback)
      now="$(date -u +%s)"
      if [ ! -f "$STATE/train_100.pass" ] && [ "$now" -gt "$DEADLINE_EPOCH" ]; then
        SKIP100=1
        echo "MMTS_FALLBACK=SKIP_TS100 reason=deadline deadline=$DEADLINE_UTC now=$(utc)"
      else
        echo "MMTS_FALLBACK=CONTINUE deadline=$DEADLINE_UTC now=$(utc)"
      fi ;;
    train_100|g5_100|up_100|eval_100_s7|eval_100_s0|eval_100_s42)
      if [ "$SKIP100" = 1 ]; then echo "MMTS_STEP=$s SKIP reason=fallback $(utc)"; continue; fi
      case "$s" in
        train_100) do_train 100 ;;
        g5_100)    do_judged g5_100 "bash $(q "$SELF") --g5 $(q "$EVAL_WT") 100" "^MMTS_G5=PASS run=$(run_of 100)( |$)" gpu \
                     "bash $(q "$SELF") --g5 $(q "$EVAL_WT") 100 --dry-run" ;;
        up_100)    do_upload 100 ;;
        eval_100_s7)  do_eval 100 7 ;;
        eval_100_s0)  do_eval 100 0 ;;
        eval_100_s42) do_eval 100 42 ;;
      esac ;;
    eval_2026_s0)  do_eval 2026 0 ;;
    eval_2026_s42) do_eval 2026 42 ;;
    summary)
      # F3：上传日志软检查（只读、不阻塞）
      for ts in 2026 100; do
        [ "$ts" = 100 ] && [ "$SKIP100" = 1 ] && continue
        grep -q '^HF_VERIFY=PASS' "$LOGS/mmts-up$ts.log" 2>/dev/null \
          || echo "MMTS_UP_WARN ts=$ts log=$LOGS/mmts-up$ts.log 尚无 HF_VERIFY=PASS（不阻塞，主会话核对）"
      done
      # F5：兜底时只接受 ts2026 三格齐全、缺的恰为 ts100 三格；PARTIAL 不写 summary.pass
      sum_cmd="cd $(q "$EVAL_WT") && uv run --no-project python scripts/evaluation/mmts_3seed_summary.py --out $(q "$SUMMARY_OUT") --eval-root $(q "$EVAL_WT/v1-store/evaluation")"
      if [ "$SKIP100" = 1 ]; then
        do_judged summary "$sum_cmd" '^MMTS_3SEED=PARTIAL rows=2 cells=6/9 missing=ts100-s7,ts100-s0,ts100-s42$' cpu "" nomark
      else
        do_judged summary "$sum_cmd" '^MMTS_3SEED=PASS rows=3 seeds=3$' cpu
      fi ;;
  esac
done

if [ "$DRY" = 1 ]; then echo "MMTS_CHAIN=DRY_DONE $(utc)"; else echo "MMTS_CHAIN=DONE $(utc)"; fi
