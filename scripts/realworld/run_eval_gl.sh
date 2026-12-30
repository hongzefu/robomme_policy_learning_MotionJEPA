#!/usr/bin/env bash
# 在已批准的 Great Lakes 占位作业内，回放通过后启动回环服务。
set -euo pipefail

if [[ $# != 4 ]]; then
    echo "用法: $0 作业号 jia|yi 代码目录 端口" >&2
    exit 2
fi
expected_job=$1
model=$2
code_dir=$3
port=$4
root=/nfs/turbo/coe-chaijy-unreplicated/hongzefu/motionmem-data-collect
environment=$root/rw_env

if [[ ! $expected_job =~ ^[0-9]+$ ]]; then
    echo "GL_EVAL=FAIL 作业号须为数字" >&2
    exit 2
fi
case "$model" in
    jia)
        config=mme_vla_suite_rw_jia
        checkpoint=$root/rw_checkpoints/$config/rw-jia-swap-b128-30k/25000
        ;;
    yi)
        config=rw_yi_swap_e2e8
        checkpoint=$root/rw_checkpoints/$config/rw-yi-swap-e2e8-b128-30k/25000
        ;;
    *) echo "GL_EVAL=FAIL 未知模型 $model" >&2; exit 2 ;;
esac
if [[ ! $port =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
    echo "GL_EVAL=FAIL 端口须在 1–65535" >&2
    exit 2
fi
host=$(hostname -s)
if [[ -z ${SLURM_JOB_ID:-} || $SLURM_JOB_ID != "$expected_job" || $host != gl* ]]; then
    echo "GL_EVAL=FAIL job=${SLURM_JOB_ID:-none} host=$host" >&2
    exit 2
fi
if [[ -z ${CUDA_VISIBLE_DEVICES:-} || $CUDA_VISIBLE_DEVICES == *,* ]]; then
    echo "GL_EVAL=FAIL 本步骤需要 Slurm 分配一张卡" >&2
    exit 2
fi
if ! code_dir=$(realpath -e -- "$code_dir") || [[ $code_dir != "$root/"* || ! -d $code_dir ]]; then
    echo "GL_EVAL=FAIL 代码必须在本项目 Turbo 路径下" >&2
    exit 2
fi
log_dir=$environment/logs
mkdir -p "$log_dir"
log=$log_dir/eval-${expected_job}-${SLURM_STEP_ID:-unknown}-${model}-${port}.log
exec > >(tee "$log") 2>&1
trap 'status=$?; printf "EXIT_CODE=%s\n" "$status"' EXIT

unset CONDA_PREFIX VIRTUAL_ENV JAX_PLATFORMS
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$code_dir/src" PYTHONUNBUFFERED=1
export UV_CACHE_DIR="$environment/cache/uv" UV_LINK_MODE=copy
export OPENPI_DATA_HOME="$environment/v1-store/models"
export MMEVLA_V1_STORE="$environment/v1-store"
export MMEVLA_FRAMESAMP_SOURCE="$root/rw_v1/source"
export MMEVLA_FRAMESAMP_MANIFEST="$root/rw_v1/manifest.json"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_HOME="$MMEVLA_V1_STORE/cache/hf" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

python="$environment/policy_learning/.venv/bin/python"
if [[ ! -x $python || ! -d $checkpoint/params ]]; then
    echo "GL_EVAL=FAIL 缺固定 Python 或 25k 存档" >&2
    exit 2
fi
if [[ $model == yi ]]; then
    if [[ ! -x $MMEVLA_V1_STORE/venvs/wan/bin/python ]]; then
        echo "GL_EVAL=FAIL 缺乙模型在线编码环境" >&2
        exit 2
    fi
    export MMEVLA_MOTION_ONLINE_GPU="$CUDA_VISIBLE_DEVICES"
    export MMEVLA_MOTION_STORE="$root/rw_v1/motion_wan/store"
fi
cd "$code_dir"
printf 'GL_EVAL=START job=%s step=%s host=%s gpu=%s config=%s ckpt=%s port=%s\n' \
    "$SLURM_JOB_ID" "${SLURM_STEP_ID:-unknown}" "$host" "$CUDA_VISIBLE_DEVICES" "$config" "$checkpoint" "$port"
uv run --no-project --offline "$python" -u -B scripts/realworld/serve_yi.py \
    --config "$config" --ckpt "$checkpoint" --warmup-root "$root/rw_v1" --port "$port" --replay-check
