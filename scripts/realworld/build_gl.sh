#!/bin/bash
# 真机建库，在集群作业里按阶段跑。用法：bash build_gl.sh <阶段> <片号> <提交号>
#   check     只核环境、显卡、ffmpeg，不写数据
#   speed     4 条走一遍转换到打包（写到 <数据根>-speed），逐步计时
#   convert   转换（片 0、1）          manifest  扫一次建清单和视图（片号填 0）
#   siglip    抽 SigLIP 特征（片 0、1）  finish    合并、收尾核对、256 次同卡复算（片号填 0）
#   pack      打包、全量核对、统计；纯 CPU，也可在 vail 上跑（片号填 0）
#   wan       抽 Wan latent（片 0、1）   wanpack   转表（片号填 0）
# 可用环境变量：RW_SITE（默认 gl）、RW_CODE、RW_DATA、RW_SCALE（默认 all）、RW_WORKERS（默认 3）、RW_RESUME=1（续跑本片）
set -euo pipefail
STAGE=${1:?缺阶段} SHARD=${2:?缺片号} COMMIT=${3:?缺提交号}
[[ $SHARD == 0 || $SHARD == 1 ]] || { echo "片号只能是 0 或 1" >&2; exit 2; }
LINE=jia
case $STAGE in wan | wanpack) LINE=yi ;; esac
[ "$STAGE" = wan ] && export RW_NEED_WAN=1
source "$(dirname "${BASH_SOURCE[0]}")/rw_env.sh" "${RW_SITE:-gl}" "$LINE" "$COMMIT" || exit 1
cd "$RW_CODE"
SCALE=${RW_SCALE:-all}
RESUME=()
[ "${RW_RESUME:-0}" = 1 ] && RESUME=(--resume)

step() {                       # step <名字> <命令...>：跑一步并报耗时，失败即停
  local name=$1 t0=$SECONDS; shift
  echo "STEP_BEGIN $name $(TZ=America/Detroit date '+%F %T')"
  "$@"
  echo "STEP_DONE $name seconds=$((SECONDS - t0))"
}
convert() {
  step "convert$1" "$RW_PY" scripts/realworld/data_jia.py convert --raw-root "$RW_RAW" --root "$RW_DATA" --scale "$SCALE" \
    --shard-idx "$1" --num-shards 2 --workers "${RW_WORKERS:-3}" "${RESUME[@]}"
}
manifest() { step manifest "$RW_PY" scripts/realworld/data_jia.py manifest --raw-root "$RW_RAW" --root "$RW_DATA" --scale "$SCALE"; }
siglip() {
  local mode=(--require_empty_output)
  [ ${#RESUME[@]} -gt 0 ] && mode=("${RESUME[@]}")
  step "siglip$1" "$RW_PY" scripts/dataset/build_shard.py --manifest "$RW_DATA/manifest.json" --raw_dir "$RW_DATA/h5" \
    --out "$RW_DATA/shard$1" --shard_idx "$1" --num_shards 2 "${mode[@]}"
}
finish() {
  step merge "$RW_PY" scripts/realworld/data_jia.py merge --root "$RW_DATA"
  step finalize "$RW_PY" scripts/dataset/finalize_checks.py check --manifest "$RW_DATA/manifest.json" \
    --out "$RW_DATA/source" --raw_dir "$RW_DATA/h5" --spot_check 256
}
pack() {
  local procs=${RW_PACK_PROCS:-8}
  step pack "$RW_PY" scripts/dataset/pack_framesamp_store.py pack --layout framesamp-8x8-v1 --source "$RW_DATA/source" \
    --manifest "$RW_DATA/manifest.json" --out "$RW_DATA/framesamp" --procs "$procs" "${RESUME[@]}"
  # --resume 在这里是接管上一步留下的锁
  step verify "$RW_PY" scripts/dataset/pack_framesamp_store.py verify --store "$RW_DATA/framesamp" --procs "$procs" --resume
  step norm env JAX_PLATFORMS=cpu "$RW_PY" scripts/realworld/data_jia.py norm --root "$RW_DATA"
}

case $STAGE in
  check)
    uname -r; nproc; free -g | sed -n 2p; df -h "$_rw_base" | tail -1; nvidia-smi
    "$RW_PY" -c 'import mme_vla_suite, jax; print(mme_vla_suite.__file__, jax.devices())'
    step ffmpeg "$RW_PY" - "$RW_RAW/g01/ep_000" <<'PY'
import sys, h5py, imageio_ffmpeg
ep = sys.argv[1]
print(imageio_ffmpeg.get_ffmpeg_exe(), imageio_ffmpeg.get_ffmpeg_version())
frames = imageio_ffmpeg.count_frames_and_secs(f"{ep}/demo_A.mkv")[0]
rows = len(h5py.File(f"{ep}/steps.h5")["demo/t"])
print(f"FFMPEG={'PASS' if frames == rows else 'FAIL'} frames={frames} rows={rows}")
sys.exit(frames != rows)
PY
    ;;
  speed)
    RW_DATA=$RW_DATA-speed SCALE=4
    convert 0; convert 1; manifest; siglip 0; siglip 1; finish; pack
    du -sh "$RW_DATA"/* ;;
  convert) convert "$SHARD" ;;
  manifest) manifest ;;
  siglip) siglip "$SHARD" ;;
  finish) finish ;;
  pack) pack ;;
  wan)
    step "wan$SHARD" "$RW_WAN_VENV/bin/python" scripts/realworld/extract_wan.py --manifest "$RW_DATA/manifest.json" \
      --h5-root "$RW_DATA/h5" --out "$RW_DATA/motion_wan/shard$SHARD" --shard-idx "$SHARD" ;;
  wanpack)
    step wanpack "$RW_PY" scripts/realworld/pack_wan.py --manifest "$RW_DATA/manifest.json" \
      --latents "$RW_DATA/motion_wan/shard0" "$RW_DATA/motion_wan/shard1" --out "$RW_DATA/motion_wan/store" ;;
  *) echo "没有这个阶段：$STAGE" >&2; exit 2 ;;
esac
echo "STAGE_DONE $STAGE shard=$SHARD"
