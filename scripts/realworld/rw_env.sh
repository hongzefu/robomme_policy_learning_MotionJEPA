# 真机数据链的环境：设好某个集群、某条线的代码、权重、数据、缓存绝对路径。
# 用法（在 bash 脚本里）：source rw_env.sh <vail|gl|delta> <jia|yi> <提交号> || exit 1
# 可预先设：RW_CODE（代码检出）、RW_DATA（数据根）、RW_NEED_WAN=1（要抽 Wan 时才设）、RW_WAN_VENV。

_rw_die() { echo "RW_ENV=FAIL $*" >&2; }

RW_SITE=${1:-} RW_LINE=${2:-} RW_COMMIT=${3:-}
case "$RW_LINE" in jia | yi) ;; *) _rw_die "线只能是 jia 或 yi：'$RW_LINE'"; return 1 ;; esac
[ -n "$RW_COMMIT" ] || { _rw_die "缺提交号"; return 1; }

_rw_turbo=/nfs/turbo/coe-chaijy-unreplicated/hongzefu/motionmem-data-collect
case "$RW_SITE" in
  vail)
    _rw_host='^sled-vail' _rw_base=/data/hongzefu
    _rw_code=$_rw_base/motionmem-data-collect/policy_learning
    RW_VENV=${RW_VENV:-$_rw_code/.venv}
    RW_ASSETS=$_rw_base/robomme_policy_learning_MotionJEPA/v1-store
    RW_WAN_VENV=${RW_WAN_VENV:-$RW_ASSETS/venvs/wan}
    RW_DATA=${RW_DATA:-$_rw_base/rw_v1_smoke/a1-4ep} RW_CKPT=$_rw_base/rw_v1_smoke/checkpoints
    RW_CACHE=$_rw_base/.cache RW_RAW=$_rw_turbo/collect200 ;;
  gl)
    _rw_host='^gl' _rw_base=$_rw_turbo
    _rw_code=$_rw_base/rw_env/policy_learning
    RW_VENV=${RW_VENV:-$_rw_code/.venv}
    RW_ASSETS=$_rw_base/rw_env/v1-store
    RW_WAN_VENV=${RW_WAN_VENV:-$RW_ASSETS/venvs/wan}
    RW_DATA=${RW_DATA:-$_rw_base/rw_v1} RW_CKPT=$_rw_base/rw_checkpoints
    RW_CACHE=$_rw_base/rw_env/cache RW_RAW=$_rw_turbo/collect200 ;;
  delta)
    _rw_host='delta|^gpu[a-z][0-9]+|^dt-' _rw_base=/work/nvme/bkev/hfu5
    _rw_code=$_rw_base/rw_env/policy_learning
    RW_VENV=${RW_VENV:-$_rw_code/.venv}
    RW_ASSETS=$_rw_base/rw_env/v1-store
    RW_WAN_VENV=${RW_WAN_VENV:-}
    RW_DATA=${RW_DATA:-$_rw_base/rw_v1} RW_CKPT=$_rw_base/rw_checkpoints
    RW_CACHE=$_rw_base/rw_env/cache RW_RAW= ;;
  *) _rw_die "集群只能是 vail、gl、delta：'$RW_SITE'"; return 1 ;;
esac
# 乙用同级的另一个检出，两条线互不影响；环境共用
[ "$RW_LINE" = yi ] && _rw_code=${_rw_code}_yi
RW_CODE=${RW_CODE:-$_rw_code}

# 集群类型和实际机器、路径不符就退出
[[ $(hostname -f) =~ $_rw_host ]] || { _rw_die "主机 $(hostname -f) 不是 $RW_SITE"; return 1; }
for _p in "$RW_CODE" "$RW_DATA" "$RW_CKPT"; do
  [[ $_p == "$_rw_base"/* ]] || { _rw_die "$_p 不在 $RW_SITE 的 $_rw_base 下"; return 1; }
done
# 缺解释器或权重就退出，不在运行中下载
for _p in "$RW_VENV/bin/python" "$RW_ASSETS/models/pi05_vision_encoder/siglip_params.pkl" \
  "$RW_ASSETS/models/big_vision/paligemma_tokenizer.model" \
  "$RW_ASSETS/models/openpi-assets/checkpoints/pi05_base/params"; do
  [ -e "$_p" ] || { _rw_die "缺 $_p"; return 1; }
done
if [ "${RW_NEED_WAN:-0}" = 1 ]; then
  for _p in "$RW_WAN_VENV/bin/python" "$RW_ASSETS/cache/hf"; do
    [ -e "$_p" ] || { _rw_die "缺 Wan 环境或权重 $_p"; return 1; }
  done
  export HF_HOME=$RW_ASSETS/cache/hf HF_HUB_OFFLINE=1
fi
# 代码必须就是指定的提交
_rw_head=$(git -C "$RW_CODE" rev-parse HEAD) || { _rw_die "$RW_CODE 不是 git 检出"; return 1; }
[[ ${#RW_COMMIT} -ge 7 && $_rw_head == "$RW_COMMIT"* ]] || { _rw_die "代码在 $_rw_head，不是 $RW_COMMIT"; return 1; }

RW_PY=$RW_VENV/bin/python
export RW_SITE RW_LINE RW_CODE RW_VENV RW_ASSETS RW_DATA RW_CKPT RW_RAW RW_CACHE RW_WAN_VENV RW_PY
export PYTHONPATH=$RW_CODE/src PYTHONUNBUFFERED=1
export OPENPI_DATA_HOME=$RW_ASSETS/models
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export UV_CACHE_DIR=$RW_CACHE/uv UV_LINK_MODE=copy WANDB_MODE=disabled
# 库里记的是打包时的绝对路径，换机器后靠这几项改指，不改清单内容
export MMEVLA_FRAMESAMP_SOURCE=$RW_DATA/source MMEVLA_FRAMESAMP_MANIFEST=$RW_DATA/manifest.json
if [ "$RW_LINE" = yi ]; then export MMEVLA_MOTION_STORE=$RW_DATA/motion_wan/store; fi
echo "RW_ENV=PASS site=$RW_SITE line=$RW_LINE host=$(hostname) code=$RW_CODE@${_rw_head:0:12} data=$RW_DATA"
