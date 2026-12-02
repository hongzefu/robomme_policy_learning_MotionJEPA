#!/usr/bin/env bash
# 1202 计划（根目录 1202-4task-mmmod-trainseed-50k-plan.md）S1：Table I MotionMEM modulation（mm-mod）补训练 seed 的 runner。
# 除训练 seed、步数（50001）与 exp-name 外，与原 run v2-1600ep-m8x8-modul-motion-b128-80k 完全一致：
#   - 代码：主检出 HEAD 必须是原起跑提交 2f10473161b760f16d9240d3c2959ff326cde66b 且 clean（由主会话切换，本脚本只断言）；
#   - argv：原 launch.actual.json 的 train_argv 去掉 --exp-name 后逐字照抄，再追加 --exp-name / --seed / --num-train-steps；
#   - 环境：照抄原 runner v1-store/logs/mv2-prod-runner.sh 的环境设置，含 export TRAIN_TIMING_STEPS=300（原 runner 第 25 行；
#     G2 实测：seed 42 下设 300 时 step 0 的 loss/grad_norm/mem_enc_norm/param_norm 与原 run 逐位相同，不设时 grad_norm 与
#     mem_enc_norm 偏 0.5%，计时开关会改数值，必须照抄）；原 runner 未设的 TRAIN_TIMING_PROFILE / TF_PROFILER_TRACE_VIEWER_MAX_EVENTS
#     保持 unset。step_timing.jsonl 与 step_trace/ 由 train.py 写进 TRAIN_RECORD_DIR（与原 run 相同）。唯一例外：
#     TRAIN_RECORD_DIR 与 MMEVLA_JAX_CACHE_DIR 按原规则换成新 run 名；不带原 runner 的 15 s nvidia-smi 采样（纯监控）。
# 路径一律写死主检出绝对路径：本脚本可能从 v21 worktree 被调起，训练在主检出跑，不能按脚本位置推仓库根。
#
# 用法：
#   bash run_mmmod_ts_50k.sh --seed <2026|100>               # G0 → G1 → G1′ → preflight → 训练 50001 步 → 收尾核对
#   bash run_mmmod_ts_50k.sh --seed <2026|100> --dry-run     # 只跑 G0，打印完整训练命令，不执行
#   bash run_mmmod_ts_50k.sh --seed <2026|100> --gates-only  # 只跑 G0 / G1 / G1′（只读），不起训练
# 训练日志由调用方 tee（tmux 外壳），本脚本不重定向。
# 单测专用（只在 --dry-run 下允许，其他情形设了即拒）：
#   MMTS_SKIP_HEAD_CHECK=1  跳过 G0 的「主检出 HEAD = 2f104731 且 clean」断言；
#   MMTS_SKIP_GPU_CHECK=1   跳过 G0 的「8 卡显存占用之和为 0」断言。
set -o pipefail

usage() { printf '用法: %s --seed <2026|100> [--dry-run|--gates-only]\n' "$0" >&2; exit 2; }

SEED=""; MODE=train
while [ $# -gt 0 ]; do
  case "$1" in
    --seed) [ $# -ge 2 ] || usage; SEED="$2"; shift ;;
    --dry-run) [ "$MODE" = train ] || usage; MODE=dry ;;
    --gates-only) [ "$MODE" = train ] || usage; MODE=gates ;;
    *) usage ;;
  esac
  shift
done
[ -n "$SEED" ] || usage
case "$SEED" in
  2026|100) ;;
  *) printf 'seed 只允许 2026 或 100（计划 D1，用户原话「seed用2026 100」），拒绝 %s\n' "$SEED" >&2; exit 2 ;;
esac
for v in MMTS_SKIP_HEAD_CHECK MMTS_SKIP_GPU_CHECK; do
  if [ -n "${!v:-}" ] && [ "$MODE" != dry ]; then
    printf '%s 只允许与 --dry-run 同用（单测夹具），拒绝\n' "$v" >&2; exit 2
  fi
done

# ── 常量（全部绝对路径）──
MAIN=/scratch/hongze/robomme_policy_learning_MotionJEPA
TRAIN_HEAD=2f10473161b760f16d9240d3c2959ff326cde66b
V1_STORE_ABS="$MAIN/v1-store"
CONFIG=mme_vla_suite_b128_80k
RUN="v2-1600ep-m8x8-modul-motion-b128-50k-ts$SEED"
STEPS=50001
EXPECT_CKPTS="5000 10000 15000 20000 25000 30000 35000 40000 45000 50000"
LIB=4task-v2-1600ep-604f16da
DS="$V1_STORE_ABS/datasets/$LIB"
ASSETS_DIR="$V1_STORE_ABS/train-assets/mme_vla_suite/$LIB"
HC=perceptual-framesamp-modul-8frame-8x8-motion.yaml
HC_FILE="$MAIN/src/mme_vla_suite/models/config/robomme/$HC"
HC_RAW_SHA=6c9f165f928786e456b98c2448a60d6be2c2fd3e935882d9fc08e439964f1d20       # YAML 文件字节（preflight --history-config-sha256 用）
HC_RESOLVED_SHA=9650f225fe42b802262f93b71139cebbda934dc5ccfaa849fa4dadaf30d73110  # 原 run 桶根 history_config.resolved.sha256
NORM_SHA=856c75ea504bd104c552027987b98a512d2d0b406738a7a8a500ada96d8ed173
MOTION_META_SHA=d3a518011c80a115f7b398458a510a6f128f47e76c03fc251e59dab4c9c56268
MOTION_LAYOUT=motion-768-grid16-demopad17-v1
MOTION_ROWS=71316
MANIFEST_ID=4cd5a170b0ed9718922bfd7c9287e80b3681a0ea7489dfdb07ddeb3a53dbb918       # 各侧 manifest_sha256（canonical identity）
ENC_RUN=wan-full1600-filter2-b176x4-72ep-a
ENC_CKPT="$V1_STORE_ABS/external/motionjepa/$ENC_RUN/checkpoint_epoch_72.pt"
ENC_CKPT_SHA=0c1986297ccc0ab1913910f33a09ec74ba4c208844d0f5d72dd7ba59e0d9e3ca
VLA_PIN_EXPECT=41f4ca551eecc336d687cded57db17e208ae86bb40dc9f04c9b0a7722985193f   # 库 input_manifest 4 个 H5 的 pin，两条 run 共用
RUN_ROOT="$V1_STORE_ABS/train-runs/$CONFIG/$RUN"
REC="$V1_STORE_ABS/bench/$RUN"                       # 原 runner REC 规则：$MAIN/v1-store/bench/$RUN
JAX_CACHE="$V1_STORE_ABS/cache/jax/$RUN"
MIN_FREE_G=400

# 原 train_argv（5a66e4e0 launch.actual.json）去掉解释器、脚本名与 --exp-name 后逐字照抄，再追加三项
TRAIN_ARGS=(
  "$CONFIG"
  --assets-base-dir "$V1_STORE_ABS/train-assets"
  --data.assets.assets-dir "$ASSETS_DIR"
  --data.assets.asset-id robomme
  --checkpoint-base-dir "$V1_STORE_ABS/train-runs"
  --dataset-path "$DS/framesamp-8x8"
  --model.history-config "$HC"
  --exp-name "$RUN"
  --seed "$SEED"
  --num-train-steps "$STEPS"
)

# 2f104731 train.py 读取的计时开关：照抄原 runner 设 300（改变数值，见文件头）
TIMING_STEPS=300
# 原 runner 未设置的计时 / trace 相关变量，训练前 unset
TIMING_UNSET=(TRAIN_TIMING_PROFILE TF_PROFILER_TRACE_VIEWER_MAX_EVENTS)
# 原 runner 的 unset（PYTHONPATH；JAX_PLATFORMS MMEVLA_MOTION_STORE WANDB_MODE），另加 UV_PROJECT_ENVIRONMENT（让 uv 用主检出 .venv）
# 与数据侧放行开关（原 run 均未设置）
OTHER_UNSET=(PYTHONPATH JAX_PLATFORMS MMEVLA_MOTION_STORE WANDB_MODE UV_PROJECT_ENVIRONMENT
             MMEVLA_FRAMESAMP_ALLOW_UNVERIFIED MMEVLA_MOTION_ALLOW_UNVERIFIED MMEVLA_FRAMESAMP_ALLOW_SUBSET MMEVLA_FRAMESAMP_VERIFY)

print_cmd() {
  printf 'TRAIN_CMD=cd %q && PYTHONUNBUFFERED=1 uv run --no-sync python scripts/training/train.py' "$MAIN"
  printf ' %q' "${TRAIN_ARGS[@]}"; printf '\n'
}

# ── G0：主检出 HEAD / clean、8 卡空闲、run 目录与记录目录不存在、/scratch 剩余 ≥ 400G ──
g0() {
  local fails=() head porc used free_g
  if [ "${MMTS_SKIP_HEAD_CHECK:-}" = 1 ]; then
    echo "MMTS_G0_HEAD=SKIPPED reason=MMTS_SKIP_HEAD_CHECK（仅单测）"
  else
    head="$(git -C "$MAIN" rev-parse HEAD 2>&1)"
    [ "$head" = "$TRAIN_HEAD" ] || fails+=("head=$head!=$TRAIN_HEAD")
    porc="$(git -C "$MAIN" status --porcelain 2>&1)"
    [ -z "$porc" ] || fails+=("main_dirty=$(printf '%s' "$porc" | head -c 200 | tr '\n' ';')")
  fi
  if [ "${MMTS_SKIP_GPU_CHECK:-}" = 1 ]; then
    echo "MMTS_G0_GPU=SKIPPED reason=MMTS_SKIP_GPU_CHECK（仅单测）"
  else
    used="$(nvidia-smi --id=0,1,2,3,4,5,6,7 --query-gpu=memory.used --format=csv,noheader,nounits 2>&1 | paste -sd+ | bc 2>&1)"
    [ "$used" = 0 ] || fails+=("gpu_mem_used_mib=$used")
  fi
  [ ! -e "$RUN_ROOT" ] || fails+=("run_root_exists=$RUN_ROOT")
  [ ! -e "$REC" ] || fails+=("record_dir_exists=$REC")
  free_g="$(df -BG --output=avail /scratch | tail -1 | tr -dc '0-9')"
  [ -n "$free_g" ] && [ "$free_g" -ge "$MIN_FREE_G" ] || fails+=("scratch_free=${free_g:-?}G<${MIN_FREE_G}G")
  if [ ${#fails[@]} -eq 0 ]; then
    echo "MMTS_G0=PASS run=$RUN seed=$SEED head=$TRAIN_HEAD scratch_free=${free_g}G"
    return 0
  fi
  echo "MMTS_G0=FAIL reason=$(IFS=,; echo "${fails[*]}")"
  return 1
}

# ── G1：静态 sha 并行复核 + history YAML resolved sha（按 train.py::init_history_config 同口径复算）──
g1() {
  local tmp bad=0 f want got res
  tmp="$(mktemp)"
  cat > "$tmp" <<EOF
f7677e69e5c473ab2962a5ac05a5909348c2f96736152b7217b77f0d2eb4231a  $DS/framesamp-8x8/meta/store_meta.json
03fb46e150dd9015f264f9bd8f08b35883d84da40e9e8080147d2af5fef9b6c5  $DS/motion/motion_token.f32.bin
d68696a0c260d689e05f600b135d8372b7bf953a491be41cf364d703068b7864  $DS/motion/meta/motion_index.json
$MOTION_META_SHA  $DS/motion/meta/store_meta.json
$NORM_SHA  $ASSETS_DIR/robomme/norm_stats.json
$HC_RAW_SHA  $HC_FILE
EOF
  # 每个文件一个 sha256sum 进程并行
  while read -r want f; do
    ( got="$(sha256sum "$f" 2>/dev/null | cut -d' ' -f1)"
      if [ "$got" = "$want" ]; then echo "G1_FILE=PASS file=$f sha256=$got"; else echo "G1_FILE=FAIL file=$f want=$want got=${got:-missing}"; fi ) &
  done < "$tmp"
  wait
  rm -f "$tmp"
  # resolved sha：OmegaConf.to_yaml(OmegaConf.load(yaml), resolve=True) 的 utf-8 字节 sha256（2f104731 train.py::init_history_config 口径）
  res="$(env -u PYTHONPATH JAX_PLATFORMS=cpu "$MAIN/.venv/bin/python" -I -c '
import hashlib, sys
from omegaconf import OmegaConf
print(hashlib.sha256(OmegaConf.to_yaml(OmegaConf.load(sys.argv[1]), resolve=True).encode("utf-8")).hexdigest())' "$HC_FILE" 2>&1 | tail -1)"
  if [ "$res" = "$HC_RESOLVED_SHA" ]; then echo "G1_RESOLVED=PASS yaml=$HC resolved_sha256=$res"; else echo "G1_RESOLVED=FAIL yaml=$HC want=$HC_RESOLVED_SHA got=$res"; fi
  return 0
}

run_g1() {
  local out
  out="$(g1)"
  printf '%s\n' "$out"
  if printf '%s\n' "$out" | grep -q '=FAIL'; then echo "MMTS_G1=FAIL reason=$(printf '%s\n' "$out" | grep -c '=FAIL')_items"; return 1; fi
  echo "MMTS_G1=PASS files=6 resolved=$HC_RESOLVED_SHA"
}

# ── G1′ DATA_LINEAGE（P-LINEAGE，FAIL 即非零退出，不得 WAIVE）──
# 比对写法照抄 run_4task_e2eenc_50k.sh G0 环 5：VLA 侧取库 meta/input_manifest.json 的 4 个 H5 sha256；encoder 侧取
# encoder 产出的 motion 表 provenance（encoder.run_name = wan-full1600-filter2-b176x4-72ep-a、checkpoint_sha256 与磁盘 ckpt 一致）
# 记录的 input_manifest_sha256，按摘要寻址到清单，再逐文件比较 sha256 集合；两侧 pin 必须相等。
run_lineage() {
  env -u MMEVLA_MOTION_STORE -u PYTHONPATH JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 "$MAIN/.venv/bin/python" -I - \
    "$DS" "$MANIFEST_ID" "$ENC_RUN" "$ENC_CKPT" "$ENC_CKPT_SHA" "$VLA_PIN_EXPECT" "$LIB" <<'PY'
import hashlib, json, pathlib, sys

ds = pathlib.Path(sys.argv[1])
manifest_id, enc_run, enc_ckpt, enc_ckpt_sha, vla_pin_expect, lib = sys.argv[2:9]
fails = []
def need(ok, ring, msg):
    print(f"LINEAGE_RING={'PASS' if ok else 'FAIL'} ring={ring} {msg}", flush=True)
    if not ok:
        fails.append(f"{ring}:{msg}")
def sha(p):
    p = pathlib.Path(p)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()
def jload(p):
    p = pathlib.Path(p)
    return json.loads(p.read_text()) if p.is_file() else {}
def pin_of(files):
    return hashlib.sha256("\n".join(f"{k}:{files[k]['sha256']}" for k in sorted(files)).encode()).hexdigest()
def h5_set(manifest):
    return {k: v.get("sha256") for k, v in (manifest.get("files") or {}).items()}

# 环 1：VLA 库 input_manifest 本地与 bucket 逐字节相同，4 个 H5
local_im, bucket_im = ds / "meta/input_manifest.json", ds / "meta.bucket/input_manifest.json"
same = local_im.is_file() and bucket_im.is_file() and local_im.read_bytes() == bucket_im.read_bytes()
need(same, 1, f"input_manifest 本地与 bucket 逐字节相同={same}")
im = jload(local_im) or {"files": {}, "raw_dir": None}
vla_files = h5_set(im)
need(len(vla_files) == 4 and all(len(str(v or "")) == 64 for v in vla_files.values()), 1, f"H5 文件数={len(vla_files)}")
# 环 2：VLA 侧 framesamp 库与 source 的 manifest identity、raw_dir、source_provenance 摘要
sm = jload(ds / "framesamp-8x8/meta/store_meta.json")
sp_path = ds / "source/meta/provenance.json"
sp = jload(sp_path)
need(sm.get("manifest_sha256") == manifest_id and sp.get("manifest_sha256") == manifest_id, 2,
     f"store_meta/source manifest_sha256={sm.get('manifest_sha256')}/{sp.get('manifest_sha256')}")
need(sm.get("source_provenance_sha256") is not None and sm.get("source_provenance_sha256") == sha(sp_path), 2,
     "store_meta.source_provenance_sha256 = sha256(source/meta/provenance.json)")
need(sp.get("raw_dir") is not None and sp.get("raw_dir") == im.get("raw_dir"), 2, f"source raw_dir={sp.get('raw_dir')}")
need(sm.get("source_dataset_root") is not None and pathlib.Path(sm["source_dataset_root"]).resolve() == (ds / "source").resolve(), 2,
     f"store_meta.source_dataset_root={sm.get('source_dataset_root')}")
# 环 3：encoder 侧——motion 表由 wan-full1600-filter2-b176x4-72ep-a/checkpoint_epoch_72.pt#encoder 编码，ckpt 字节与登记一致
prov = (jload(ds / "motion/meta/store_meta.json").get("provenance") or {})
enc = prov.get("encoder") or {}
need(enc.get("run_name") == enc_run and enc.get("checkpoint_name") == "checkpoint_epoch_72.pt" and enc.get("state_key") == "encoder", 3,
     f"motion.provenance.encoder run={enc.get('run_name')} ckpt={enc.get('checkpoint_name')} key={enc.get('state_key')}")
disk_ckpt_sha = sha(enc_ckpt)
need(enc.get("checkpoint_sha256") == enc_ckpt_sha and disk_ckpt_sha == enc_ckpt_sha, 3,
     f"encoder ckpt sha256 登记={enc.get('checkpoint_sha256')} 磁盘={disk_ckpt_sha}")
need(prov.get("manifest_sha256") == manifest_id, 3, f"motion manifest_sha256={prov.get('manifest_sha256')}")
need(prov.get("raw_dir") is not None and prov.get("raw_dir") == im.get("raw_dir"), 3, f"motion raw_dir={prov.get('raw_dir')}")
# 环 5（P-LINEAGE）：encoder 侧独立记录的 input_manifest 摘要 → 按摘要寻址清单 → 逐文件比较 H5 sha256 集合
records = []
rec = prov.get("input_manifest_sha256")
if rec:
    records.append(("motion.provenance", rec))
lat = jload(ds / "wan-latents/metadata.json")
if "input_manifest_sha256" in lat:
    records.append(("wan-latents.metadata", lat.get("input_manifest_sha256")))
need(lat.get("manifest_sha256") == manifest_id, 5, f"wan-latents manifest_sha256={lat.get('manifest_sha256')}")
need(bool(rec), 5, f"motion.provenance.input_manifest_sha256={rec}")
need(all(v == rec for _, v in records), 5, f"encoder 侧各记录一致: {records}")
found = None
for cand in (ds / "meta/input_manifest.json", ds / "meta.bucket/input_manifest.json"):
    if rec and sha(cand) == rec:
        found = cand
        break
need(found is not None, 5, f"按摘要 {rec} 寻址到的清单={found}")
enc_files = h5_set(jload(found)) if found is not None else {}
diff_files = sorted(k for k in set(vla_files) | set(enc_files) if vla_files.get(k) is None or vla_files.get(k) != enc_files.get(k))
need(len(vla_files) == 4 and len(enc_files) == 4 and not diff_files, 5,
     f"逐文件比较 vla={len(vla_files)} enc={len(enc_files)} 不符={diff_files}")
vla_pin = pin_of(im.get("files") or {}) if len(vla_files) == 4 else None
enc_pin = pin_of(jload(found)["files"]) if found is not None and len(enc_files) == 4 else None
ok = not fails and vla_pin is not None and enc_pin is not None and vla_pin == enc_pin
print(f"DATA_LINEAGE={'PASS' if ok else 'FAIL'} encoder_ckpt={enc_ckpt_sha[:8]} encoder_source_pin={enc_pin} "
      f"vla_input_pin={vla_pin} files={len(vla_files)} mismatches={len(fails) + len(diff_files)} "
      f"encoder_run={enc_run} binding=input_manifest_sha256:{str(rec)[:8]} enc_record={'+'.join(n for n, _ in records) or 'none'}", flush=True)
# 两条补训 run（ts2026 / ts100）共用同一库：本 run 的 vla_input_pin 必须等于写死的共用 pin
same_lib = ok and ds.name == lib and vla_pin == vla_pin_expect
print(f"PAIRED_RUNS_SAME_LIB={'PASS' if same_lib else 'FAIL'} lib={ds.name} vla_input_pin={vla_pin} expect={vla_pin_expect}", flush=True)
sys.exit(0 if ok and same_lib else 1)
PY
}

# ── 训练后核对：10 份 ckpt 各有 _CHECKPOINT_METADATA；metrics.jsonl 里 loss 全部有限 ──
post_check() {
  local fails=() s got want
  for s in $EXPECT_CKPTS; do
    [ -f "$RUN_ROOT/$s/_CHECKPOINT_METADATA" ] || fails+=("missing_ckpt_meta=$s")
  done
  got="$(cd "$RUN_ROOT" 2>/dev/null && ls -1 | grep -E '^[0-9]+$' | sort -n | paste -sd' ')"
  want="$EXPECT_CKPTS"
  [ "$got" = "$want" ] || fails+=("ckpt_set=[$got]")
  if ! env -u PYTHONPATH "$MAIN/.venv/bin/python" -I - "$REC/metrics.jsonl" <<'PY'
import json, math, sys
p = sys.argv[1]
rows = n_loss = bad = 0
last = None
try:
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            rows += 1
            last = r.get("step")
            for k, v in r.items():
                if "loss" in k and isinstance(v, dict):
                    n_loss += 1
                    if not math.isfinite(float.fromhex(v["hex"]) if v.get("hex") not in (None, "nan", "inf", "-inf") else float("nan")):
                        bad += 1
except FileNotFoundError:
    print(f"METRICS=FAIL reason=missing path={p}"); sys.exit(1)
ok = rows > 0 and n_loss > 0 and bad == 0 and last == 50000
print(f"METRICS={'PASS' if ok else 'FAIL'} path={p} rows={rows} loss_values={n_loss} nonfinite={bad} last_step={last}")
sys.exit(0 if ok else 1)
PY
  then fails+=("metrics_check")
  fi
  if [ ${#fails[@]} -eq 0 ]; then
    echo "MMTS_TRAIN=PASS run=$RUN seed=$SEED steps=$STEPS ckpts=10"; return 0
  fi
  echo "MMTS_TRAIN=FAIL reason=$(IFS=,; echo "${fails[*]}")"; return 1
}

# ── 主流程 ──
printf 'MMTS_START run=%s seed=%s mode=%s train_head=%s start_utc=%s\n' "$RUN" "$SEED" "$MODE" "$TRAIN_HEAD" "$(date -u +%FT%TZ)"

if [ "$MODE" = dry ]; then
  g0 || exit 1
  printf 'MMTS_ENV TRAIN_TIMING_STEPS=%s unset=%s record_dir=%s jax_cache=%s xla_mem_fraction=0.95 run_root=%s\n' \
    "$TIMING_STEPS" "$(IFS=,; echo "${TIMING_UNSET[*]},${OTHER_UNSET[*]}")" "$REC" "$JAX_CACHE" "$RUN_ROOT"
  print_cmd
  exit 0
fi

g0 || exit 1
run_g1 || exit 1
run_lineage || { echo "MMTS_G1P=FAIL reason=DATA_LINEAGE（P-LINEAGE，不得 WAIVE）"; exit 1; }
[ "$MODE" = gates ] && { echo "MMTS_GATES=PASS run=$RUN seed=$SEED"; exit 0; }

print_cmd
(
  set -euo pipefail
  cd "$MAIN"
  source "$MAIN/scripts/training/paths.sh"                 # 主检出绝对路径的那份：V1_STORE / OPENPI_DATA_HOME 等指向主检出
  set -a; . "$MAIN/v1-store/secrets/wandb.env"; set +a      # WANDB_API_KEY / WANDB_ENTITY，不进日志
  test "$(git rev-parse HEAD)" = "$TRAIN_HEAD"
  test -z "$(git status --porcelain)"
  test "$V1_STORE" = "$V1_STORE_ABS"
  export CUDA_CACHE_PATH="$V1_STORE/cache/cuda"
  export WANDB_DATA_DIR="$V1_STORE/cache/wandb-data" XDG_DATA_HOME="$V1_STORE/cache/xdg-data"
  export TRAIN_TIMING_STEPS="$TIMING_STEPS"                 # 照抄原 runner 第 25 行（改变数值，不得去掉）
  unset "${TIMING_UNSET[@]}"
  unset "${OTHER_UNSET[@]}"
  export UV_CACHE_DIR="$V1_STORE/cache/uv" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
  export MMEVLA_JAX_CACHE_DIR="$JAX_CACHE"                  # 例外二：按新 run 名
  export TRAIN_RECORD_DIR="$REC"
  export MMEVLA_FRAMESAMP_SOURCE="$DS/source"
  export MMEVLA_FRAMESAMP_MANIFEST="$DS/meta/episode_manifest.json"
  test "$(nvidia-smi --id=0,1,2,3,4,5,6,7 --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc)" = "0"
  printf 'RUN=%s\nSEED=%s\nTRAIN_HEAD=%s\nREPO=%s\nV1_STORE=%s\nTRAIN_RECORD_DIR=%s\nMMEVLA_JAX_CACHE_DIR=%s\nTRAIN_TIMING_STEPS=%s\nSTART_UTC=%s\n' \
    "$RUN" "$SEED" "$TRAIN_HEAD" "$MAIN" "$V1_STORE" "$REC" "$JAX_CACHE" "$TRAIN_TIMING_STEPS" "$(date -u +%FT%TZ)"

  JAX_PLATFORMS=cpu uv run --no-sync python scripts/training/preflight_train_launch.py \
    --repo "$MAIN" --train-head "$TRAIN_HEAD" \
    --history-config "$HC" --history-config-sha256 "$HC_RAW_SHA" \
    --assets-dir "$ASSETS_DIR" --asset-id robomme \
    --norm-stats-sha256 "$NORM_SHA" \
    --dataset-path "$DS/framesamp-8x8" \
    --run-root "$RUN_ROOT" \
    --motion-store "$DS/motion" --motion-store-meta-sha256 "$MOTION_META_SHA" \
    --motion-layout "$MOTION_LAYOUT" --motion-rows "$MOTION_ROWS" \
    -- "${TRAIN_ARGS[@]}"

  uv run --no-sync python scripts/training/train.py "${TRAIN_ARGS[@]}"
)
rc=$?
echo "TRAIN_EXIT=$rc end_utc=$(date -u +%FT%TZ)"
if [ "$rc" -ne 0 ]; then
  echo "MMTS_TRAIN=FAIL reason=train_or_preflight_rc=$rc"
  exit "$rc"
fi
post_check
