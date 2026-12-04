#!/usr/bin/env bash
# INT8 (explicit Q/DQ) engines next to their FP16 engines on the Jetson, in one session: build, then for each
# model the FP16 engine and its INT8 variants back to back (fixed-engine latency and energy, bench_chain.py
# --mode fixed --depth 1), a drift repeat, then full-test accuracy of every engine.
# Same helpers, protocol, resume and --quick behaviour as run_session.sh. Each run is a new python3 process.
#   ./run_session_int8.sh --quick   smoke path (short windows, 90-image list, ViT-Ti/224 pair only). Run this first.
#   ./run_session_int8.sh           one session. Finished run_ids, built engines and finished evals are skipped.
# Environment: DATA (default data/resisc45), RESULTS_DIR (default results_int8; one folder per session),
#              SKIP_EVAL=1 skips the accuracy runs, LPCV_POWER_MODE must be 15W (except --quick),
#              TEACHER_INT8, TI224_INT8, TI176_INT8, FASTVIT_INT8 = the Q/DQ stems (or set them below).
# The Q/DQ files onnx/<stem>_qdq_<preset>_<cal>.onnx and .json come from the Q/DQ quantiser in src/ (see
# src/int8_quantize.sh). Calibration uses TRAIN images. The chosen variant of each model has the highest
# VALIDATION macro-F1 among the variants with at least 90 % of the GEMMs in INT8 by count. There is no default
# variant: the session measures only the stems set in the editable block. build_engines.py builds every
# stem with _qdq_ in its name with the INT8 and FP16 flags; the FP16 stems build as before.
set -u
cd "$(dirname "$0")" || exit 1

QUICK=0
if [ "${1:-}" = "--quick" ]; then QUICK=1; elif [ -n "${1:-}" ]; then echo "usage: $0 [--quick]"; exit 64; fi

PY=python3
DATA=${DATA:-data/resisc45}
ONNX=onnx
ENG=engines
SESSION=$(date +%Y%m%d_%H%M%S)
if [ $QUICK = 1 ]; then
  OUT=smoke_results_int8; LIST=lists/test_quick.txt; GAP=5; QF=--quick; RT=smoke
  EVAL_OUT=$OUT/eval_$SESSION
  WIN_S=11; TIMED=100            # bench_chain QUICK: 2 settle + 3 idle + 1 warm-up + 5 busy; 100 timed
else
  OUT=${RESULTS_DIR:-results_int8}; LIST=lists/test.txt; GAP=60; QF=; RT=final
  EVAL_OUT=$OUT/eval
  WIN_S=34; TIMED=1000           # bench_chain FULL: 2 settle + 10 idle + 2 warm-up + 20 busy; 1000 timed
fi
mkdir -p logs "$OUT" "$ENG"
LOG=logs/session_${SESSION}_int8$([ $QUICK = 1 ] && echo _quick).log
exec > >(tee -a "$LOG") 2>&1
STATUS=$OUT/steps.tsv
[ -s "$STATUS" ] || printf 'time\tstep\trun\trc\tseconds\tnote\n' > "$STATUS"

# ---------------- edit here: models and their INT8 variants ----------------
# FP16 ONNX stems (files onnx/<stem>.onnx and onnx/<stem>.json, as run_session.sh)
TEACHER=vit_base_teacher_dense_r224                 # ViT-B/16 teacher at 224
TI224=vit_tiny_r224_seed0_single_r224                         # ViT-Ti at 224
TI176=vit_tiny_r176_seed0_single_r176                      # ViT-Ti trained and run at 176
FASTVIT=fastvit_t8_r224_lr2e4_seed0_timm-single_r224      # FastViT-T8 at 224 (reparameterised)
MR176=vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r176                    # multi-resolution ViT-Ti (one weight set), 176 px pass
MR224=vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r224                    # the same weights, 224 px pass
# The Q/DQ stem of each model is the chosen variant, set before the session, for
# example TI224_INT8=${TI224}_qdq_linattn_mm. No default: a model whose stem is empty is left out, and the
# session stops when every stem is empty. Keep FASTVIT_INT8 empty unless validation approves a variant:
# post-training INT8 of FastViT-T8 gave 2 to 7 % top-1 on validation (simulated).
# An extra variant is allowed only as an ablation declared before the session: append ",ablation=<Q/DQ stem>",
# for example TI224_INT8=${TI224}_qdq_linattn_mm,ablation=${TI224}_qdq_lin_mm (the variant with the highest
# validation macro-F1 without the 90 % rule).
# The variants below were chosen on VALIDATION (src/int8_quantize.sh, 6,300 images, 2026-12-04).
# The teacher has only the linear MinMax variant. It runs as the chosen variant and covers 50 of 74 GEMMs.
TEACHER_INT8=${TEACHER_INT8:-${TEACHER}_qdq_lin_mm}
TI224_INT8=${TI224_INT8:-${TI224}_qdq_linattn_mm,ablation=${TI224}_qdq_lin_mm}
# TI176 was left out on 2026-12-04 for board time (its chosen variant was ${TI176}_qdq_linattn_mm).
TI176_INT8=${TI176_INT8:-}
FASTVIT_INT8=${FASTVIT_INT8:-}
MR176_INT8=${MR176_INT8:-${MR176}_qdq_linattn_mm,ablation=${MR176}_qdq_lin_mm}
MR224_INT8=${MR224_INT8:-${MR224}_qdq_linattn_p9999,ablation=${MR224}_qdq_lin_mm}
# ---------------- end of the editable part ----------------
# One entry per model: run name, FP16 stem, then the INT8 variants as <tag>=<Q/DQ stem>. The run name of a
# variant is <name>_int8_<tag>: chosen for the chosen variant, ablation for the ablation.
MODELS=""
add_model() {   # run_name fp16_stem int8_stems
  if [ -z "$3" ]; then echo "NOTE: $1 left out: no INT8 stem set"; return; fi
  local v
  for v in $(echo "chosen=$3" | tr ',' ' '); do
    case "${v#*=}" in *_qdq_*) ;; *) echo "ERROR: $1: '${v#*=}' is not a Q/DQ stem (<stem>_qdq_<preset>_<cal>)"; exit 2 ;; esac
  done
  MODELS="$MODELS $1:$2:chosen=$3"
}
add_model vit_base_teacher "$TEACHER" "$TEACHER_INT8"
add_model vit_tiny_r224 "$TI224" "$TI224_INT8"
add_model vit_tiny_r176 "$TI176" "$TI176_INT8"
add_model fastvit_t8 "$FASTVIT" "$FASTVIT_INT8"
add_model vit_tiny_resolution_loop_r176_seed0 "$MR176" "$MR176_INT8"
add_model vit_tiny_resolution_loop_r224_seed0 "$MR224" "$MR224_INT8"
if [ $QUICK = 1 ]; then MODELS=$(for m in $MODELS; do echo "$m"; done | grep "^vit_tiny_r224:"); fi
if [ -z "$MODELS" ]; then
  echo "ERROR: no INT8 variant set$([ $QUICK = 1 ] && echo ' for vit_tiny_r224 (--quick uses vit_tiny_r224 only)'). Set TEACHER_INT8, TI224_INT8,"
  echo "  TI176_INT8 (and FASTVIT_INT8 only if validation approves one) in the editable block of $0 to the"
  echo "  chosen Q/DQ stems (see src/int8_quantize.sh)."
  exit 2
fi

ALL_STEMS=""
NRUN=1                                          # the drift repeat
for m in $MODELS; do
  rest=${m#*:}; ALL_STEMS="$ALL_STEMS ${rest%%:*}"; NRUN=$(( NRUN + 1 ))
  for v in $(echo "${rest#*:}" | tr ',' ' '); do ALL_STEMS="$ALL_STEMS ${v#*=}"; NRUN=$(( NRUN + 1 )); done
done

LAST_END=$(date +%s)   # session start counts as the end of the previous process (a resumed session may follow one)
log_status() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%H:%M:%S)" "$1" "$2" "$3" "$4" "$5" >> "$STATUS"; }

wait_gap_and_idle() {
  if [ "$LAST_END" -gt 0 ]; then
    local left=$(( LAST_END + GAP - $(date +%s) ))
    if [ $left -gt 0 ]; then echo "  gap: sleeping ${left} s"; sleep $left; fi
  fi
  local g i
  for i in $(seq 1 24); do
    g=$($PY session_state.py gr3d 2>/dev/null | tail -n 1)
    if [ "$g" = "0" ]; then echo "  GR3D_FREQ 0%"; return 0; fi
    case "$g" in
      ''|*[!0-9]*) echo "  WARNING: GR3D_FREQ not readable ('$g'); not waiting (bench_chain.py refuses with rc 4 unless --quick)"
                   return 0 ;;
    esac
    echo "  GR3D_FREQ ${g}% (try $i/24), waiting 5 s"; sleep 5
  done
  echo "  WARNING: GPU not idle after 120 s; bench_chain.py will refuse with rc 4"
  return 0
}

run_proc() {   # step run_id command...
  local step=$1 rid=$2; shift 2
  local t0=$(date +%s)
  echo; echo "=== [step $step] $rid  $(date +%H:%M:%S)"; echo "+ $*"
  echo "  load before: $(cut -d' ' -f1-3 /proc/loadavg)"
  "$@"; local rc=$?
  echo "  load after: $(cut -d' ' -f1-3 /proc/loadavg)"
  LAST_END=$(date +%s)
  local dt=$(( LAST_END - t0 ))
  if [ $rc = 0 ]; then echo "=== OK $rid (${dt} s)"; log_status "$step" "$rid" 0 "$dt" ok
  else echo "=== FAILED $rid rc=$rc (${dt} s)"; log_status "$step" "$rid" "$rc" "$dt" FAILED; fi
  return 0
}

skip() { echo "--- [step $1] skip $2: $3"; log_status "$1" "$2" - 0 "skip: $3"; }

build() {   # stem   (build_engines.py builds a stem with _qdq_ in its name as a Q/DQ INT8 network)
  local s=$1
  if [ -f "$ENG/$s.engine" ] && [ -f "$ENG/$s.layers.csv" ]; then skip 1 "build_$s" "engine exists"; return; fi
  if [ -f "$ENG/$s.engine" ]; then skip 1 "build_$s" "INCOMPLETE: engine without layers.csv, inspect"; return; fi
  if [ ! -f "$ONNX/$s.onnx" ]; then echo "FAILED build_$s: $ONNX/$s.onnx missing"; log_status 1 "build_$s" missing 0 "no onnx"; return; fi
  run_proc 1 "build_$s" $PY build_engines.py --onnx-dir "$ONNX" --out-dir "$ENG" --only "$s"
}

need_engines() {   # step run_id stems... ; returns 1 (and logs) when an engine is missing
  local step=$1 rid=$2; shift 2
  local s
  for s in "$@"; do
    if [ ! -f "$ENG/$s.engine" ]; then skip "$step" "$rid" "engine $s missing"; return 1; fi
  done
  return 0
}

already() {   # step run_id ; returns 0 when this run_id must be skipped
  [ $QUICK = 1 ] && return 1
  $PY session_state.py has-run "$OUT" "$2"; local r=$?
  if [ $r = 0 ]; then skip "$1" "$2" "already in $OUT/efficiency_chain.csv"; return 0; fi
  if [ $r = 2 ]; then skip "$1" "$2" "INTERRUPTED: $OUT/latency_raw/$2.csv exists without a row; move it aside to rerun"; return 0; fi
  return 1
}

bench_fixed() {   # name stem [drift]
  local name=$1 s=$2 rt=$RT extra=""
  if [ "${3:-}" = drift ] && [ $QUICK = 0 ]; then rt=drift; extra="--run-type drift"; fi
  local step=2; [ "${3:-}" = drift ] && step=5
  local rid; rid=$($PY session_state.py run-id fixed "$name" "$rt")
  need_engines $step "$rid" "$s" || return
  already $step "$rid" && return
  wait_gap_and_idle
  run_proc $step "$rid" $PY nohost.py bench_chain.py --mode fixed --depth 1 --name "$name" --engines "$ENG/$s.engine" \
    --out-dir "$OUT" $QF $extra
}

eval_run() {   # step name threshold stems...
  local step=$1 name=$2 th=$3; shift 3
  local rid="eval_${name}_t${th}"
  if [ "${SKIP_EVAL:-0}" = 1 ]; then skip "$step" "$rid" "SKIP_EVAL=1"; return; fi
  local engines="" s
  for s in "$@"; do engines="$engines $ENG/$s.engine"; done
  need_engines "$step" "$rid" "$@" || return
  if [ -f "$EVAL_OUT/${name}_t${th}.json" ]; then skip "$step" "$rid" "$EVAL_OUT/${name}_t${th}.json exists"; return; fi
  if [ -f "$EVAL_OUT/${name}_t${th}.csv" ]; then skip "$step" "$rid" "INTERRUPTED: csv without json; move it aside"; return; fi
  wait_gap_and_idle
  run_proc "$step" "$rid" $PY eval_resloop.py --name "$name" --threshold "$th" --engines $engines \
    --list "$LIST" --root "$DATA" --onnx-dir "$ONNX" --out "$EVAL_OUT"
}

each_engine() {   # function: calls "$1 name stem" for every FP16 engine and INT8 variant, model by model
  local m rest name v
  for m in $MODELS; do
    name=${m%%:*}; rest=${m#*:}
    "$1" "$name" "${rest%%:*}"
    for v in $(echo "${rest#*:}" | tr ',' ' '); do "$1" "${name}_int8_${v%%=*}" "${v#*=}"; done
  done
}

bench_one() { bench_fixed "$1" "$2"; }
eval_one() { eval_run 4 "$1" 1 "$2"; }

# ---------------- checks and estimates ----------------
echo "int8 session $SESSION  quick=$QUICK  out=$OUT  list=$LIST  data=$DATA  gap=${GAP}s  log=$LOG"
echo "models (name:FP16 stem:INT8 variants):"; for m in $MODELS; do echo "  $m"; done
echo "LPCV_POWER_MODE=${LPCV_POWER_MODE:-unset}  LAB1_HELPER_DIR=${LAB1_HELPER_DIR:-/course-data/lab1 (default)}"
if [ $QUICK = 0 ] && [ "${LPCV_POWER_MODE:-}" != 15W ]; then echo "ERROR: LPCV_POWER_MODE is not 15W"; exit 2; fi
for f in "$LIST" jcommon.py trt_chain.py build_engines.py bench_chain.py eval_chain.py resloop.py \
         eval_resloop.py session_state.py nohost.py; do
  [ -f "$f" ] || { echo "ERROR: $f missing"; exit 2; }
done
first=$(head -1 "$LIST" | cut -f1)
[ -f "$DATA/$first" ] || { echo "ERROR: first listed image $DATA/$first not found; set DATA"; exit 2; }
for s in $ALL_STEMS; do
  [ -f "$ONNX/$s.onnx" ] && [ -f "$ONNX/$s.json" ] || echo "WARNING: $ONNX/$s.onnx or .json missing"
done
PER=$(( WIN_S + GAP ))
echo "Lower bound for the fixed runs (windows and gaps only): $NRUN runs x ${PER} s = $(( NRUN * PER / 60 )) min"

# ---------------- step 1: engines ----------------
echo; echo "##### step 1: FP16 and Q/DQ INT8 engines"
for s in $ALL_STEMS; do build "$s"; done
for s in $ALL_STEMS; do
  if [ -f "$ENG/$s.precision.json" ]; then
    $PY -c "import json,sys; r=json.load(open(sys.argv[1])); print('  %s: flags %s, Q/DQ layers %d/%d, layers by output precisions %s, engine GEMM/conv layers with all inputs INT8 %d/%d (some INT8 %d), Myelin layers %d' % (r['engine'], '+'.join(r['builder_flags']), r['network_quantize_layers'], r['network_dequantize_layers'], r['layers_by_all_output_precisions'], r['gemm_like_with_int8_input'], len(r['gemm_like_layers']), r['gemm_like_with_some_int8_input'], r['myelin_layers']))" "$ENG/$s.precision.json"
    $PY -c "import json,sys; c=json.load(open(sys.argv[1]))['quantization']['coverage']; print('    INT8 share from the Q/DQ ONNX (the reported figure): %d/%d GEMMs by count (%.1f %%), %.1f %% by MACs' % (c['int8_nodes'], c['gemm_nodes'], 100 * c['int8_share_count'], 100 * c['int8_share_macs']))" "$ONNX/$s.json" 2>/dev/null \
      || echo "    INT8 share: $ONNX/$s.json has no quantization.coverage block"
  fi
done

# ---------------- step 2: fixed-mode latency and energy, FP16 then INT8, model by model ----------------
echo; echo "##### step 2: fixed mode, FP16 and INT8 engines of each model back to back"
each_engine bench_one

# ---------------- step 5: drift repeat of the first run ----------------
echo; echo "##### step 5: drift repeat"
first_model=$(echo $MODELS | cut -d' ' -f1)
first_rest=${first_model#*:}
bench_fixed "${first_model%%:*}" "${first_rest%%:*}" drift

# ---------------- step 4: accuracy of every engine on the full list ----------------
echo; echo "##### step 4: single-engine accuracy, FP16 and INT8"
each_engine eval_one

echo; echo "##### int8 session $SESSION finished $(date +%H:%M:%S). Status table ($STATUS):"
column -t -s "$(printf '	')" "$STATUS" 2>/dev/null || cat "$STATUS"
echo "FAILED lines this file: $(grep -c FAILED "$STATUS")"
echo SESSION_DONE
