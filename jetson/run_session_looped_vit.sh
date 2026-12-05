#!/usr/bin/env bash
# One board session for the looped ViT (block loop 3,3,2,3) trained with extended distillation, seed 0
# (vit_tiny_block_loop_3_3_2_3_extended_distillation_seed0). The model was trained at 224 px only. Its two
# engines run the same weights at 176 and at 224 px: a 176 px pass, then the 224 px pass when the maximum
# softmax probability of the 176 px pass is below the threshold.
# The 176 and 224 engines alone (latency, energy, accuracy) and the chain at the threshold LOOP_TH
# (stream latency and energy, accuracy).
# ViT-B/16 teacher and plain ViT-Ti/224 fixed rows are measured in the same session as references.
# Same helpers, protocol, resume and --quick behaviour as run_session_vit_tiny_176_224.sh, which this script
# copies. Each run is a new python3 process.
#   ./run_session_looped_vit.sh --quick   smoke path (short windows, 90-image list). Run this first.
#   ./run_session_looped_vit.sh           one session. Finished run_ids, built engines and finished evals are skipped.
# Environment: DATA (default data/resisc45), RESULTS_DIR (default results_looped_vit; one folder per session),
#              SKIP_EVAL=1 skips the accuracy runs, LPCV_POWER_MODE must be 15W (except --quick),
#              LOOP_TH (required): threshold of the 176 -> 224 px chain for seed 0,
#              SEEDS (default "0"): a seed whose ONNX or JSON files are missing is skipped with a step-log line.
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
  OUT=smoke_results_looped_vit; LIST=lists/test_quick.txt; GAP=5; QF=--quick; RT=smoke
  EVAL_OUT=$OUT/eval_$SESSION
  WIN_S=11; TIMED=100            # bench_chain QUICK: 2 settle + 3 idle + 1 warm-up + 5 busy; 100 timed
else
  OUT=${RESULTS_DIR:-results_looped_vit}; LIST=lists/test.txt; GAP=60; QF=; RT=final
  EVAL_OUT=$OUT/eval
  WIN_S=34; TIMED=1000           # bench_chain FULL: 2 settle + 10 idle + 2 warm-up + 20 busy; 1000 timed
fi
mkdir -p logs "$OUT" "$ENG"
LOG=logs/session_${SESSION}_looped_vit$([ $QUICK = 1 ] && echo _quick).log
exec > >(tee -a "$LOG") 2>&1
STATUS=$OUT/steps.tsv
[ -s "$STATUS" ] || printf 'time\tstep\trun\trc\tseconds\tnote\n' > "$STATUS"

# ONNX stems (files onnx/<stem>.onnx and onnx/<stem>.json)
TEACHER=vit_base_teacher_dense_r224
TI224=vit_tiny_r224_seed0_single_r224
SEEDS=${SEEDS:-0}
stem176() { echo "vit_tiny_block_loop_3_3_2_3_extended_distillation_seed$1_blockloop_r176_d2_h3m3l2t3"; }
stem224() { echo "vit_tiny_block_loop_3_3_2_3_extended_distillation_seed$1_blockloop_r224_d2_h3m3l2t3"; }
# Threshold: the threshold with the lowest validation MACs that reaches 96.5 % validation top-1 on the
# 176 -> 224 px chain, as in run_session_vit_tiny_176_224.sh. The sessions of 2026-12-04 used LOOP_TH=0.71.
TH16_0=${LOOP_TH:?set LOOP_TH (validation threshold of the 176 -> 224 px chain, seed 0)}
TH16_1=
TH16_2=

# seeds with all four files (176 and 224, ONNX and JSON) and a threshold; the others are skipped below
ACTIVE=""
MISSING_SEEDS=""
for sd in $SEEDS; do
  ok=1
  for s in $(stem176 "$sd") $(stem224 "$sd"); do
    [ -f "$ONNX/$s.onnx" ] && [ -f "$ONNX/$s.json" ] || ok=0
  done
  th_var=TH16_$sd
  [ -n "${!th_var:-}" ] || ok=0
  if [ $ok = 1 ]; then ACTIVE="$ACTIVE $sd"; else MISSING_SEEDS="$MISSING_SEEDS $sd"; fi
done
ALL_STEMS="$TEACHER $TI224"
for sd in $ACTIVE; do ALL_STEMS="$ALL_STEMS $(stem176 "$sd") $(stem224 "$sd")"; done
BUILD_STEMS=$ALL_STEMS
NSEED=$(echo $ACTIVE | wc -w)
NOLD=0   # no extra threshold in this session
NRUN=$(( 2 + 2 * NSEED + 1 ))      # fixed rows: teacher, vit_tiny_r224, 176 and 224 per seed, drift repeat
NSTREAM=$(( NSEED + NOLD ))
NEVAL=$(( 3 * NSEED + NOLD ))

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

build() {   # stem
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

bench_loop() {   # name low_stem high_stem threshold
  local rid; rid=$($PY session_state.py run-id stream "$1" "$4" "$RT")
  need_engines 3 "$rid" "$2" "$3" || return
  already 3 "$rid" && return
  wait_gap_and_idle
  run_proc 3 "$rid" $PY nohost.py bench_resloop.py --name "$1" --threshold "$4" --low "$ENG/$2.engine" \
    --high "$ENG/$3.engine" --list "$LIST" --root "$DATA" --onnx-dir "$ONNX" --out-dir "$OUT" $QF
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

# ---------------- checks and estimates ----------------
echo "looped_vit session $SESSION  quick=$QUICK  out=$OUT  list=$LIST  data=$DATA  gap=${GAP}s  log=$LOG"
echo "LPCV_POWER_MODE=${LPCV_POWER_MODE:-unset}  LAB1_HELPER_DIR=${LAB1_HELPER_DIR:-/course-data/lab1 (default)}"
echo "SEEDS=$SEEDS  active:${ACTIVE:- none}  skipped:${MISSING_SEEDS:- none}"
if [ $QUICK = 0 ] && [ "${LPCV_POWER_MODE:-}" != 15W ]; then echo "ERROR: LPCV_POWER_MODE is not 15W"; exit 2; fi
for f in "$LIST" jcommon.py trt_chain.py build_engines.py bench_chain.py eval_chain.py resloop.py \
         bench_resloop.py eval_resloop.py session_state.py nohost.py; do
  [ -f "$f" ] || { echo "ERROR: $f missing"; exit 2; }
done
first=$(head -1 "$LIST" | cut -f1)
[ -f "$DATA/$first" ] || { echo "ERROR: first listed image $DATA/$first not found; set DATA"; exit 2; }
for s in $ALL_STEMS; do
  [ -f "$ONNX/$s.onnx" ] && [ -f "$ONNX/$s.json" ] || echo "WARNING: $ONNX/$s.onnx or .json missing"
done
for sd in $MISSING_SEEDS; do
  skip 0 "seed_s$sd" "onnx/json of $(stem176 "$sd") or $(stem224 "$sd") missing, or no TH16_$sd"
done
PER=$(( WIN_S + GAP ))
echo "Lower bound (windows and gaps only): $NRUN fixed + $NSTREAM stream runs x ${PER} s = $(( (NRUN + NSTREAM) * PER / 60 )) min"
echo "  + $NEVAL evals over $(grep -c . "$LIST") images (about 1-2 min each + ${GAP} s gap), not in the bound"

# ---------------- step 1: engines ----------------
echo; echo "##### step 1: FP16 engines"
for s in $BUILD_STEMS; do build "$s"; done

# ---------------- step 2: fixed-mode latency and energy, one engine each ----------------
echo; echo "##### step 2: fixed mode, single engines"
bench_fixed vit_base_teacher $TEACHER
bench_fixed vit_tiny_r224 $TI224
for sd in $ACTIVE; do
  bench_fixed "looped_vit_extended_distillation_r176_seed$sd" "$(stem176 "$sd")"
  bench_fixed "looped_vit_extended_distillation_r224_seed$sd" "$(stem224 "$sd")"
done

# ---------------- step 3: 176/224 chain, stream latency and energy, and accuracy ----------------
echo; echo "##### step 3: 176/224 chain"
for sd in $ACTIVE; do
  th_var=TH16_$sd
  eval_run 3 "looped_vit_extended_distillation_r176_r224_seed$sd" "${!th_var}" "$(stem176 "$sd")" "$(stem224 "$sd")"
  bench_loop "looped_vit_extended_distillation_r176_r224_seed$sd" "$(stem176 "$sd")" "$(stem224 "$sd")" "${!th_var}"
done

# ---------------- step 5: drift repeat of the first run ----------------
echo; echo "##### step 5: drift repeat"
bench_fixed vit_base_teacher $TEACHER drift

# ---------------- step 4: accuracy of single engines on the full list ----------------
echo; echo "##### step 4: single-engine accuracy"
for sd in $ACTIVE; do
  eval_run 4 "looped_vit_extended_distillation_r224_seed$sd" 1 "$(stem224 "$sd")"
  eval_run 4 "looped_vit_extended_distillation_r176_seed$sd" 1 "$(stem176 "$sd")"
done

echo; echo "##### looped_vit session $SESSION finished $(date +%H:%M:%S). Status table ($STATUS):"
column -t -s "$(printf '\t')" "$STATUS" 2>/dev/null || cat "$STATUS"
echo "FAILED lines this file: $(grep -c FAILED "$STATUS")"
echo SESSION_DONE
