#!/usr/bin/env bash
# One measurement session on the Jetson: build engines, fixed-depth runs, two-resolution loop, accuracy runs,
# drift repeat. Each run is a new python3 process.
#   ./run_session.sh --quick     Smoke run with short windows, the 90-image list and 3 engines. Run this first.
#   ./run_session.sh             The session. It can be stopped with Ctrl-C and started again. Finished
#                                run_ids, built engines and finished accuracy runs are skipped.
# Environment:
#   DATA             image root that contains test/<class>/<file>.jpg (default: data/resisc45)
#   RESULTS_DIR      output folder of a full session (default: results_chain). Use a second folder for a
#                    repeat session.
#   SKIP_EVAL        SKIP_EVAL=1 skips the accuracy runs. A repeat session needs only latency and energy.
#   LPCV_POWER_MODE  must be 15W. bench_chain.py checks it. Without --quick the session stops when it is not 15W.
#   LAB1_HELPER_DIR  folder with the course files power_window.py and lab1_trt.py (default: /course-data/lab1)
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
  OUT=smoke_results_chain; LIST=lists/test_quick.txt; GAP=5; QF=--quick; RT=smoke
  EVAL_OUT=$OUT/eval_$SESSION
  WIN_S=11; TIMED=100            # bench_chain QUICK: 2 s settle, 3 s idle, 1 s warm-up, 5 s busy, 100 timed inferences
else
  OUT=${RESULTS_DIR:-results_chain}; LIST=lists/test.txt; GAP=60; QF=; RT=final
  EVAL_OUT=$OUT/eval
  WIN_S=34; TIMED=1000           # bench_chain FULL: 2 s settle, 10 s idle, 2 s warm-up, 20 s busy, 1000 timed inferences
fi
mkdir -p logs "$OUT" "$ENG"
LOG=logs/session_${SESSION}$([ $QUICK = 1 ] && echo _quick).log
exec > >(tee -a "$LOG") 2>&1
STATUS=$OUT/steps.tsv
[ -s "$STATUS" ] || printf 'time\tstep\trun\trc\tseconds\tnote\n' > "$STATUS"

# ONNX stems (files onnx/<stem>.onnx and onnx/<stem>.json)
TEACHER=vit_base_teacher_dense_r224
TI224=vit_tiny_r224_seed0_single_r224
# Step 1 builds the engine of TI224_E20. No later step uses it.
TI224_E20=vit_tiny_r224_e20_seed0_single_r224
TI_LOOP_160=vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r160
TI_LOOP_176=vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r176
TI_LOOP_192=vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r192
TI_LOOP_224=vit_tiny_resolution_loop_160_176_192_224_seed0_mrloop_r224
TI176=vit_tiny_r176_seed0_single_r176
FASTVIT=fastvit_t8_r224_lr2e4_seed0_timm-single_r224
S224=vit_small_r224_seed0_single_r224
EFFV2=efficientformerv2_s1_r224_lr2e4_seed0_timm-single_r224
MERGE=vit_tiny_token_merge_7_seed0_merge_r224_m7s0
ALL_STEMS="$TEACHER $TI224 $TI_LOOP_192 $TI_LOOP_224 $TI176 $FASTVIT $S224 $TI_LOOP_160 $TI_LOOP_176 $EFFV2 $MERGE $TI224_E20"
if [ $QUICK = 1 ]; then BUILD_STEMS="$TI224 $TI_LOOP_192 $TI_LOOP_224"; else BUILD_STEMS=$ALL_STEMS; fi
# Thresholds for seed 0 (run vit_tiny_resolution_loop_160_176_192_224_seed0), from
# results/resolution_loop/resolution_loop_chains.csv: 192/224 -> 0.39, 176/224 -> 0.58
TH_192=0.39
TH_176=0.58

# The session start counts as the end of the previous process, because a resumed session can follow another one.
LAST_END=$(date +%s)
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

need_engines() {   # step run_id stems... Returns 1 and logs a skip when an engine is missing.
  local step=$1 rid=$2; shift 2
  local s
  for s in "$@"; do
    if [ ! -f "$ENG/$s.engine" ]; then skip "$step" "$rid" "engine $s missing"; return 1; fi
  done
  return 0
}

already() {   # step run_id. Returns 0 when this run_id must be skipped.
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
echo "session $SESSION  quick=$QUICK  out=$OUT  list=$LIST  data=$DATA  gap=${GAP}s  log=$LOG"
echo "LPCV_POWER_MODE=${LPCV_POWER_MODE:-unset}  LAB1_HELPER_DIR=${LAB1_HELPER_DIR:-/course-data/lab1 (default)}"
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
NLIST=$(grep -c . "$LIST")
PER=$(( WIN_S + GAP ))
echo "Estimated duration of the protocol windows and the gaps. Not included, because not measured on the board:"
echo "engine load, $TIMED timed inferences per bench run, image decoding and engine building."
echo "  step 1 build: $(echo $BUILD_STEMS | wc -w) engines, not estimated"
echo "  step 2 fixed: 11 runs x ${PER} s = $(( 11 * PER )) s ($(( 11 * PER / 60 )) min) + 11 x $TIMED timed inferences"
echo "  step 3 loop:  2 evals x $NLIST images (not estimated) + 2 stream runs x ${PER} s = $(( 2 * PER )) s + image preprocessing"
echo "  step 4 acc:   2 evals x $NLIST images, not estimated (+ ${GAP} s gap each)"
echo "  step 5 drift: 1 run x ${PER} s"
echo "  lower bound for steps 2-5 windows and gaps: $(( 14 * PER + 4 * GAP )) s ($(( (14 * PER + 4 * GAP) / 60 )) min)"

# ---------------- step 1: engines ----------------
echo; echo "##### step 1: FP16 engines"
for s in $BUILD_STEMS; do build "$s"; done

# ---------------- step 2: fixed-mode latency and energy, one engine each ----------------
echo; echo "##### step 2: fixed mode, single engines"
bench_fixed vit_base_teacher $TEACHER
bench_fixed vit_tiny_r224       $TI224
bench_fixed vit_tiny_resolution_loop_r192     $TI_LOOP_192
bench_fixed vit_tiny_resolution_loop_r224     $TI_LOOP_224
bench_fixed vit_tiny_r176       $TI176
bench_fixed fastvit_t8_r224  $FASTVIT
bench_fixed vit_small_r224        $S224
bench_fixed vit_tiny_resolution_loop_r160     $TI_LOOP_160
bench_fixed vit_tiny_resolution_loop_r176     $TI_LOOP_176
bench_fixed efficientformerv2_s1_r224    $EFFV2
bench_fixed vit_tiny_token_merge_7    $MERGE

# ---------------- step 3: resolution loop ----------------
echo; echo "##### step 3: resolution loop"
eval_run 3 vit_tiny_resolution_loop_r192_r224 $TH_192 $TI_LOOP_192 $TI_LOOP_224
bench_loop vit_tiny_resolution_loop_r192_r224 $TI_LOOP_192 $TI_LOOP_224 $TH_192
eval_run 3 vit_tiny_resolution_loop_r176_r224 $TH_176 $TI_LOOP_176 $TI_LOOP_224
bench_loop vit_tiny_resolution_loop_r176_r224 $TI_LOOP_176 $TI_LOOP_224 $TH_176

# ---------------- step 4: accuracy of single engines on the full list ----------------
echo; echo "##### step 4: single-engine accuracy"
eval_run 4 vit_tiny_r224 1 $TI224
eval_run 4 fastvit_t8_r224 1 $FASTVIT

# ---------------- step 5: drift repeat of the first run ----------------
echo; echo "##### step 5: drift repeat"
bench_fixed vit_base_teacher $TEACHER drift

echo; echo "##### session $SESSION finished $(date +%H:%M:%S). Status table ($STATUS):"
column -t -s "$(printf '\t')" "$STATUS" 2>/dev/null || cat "$STATUS"
echo "FAILED lines this file: $(grep -c FAILED "$STATUS")"
