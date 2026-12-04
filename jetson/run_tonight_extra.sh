#!/usr/bin/env bash
# Extra measurements on the Jetson after run_tonight.sh (round 8: fastvit_t8 trained at 160/192/224 with one
# weight set, "timm-mr", run h8_R1_mr_s0, shared BN statistics). Same helpers, protocol, output folders,
# resume and --quick behaviour as run_tonight.sh. Each run is a fresh python3 process.
#   ./run_tonight_extra.sh --quick   smoke path (short windows, 90-image list, the 3 engines built). Run FIRST.
#   ./run_tonight_extra.sh           the extra session. Safe to stop (Ctrl-C) and start again: finished run_ids,
#                                    built engines and finished evals are skipped.
# Needs on the board, in addition to the CHECKLIST.md files: onnx/h8_R1_mr_s0_timm-mr_r160.onnx/.json,
# onnx/h8_R1_mr_s0_timm-mr_r192.onnx/.json and onnx/h8_R1_mr_s0_timm-mr_r224.onnx/.json
# (from results/onnx/).
# Environment: DATA = image root that contains test/<class>/<file>.jpg (default: data/resisc45)
#              LPCV_POWER_MODE must be 15W (checked by bench_chain.py; the session stops if not, except --quick)
#              LAB1_HELPER_DIR (default /course-data/lab1) holds the unchanged power_window.py and lab1_trt.py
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
  WIN_S=11; TIMED=100            # bench_chain QUICK: 2 settle + 3 idle + 1 warm-up + 5 busy; 100 timed
else
  OUT=results_chain; LIST=lists/test.txt; GAP=60; QF=; RT=final
  EVAL_OUT=$OUT/eval
  WIN_S=34; TIMED=1000           # bench_chain FULL: 2 settle + 10 idle + 2 warm-up + 20 busy; 1000 timed
fi
mkdir -p logs "$OUT" "$ENG"
LOG=logs/session_${SESSION}_extra$([ $QUICK = 1 ] && echo _quick).log
exec > >(tee -a "$LOG") 2>&1
STATUS=$OUT/steps.tsv
[ -s "$STATUS" ] || printf 'time\tstep\trun\trc\tseconds\tnote\n' > "$STATUS"

# ONNX stems (files onnx/<stem>.onnx and onnx/<stem>.json)
MR_160=h8_R1_mr_s0_timm-mr_r160
MR_192=h8_R1_mr_s0_timm-mr_r192
MR_224=h8_R1_mr_s0_timm-mr_r224
ALL_STEMS="$MR_160 $MR_192 $MR_224"
BUILD_STEMS=$ALL_STEMS
# best two-engine R1 chain at the seed-0 val-match threshold (a), from results/multires/leaderboard.csv
# (round 8, seed 0, shared BN, target (a) = fastvit_t8/224 seed-0 val top-1 96.2222): 160 -> 224, threshold 0.77;
# server PyTorch: test 6040/6300 = 95.873 %, exit counts 5586 / 714, mean rel MACs 0.01861 (fastvit_t8/224 alone 0.02984).
# The three-pass chain 160 -> 192 -> 224 is not used: resloop.py / bench_resloop.py take two engines only.
LOOP_NAME=mr160_224
LOOP_LOW=$MR_160
TH_A=0.77

LAST_END=$(date +%s)   # session start counts as the end of the previous process (a resumed session may follow one)
log_status() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%H:%M:%S)" "$1" "$2" "$3" "$4" "$5" >> "$STATUS"; }

wait_gap_and_idle() {
  if [ "$LAST_END" -gt 0 ]; then
    local left=$(( LAST_END + GAP - $(date +%s) ))
    if [ $left -gt 0 ]; then echo "  gap: sleeping ${left} s"; sleep $left; fi
  fi
  local g i
  for i in $(seq 1 24); do
    g=$($PY tonight_state.py gr3d 2>/dev/null | tail -n 1)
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
  $PY tonight_state.py has-run "$OUT" "$2"; local r=$?
  if [ $r = 0 ]; then skip "$1" "$2" "already in $OUT/efficiency_chain.csv"; return 0; fi
  if [ $r = 2 ]; then skip "$1" "$2" "INTERRUPTED: $OUT/latency_raw/$2.csv exists without a row; move it aside to rerun"; return 0; fi
  return 1
}

bench_fixed() {   # name stem
  local name=$1 s=$2 step=2
  local rid; rid=$($PY tonight_state.py run-id fixed "$name" "$RT")
  need_engines $step "$rid" "$s" || return
  already $step "$rid" && return
  wait_gap_and_idle
  run_proc $step "$rid" $PY nohost.py bench_chain.py --mode fixed --depth 1 --name "$name" --engines "$ENG/$s.engine" \
    --out-dir "$OUT" $QF
}

bench_loop() {   # name low_stem high_stem threshold
  local rid; rid=$($PY tonight_state.py run-id stream "$1" "$4" "$RT")
  need_engines 3 "$rid" "$2" "$3" || return
  already 3 "$rid" && return
  wait_gap_and_idle
  run_proc 3 "$rid" $PY nohost.py bench_resloop.py --name "$1" --threshold "$4" --low "$ENG/$2.engine" \
    --high "$ENG/$3.engine" --list "$LIST" --root "$DATA" --onnx-dir "$ONNX" --out-dir "$OUT" $QF
}

eval_run() {   # step name threshold stems...
  local step=$1 name=$2 th=$3; shift 3
  local rid="eval_${name}_t${th}"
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
echo "extra session $SESSION  quick=$QUICK  out=$OUT  list=$LIST  data=$DATA  gap=${GAP}s  log=$LOG"
echo "LPCV_POWER_MODE=${LPCV_POWER_MODE:-unset}  LAB1_HELPER_DIR=${LAB1_HELPER_DIR:-/course-data/lab1 (default)}"
if [ $QUICK = 0 ] && [ "${LPCV_POWER_MODE:-}" != 15W ]; then echo "ERROR: LPCV_POWER_MODE is not 15W"; exit 2; fi
for f in "$LIST" jcommon.py trt_chain.py build_engines.py bench_chain.py eval_chain.py resloop.py \
         bench_resloop.py eval_resloop.py tonight_state.py nohost.py; do
  [ -f "$f" ] || { echo "ERROR: $f missing"; exit 2; }
done
first=$(head -1 "$LIST" | cut -f1)
[ -f "$DATA/$first" ] || { echo "ERROR: first listed image $DATA/$first not found; set DATA"; exit 2; }
for s in $ALL_STEMS; do
  [ -f "$ONNX/$s.onnx" ] && [ -f "$ONNX/$s.json" ] || echo "WARNING: $ONNX/$s.onnx or .json missing"
done
NLIST=$(grep -c . "$LIST")
PER=$(( WIN_S + GAP ))
echo "Estimated duration (protocol windows and gaps only; engine load, $TIMED timed inferences per bench run,"
echo "image decoding and engine building are NOT included because they were never measured on the board):"
echo "  step 1 build: $(echo $BUILD_STEMS | wc -w) engines, not estimated"
echo "  step 2 fixed: 3 runs x ${PER} s = $(( 3 * PER )) s ($(( 3 * PER / 60 )) min) + 3 x $TIMED timed inferences"
echo "  step 3 loop:  1 eval x $NLIST images (not estimated) + 1 stream run x ${PER} s + image preprocessing"
echo "  lower bound for steps 2-3 windows and gaps: $(( 4 * PER + GAP )) s ($(( (4 * PER + GAP) / 60 )) min)"

# ---------------- step 1: engines ----------------
echo; echo "##### step 1: FP16 engines (round 8)"
for s in $BUILD_STEMS; do build "$s"; done

# ---------------- step 2: fixed-mode latency and energy, one engine each ----------------
echo; echo "##### step 2: fixed mode, single engines (round 8)"
bench_fixed mr_fv_r160 $MR_160
bench_fixed mr_fv_r192 $MR_192
bench_fixed mr_fv_r224 $MR_224

# ---------------- step 3: resolution loop ----------------
echo; echo "##### step 3: resolution loop (round 8)"
eval_run 3 $LOOP_NAME $TH_A $LOOP_LOW $MR_224
bench_loop $LOOP_NAME $LOOP_LOW $MR_224 $TH_A

echo; echo "##### extra session $SESSION finished $(date +%H:%M:%S). Status table ($STATUS):"
column -t -s "$(printf '\t')" "$STATUS" 2>/dev/null || cat "$STATUS"
echo "FAILED lines this file: $(grep -c FAILED "$STATUS")"
