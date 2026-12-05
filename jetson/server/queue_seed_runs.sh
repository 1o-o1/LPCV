#!/bin/bash
# Training machine: starts the remaining seed runs of 2026-12-04 in parallel, each followed by its test
# evaluation, and the test evaluation of the looped ViT with extended distillation, seeds 1 and 2, when their
# training queue has finished. Usage: bash queue_seed_runs.sh > logs/queue_seed_runs.log 2>&1
# The script changes to src/ of this repository. All paths are relative to that folder. The seed-0 runs under
# runs/ are not in this repository. The training queue of the looped ViT seeds is not included either; it
# writes QUEUE_DONE to logs/block_loop_extended_distillation_queue.log when it ends.
# results/seed_runs_2026-12-04/queue_seed_runs.log is the log of the run of this script.
set -u
export HF_HOME=hf_home HF_HUB_OFFLINE=1
cd "$(dirname "$0")/../../src" || exit 1
PY=python
mkdir -p logs
say() { echo "$(date +%H:%M:%S) $*"; }
ev() { $PY -B evaluate.py --ckpt runs/$1/best.pt --out runs/$1/eval --tag $1 > logs/$1.eval.out 2>&1
       say "EVAL $1 rc=$? $(grep -hE ' test: ' logs/$1.eval.out | tr '\n' ' ' | cut -c1-200)"; }
one() {   # seed-0 run, seed: reseed.py repeats the training arguments of the run with the other seed
  local run=$1 s=$2 n=${1%_seed0}_seed$2
  [ -e runs/$n ] && mv runs/$n runs/${n}_old_$(date +%H%M)
  local a; a=$($PY -B reseed.py $run $s) || { say "RESEED_FAIL $n"; return; }
  say "START $n"; eval "$PY -B train.py $a" > logs/$n.train.out 2>&1; say "END $n rc=$?"; ev $n; }
one vit_tiny_block_loop_3_3_2_3_e40_seed0 1 & one vit_tiny_block_loop_3_3_2_3_e40_seed0 2 &
one vit_small_r224_seed0 1 & one vit_small_r224_seed0 2 &
one vit_tiny_recurrent_loop_experts4_attn1_seed0 1 & one vit_tiny_recurrent_loop_experts4_attn1_seed0 2 &
one vit_tiny_moe_loop_k12_a12_seed0 1 & one vit_tiny_moe_loop_k12_a12_seed0 2 &
one vit_tiny_block_loop_3_3_2_3_exit_seed0 2 &
( until grep -q QUEUE_DONE logs/block_loop_extended_distillation_queue.log 2>/dev/null; do sleep 60; done
  ev vit_tiny_block_loop_3_3_2_3_extended_distillation_seed1 & ev vit_tiny_block_loop_3_3_2_3_extended_distillation_seed2 & wait ) &
wait; say QUEUE_SEED_RUNS_DONE
