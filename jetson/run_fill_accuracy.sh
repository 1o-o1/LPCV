#!/usr/bin/env bash
# Board top-1 (seed 0, full test list) of engines that have energy rows but no board accuracy: ViT-S/16 at 224,
# ViT-Ti/16 at 176, token merging, and the recurrent and block loops with extended distillation (seed 0). Each engine is built
# if it is missing, then eval_resloop.py runs as in step 4 of run_session_int8.sh.
set -u
cd "$(dirname "$0")" || exit 1
OUT=results_fill; mkdir -p $OUT/eval logs
for s in vit_small_r224_seed0_single_r224 vit_tiny_r176_seed0_single_r176 vit_tiny_token_merge_7_seed0_merge_r224_m7s0 vit_tiny_recurrent_loop_experts4_attn10_extended_distillation_seed0_recloop_r224_d12_e4a10 vit_tiny_block_loop_3_3_2_3_extended_distillation_seed0_blockloop_r224_d2_h3m3l2t3; do
  [ -f engines/$s.engine ] || python3 build_engines.py --onnx-dir onnx --out-dir engines --only $s
  [ -f $OUT/eval/${s}_t1.json ] || python3 eval_resloop.py --name $s --threshold 1 --engines engines/$s.engine \
    --list lists/test.txt --root data/resisc45 --onnx-dir onnx --out $OUT/eval
  echo "rc=$? $s"
done
echo FILL_DONE
