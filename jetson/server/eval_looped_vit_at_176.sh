#!/bin/bash
# Training machine: evaluates the looped ViT with extended distillation (seeds 0, 1, 2), which was trained at
# 224 px only, at 176 px input. The script copies each checkpoint with the stored training argument res set
# to 176 and runs evaluate.py on the copy. No weight changes. Usage: bash eval_looped_vit_at_176.sh
# The script changes to src/ of this repository. All paths are relative to that folder. The checkpoints under
# runs/ are not in this repository.
export HF_HOME=hf_home HF_HUB_OFFLINE=1
cd "$(dirname "$0")/../../src" || exit 1
PY=python
mkdir -p logs
for s in 0 1 2; do
  run=vit_tiny_block_loop_3_3_2_3_extended_distillation_seed$s
  src=runs/$run/best.pt; dst=runs/${run}_at176
  mkdir -p $dst
  $PY -B - "$src" "$dst/best.pt" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
a = ck["args"]; a = vars(a) if not isinstance(a, dict) else a
print("res before", a.get("res")); a["res"] = 176
if not isinstance(ck["args"], dict): ck["args"] = type(ck["args"])(**a)
else: ck["args"] = a
torch.save(ck, sys.argv[2]); print("saved res", 176)
PY
  $PY -B evaluate.py --ckpt $dst/best.pt --out $dst/eval --tag ${run}_at176 > logs/${run}_at176.eval.out 2>&1
  echo "seed $s rc=$? $(grep -hE '(val|test): [0-9]+/6300' logs/${run}_at176.eval.out | tr '\n' ' ' | cut -c1-220)"
done
