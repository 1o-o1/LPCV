#!/bin/bash
# Training machine: INT8 Q/DQ simulation of ViT-B/16 on the test list with quantize_qdq.py (linear layers,
# minmax calibration on 512 training images, onnxruntime on the CPU): the teacher, and the ViT-B/16 baselines
# with seeds 0 and 1 after their ONNX export. Usage: bash int8_vit_base_test.sh
# The script changes to src/ of this repository. All paths are relative to that folder. It needs
# onnx_board/vit_base_teacher_dense_r224.onnx and .json from export_board_onnx.sh, and the fine-tuned
# checkpoints runs/vit_base_r224_seed0/best.pt and runs/vit_base_r224_seed1/best.pt. The fine-tune script
# of the ViT-B/16 baselines and the checkpoints are not in this repository.
set -u
export HF_HOME=hf_home HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "$(dirname "$0")/../../src" || exit 1
PY=python; D=${LPCV_DATA:-data/resisc45}; OD=onnx_int8_test; mkdir -p $OD onnx_vit_base logs
say() { echo "$(date +%H:%M:%S) $*"; }
q() {  # onnx file, name
  nice -n 10 $PY -B quantize_qdq.py --onnx $1 --data-root $D --val-list $D/lists/test.txt --preset linear \
    --calib-method minmax --n-calib 512 --calib-seed 0 --val-n 0 --provider cpu --threads 8 --out-dir $OD \
    --name ${2}_qdq_lin_mm_TEST > logs/int8_test_$2.out 2>&1
  say "INT8 $2 rc=$? $(grep -h '^RESULT' logs/int8_test_$2.out | cut -c1-220)"; }
exp() {  # seed
  local s=$1 ck=runs/vit_base_r224_seed$1/best.pt
  SEED=$s CK=$ck nice -n 10 $PY -B - > logs/export_vit_base_seed$s.out 2>&1 <<'PYEOF'
import json, os
from pathlib import Path
import numpy as np, torch, onnx, onnxruntime as ort
from model_two_pass import create_vit
from model_merge_and_timm import set_fused_attn
torch.set_num_threads(8)
st = torch.load(os.environ["CK"], map_location="cpu", weights_only=False)
m = create_vit("vit_base_patch16_224", 45, dynamic=False)
m.load_state_dict(st.get("model", st), strict=True); m.eval(); set_fused_attn(m, False)
od = Path("onnx_vit_base"); stem = f"vit_base_r224_seed{os.environ['SEED']}_dense_r224"
op = od / f"{stem}.onnx"
with torch.no_grad():
    torch.onnx.export(m, (torch.randn(1, 3, 224, 224),), str(op), opset_version=17, input_names=["input"],
                      output_names=["logits"], do_constant_folding=True, dynamo=False)
onnx.checker.check_model(str(op), full_check=True)
src = json.load(open("onnx_board/vit_base_teacher_dense_r224.json"))
src.update({"file": op.name, "source_run": f"runs/vit_base_r224_seed{os.environ['SEED']}/best.pt",
            "description": f"fine-tuned ViT-B/16, seed {os.environ['SEED']}, one pass at 224"})
(od / f"{stem}.json").write_text(json.dumps(src, indent=1), encoding="utf-8")
print("wrote", op.name, flush=True)
PYEOF
  say "EXPORT seed$s rc=$? $(grep -h '^wrote\|Error' logs/export_vit_base_seed$s.out | head -1)"; }
q onnx_board/vit_base_teacher_dense_r224.onnx vit_base_teacher_dense_r224 &
exp 0; exp 1
q onnx_vit_base/vit_base_r224_seed0_dense_r224.onnx vit_base_r224_seed0_dense_r224 &
q onnx_vit_base/vit_base_r224_seed1_dense_r224.onnx vit_base_r224_seed1_dense_r224 &
wait; say DONE
