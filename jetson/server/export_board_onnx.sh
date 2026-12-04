# Export the fastvit_t8 and ViT-B teacher ONNX files on the training machine and compare them with PyTorch on
# validation images. Usage: bash export_board_onnx.sh
# The script changes to src/ of this repository. All paths are relative to that folder. It writes onnx_board/
# and logs/ there. The checkpoints under runs/ and teacher/ are not in this repository.
set -u
export HF_HOME=hf_home HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$(dirname "$0")/../../src" || exit 1
PY=python
OD=onnx_board
mkdir -p $OD logs
echo "== fastvit export"
t0=$(date +%s)
nice -n 19 $PY -B export_onnx.py --ckpt runs/fastvit_t8_r224_lr2e4_seed0/best.pt --out-dir $OD > logs/export_board_onnx_fastvit.out 2>&1; echo "rc=$? $(( $(date +%s)-t0 ))s"
grep -E '^wrote|Error' logs/export_board_onnx_fastvit.out | cut -c1-600 | sed "s#$HOME#~#g"
echo "== teacher export"
t0=$(date +%s)
nice -n 19 $PY -B - > logs/export_board_onnx_teacher.out 2>&1 <<'EOF'
import json, os
from pathlib import Path
import numpy as np, torch, timm, onnx, onnxruntime as ort
import macs as M
from model_two_pass import create_vit
from model_merge_and_timm import set_fused_attn
torch.set_num_threads(4)
ck = os.path.expanduser("teacher/vit_b16_finetuned.pt")
st = torch.load(ck, map_location="cpu", weights_only=False)
m = create_vit("vit_base_patch16_224", 45, dynamic=False)
m.load_state_dict(st.get("model", st), strict=True)
m.eval(); set_fused_attn(m, False)
od = Path(os.path.expanduser("onnx_board")); stem = "vit_base_teacher_dense_r224"
op, jp = od / f"{stem}.onnx", od / f"{stem}.json"
torch.manual_seed(0)
dummy = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    torch.onnx.export(m, (dummy,), str(op), opset_version=17, input_names=["input"], output_names=["logits"],
                      do_constant_folding=True, dynamo=False)
onnx.checker.check_model(str(op), full_check=True)
sess = ort.InferenceSession(str(op), providers=["CPUExecutionProvider"])
g = torch.Generator().manual_seed(1); worst, same = 0.0, 0
for _ in range(64):
    x = torch.randn(1, 3, 224, 224, generator=g)
    with torch.no_grad():
        r = m(x).numpy()
    o = sess.run(None, {"input": x.numpy()})[0]
    worst = max(worst, float(np.abs(r - o).max())); same += int((r.argmax(-1) == o.argmax(-1)).all())
check = {"onnx_checker": "passed", "opset": 17, "onnxruntime": ort.__version__, "n_inputs": 64,
         "input_distribution": "N(0,1), seeded", "max_abs_logit_diff": worst, "argmax_equal": same,
         "atol": 1e-3, "passed": bool(worst < 1e-3 and same == 64)}
info = {"file": op.name, "mode": "teacher-dense", "architecture": "vit_base_patch16_224", "resolution": 224,
        "input_shapes": [[1, 3, 224, 224]], "input_names": ["input"], "output_names": ["logits"], "batch": 1,
        "dtype": "float32", "depth": None, "params": int(sum(p.numel() for p in m.parameters())),
        "macs": int(M.REF), "rel_macs_vs_vit_b_224": 1.0, "ref_macs_vit_b_224": M.REF,
        "description": "fine-tuned ViT-B/16 teacher (vit_b16_finetuned.pt), one pass at 224",
        "preprocessing": {"color": "RGB", "layout": "NCHW", "resize": "whole image to 224x224, bicubic",
                          "scale": "pixel / 255", "mean": [0.5] * 3, "std": [0.5] * 3,
                          "formula": "(pixel / 255 - mean) / std"},
        "source_run": "teacher/vit_b16_finetuned.pt", "source_epoch": st.get("epoch") if isinstance(st, dict) else None,
        "check": check, "versions": {"torch": torch.__version__, "timm": timm.__version__, "onnx": onnx.__version__}}
jp.write_text(json.dumps(info, indent=1), encoding="utf-8")
print("wrote", op.name, jp.name, "check", json.dumps(check), flush=True)
EOF
echo "rc=$? $(( $(date +%s)-t0 ))s"
grep -E '^wrote|Error' logs/export_board_onnx_teacher.out | cut -c1-600 | sed "s#$HOME#~#g"
echo "== val image check (every 100th VAL image, recipe preprocessing)"
nice -n 19 $PY -B - 2>&1 <<'EOF' | grep -vE 'Warning|warnings.warn' | sed "s#$HOME#~#g"
import os, json, numpy as np, torch, onnxruntime as ort
torch.set_num_threads(4)
from export_onnx import load_student
from model_merge_and_timm import deploy, set_fused_attn
from model_two_pass import create_vit
from train import DEFAULT_DATA, MultiRes
od = os.path.expanduser("onnx_board")
fv, a, ck = load_student("runs/fastvit_t8_r224_lr2e4_seed0/best.pt")
dep = deploy(fv, a, None, None, 2); fmod = dep["module"].eval(); set_fused_attn(fmod, False)
st = torch.load(os.path.expanduser("teacher/vit_b16_finetuned.pt"), map_location="cpu", weights_only=False)
tm = create_vit("vit_base_patch16_224", 45, dynamic=False); tm.load_state_dict(st.get("model", st), strict=True); tm.eval(); set_fused_attn(tm, False)
fj = [f for f in os.listdir(od) if f.startswith("fastvit_t8") and f.endswith(".json")][0]
res = json.load(open(os.path.join(od, fj)))["resolution"]
pairs = [(fj[:-5], fmod, res), ("vit_base_teacher_dense_r224", tm, 224)]
for stem, mod, r in pairs:
    sess = ort.InferenceSession(os.path.join(od, stem + ".onnx"), providers=["CPUExecutionProvider"])
    ds = MultiRes(os.path.expanduser(DEFAULT_DATA), "val", [r])
    worst, same, n, correct_t, correct_o = 0.0, 0, 0, 0, 0
    for i in range(0, len(ds), 100):
        xs, lab, _ = ds[i]; x = xs[0].reshape(1, 3, r, r).float()
        with torch.no_grad():
            t = mod(x).numpy()
        o = sess.run(None, {"input": x.numpy()})[0]
        worst = max(worst, float(np.abs(o - t).max())); same += int(o.argmax() == t.argmax()); n += 1
        correct_t += int(t.argmax() == lab); correct_o += int(o.argmax() == lab)
    print(f"VALCHECK {stem} res {r}: n {n} max|ort-torch| {worst:.3e} argmax_equal {same}/{n} "
          f"correct torch {correct_t}/{n} onnx {correct_o}/{n}", flush=True)
EOF
ls -la $OD | awk '{print $5,$9}'
sha256sum $OD/*.onnx | sed "s#$HOME#~#g"