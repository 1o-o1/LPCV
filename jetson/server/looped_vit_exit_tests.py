"""Training machine: exit tests on the looped ViT with extended distillation
(vit_tiny_block_loop_3_3_2_3_extended_distillation_seed0 to seed2), without retraining.
Per seed and split (val, test): logits of one pass (depth 1) and two passes (depth 2) at 224 and 176 px.
Cascades, threshold = cheapest on VAL whose VAL top-1 >= the full model's VAL top-1 (grid 0.00..0.99):
  depth exit:      depth1@224 -> depth2@224
  resolution exit: depth2@176 -> depth2@224
  both:            depth1@176 -> depth2@224
Prints top-1 of each single path and each cascade on val and test, with the exit fraction, and writes
logs/looped_vit_exit_tests.json (relative to src/). The checkpoints under runs/ are not in this repository.
Usage: python looped_vit_exit_tests.py"""
import json, sys, os
import numpy as np, torch
from torch.utils.data import DataLoader
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
sys.path.insert(0, SRC)
os.chdir(SRC)   # runs/ and logs/ are relative to src/, as in the other scripts of this folder
from export_onnx import load_student
from train import MultiRes, DEFAULT_DATA

dev = "cuda"
out = {}
for s in (0, 1, 2):
    model, a, _ = load_student(f"runs/vit_tiny_block_loop_3_3_2_3_extended_distillation_seed{s}/best.pt")
    model = model.to(dev).eval()
    res = {}
    for split in ("val", "test"):
        ds = MultiRes(os.path.expanduser(a.data_root) if a.data_root else DEFAULT_DATA, split, [176, 224])
        dl = DataLoader(ds, batch_size=128, num_workers=4)
        L = {k: [] for k in ("d1_176", "d2_176", "d1_224", "d2_224")}; Y = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for ims, y, _ in dl:
                x176, x224 = ims[0].to(dev), ims[1].to(dev)
                L["d1_176"].append(model(x176, depth=1).float().softmax(-1).cpu())
                L["d2_176"].append(model(x176, depth=2).float().softmax(-1).cpu())
                L["d1_224"].append(model(x224, depth=1).float().softmax(-1).cpu())
                L["d2_224"].append(model(x224, depth=2).float().softmax(-1).cpu())
                Y.append(y)
        res[split] = ({k: torch.cat(v).numpy() for k, v in L.items()}, torch.cat(Y).numpy())
    row = {}
    for k in ("d1_176", "d2_176", "d1_224", "d2_224"):
        row[k] = {sp: round(100 * float((res[sp][0][k].argmax(1) == res[sp][1]).mean()), 3) for sp in ("val", "test")}
    def casc(lo, hi, sp, th):
        P, y = res[sp][0], res[sp][1]
        c = P[lo].max(1) >= th
        pred = np.where(c, P[lo].argmax(1), P[hi].argmax(1))
        return 100 * float((pred == y).mean()), float(c.mean())
    target = row["d2_224"]["val"]
    for name, lo in (("depth_exit", "d1_224"), ("res_exit", "d2_176"), ("both", "d1_176")):
        th_ok = None
        for th in np.round(np.arange(0.0, 1.0, 0.01), 2):
            if casc(lo, "d2_224", "val", th)[0] >= target - 1e-9:
                th_ok = float(th); break
        if th_ok is None:
            row[name] = "no threshold reaches the full model on val"; continue
        tv, fv = casc(lo, "d2_224", "val", th_ok); tt, ft = casc(lo, "d2_224", "test", th_ok)
        row[name] = {"threshold": th_ok, "val": round(tv, 3), "test": round(tt, 3), "test_exit_frac": round(ft, 4)}
    out[f"s{s}"] = row
    print(f"s{s}", json.dumps(row), flush=True)
os.makedirs("logs", exist_ok=True)
json.dump(out, open("logs/looped_vit_exit_tests.json", "w"), indent=1)
print("DONE")
