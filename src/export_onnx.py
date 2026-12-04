"""Export a train.py checkpoint to a fixed-shape, batch-1, FP32 ONNX file (opset 17) and compare it
with PyTorch.

Graph per mode (model_merge_and_timm.deploy):
  single, mrloop, depth: the ViT at --res, optionally truncated after --depth blocks. For mrloop
                         this is one pass at --res. Export each resolution of the loop separately.
  merge:                 the token-merging ViT at --res with the schedule of the checkpoint.
                         --merge-r and --merge-start export the same weights with another schedule.
  timm-single:           the timm model after timm reparameterisation (RepViT, FastViT), at --res.
  timm-mr:               as timm-single, one resolution per file (--res 160, 192 or 224, shared BN
                         statistics).
  wloop:                 --wloop-pass 1 (narrow slice, 224 only) or 2 (full width).
  rloop:                 both passes in one graph (inputs at r1 and r2, outputs logits1 and
                         logits2). Needs --select attn.
  moeloop:               the loop run for --depth steps (default 12, for example 6, 8 or 10) with
                         the head of that step, or the step-12 head if the step has no exit.
                         --moe-mix sets the mixing (ckpt, soft or hard).
  recloop:               fixed exit. --depth is the number of blocks run: 3, 5 or 7 with the default
                         exits, or 12 for the final output (default). LoRA is folded into
                         per-recursion weights (attention and FFN).
  blockloop:             fixed loop count. --depth is the number of passes of the middle block
                         (1..L, default L). The tail runs once. The graph holds the tied model
                         (own weights dropped).
Fused attention is switched off for export. The graph then holds an explicit matmul and softmax,
which is the same arithmetic.

Checks: onnx.checker.check_model(full_check=True). If onnxruntime is installed, the ONNX output is
compared with the PyTorch output of the exported module on --n-check seeded random N(0, 1) inputs.
The check passes when max |logit difference| < --atol (default 1e-3) and the argmax is equal on
every input.

Output: <name>.onnx and <name>.json (mode, architecture, resolution, parameters, MACs,
preprocessing, source run name, check result).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import macs as M
from evaluate import load_args
from model_merge_and_timm import deploy, set_fused_attn
from train import build_student

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "onnx"
MEAN = STD = [0.5, 0.5, 0.5]


def load_student(ckpt_path, merge_r=None, merge_start=None):
    ck = torch.load(os.path.expanduser(ckpt_path), map_location="cpu", weights_only=False)
    a = load_args(ck)
    if a.mode in ("timm-single", "timm-mr"):
        a.timm_pretrained = False
    model = build_student(a)
    model.load_state_dict(ck["model"], strict=True)
    if a.mode == "merge":
        if merge_r is not None:
            model.r = int(merge_r)
        if merge_start is not None:
            model.start = int(merge_start)
    return model.eval(), a, ck


def _graph_weights(onnx_path):
    """Float weights stored in the file: elements of the float initializers and of the Constant tensors
    with at least one dimension."""
    import onnx
    g = onnx.load(str(onnx_path)).graph
    ts = list(g.initializer) + [at.t for nd in g.node if nd.op_type == "Constant"
                                for at in nd.attribute if at.name == "value"]
    return int(sum(np.prod(t.dims) for t in ts if t.data_type == onnx.TensorProto.FLOAT and len(t.dims)))


def run_name(a, ckpt_path):
    out = str(getattr(a, "out", "") or "")
    name = Path(out.replace("\\", "/")).name if out and out != "unused" else ""
    return name or Path(ckpt_path).parent.name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--res", type=int, help="input resolution. Default: the --res of the run. rloop uses r1 and r2")
    p.add_argument("--depth", type=int, help="single, mrloop, depth, merge: truncate after this many blocks. "
                                             "moeloop: number of steps. recloop: blocks run at the exit "
                                             "(3, 5, 7 or 12). blockloop: loop count")
    p.add_argument("--moe-mix", choices=["ckpt", "soft", "hard"], default="ckpt",
                   help="moeloop: expert mixing (ckpt = the --moe-hard setting of the run)")
    p.add_argument("--wloop-pass", type=int, choices=[1, 2], default=2,
                   help="wloop: 1 = narrow pass, 2 = full-width pass")
    p.add_argument("--merge-r", type=int, help="merge: tokens removed per block (default: value of the checkpoint)")
    p.add_argument("--merge-start", type=int, help="merge: first merging block (default: value of the checkpoint)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--name", help="file stem (default: built from run, mode, resolution, schedule)")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--n-check", type=int, default=64)
    p.add_argument("--atol", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    e = p.parse_args(argv)
    torch.manual_seed(e.seed)
    model, a, ck = load_student(e.ckpt, e.merge_r, e.merge_start)
    if a.mode == "moeloop" and e.moe_mix != "ckpt":
        model.hard = e.moe_mix == "hard"
    dep = deploy(model, a, e.res, e.depth, e.wloop_pass)
    mod = dep["module"].eval()
    set_fused_attn(mod, False)
    if hasattr(mod, "owner"):
        set_fused_attn(mod.owner, False)
    run = run_name(a, e.ckpt)
    if e.name:
        stem = e.name
    else:
        stem = f"{run}_{a.mode}_r{dep['res']}"
        if a.mode == "merge":
            stem += f"_m{model.r}s{model.start}"
        if dep.get("depth"):
            stem += f"_d{dep['depth']}"
        if a.mode == "wloop":
            stem += f"_p{e.wloop_pass}"
        if a.mode == "moeloop":
            stem += f"_k{model.K}a{model.A}_{'hard' if model.hard else 'soft'}"
        if a.mode == "recloop":
            stem += f"_e{model.E}a{model.A}"
        if a.mode == "blockloop":
            stem += f"_h{model.H}m{model.M}l{model.L}t{model.Tn}" + ("_kv" if model.kv_reuse else "")
    out_dir = Path(os.path.expanduser(e.out_dir)); out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path, json_path = out_dir / f"{stem}.onnx", out_dir / f"{stem}.json"
    shapes = dep["inputs"]
    in_names = ["input"] if len(shapes) == 1 else [f"input{i + 1}" for i in range(len(shapes))]
    dummy = tuple(torch.randn(*s) for s in shapes)
    with torch.no_grad():
        ref0 = mod(*dummy)
    n_out = len(ref0) if isinstance(ref0, (tuple, list)) else 1
    out_names = ["logits"] if n_out == 1 else [f"logits{i + 1}" for i in range(n_out)]
    # dynamo=False selects the TorchScript exporter. It is the default before torch 2.9. Newer torch
    # versions default to the dynamo exporter.
    with torch.no_grad():
        torch.onnx.export(mod, dummy, str(onnx_path), opset_version=e.opset, input_names=in_names,
                          output_names=out_names, do_constant_folding=True,
                          dynamo=False)
    import onnx
    onnx.checker.check_model(str(onnx_path), full_check=True)
    check = {"onnx_checker": "passed", "opset": e.opset}
    try:
        import onnxruntime as ort
    except ImportError:
        ort = None
    if ort is None:
        check.update(onnxruntime="not installed; PyTorch comparison skipped", passed=None)
    else:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        g = torch.Generator().manual_seed(e.seed + 1)
        worst, same = 0.0, 0
        for _ in range(e.n_check):
            xs = tuple(torch.randn(*s, generator=g) for s in shapes)
            with torch.no_grad():
                ref = mod(*xs)
            ref = list(ref) if isinstance(ref, (tuple, list)) else [ref]
            got = sess.run(None, {n: x.numpy() for n, x in zip(in_names, xs)})
            ok = True
            for r_, g_ in zip(ref, got):
                r_ = r_.float().numpy()
                worst = max(worst, float(np.abs(r_ - g_).max()))
                ok = ok and bool((r_.argmax(-1) == g_.argmax(-1)).all())
            same += int(ok)
        check.update(onnxruntime=ort.__version__, n_inputs=e.n_check, input_distribution="N(0,1), seeded",
                     max_abs_logit_diff=worst, argmax_equal=same, atol=e.atol,
                     passed=bool(worst < e.atol and same == e.n_check))
    import timm
    info = {"file": onnx_path.name, "mode": a.mode, "architecture": a.arch, "resolution": dep["res"],
            "input_shapes": [list(s) for s in shapes], "input_names": in_names, "output_names": out_names,
            "batch": 1, "dtype": "float32", "depth": dep.get("depth"), "params": dep["params"],
            "macs": int(dep["macs"]), "rel_macs_vs_vit_b_224": dep["macs"] / M.REF, "ref_macs_vit_b_224": M.REF,
            "description": dep["desc"],
            "preprocessing": {"color": "RGB", "layout": "NCHW", "resize": f"whole image to {dep['res']}x{dep['res']}, "
                              "bicubic", "scale": "pixel / 255", "mean": MEAN, "std": STD,
                              "formula": "(pixel / 255 - mean) / std"},
            "source_run": run, "source_epoch": ck.get("epoch"), "check": check,
            "versions": {"torch": torch.__version__, "timm": timm.__version__, "onnx": onnx.__version__}}
    if a.mode == "merge":
        info["merge"] = {"r": model.r, "start": model.start, "token_counts": dep["token_counts"],
                         "trained_r": a.merge_r, "trained_start": a.merge_start}
    if a.mode in ("timm-single", "timm-mr"):
        info["macs_note"] = "FlopCounterMode on the reparameterised model; macs_train_form before reparameterisation"
        info["macs_train_form"] = int(dep["macs_train_form"])
        info["preprocessing"]["in_graph_conversion"] = {
            "note": "the graph converts the (pixel/255 - 0.5)/0.5 input to the model's own timm normalisation",
            "model_mean": model.renorm.mean, "model_std": model.renorm.std}
    if a.mode == "timm-mr":
        info["timm_mr"] = {"trained_res": dep["trained_res"], "res_was_trained": dep["res"] in dep["trained_res"],
                           "bn_stats": "shared (one weight set for every resolution)"}
    if a.mode == "rloop":
        info["rloop"] = {"r1": model.r1, "r2": model.r2, "keep": model.keep, "carry": model.carry,
                         "macs": "both passes (pass-2 cumulative)"}
    if a.mode == "moeloop":
        info["moeloop"] = {"steps": dep["depth"], "moe_k": model.K, "attn_groups": model.A,
                           "mixing": "hard" if model.hard else "soft", "exit_steps": list(model.exit_steps),
                           "params_unique": dep["params"]}
    if a.mode == "recloop":
        info["recloop"] = {"blocks_run": dep["depth"], "experts": model.E, "attn_groups": model.A,
                           "step_norm": model.step_norm, "lora_rank": model.lora_rank,
                           "lora_rank_ffn": model.lora_rank_ffn, "exit_recs": list(model.exit_recs),
                           "params_unique": dep["params"], "graph_weights": _graph_weights(onnx_path),
                           "note": "LoRA folded into per-recursion weights in the graph (no extra MACs). "
                                   "params and params_unique = unique trained parameters before folding. "
                                   "graph_weights = float weights stored in the .onnx file (folding stores "
                                   "one weight per recursion for every weight with a LoRA)"}
    if a.mode == "blockloop":
        info["blockloop"] = {"loops_run": dep["depth"], "config_h_m_l_t": [model.H, model.M, model.L, model.Tn],
                             "kv_reuse": model.kv_reuse, "step_norm": model.step_norm, "gate": model.use_gate,
                             "params_unique": dep["params"]}
    json_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"wrote {onnx_path.name} and {json_path.name} in {out_dir.name}: check {json.dumps(check)}", flush=True)
    return info


if __name__ == "__main__":
    main()
