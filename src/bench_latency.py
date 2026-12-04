"""Batch-1 latency in eager PyTorch.

Model: from --ckpt (any train.py mode) or, without --ckpt, built with random weights from --mode
and --arch (latency does not depend on the weight values). The timed graph is model_merge_and_timm.deploy:
single/mrloop/depth ViT at --res (160, 176, 192, 224, ...), optionally truncated after --depth blocks
(6, 8, 10, 12); merge (with --merge-r/--merge-start); timm-single (timm reparameterised unless
--no-reparam); wloop (--wloop-pass); rloop (both passes); moeloop at --depth steps (6, 8, 10, 12) with
--moe-mix soft or hard (random weights: --moe-k, --attn-groups; exits 6 8 10 12); recloop at a fixed
exit (--depth 3, 5, 7 or 12 blocks; random weights: --rec-experts, --rec-attn, --rec-step-norm,
--rec-step-lora, exits 2 4 6); blockloop at a fixed loop count (--depth 1..L; random weights:
--bl-config H M L T, --bl-kv-reuse); timm-mr at --res (reparameterised, as timm-single). Attention keeps
the timm default (fused SDPA).

Timing on CUDA: FP16 autocast (unless --no-amp), torch.no_grad, eval mode. --warmup calls (default 200)
then --iters timed calls (default 1000); each call is bracketed by torch.cuda.synchronize() and timed
with time.perf_counter. Inputs are random N(0, 1) tensors made before timing (a pool of 8, cycled).
On CPU (smoke tests) there is no synchronize and no autocast. Reports median, mean and p99 in ms, the
model MACs and MACs relative to ViT-B/224. --out appends one JSON line per run.
"""
import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

import macs as M
from export_onnx import load_student
from model_merge_and_timm import deploy
from train import build_student, parser as train_parser


def build(e):
    if e.ckpt:
        model, a, _ = load_student(e.ckpt, e.merge_r, e.merge_start)
        return model, a, "checkpoint"
    argv = ["--mode", e.mode, "--arch", e.arch, "--out", "unused", "--synthetic", "1", "--res", str(e.res or 224)]
    if e.merge_r is not None:
        argv += ["--merge-r", str(e.merge_r)]
    if e.merge_start is not None:
        argv += ["--merge-start", str(e.merge_start)]
    if e.mode == "moeloop":
        argv += ["--moe-k", str(e.moe_k), "--attn-groups", str(e.attn_groups), "--exit-steps", "6", "8", "10", "12"]
    if e.mode == "recloop":
        argv += ["--rec-experts", str(e.rec_experts), "--rec-attn", str(e.rec_attn),
                 "--rec-step-lora", str(e.rec_step_lora)] + (["--rec-step-norm"] if e.rec_step_norm else [])
    if e.mode == "blockloop":
        h, m, l, t = e.bl_config
        argv += ["--bl-head", str(h), "--bl-mid", str(m), "--bl-loops", str(l), "--bl-tail", str(t),
                 "--bl-tie-epochs", "0"] + (["--bl-kv-reuse"] if e.bl_kv_reuse else [])
    a = train_parser().parse_args(argv)
    torch.manual_seed(e.seed)
    return build_student(a).eval(), a, "random weights"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt")
    p.add_argument("--mode", default="single",
                   choices=["single", "mrloop", "depth", "merge", "timm-single", "wloop", "rloop", "moeloop",
                            "recloop", "blockloop", "timm-mr"])
    p.add_argument("--rec-experts", type=int, default=4, help="recloop without --ckpt")
    p.add_argument("--rec-attn", type=int, default=1, help="recloop without --ckpt")
    p.add_argument("--rec-step-norm", action="store_true", help="recloop without --ckpt")
    p.add_argument("--rec-step-lora", type=int, default=0, help="recloop without --ckpt (folded before timing)")
    p.add_argument("--bl-config", type=int, nargs=4, default=[2, 4, 2, 2], metavar=("H", "M", "L", "T"),
                   help="blockloop without --ckpt")
    p.add_argument("--bl-kv-reuse", action="store_true", help="blockloop without --ckpt")
    p.add_argument("--moe-k", type=int, default=12, help="moeloop without --ckpt: number of experts")
    p.add_argument("--attn-groups", type=int, default=12, help="moeloop without --ckpt: attention groups")
    p.add_argument("--moe-mix", choices=["ckpt", "soft", "hard"], default="ckpt",
                   help="moeloop: ckpt = the run's --moe-hard setting (random weights: soft)")
    p.add_argument("--arch", default="vit_tiny_patch16_224")
    p.add_argument("--res", type=int)
    p.add_argument("--depth", type=int)
    p.add_argument("--merge-r", type=int)
    p.add_argument("--merge-start", type=int)
    p.add_argument("--wloop-pass", type=int, choices=[1, 2], default=2)
    p.add_argument("--no-reparam", action="store_true", help="timm-single: time the training-form model")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="FP16 autocast on CUDA")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--out", help="append one JSON line to this file")
    e = p.parse_args(argv)
    model, a, source = build(e)
    if a.mode == "moeloop" and e.moe_mix != "ckpt":
        model.hard = e.moe_mix == "hard"
    dep = deploy(model, a, e.res, e.depth, e.wloop_pass)
    mod = dep["module"]
    if a.mode in ("timm-single", "timm-mr") and e.no_reparam:
        mod, dep["macs"] = model, dep["macs_train_form"]  # training form, same input conversion
    dev = torch.device(e.device)
    mod = mod.to(dev).eval()
    cuda = dev.type == "cuda"
    amp = bool(e.amp and cuda)
    g = torch.Generator().manual_seed(e.seed)
    pool = [tuple(torch.randn(*s, generator=g).to(dev) for s in dep["inputs"]) for _ in range(8)]
    ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if amp else nullcontext
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    times = []
    with torch.no_grad():
        for i in range(e.warmup + e.iters):
            xs = pool[i % len(pool)]
            sync()
            t0 = time.perf_counter()
            with ctx():
                mod(*xs)
            sync()
            t1 = time.perf_counter()
            if i >= e.warmup:
                times.append((t1 - t0) * 1e3)
    t = np.asarray(times)
    rec = {"tag": e.tag, "mode": a.mode, "arch": a.arch, "res": dep["res"], "depth": dep.get("depth"),
           "weights": source, "device": torch.cuda.get_device_name(dev) if cuda else "cpu",
           "precision": "fp16 autocast" if amp else "fp32", "batch": 1, "warmup": e.warmup, "iters": e.iters,
           "median_ms": float(np.median(t)), "mean_ms": float(t.mean()), "p99_ms": float(np.percentile(t, 99)),
           "macs": int(dep["macs"]), "rel_macs_vs_vit_b_224": dep["macs"] / M.REF, "params": dep["params"],
           "desc": dep["desc"], "torch": torch.__version__}
    if a.mode == "merge":
        rec["merge"] = {"r": model.r, "start": model.start}
    if a.mode in ("timm-single", "timm-mr"):
        rec["reparameterised"] = not e.no_reparam
    if a.mode == "moeloop":
        rec["moeloop"] = {"moe_k": model.K, "attn_groups": model.A, "mixing": "hard" if model.hard else "soft"}
    if a.mode == "recloop":
        rec["recloop"] = {"experts": model.E, "attn_groups": model.A, "blocks_run": dep["depth"],
                          "lora_rank": model.lora_rank}
    if a.mode == "blockloop":
        rec["blockloop"] = {"config_h_m_l_t": [model.H, model.M, model.L, model.Tn], "loops_run": dep["depth"],
                            "kv_reuse": model.kv_reuse}
    print(json.dumps(rec), flush=True)
    if e.out:
        path = Path(os.path.expanduser(e.out)); path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


if __name__ == "__main__":
    main()
