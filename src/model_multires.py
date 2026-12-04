"""Multi-resolution timm model: one timm classifier trained at several input resolutions (--mode timm-mr).

TimmMR = TimmSingle (same timm model, same state-dict keys, same per-model input conversion Renorm)
used at 224 and at lower resolutions with one weight set, as MRLoop does for the ViT.

Training (train.compute_loss, the mrloop branch): each batch one pass at 224 and one pass at r,
r drawn per batch from --mr-res with the CPU generator seeded by --seed; the r input is the same
augmented 224 crop resized to r (train.resize: bicubic, antialias, as MRLoop); the frozen
ViT-B teacher runs once, on the 224 crop. Loss = CE+KD(224) + CE+KD(r); --mr-self-kd adds
--mr-self-kd-weight * KL(T) * T^2 from the detached 224 student logits to the r logits.
BatchNorm: one set of running statistics shared by every resolution (plain timm training).

Evaluation (eval_timm_mr, called by evaluate.main for timm-mr checkpoints): logits at every trained
resolution and at 224 (whole image resized to r, PIL bicubic); exit chains model_resolution_loop.chains (every
r -> 224, and 160 -> 192 -> 224 when both were trained); an image leaves at the first pass whose max
softmax >= threshold, else at 224. Thresholds are chosen on VAL only (evaluate.mr_select); TEST is
reported at the chosen threshold. Cost per pass = macs.flop_macs on the reparameterised deploy copy
at that resolution (the head is part of every pass, so every exit check pays its own head); the cost
of leaving after pass j is the running sum over the passes run so far.
--bn-recal (evaluation only) adds a second report (tag + "_bnrecal"): for every resolution r the BN
running statistics are re-estimated from --bn-recal-n TRAINING images (fixed subset, seed
--bn-recal-seed, whole image resized to r, no augmentation) before reparameterisation; only BN
buffers change. The fused (reparameterised) weights then differ per resolution, so the deployed
loop no longer stores one set of weights.
"""
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model_resolution_loop import FULL_RES, check_mr_res
from model_merge_and_timm import TimmSingle

STORAGE_NOTE = ("BN statistics recalibrated per resolution: the fused (reparameterised) weights differ per "
                "resolution, so storage is no longer one set of weights (one fused copy per resolution).")
FORMULA_MULTIRES = ("timm-mr: MACs per pass = torch FlopCounterMode on the reparameterised deploy copy at that "
                 "resolution (1x3xRxR, eval, MACs = FLOPs / 2; matmul and convolution only, head included). "
                 "Leaving after pass j of a chain pays the running sum of the per-pass MACs of passes 0..j.")


class TimmMR(TimmSingle):
    """TimmSingle trained at 224 and at the resolutions in mr_res; no extra parameters."""

    def __init__(self, arch, num_classes=45, pretrained=False, mr_res=(160, 192)):
        super().__init__(arch, num_classes, pretrained=pretrained)
        self.mr_res = check_mr_res(mr_res)


def bn_layers(module):
    return [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


@torch.no_grad()
def bn_recalibrate(model, loader, device=None, res=None):
    """Copy of `model` (TimmSingle/TimmMR) whose BN running statistics are re-estimated from the
    batches of `loader` only. Every other module stays in eval mode; BN layers use batch statistics
    and the running estimate is the batch-size-weighted mean of the batch means and of the (unbiased)
    batch variances (momentum b / (seen + b) per batch). Parameters are not touched. Batches are
    (x, ...) or ([x], ...) as MultiRes gives them; with res given every x must be res x res.
    Returns (recalibrated eval-mode copy, info)."""
    m = copy.deepcopy(model).eval()
    if device is not None:
        m = m.to(device)
    bns = bn_layers(m)
    if not bns:
        raise ValueError("model has no BatchNorm layers")
    momenta = [b.momentum for b in bns]
    for b in bns:
        b.reset_running_stats()
        b.train()
    dev = next(m.parameters()).device
    seen, nb, idx_used = 0, 0, []
    for batch in loader:
        x = batch[0]
        if isinstance(x, (list, tuple)):
            assert len(x) == 1, "recalibration loader must give one resolution"
            x = x[0]
        if res is not None and tuple(x.shape[-2:]) != (int(res), int(res)):
            raise ValueError(f"recalibration batch at {tuple(x.shape[-2:])}, expected {res}")
        b = int(x.shape[0])
        for bn in bns:
            bn.momentum = b / (seen + b)
        m.single(x.to(dev).float())
        seen, nb = seen + b, nb + 1
        if len(batch) >= 3:
            idx_used += [int(i) for i in batch[2]]
    for bn, mo in zip(bns, momenta):
        bn.momentum = mo
    m.eval()
    if seen == 0:
        raise ValueError("empty recalibration loader")
    return m, {"images": seen, "batches": nb, "bn_layers": len(bns), "indices": idx_used}


def res_macs(model, res_list):
    """{r: MACs of the reparameterised deploy copy at r} (macs.flop_macs, as timm-single)."""
    import macs as M
    dc = model.deploy_copy()
    return {int(r): int(M.flop_macs(dc, int(r))) for r in res_list}


def chain_costs(pass_macs, chain):
    """Cumulative MACs when leaving after pass j of `chain`: sum of pass_macs over passes 0..j."""
    rs = [int(r) for r in chain]
    assert rs == sorted(set(rs))
    out, tot = [], 0
    for r in rs:
        tot += int(pass_macs[r])
        out.append(tot)
    return out


def deploy_timm_mr(model, a, res=None, depth=None):
    """Deployment graph (export, timing) of a timm-mr student at one resolution: the reparameterised
    copy with the Renorm input conversion, as timm-single."""
    import macs as M
    from model_merge_and_timm import n_params
    if depth is not None:
        raise ValueError("--depth is not supported for mode timm-mr")
    res = int(res or FULL_RES)
    trained = check_mr_res(a.mr_res) + [FULL_RES]
    net = model.deploy_copy()
    return {"res": res, "depth": None, "module": net, "inputs": [(1, 3, res, res)], "params": n_params(net),
            "macs": M.flop_macs(net, res), "macs_train_form": M.flop_macs(model.net.eval(), res),
            "trained_res": trained,
            "desc": f"{a.arch} timm-mr (one weight set trained at {'/'.join(map(str, trained))}), "
                    f"reparameterised (timm), one pass at {res}"}


@torch.no_grad()
def multi_model_logits(models, res, loader, device, amp):
    """Logits at every r in res (models[r].single on the r input). Every sample exactly once."""
    from train import autocast
    outs, ys, seen = {}, [], []
    for ims, y, idx in loader:
        assert len(ims) == len(res)
        for r, im in zip(res, ims):
            assert tuple(im.shape[-2:]) == (r, r)
            with autocast(amp):
                o = models[r].single(im.to(device, non_blocking=True))
            outs.setdefault(f"r{r}", []).append(o.float().cpu().numpy().astype(np.float16))
        ys.append(y.numpy()); seen += idx.tolist()
    if len(seen) != len(set(seen)) or len(seen) != len(loader.dataset):
        raise AssertionError("not every sample evaluated exactly once")
    return {k: np.concatenate(v) for k, v in outs.items()}, np.concatenate(ys)


def recal_loader(e, a, r):
    """Fixed subset of the TRAINING split at resolution r (eval transform: whole image resized to r,
    PIL bicubic, no augmentation): e.bn_recal_n images drawn with e.bn_recal_seed (same images at
    every r). Never validation or test. Returns (loader, info)."""
    from torch.utils.data import DataLoader, Subset
    import train as TR
    if e.synthetic:  # tests only: random tensors standing in for the training split
        ds, workers, split = TR.SyntheticMultiRes(max(e.synthetic, e.bn_recal_n), 777, [r]), 0, "synthetic-train"
    else:
        ds, workers, split = TR.MultiRes(os.path.expanduser(e.data_root), "train", [r]), e.workers, "train"
    g = torch.Generator().manual_seed(int(e.bn_recal_seed))
    idx = torch.randperm(len(ds), generator=g)[:min(int(e.bn_recal_n), len(ds))].tolist()
    dl = DataLoader(Subset(ds, idx), batch_size=e.batch, shuffle=False, num_workers=workers)
    return dl, {"split": split, "n": len(idx), "seed": int(e.bn_recal_seed),
                "transform": f"whole image resized to {r} (PIL bicubic), no augmentation",
                "indices_in_train_list": idx}


def _report(e, a, ck, tag, logits, labels, pass_macs, chains, out, extra):
    """evaluate mrloop-style outputs for one set of logits: per_pass, curve/sweep/chosen, eval.json."""
    import evaluate as ER
    import macs as M
    from train import tilde
    for split in e.splits:
        np.save(out / "logits" / f"labels_{split}.npy", labels[split])
        for k, v in logits[split].items():
            np.save(out / "logits" / f"{tag}_{k}_{split}.npy", v)
    cc_all = {"/".join(map(str, ch)): chain_costs(pass_macs, ch) for ch in chains}
    summary = {"tag": tag, "ckpt": tilde(e.ckpt), "mode": a.mode, "arch": a.arch, "train_args": a.__dict__,
               "ckpt_epoch": ck.get("epoch"), "ref_macs_vit_b_224": M.REF,
               "macs": {"pass_alone": {f"r{r}": c for r, c in pass_macs.items()}, "chains": cc_all},
               "macs_formula": FORMULA_MULTIRES, **extra, "per_pass": {}, "chosen": []}
    for split in e.splits:
        y = labels[split]
        for k, v in logits[split].items():
            c = int((v.astype(np.float32).argmax(1) == y).sum())
            cost = pass_macs[int(k[1:])]
            summary["per_pass"].setdefault(k, {})[split] = {"correct": c, "n": int(len(y)),
                                                             "top1": 100.0 * c / len(y), "rel_macs": cost / M.REF}
            print(f"{tag} {k} {split}: {c}/{len(y)} = {100.0 * c / len(y):.3f}  rel MACs {cost / M.REF:.5f}",
                  flush=True)
    if "val" in logits:
        if e.val_match is not None:
            summary["val_match"] = e.val_match
        curve, rows = [], []
        for ch in chains:
            lname = "/".join(map(str, ch))
            keys, cc = [f"r{r}" for r in ch], cc_all[lname]
            ext = {"loop": lname, "bn_stats": extra["bn_stats"]}
            curve += ER.curve_rows(logits, labels, keys, cc, e.splits, extra=ext)
            rows += ER.curve_rows(logits, labels, keys, cc, e.splits, grid=ER.GRID, extra=ext)
            for t in e.targets:
                summary["chosen"].append(ER.mr_chosen(logits, labels, keys, cc, t, e.splits, extra=ext))
            if e.val_match is not None:
                r = ER.mr_chosen(logits, labels, keys, cc, e.val_match, e.splits, extra=ext)
                summary["chosen"].append({**r, "note": f"val-match {e.val_match}: cheapest val threshold "
                                                       f"with val >= {e.val_match}" + (
                                                           "" if r["threshold"] is not None else ", not reached")})
        ER.write_csv(out / f"{tag}_curve.csv", curve)
        ER.write_csv(out / f"{tag}_sweep.csv", rows)
    if summary["chosen"]:
        ER.write_csv(out / f"{tag}_chosen.csv", summary["chosen"])
    (out / f"{tag}_eval.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    for r in summary["chosen"]:
        print("CHOSEN", json.dumps(r), flush=True)
    return summary


def eval_timm_mr(e, ck, a):
    """evaluate.main for timm-mr checkpoints. Returns the shared-BN summary; with --bn-recal it also
    holds the recalibrated summary under "bn_recal"."""
    from torch.utils.data import DataLoader
    import train as TR
    from model_resolution_loop import chains as mr_chains
    device = torch.device(e.device)
    amp = bool(e.amp and device.type == "cuda")
    a.timm_pretrained = False  # weights come from the checkpoint; never download here
    model = TR.build_student(a)
    model.load_state_dict(ck["model"], strict=True)
    model = model.to(device).eval()
    res = TR.eval_res(a)
    chains = mr_chains(a.mr_res)
    out = Path(os.path.expanduser(e.out)); (out / "logits").mkdir(parents=True, exist_ok=True)
    pass_macs = res_macs(model, res)
    loaders = {}
    for split in e.splits:
        if e.synthetic:
            ds, workers = TR.SyntheticMultiRes(e.synthetic, 123 + len(split), res), 0
        else:
            ds, workers = TR.MultiRes(os.path.expanduser(e.data_root), split, res), e.workers
        loaders[split] = DataLoader(ds, batch_size=e.batch, shuffle=False, num_workers=workers)

    def run(models):
        lg, lb = {}, {}
        for split, dl in loaders.items():
            lg[split], lb[split] = multi_model_logits(models, res, dl, device, amp)
        return lg, lb

    lg, lb = run({r: model for r in res})
    shared = _report(e, a, ck, e.tag, lg, lb, pass_macs, chains, out,
                     {"bn_stats": "shared", "storage": "one weight set for every resolution"})
    if not getattr(e, "bn_recal", False):
        return shared
    models, info = {}, {}
    for r in res:
        rl, src = recal_loader(e, a, r)
        models[r], st = bn_recalibrate(model, rl, device, r)
        st.pop("indices")
        info[f"r{r}"] = st
    src_info = {k: v for k, v in src.items()}
    print("NOTE " + STORAGE_NOTE, flush=True)
    lg2, lb2 = run(models)
    rec = _report(e, a, ck, e.tag + "_bnrecal", lg2, lb2, pass_macs, chains, out,
                  {"bn_stats": "recalibrated", "storage": STORAGE_NOTE,
                   "bn_recal": {"source": src_info, "per_resolution": info,
                                "when": "before reparameterisation; BN buffers only"}})
    shared["bn_recal"] = rec
    return shared


__all__ = ["TimmMR", "bn_recalibrate", "bn_layers", "res_macs", "chain_costs", "deploy_timm_mr", "eval_timm_mr",
           "STORAGE_NOTE", "FORMULA_MULTIRES"]
