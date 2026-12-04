"""Evaluate a train.py checkpoint.

Save the logits of every pass, sweep the exit threshold, choose thresholds on validation data only,
then report test accuracy and mean MACs at the chosen threshold.

Rules for every mode:
  Inputs are the whole image resized to r with PIL bicubic.
  An image leaves at the first pass or exit whose max softmax >= threshold. Otherwise it takes the
  last one. The cost is cumulative: an image pays for every pass that it ran.
  For each target validation (VAL) accuracy, the chosen threshold is the one with the lowest VAL mean
  MACs among the thresholds that reach the target on VAL. TEST logits are never used for this choice.
  TEST is reported at the chosen threshold.
  Every image is counted exactly once (asserted).

Files written to --out:
  logits/{tag}_{pass}_{split}.npy (float16) and logits/labels_{split}.npy
  {tag}_sweep.csv     multi-exit modes: one row per threshold of GRID, for every chain or schedule
  {tag}_curve.csv     multi-exit modes: the same columns for the thresholds 0.00, 0.01, ..., 1.00, 1.01
                      (VAL and TEST accuracy, mean relative MACs, exit counts)
  {tag}_chosen.csv    the chosen rows for --targets (default 95.5, 95.81, 96.0, 96.5) and --val-match
  {tag}_eval.json     accuracy per pass, MAC counts and the chosen rows

single: one row per target (all images, one pass).

rloop: pass 1 at r1, pass 2 at r2. An image that takes pass 2 pays pass 1 + pass 2 MACs.

wloop: evaluated as rloop. Pass 1 is the narrow slice. Pass 2 is the full width.

depth: logits at exits 6, 8, 10 and 12 (logits/{tag}_exit{n}_{split}.npy). One sweep per exit
schedule in model_depth_exit.SCHEDULES. Cost: macs.depth_schedule.

mrloop: logits at every trained low resolution and at 224 (logits/{tag}_r{res}_{split}.npy).
Exit chains (model_resolution_loop.chains): every r -> 224, and 160 -> 192 -> 224 when the run was
trained on 160 and 192. Cost: macs.mrloop_chain (all passes so far plus one head per exit check).
The curve file has the column "loop". --val-match X adds one chosen row per chain: the cheapest
GRID threshold whose VAL accuracy is >= X.

merge and timm-single: one-pass models, reported as single. The MACs of merge come from macs.merge
(token counts per block). The MACs of timm-single come from macs.flop_macs (FlopCounterMode) on the
reparameterised model.

moeloop: logits at every exit step (logits/{tag}_exit{n}_{split}.npy). --moe-mix selects the
mixing: ckpt (as trained, with or without --moe-hard), soft or hard. Schedules
(model_moe_loop.moe_schedules): all exits, and each (e, 12). The curve file has the column
"schedule". --val-match X works as in mrloop. Cost: macs.moeloop_schedule (patch embed, the steps
up to the exit with the mixing cost unless hard, and one head per exit check).

recloop: logits at every exit (logits/{tag}_rec{k}_{split}.npy) and at the final output
({tag}_final_{split}.npy).
blockloop: logits at every loop count ({tag}_loop{p}_{split}.npy). Without --bl-exit only loop L
is saved.
Both: per_pass gives the accuracy of every output alone (cost: macs.recloop_alone and
macs.blockloop_alone). Schedules (model_shared_loops.schedules): all outputs, and each
(output, final). The curve file has the column "schedule". --val-match X works as in mrloop.
Cost: macs.recloop_schedule and macs.blockloop_schedule. Every check pays its exit head. In
blockloop every check also pays the tail blocks and the head.

timm-mr: evaluated by model_multires.eval_timm_mr. Logits at every trained resolution and at 224.
Chains and --val-match work as in mrloop. The MACs per pass come from macs.flop_macs on the
reparameterised copy at that resolution. The chain cost is cumulative. --bn-recal adds a second
report ({tag}_bnrecal_*). For this report the BN statistics are estimated again per resolution from
--bn-recal-n TRAINING images before reparameterisation. The fused weights then differ per
resolution.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import macs as M
from model_depth_exit import EVAL_EXITS, SCHEDULES
from model_resolution_loop import chains as mr_chains
from model_moe_loop import moe_schedules
import model_shared_loops as shared_loops
from model_shared_loops import SHARED_LOOP_MODES
from train import DEFAULT_DATA, MultiRes, SyntheticMultiRes, autocast, build_student, eval_res, tilde
from train import parser as train_parser

GRID = [0.0] + [round(float(x), 2) for x in np.arange(0.30, 0.995, 0.01)] + [0.995, 0.999, 1.01]
TARGETS = [95.5, 95.81, 96.0, 96.5]
CURVE_GRID = [round(0.01 * i, 2) for i in range(101)] + [1.01]


def softmax_conf(L):
    L = L.astype(np.float32)
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    pr = e / e.sum(1, keepdims=True)
    return pr.max(1), pr.argmax(1)


def exit_accounting(conf1, pred1, pred2, th, cost1, cost2_cum):
    """Returns predictions, number exiting after pass 1 / pass 2, mean MACs (absolute)."""
    ex = conf1 >= th
    pred = np.where(ex, pred1, pred2)
    cost = np.where(ex, cost1, cost2_cum).astype(np.float64)
    n1, n2 = int(ex.sum()), int((~ex).sum())
    assert n1 + n2 == len(conf1) == len(pred) == len(cost)
    return pred, n1, n2, float(cost.mean())


def multi_exit_accounting(confs, preds, th, cum_costs):
    """K exits. An image leaves at the first exit j < K-1 with conf_j >= th, else at exit K-1.
    cum_costs[j] = total MACs paid when leaving at exit j. Returns predictions, per-exit counts,
    per-image exit index, mean MACs (absolute). Every image is counted exactly once (asserted)."""
    K, n = len(confs), len(confs[0])
    assert K == len(preds) == len(cum_costs) >= 1
    taken = np.full(n, -1, dtype=np.int64)
    for j in range(K - 1):
        taken[(taken < 0) & (np.asarray(confs[j]) >= th)] = j
    taken[taken < 0] = K - 1
    pred = np.stack([np.asarray(p) for p in preds])[taken, np.arange(n)]
    cost = np.asarray(cum_costs, dtype=np.float64)[taken]
    counts = np.bincount(taken, minlength=K)
    assert counts.sum() == n == len(pred) == len(cost) and (taken >= 0).all()
    return pred, counts.tolist(), taken, float(cost.mean())


def curve_rows(logits, labels, keys, cum_costs, splits, grid=None, extra=None):
    """Full threshold curve for a multi-exit model or cascade. logits[split][key]: exits in order."""
    rows = []
    for th in (CURVE_GRID if grid is None else grid):
        row = dict(extra or {}); row["threshold"] = th
        for split in splits:
            y = labels[split]
            cp = [softmax_conf(logits[split][k]) for k in keys]
            pred, counts, _, cm = multi_exit_accounting([c for c, _ in cp], [p for _, p in cp], th, cum_costs)
            corr = int((pred == y).sum())
            row.update({f"{split}_top1": round(100.0 * corr / len(y), 4), f"{split}_mean_rel_macs": round(cm / M.REF, 5),
                        f"{split}_correct": corr, f"{split}_n": int(len(y)),
                        f"{split}_exit_counts": "/".join(str(c) for c in counts)})
        rows.append(row)
    return rows


def mr_select(val_logits, val_labels, keys, cum_costs, target, grid=None):
    """VAL only: the cheapest threshold whose VAL top-1 >= target. Cheapest means lowest VAL mean MACs.
    Ties go to the higher VAL accuracy, then to the earlier grid value. Returns the VAL row, or None if
    the target is not reached."""
    rows = curve_rows({"val": val_logits}, {"val": val_labels}, keys, cum_costs, ["val"],
                      grid=GRID if grid is None else grid)
    ok = [r for r in rows if r["val_top1"] >= target]
    return min(ok, key=lambda r: (r["val_mean_rel_macs"], -r["val_top1"])) if ok else None


def mr_chosen(logits, labels, keys, cum_costs, target, splits, extra=None, grid=None):
    """Chosen row for one target: threshold from mr_select on VAL, then every split at that threshold."""
    b = mr_select(logits["val"], labels["val"], keys, cum_costs, target, grid)
    if b is None:
        return {"target_val_top1": target, **(extra or {}), "threshold": None, "note": "target not reached on val"}
    row = curve_rows(logits, labels, keys, cum_costs, splits, grid=[b["threshold"]], extra=extra)[0]
    assert row["val_top1"] == b["val_top1"]
    return {"target_val_top1": target, **row}


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def load_args(ckpt):
    saved = ckpt["args"]
    a = train_parser().parse_args(["--mode", saved["mode"], "--out", "unused", "--synthetic", "1"])
    for k, v in saved.items():
        setattr(a, k, v)
    return a


@torch.no_grad()
def run_split(model, a, loader, device, amp, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    outs, ys, seen = {}, [], []
    for ims, y, idx in loader:
        ims = [t.to(device, non_blocking=True) for t in ims]
        with autocast(amp):
            if a.mode == "rloop":
                res = model(ims[0], ims[1], generator=gen)
            elif a.mode == "wloop":
                res = model(ims[0])
            elif a.mode == "depth":
                res = model.exits(ims[0], EVAL_EXITS)
            elif a.mode == "mrloop":
                res = [model.single(im) for im in ims]
            elif a.mode in ("moeloop",) + SHARED_LOOP_MODES:
                res = model.exits(ims[0])
            else:
                res = (model.single(ims[0]),)
        names = [f"exit{n}" for n in EVAL_EXITS] if a.mode == "depth" else [f"pass{k + 1}" for k in range(len(res))]
        if a.mode in SHARED_LOOP_MODES:
            names = list(model.exit_names)
            assert len(names) == len(res)
        if a.mode == "moeloop":
            names = [f"exit{n}" for n in model.exit_steps]
            assert len(names) == len(res)
        if a.mode == "mrloop":
            names = [f"r{r}" for r in eval_res(a)]
            assert len(names) == len(res)
        for k, o in zip(names, res):
            outs.setdefault(k, []).append(o.float().cpu().numpy().astype(np.float16))
        ys.append(y.numpy()); seen += idx.tolist()
    if len(seen) != len(set(seen)) or len(seen) != len(loader.dataset):
        raise AssertionError("not every sample evaluated exactly once")
    return {k: np.concatenate(v) for k, v in outs.items()}, np.concatenate(ys)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--data-root", default=DEFAULT_DATA)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--targets", type=float, nargs="+", default=TARGETS)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0, help="seed of the random token selection (rloop, --select random)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--synthetic", type=int, default=0, help="tests only")
    p.add_argument("--val-match", type=float,
                   help="extra chosen row per chain or schedule: cheapest validation threshold with "
                        "validation top-1 >= X. Modes: mrloop, moeloop, timm-mr, "
                        "recloop and blockloop")
    p.add_argument("--moe-mix", choices=["ckpt", "soft", "hard"], default="ckpt",
                   help="moeloop: expert mixing at evaluation (ckpt = the --moe-hard setting of the run)")
    p.add_argument("--bn-recal", action="store_true",
                   help="timm-mr: add a second report (tag suffix _bnrecal) with BN statistics estimated again per "
                        "resolution from TRAINING images. The fused weights then differ per resolution")
    p.add_argument("--bn-recal-n", type=int, default=2000, help="timm-mr --bn-recal: training images used")
    p.add_argument("--bn-recal-seed", type=int, default=0, help="timm-mr --bn-recal: seed of the subset draw")
    e = p.parse_args(argv)
    ck = torch.load(os.path.expanduser(e.ckpt), map_location="cpu", weights_only=False)
    a = load_args(ck)
    if e.bn_recal and a.mode != "timm-mr":
        raise SystemExit("--bn-recal is implemented for timm-mr checkpoints only")
    if a.mode == "timm-mr":
        from model_multires import eval_timm_mr
        return eval_timm_mr(e, ck, a)
    if e.val_match is not None and a.mode not in ("mrloop", "moeloop") + SHARED_LOOP_MODES:
        raise SystemExit("--val-match is implemented for mrloop, moeloop, recloop and blockloop checkpoints only")
    device = torch.device(e.device)
    amp = bool(e.amp and device.type == "cuda")
    if a.mode == "timm-single":
        a.timm_pretrained = False  # The weights come from the checkpoint. Nothing is downloaded here.
    model = build_student(a)
    model.load_state_dict(ck["model"], strict=True)
    model = model.to(device).eval()
    if a.mode == "moeloop" and e.moe_mix != "ckpt":
        model.hard = e.moe_mix == "hard"
    out = Path(os.path.expanduser(e.out)); (out / "logits").mkdir(parents=True, exist_ok=True)
    res = [a.r1, a.r2] if a.mode == "rloop" else [a.res]
    if a.mode == "mrloop":
        res = eval_res(a)
    d = model.vit.embed_dim if hasattr(model, "vit") else None
    if a.mode == "merge":
        c1 = c2 = M.merge(d, a.res, a.merge_r, a.merge_start)
        mc = {"single": c1, "token_counts": M.merge_counts(a.res, a.merge_r, a.merge_start)}
    elif a.mode == "timm-single":
        c1 = c2 = M.flop_macs(model.deploy_copy(), a.res)
        mc = {"single": c1, "flop_counter_train_form": M.flop_macs(model.net, a.res),
              "note": "FlopCounterMode, reparameterised model (single); train form for reference"}
    elif a.mode == "mrloop":
        mc = {"pass_alone": {f"r{r}": M.single(d, r) for r in res},
              "chains": {"/".join(map(str, ch)): M.mrloop_chain(d, ch) for ch in mr_chains(a.mr_res)}}
        c1 = c2 = None
    elif a.mode == "rloop":
        mc = M.rloop(d, a.r1, a.r2, a.keep, a.carry)
        c1, c2 = mc["pass1"], mc["pass2_cum"]
    elif a.mode == "wloop":
        mc = M.wloop(d, a.res)
        c1, c2 = mc["pass1"], mc["pass2_cum"]
    elif a.mode == "depth":
        mc = {"exit_alone": {f"exit{n}": M.depth_alone(d, a.res, n) for n in EVAL_EXITS},
              "schedules": {"/".join(map(str, s)): M.depth_schedule(d, a.res, s) for s in SCHEDULES}}
        c1 = c2 = None
    elif a.mode == "moeloop":
        hard = bool(model.hard)
        mc = {"mixing": "hard (arg-max expert)" if hard else "soft", "moe_k": model.K, "attn_groups": model.A,
              "exit_alone": {f"exit{n}": M.moeloop_alone(d, a.res, n, model.K, hard) for n in model.exit_steps},
              "schedules": {"/".join(map(str, s)): M.moeloop_schedule(d, a.res, s, model.K, hard)
                            for s in moe_schedules(model.exit_steps)},
              "params_unique": int(sum(q.numel() for q in model.parameters()))}
        c1 = c2 = None
    elif a.mode in SHARED_LOOP_MODES:
        mc = shared_loops.macs_info(model, a.res)
        c1 = c2 = None
    else:
        c1 = c2 = M.single(d, a.res)
        mc = {"single": c1}
    pass_cost = mc["exit_alone"] if a.mode in ("depth", "moeloop") + SHARED_LOOP_MODES else {"pass1": c1, "pass2": c2}
    if a.mode == "mrloop":
        pass_cost = mc["pass_alone"]
    logits, labels = {}, {}
    for split in e.splits:
        if e.synthetic:
            ds, workers = SyntheticMultiRes(e.synthetic, 123 + len(split), res), 0
        else:
            ds, workers = MultiRes(os.path.expanduser(e.data_root), split, res), e.workers
        dl = DataLoader(ds, batch_size=e.batch, shuffle=False, num_workers=workers)
        logits[split], labels[split] = run_split(model, a, dl, device, amp, e.seed)
        np.save(out / "logits" / f"labels_{split}.npy", labels[split])
        for k, v in logits[split].items():
            np.save(out / "logits" / f"{e.tag}_{k}_{split}.npy", v)
    summary = {"tag": e.tag, "ckpt": tilde(e.ckpt), "mode": a.mode, "arch": a.arch, "train_args": a.__dict__,
               "ckpt_epoch": ck.get("epoch"), "macs": mc, "ref_macs_vit_b_224": M.REF,
               "macs_formula": (M.FORMULA if a.mode in ("rloop", "single") else
                                M.FORMULA_RESOLUTION_LOOP if a.mode == "mrloop" else
                                M.FORMULA_MERGE_AND_TIMM if a.mode in ("merge", "timm-single") else
                                M.FORMULA_MOE_LOOP if a.mode == "moeloop" else
                               M.FORMULA_SHARED_LOOPS if a.mode in SHARED_LOOP_MODES else M.FORMULA_DEPTH_EXIT),
               "per_pass": {}, "chosen": []}
    for split in e.splits:
        y = labels[split]
        for k, v in logits[split].items():
            c = int((v.astype(np.float32).argmax(1) == y).sum())
            cost = pass_cost[k]
            summary["per_pass"].setdefault(k, {})[split] = {
                "correct": c, "n": int(len(y)), "top1": 100.0 * c / len(y), "rel_macs": cost / M.REF}
            print(f"{e.tag} {k} {split}: {c}/{len(y)} = {100.0 * c / len(y):.3f}  rel MACs {cost / M.REF:.4f}",
                  flush=True)
    rows = []
    if a.mode in ("rloop", "wloop") and "val" in logits:
        write_csv(out / f"{e.tag}_curve.csv", curve_rows(logits, labels, ["pass1", "pass2"], [c1, c2], e.splits))
    if a.mode == "depth" and "val" in logits:
        curve, keys_all = [], [f"exit{n}" for n in EVAL_EXITS]
        for s in SCHEDULES:
            sname = "/".join(map(str, s))
            keys, cc = [f"exit{n}" for n in s], mc["schedules"][sname]
            assert set(keys) <= set(keys_all)
            curve += curve_rows(logits, labels, keys, cc, e.splits, extra={"schedule": sname})
            srows = curve_rows(logits, labels, keys, cc, e.splits, grid=GRID, extra={"schedule": sname})
            rows += srows
            for t in e.targets:
                ok = [r for r in srows if r["val_top1"] >= t]  # VAL only
                if not ok:
                    summary["chosen"].append({"target_val_top1": t, "schedule": sname, "threshold": None,
                                              "note": "target not reached on val"})
                    continue
                b = min(ok, key=lambda r: (r["val_mean_rel_macs"], -r["val_top1"]))
                summary["chosen"].append({"target_val_top1": t, **b})
        write_csv(out / f"{e.tag}_curve.csv", curve)
        write_csv(out / f"{e.tag}_sweep.csv", rows)
    if a.mode == "mrloop" and "val" in logits:
        if e.val_match is not None:
            summary["val_match"] = e.val_match
        curve = []
        for ch in mr_chains(a.mr_res):
            lname = "/".join(map(str, ch))
            keys, cc = [f"r{r}" for r in ch], mc["chains"][lname]
            ext = {"loop": lname}
            curve += curve_rows(logits, labels, keys, cc, e.splits, extra=ext)
            rows += curve_rows(logits, labels, keys, cc, e.splits, grid=GRID, extra=ext)
            for t in e.targets:
                summary["chosen"].append(mr_chosen(logits, labels, keys, cc, t, e.splits, extra=ext))
            if e.val_match is not None:
                r = mr_chosen(logits, labels, keys, cc, e.val_match, e.splits, extra=ext)
                summary["chosen"].append({**r, "note": f"val-match {e.val_match}: cheapest val threshold "
                                                       f"with val >= {e.val_match}" + (
                                                           "" if r["threshold"] is not None else ", not reached")})
        write_csv(out / f"{e.tag}_curve.csv", curve)
        write_csv(out / f"{e.tag}_sweep.csv", rows)
    if a.mode == "moeloop" and "val" in logits:
        if e.val_match is not None:
            summary["val_match"] = e.val_match
        curve = []
        for s in moe_schedules(model.exit_steps):
            sname = "/".join(map(str, s))
            keys, cc = [f"exit{n}" for n in s], mc["schedules"][sname]
            ext = {"schedule": sname, "mixing": mc["mixing"]}
            curve += curve_rows(logits, labels, keys, cc, e.splits, extra=ext)
            rows += curve_rows(logits, labels, keys, cc, e.splits, grid=GRID, extra=ext)
            for t in e.targets:
                summary["chosen"].append(mr_chosen(logits, labels, keys, cc, t, e.splits, extra=ext))
            if e.val_match is not None:
                r = mr_chosen(logits, labels, keys, cc, e.val_match, e.splits, extra=ext)
                summary["chosen"].append({**r, "note": f"val-match {e.val_match}: cheapest val threshold "
                                                       f"with val >= {e.val_match}" + (
                                                           "" if r["threshold"] is not None else ", not reached")})
        write_csv(out / f"{e.tag}_curve.csv", curve)
        write_csv(out / f"{e.tag}_sweep.csv", rows)
    if a.mode in SHARED_LOOP_MODES and "val" in logits:
        if e.val_match is not None:
            summary["val_match"] = e.val_match
        curve = []
        for s in shared_loops.schedules(model.exit_names):
            sname = "/".join(s)
            keys, cc = list(s), mc["schedules"][sname]
            ext = {"schedule": sname}
            curve += curve_rows(logits, labels, keys, cc, e.splits, extra=ext)
            rows += curve_rows(logits, labels, keys, cc, e.splits, grid=GRID, extra=ext)
            for t in e.targets:
                summary["chosen"].append(mr_chosen(logits, labels, keys, cc, t, e.splits, extra=ext))
            if e.val_match is not None:
                r = mr_chosen(logits, labels, keys, cc, e.val_match, e.splits, extra=ext)
                summary["chosen"].append({**r, "note": f"val-match {e.val_match}: cheapest val threshold "
                                                       f"with val >= {e.val_match}" + (
                                                           "" if r["threshold"] is not None else ", not reached")})
        write_csv(out / f"{e.tag}_curve.csv", curve)
        write_csv(out / f"{e.tag}_sweep.csv", rows)
    if a.mode in ("rloop", "wloop") and "val" in logits:
        for th in GRID:
            row = {"threshold": th}
            for split in e.splits:
                y = labels[split]
                conf1, p1 = softmax_conf(logits[split]["pass1"])
                _, p2 = softmax_conf(logits[split]["pass2"])
                pred, n1, n2, cm = exit_accounting(conf1, p1, p2, th, c1, c2)
                corr = int((pred == y).sum())
                row.update({f"{split}_correct": corr, f"{split}_n": int(len(y)),
                            f"{split}_top1": round(100.0 * corr / len(y), 4),
                            f"{split}_exit1": n1, f"{split}_exit2": n2,
                            f"{split}_exit1_frac": round(n1 / len(y), 5),
                            f"{split}_mean_rel_macs": round(cm / M.REF, 5)})
            rows.append(row)
        with open(out / f"{e.tag}_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        for t in e.targets:
            ok = [r for r in rows if r["val_top1"] >= t]  # VAL only
            if not ok:
                summary["chosen"].append({"target_val_top1": t, "threshold": None, "note": "target not reached on val"})
                continue
            b = min(ok, key=lambda r: (r["val_mean_rel_macs"], -r["val_top1"]))
            summary["chosen"].append({"target_val_top1": t, **b})
    elif a.mode in ("single", "merge", "timm-single"):
        for t in e.targets:
            v = summary["per_pass"]["pass1"].get("val", {})
            row = {"target_val_top1": t, "threshold": None, "reached_on_val": v.get("top1", -1) >= t}
            for split in e.splits:
                s = summary["per_pass"]["pass1"][split]
                row.update({f"{split}_correct": s["correct"], f"{split}_n": s["n"], f"{split}_top1": s["top1"],
                            f"{split}_mean_rel_macs": s["rel_macs"]})
            summary["chosen"].append(row)
    if summary["chosen"]:
        keys = []
        for r in summary["chosen"]:
            keys += [k for k in r if k not in keys]
        with open(out / f"{e.tag}_chosen.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(summary["chosen"])
    (out / f"{e.tag}_eval.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    for r in summary["chosen"]:
        print("CHOSEN", json.dumps(r), flush=True)
    return summary


if __name__ == "__main__":
    main()
