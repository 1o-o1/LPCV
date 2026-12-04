"""Evaluate a cascade of two separately trained single-mode models from saved evaluate.py logits.
CPU only.

Pass 1 is model A at its own resolution. Pass 2 is model B. An image exits after A when the max
softmax of A is >= threshold. Otherwise it takes the prediction of B and pays cost(A) + cost(B).
The threshold grid and the validation-only rule are those of evaluate.py: for each target VAL
accuracy the chosen threshold has the lowest VAL mean MACs among the thresholds that reach the
target on VAL. TEST is reported for that threshold. Every image is counted once.
The script also writes {tag}_curve.csv: every threshold 0.00, 0.01, ..., 1.00, 1.01 with VAL and
TEST accuracy and MACs.

Usage: python cascade.py --a DIR_A TAG_A --b DIR_B TAG_B --out DIR --tag NAME
DIR_A and DIR_B are evaluate.py --out directories. The file {tag}_eval.json in each of them gives
the architecture and the resolution.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

import macs as M
from evaluate import GRID, TARGETS, curve_rows, exit_accounting, softmax_conf, write_csv


def load(d, tag, splits):
    d = Path(os.path.expanduser(d))
    s = json.loads((d / f"{tag}_eval.json").read_text(encoding="utf-8"))
    if s["mode"] != "single":
        raise SystemExit(f"{tag}: cascade takes single-mode runs only")
    a = s["train_args"]
    cost = M.single(M.DIM[a["arch"]], int(a["res"]))
    lg = {sp: np.load(d / "logits" / f"{tag}_pass1_{sp}.npy") for sp in splits}
    lab = {sp: np.load(d / "logits" / f"labels_{sp}.npy") for sp in splits}
    return {"tag": tag, "arch": a["arch"], "res": int(a["res"]), "cost": cost, "logits": lg, "labels": lab}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", nargs=2, required=True, metavar=("DIR", "TAG"))
    p.add_argument("--b", nargs=2, required=True, metavar=("DIR", "TAG"))
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--targets", type=float, nargs="+", default=TARGETS)
    e = p.parse_args(argv)
    splits = ["val", "test"]
    A, B = load(*e.a, splits), load(*e.b, splits)
    for sp in splits:
        if not np.array_equal(A["labels"][sp], B["labels"][sp]):
            raise AssertionError(f"label order differs between runs on {sp}")
    c1, c2 = A["cost"], A["cost"] + B["cost"]
    rows = []
    for th in GRID:
        row = {"threshold": th}
        for sp in splits:
            y = A["labels"][sp]
            conf1, p1 = softmax_conf(A["logits"][sp])
            _, p2 = softmax_conf(B["logits"][sp])
            pred, n1, n2, cm = exit_accounting(conf1, p1, p2, th, c1, c2)
            corr = int((pred == y).sum())
            row.update({f"{sp}_correct": corr, f"{sp}_n": int(len(y)), f"{sp}_top1": round(100.0 * corr / len(y), 4),
                        f"{sp}_exit1": n1, f"{sp}_exit2": n2, f"{sp}_exit1_frac": round(n1 / len(y), 5),
                        f"{sp}_mean_rel_macs": round(cm / M.REF, 5)})
        rows.append(row)
    out = Path(os.path.expanduser(e.out)); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{e.tag}_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    lg = {sp: {"pass1": A["logits"][sp], "pass2": B["logits"][sp]} for sp in splits}
    write_csv(out / f"{e.tag}_curve.csv", curve_rows(lg, A["labels"], ["pass1", "pass2"], [c1, c2], splits))
    chosen = []
    for t in e.targets:
        ok = [r for r in rows if r["val_top1"] >= t]  # VAL only
        if not ok:
            chosen.append({"target_val_top1": t, "threshold": None, "note": "target not reached on val"})
            continue
        b = min(ok, key=lambda r: (r["val_mean_rel_macs"], -r["val_top1"]))
        chosen.append({"target_val_top1": t, **b})
    keys = []
    for r in chosen:
        keys += [k for k in r if k not in keys]
    with open(out / f"{e.tag}_chosen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(chosen)
    summary = {"tag": e.tag, "pass1": {k: A[k] for k in ("tag", "arch", "res", "cost")},
               "pass2": {k: B[k] for k in ("tag", "arch", "res", "cost")}, "ref_macs_vit_b_224": M.REF,
               "rel_macs_pass1": c1 / M.REF, "rel_macs_both": c2 / M.REF, "chosen": chosen}
    (out / f"{e.tag}_eval.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for r in chosen:
        print("CHOSEN", json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
