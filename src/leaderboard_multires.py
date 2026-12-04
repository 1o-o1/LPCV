"""Build results/multires/leaderboard.csv from the evaluation JSON files of the multi-resolution runs.

Usage: python leaderboard_multires.py [results_dir]
Rows of a timm-single run: the run at its resolution.
Rows of a timm-mr run: every pass alone and the val-match rows of every chain, for shared and for
recalibrated BN statistics.
eval_a uses the validation accuracy of fastvit_t8 at 224 as target. eval_b uses the validation
accuracy of ViT-Ti at 224. Both targets come from the run with the same seed.
"""
import csv
import json
import sys
from pathlib import Path

COLS = ["run", "seed", "res_or_chain", "bn_mode", "params", "val_top1", "test_top1", "test_correct", "test_total",
        "rel_macs", "exit_fraction_before_224", "threshold", "target", "lr", "note"]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main(root):
    root = Path(root)
    params = load(root / "params.json")
    rows = []
    for run in sorted(params):
        info, d = params[run], root / run
        base = {"run": run, "seed": info["seed"], "params": info["params_deploy"], "lr": info["lr"]}
        if info["mode"] == "timm-single":
            s = load(d / "eval" / f"{run}_eval.json")
            for k, pp in s["per_pass"].items():
                rows.append({**base, "res_or_chain": info["res"], "bn_mode": "shared", "val_top1": pp["val"]["top1"],
                             "test_top1": pp["test"]["top1"], "test_correct": pp["test"]["correct"],
                             "test_total": pp["test"]["n"], "rel_macs": pp["test"]["rel_macs"],
                             "note": f"timm-single at {info['res']}, one pass ({k})"})
            continue
        for ev, tname in (("eval_a", "a: same-seed fastvit_t8/224 val"), ("eval_b", "b: same-seed ViT-Ti/224 val")):
            for suffix, bn in (("", "shared"), ("_bnrecal", "recalibrated")):
                f = d / ev / f"{run}_{ev[-1]}{suffix}_eval.json"
                if not f.exists():
                    continue
                s = load(f)
                if ev == "eval_a":  # Each pass alone is listed once. eval_b holds the same values.
                    for k, pp in s["per_pass"].items():
                        rows.append({**base, "res_or_chain": k[1:], "bn_mode": bn, "val_top1": pp["val"]["top1"],
                                     "test_top1": pp["test"]["top1"], "test_correct": pp["test"]["correct"],
                                     "test_total": pp["test"]["n"], "rel_macs": pp["test"]["rel_macs"],
                                     "note": "one pass alone" + ("; fused weights differ per resolution"
                                                                 if bn == "recalibrated" else "")})
                for c in s["chosen"]:
                    if "val-match" not in str(c.get("note", "")):
                        continue
                    r = {**base, "res_or_chain": c["loop"].replace("/", "->"), "bn_mode": bn,
                         "target": f"{c['target_val_top1']} ({tname})", "note": c["note"]}
                    if c.get("threshold") is not None:
                        cnt = [int(x) for x in str(c["test_exit_counts"]).split("/")]
                        r.update({"val_top1": c["val_top1"], "test_top1": c["test_top1"],
                                  "test_correct": c["test_correct"], "test_total": c["test_n"],
                                  "rel_macs": c["test_mean_rel_macs"], "threshold": c["threshold"],
                                  "exit_fraction_before_224": round(1 - cnt[-1] / sum(cnt), 4)})
                    rows.append(r)
    out = root / "leaderboard.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    for r in rows:
        print(",".join(str(r.get(c, "")) for c in COLS))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "results" / "multires"))
