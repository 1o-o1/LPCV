"""Build results/single_models/leaderboard.csv from copied evaluate.py outputs (single-model runs: merge and timm-single).

Every number is read from the copied JSON files (per_pass.pass1 of {run}_eval.json); params from
params.json (state-dict element count of best.pt, training form). One row per run.
Columns: run, seed, params, val_top1, test_top1, test_correct, test_total, rel_macs, lr, note.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "results" / "single_models"))
COLS = ["run", "seed", "params", "val_top1", "test_top1", "test_correct", "test_total", "rel_macs", "lr", "note"]


def main():
    params = json.loads((ROOT / "params.json").read_text(encoding="utf-8"))
    rows = []
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name not in ("latency", "smoke", "export_logs")):
        run = d.name
        ej = d / f"{run}_eval.json"
        if not ej.exists():
            rows.append({"run": run, "note": "no eval output (see logs)"})
            continue
        s = json.loads(ej.read_text(encoding="utf-8"))
        ta = s["train_args"]
        pp = s["per_pass"]["pass1"]
        if s["mode"] == "merge":
            note = f"merge {s['arch']} at {ta['res']}, r={ta['merge_r']} start={ta['merge_start']}"
        elif s["mode"] == "timm-single":
            note = f"timm-single {s['arch']} at {ta['res']}, timm pretrained init"
        else:
            note = f"{s['mode']} {s['arch']} at {ta['res']}"
        note += f", {ta['epochs']} epochs, KD from ViT-B/224"
        rows.append({"run": run, "seed": ta["seed"], "params": params.get(run, ""),
                     "val_top1": round(pp["val"]["top1"], 4), "test_top1": round(pp["test"]["top1"], 4),
                     "test_correct": pp["test"]["correct"], "test_total": pp["test"]["n"],
                     "rel_macs": round(pp["test"]["rel_macs"], 5), "lr": ta["lr"], "note": note})
    with open(ROOT / "leaderboard.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS, restval=""); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(",".join(str(r.get(c, "")) for c in COLS))


if __name__ == "__main__":
    main()
