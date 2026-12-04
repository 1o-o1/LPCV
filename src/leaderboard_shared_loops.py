"""Build results/shared_loops/leaderboard.csv from the evaluation JSON, history.json and an optional
latency CSV of the recloop and blockloop runs.

Usage: python leaderboard_shared_loops.py [results_dir] [latency.csv]

The final output is the last key of per_pass. For a run with exits, exit_fractions and the expected
latency come from the val-match row of the schedule with all outputs. The threshold of that row is
chosen on VAL only. If val-match is not reached, the row of target 95.5 is used and the note says so.

The expected latency (blockloop with loop exit, 2 loops) is an estimate. An image that stops after
loop 1 costs L(loop1), measured with the fixed loop count 1. An image that continues costs L(loop2),
measured with the fixed loop count 2 and one tail run, plus one more tail run. The extra tail run is
estimated as the share Tn/(H+M+Tn) of L(loop1). The time of the exit head and of the confidence
check is not included. The latency CSV is not in this repository. Without it the column
expected_latency_ms is empty.
"""
import csv, json, sys
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "results" / "shared_loops"))
LAT = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "latency" / "latency_shared_loops.csv"
lat = {}
if LAT.exists():
    for r in csv.DictReader(open(LAT)):
        lat[r["tag"]] = float(r["median_ms"])
cols = ["run", "seed", "E", "A", "init", "feat_loss", "step_norm", "lora_rank", "epochs", "params", "init_val_top1",
        "val_top1", "test_top1", "test_correct", "test_total", "rel_macs", "exit_fractions", "expected_latency_ms",
        "lr", "note"]
rows = []
for d in sorted(p for p in R.iterdir() if p.is_dir() and p.name.startswith("vit_tiny_")):
    n = d.name
    h = json.loads((d / "history.json").read_text()) if (d / "history.json").exists() else {}
    iv = h.get("initial_val", {}).get("val")
    init_val = round(iv["top1"][-1], 4) if iv else ""
    ej = d / f"{n}_eval.json"
    if not ej.exists():
        hist = h.get("history", [])
        last = f"last VAL {hist[-1]['val']['top1'][-1]:.4f} at epoch {hist[-1]['epoch']}" if hist else "no epoch"
        rows.append({"run": n, "init_val_top1": init_val, "note": f"no eval (not finished or cancelled); {last}"})
        continue
    s = json.loads(ej.read_text())
    ta = s["train_args"]; pp = s["per_pass"]; k = list(pp)[-1]
    rec = ta["mode"] == "recloop"
    bi = h.get("beta_info") or {}
    fb = ta.get("feat_beta")
    feat = "off (beta 0)" if fb == 0 else (f"beta {bi.get('beta'):.4g} ({bi.get('source')})" if bi else "on")
    if ta.get("feat_warm_epochs"):
        feat += f", {ta['feat_warm_epochs']} warm epochs"
    note = [f"output {k}", f"ckpt epoch {s['ckpt_epoch']}"]
    if rec:
        init = ta["rec_init"]
    else:
        init = f"anneal {ta['bl_tie_epochs']:g} ep" if float(ta["bl_tie_epochs"]) > 0 else "hard tie"
        note.insert(0, f"blockloop H,M,L,Tn = {ta['bl_head']},{ta['bl_mid']},{ta['bl_loops']},{ta['bl_tail']}"
                    + (" kv-reuse" if ta.get("bl_kv_reuse") else "") + (" loop-exit" if ta.get("bl_exit") else "")
                    + f" gate {ta.get('bl_gate')}")
    if len(pp) > 1:
        note.append("each output alone: " + ", ".join(
            f"{q} val {pp[q]['val']['top1']:.2f} test {pp[q]['test']['top1']:.2f} ({pp[q]['test']['correct']}) MACs {pp[q]['test']['rel_macs']:.4f}" for q in pp))
    exitfr, exlat, rel = "", "", round(pp[k]["test"]["rel_macs"], 5)
    if len(pp) > 1:
        sch = "/".join(pp)
        ch = [c for c in s["chosen"] if c.get("schedule") == sch]
        vm = [c for c in ch if c.get("target_val_top1") == s.get("val_match")]
        row = vm[0] if vm and vm[0].get("threshold") is not None else None
        tag = f"val-match {s.get('val_match')}"
        if row is None:
            note.append(f"val-match {s.get('val_match')} not reached on val")
            t95 = [c for c in ch if c.get("target_val_top1") == 95.5 and c.get("threshold") is not None]
            row, tag = (t95[0], "target 95.5") if t95 else (None, "")
        if row is not None:
            cnt = [int(x) for x in row["test_exit_counts"].split("/")]
            tot = sum(cnt)
            exitfr = "/".join(f"{c / tot:.4f}" for c in cnt)
            note.append(f"{tag}: thr {row['threshold']} val {row['val_top1']} test {row['test_top1']} ({row['test_correct']}) "
                        f"mean rel MACs {row['test_mean_rel_macs']} exits {row['test_exit_counts']}")
            if not rec and len(cnt) == 2 and f"{n}_loop1" in lat and f"{n}_loop2" in lat:
                L1, L2 = lat[f"{n}_loop1"], lat[f"{n}_loop2"]
                H, M_, Tn = ta["bl_head"], ta["bl_mid"], ta["bl_tail"]
                tail = Tn / (H + M_ + Tn) * L1
                exlat = round((cnt[0] * L1 + cnt[1] * (L2 + tail)) / tot, 4)
                note.append(f"latency L(loop1) {L1:.3f} ms, L(loop2) {L2:.3f} ms, tail re-run estimate {tail:.3f} ms")
    elif f"{n}_loop{ta.get('bl_loops')}" in lat:
        exlat = round(lat[f"{n}_loop{ta['bl_loops']}"], 4)
    rows.append({"run": n, "seed": ta["seed"], "E": ta["rec_experts"] if rec else "", "A": ta["rec_attn"] if rec else "",
                 "init": init, "feat_loss": feat,
                 "step_norm": ta["rec_step_norm"] if rec else ta.get("bl_step_norm"),
                 "lora_rank": ta["rec_step_lora"] if rec else "", "epochs": ta["epochs"],
                 "params": s["macs"].get("params_unique", ""), "init_val_top1": init_val,
                 "val_top1": round(pp[k]["val"]["top1"], 4), "test_top1": round(pp[k]["test"]["top1"], 4),
                 "test_correct": pp[k]["test"]["correct"], "test_total": pp[k]["test"]["n"],
                 "rel_macs": rel, "exit_fractions": exitfr, "expected_latency_ms": exlat, "lr": ta["lr"],
                 "note": "; ".join(note)})
with open(R / "leaderboard.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
for r in rows:
    print(",".join(str(r.get(c, "")) for c in cols))
