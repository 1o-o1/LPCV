"""Top-1 of a chain of engines (or one engine) on an image list at one exit threshold.

    python3 eval_chain.py --name loop --threshold 0.8 --engines engines/S1.engine ... --list test.txt \
        --root DATA --out results_chain/eval

Each list entry is evaluated exactly once, at batch size 1, with the same exit rule as bench_chain.py stream
mode (exit after engine k < n when max softmax >= threshold; engine n always exits). A threshold above 1
forces full depth; a single engine always exits at depth 1.

Writes <out>/<name>_t<threshold>.csv (one row per image: path, label, pred, exit_depth, max_softmax) and
<out>/<name>_t<threshold>.json (counts, Top-1, exit fractions, sha256 of the engines and the list).
Never overwrites either file.
"""
import argparse
import json
import os
import sys

import torch

import jcommon
from trt_chain import load_chain


def evaluate(chain, items, root, preset, threshold, device, image_fn=None):
    """Per-image rows [index, path, label, pred, exit_depth, max_softmax], one per list entry, in order."""
    tf = None if image_fn else jcommon.eval_transform(preset)
    rows = []
    for i, (rel, label) in enumerate(items):
        x = image_fn(i) if image_fn else jcommon.load_image(os.path.join(root, rel), tf)
        logits, k = chain.run_adaptive(x.to(device), threshold)
        probs = logits.float().softmax(-1)
        rows.append([i, rel, label, int(probs.argmax()), k, round(float(probs.amax()), 6)])
    return rows


def summarize(rows, n_exits):
    depths = [r[4] for r in rows]
    correct = sum(int(r[2] == r[3]) for r in rows)
    return {"n_images": len(rows), "correct": correct, "top1": 100.0 * correct / len(rows),
            "exit_fractions": jcommon.exit_fractions(depths, n_exits),
            "exit_counts": [depths.count(k) for k in range(1, n_exits + 1)],
            "correct_by_depth": [sum(int(r[2] == r[3]) for r in rows if r[4] == k)
                                 for k in range(1, n_exits + 1)]}


def main(argv=None, load=load_chain, image_fn=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engines", nargs="+", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--list", required=True)
    p.add_argument("--root", default=".")
    p.add_argument("--preprocess", choices=sorted(jcommon.PRESETS), default="augreg")
    p.add_argument("--out", default="results_chain/eval")
    p.add_argument("--carry", default="tokens")
    p.add_argument("--logits", default="logits")
    args = p.parse_args(argv)
    if os.environ.get("JETSON_TEST_ALLOW_CPU") == "1":
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        print("ERROR: CUDA is not available", file=sys.stderr)
        return 2
    stem = os.path.join(args.out, f"{args.name}_t{args.threshold:g}")
    if os.path.exists(stem + ".csv") or os.path.exists(stem + ".json"):
        print(f"ERROR: {stem}.csv/.json already exist", file=sys.stderr)
        return 3
    items = jcommon.read_list(args.list)
    chain = load(args.engines, carry=args.carry, logits=args.logits)
    with torch.no_grad():
        rows = evaluate(chain, items, args.root, args.preprocess, args.threshold, device, image_fn)
    if len(rows) != len(items):
        raise RuntimeError(f"{len(rows)} predictions for {len(items)} images")
    summary = summarize(rows, len(chain))
    summary.update({"name": args.name, "threshold": args.threshold, "preprocess": args.preprocess,
                    "list": args.list, "list_sha256": jcommon.sha256_of(args.list),
                    "engines": [os.path.basename(e) for e in args.engines],
                    "engine_sha256": [jcommon.sha256_of(e) for e in args.engines], "device": device.type})
    jcommon.write_new_csv(stem + ".csv", ["index", "path", "label", "pred", "exit_depth", "max_softmax"], rows)
    with open(stem + ".json", "x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"{args.name} threshold {args.threshold:g}: top-1 {summary['correct']}/{summary['n_images']} "
          f"= {summary['top1']:.2f}%  exit counts {summary['exit_counts']}")
    print(f"wrote {stem}.csv and {stem}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
