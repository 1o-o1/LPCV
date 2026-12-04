"""Top-1 and exit counts of the two-resolution loop (or of one engine) over a whole image list, one threshold.

    python3 eval_resloop.py --name rl192_224 --threshold 0.39 --engines engines/<low>.engine engines/<224>.engine \
        --list lists/test.txt --root DATA --onnx-dir onnx --out results_chain/eval
    python3 eval_resloop.py --name ti224 --threshold 1 --engines engines/t224_single_r224.engine \
        --list lists/test.txt --root DATA --onnx-dir onnx --out results_chain/eval      # single engine

Each list entry is evaluated exactly once, batch 1, with the exit rule of bench_resloop.py (exit after the low
pass when max softmax >= threshold, inclusive). Each engine gets the tensor made with its own export JSON
(resolution, mean, std). The 224 tensor is made only for images that go on to the second pass.

Writes <out>/<name>_t<threshold>.csv (index, path, label, pred, exit_depth, max_softmax_first,
max_softmax_final) and .json (n_images, correct, top1, exit_counts, exit_fractions, correct_by_depth,
sha256 of the list, engines and JSONs). Never overwrites either file.
"""
import argparse
import json
import os
import sys

import torch

import eval_chain
import jcommon
import resloop


def evaluate(loop, items, root, threshold, device, tensors_fn=None):
    """Rows [index, path, label, pred, path_taken, max_softmax_first, max_softmax_final], one per entry."""
    rows = []
    for i, (rel, label) in enumerate(items):
        path = os.path.join(root, rel)
        if tensors_fn:
            xs = list(tensors_fn(i, loop.metas))
        else:
            xs = resloop.load_tensors(path, loop.metas[:1]) + [None] * (len(loop.metas) - 1)
        lazy = _Lazy(xs, path, loop.metas, device)
        logits, k, m1 = loop.run_adaptive_info(lazy, threshold)
        probs = logits.float().softmax(-1)
        rows.append([i, rel, label, int(probs.argmax()), k, round(m1, 6), round(float(probs.amax()), 6)])
    return rows


class _Lazy:
    """xs[k] on the device; the second tensor is decoded only when the loop asks for it."""

    def __init__(self, xs, path, metas, device):
        self.xs, self.path, self.metas, self.device = xs, path, metas, device

    def __getitem__(self, k):
        if self.xs[k] is None:
            self.xs[k] = resloop.load_tensors(self.path, [self.metas[k]])[0]
        return self.xs[k].to(self.device)


def main(argv=None, engine_factory=None, tensors_fn=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engines", nargs="+", required=True, help="low engine, then the 224 engine (or one engine)")
    p.add_argument("--name", required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--list", required=True)
    p.add_argument("--root", default=".")
    p.add_argument("--onnx-dir", default="onnx")
    p.add_argument("--out", default="results_chain/eval")
    args = p.parse_args(argv)
    if len(args.engines) not in (1, 2):
        p.error("one or two engines")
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
    loop = resloop.make_loader(args.onnx_dir, engine_factory)(args.engines)
    for m in loop.metas:
        print(f"  {m['file']}: {m['resolution']}x{m['resolution']} mean {m['preprocessing']['mean']} "
              f"std {m['preprocessing']['std']}")
    with torch.no_grad():
        rows = evaluate(loop, items, args.root, args.threshold, device, tensors_fn)
    if len(rows) != len(items):
        raise RuntimeError(f"{len(rows)} predictions for {len(items)} images")
    summary = eval_chain.summarize(rows, len(loop))
    json_paths = [os.path.join(args.onnx_dir, resloop.engine_stem(e) + ".json") for e in args.engines]
    summary.update({"name": args.name, "threshold": args.threshold, "list": args.list,
                    "list_sha256": jcommon.sha256_of(args.list),
                    "engines": [os.path.basename(e) for e in args.engines],
                    "engine_sha256": [jcommon.sha256_of(e) for e in args.engines],
                    "json_sha256": [jcommon.sha256_of(j) for j in json_paths],
                    "resolutions": [int(m["resolution"]) for m in loop.metas], "device": device.type})
    jcommon.write_new_csv(stem + ".csv", ["index", "path", "label", "pred", "exit_depth", "max_softmax_first",
                                          "max_softmax_final"], rows)
    with open(stem + ".json", "x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"{args.name} threshold {args.threshold:g}: top-1 {summary['correct']}/{summary['n_images']} "
          f"= {summary['top1']:.4f}%  exit counts {summary['exit_counts']}")
    print(f"wrote {stem}.csv and {stem}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
