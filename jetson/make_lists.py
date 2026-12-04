"""Board image lists from the project's RESISC45 split (no images are copied).

The ONNX models were trained and evaluated by src/train.py, which reads
<data root>/lists/{train,val,test}.txt ('relative/path<TAB>label', paths relative to the data root, e.g.
test/airplane/airplane_001.jpg<TAB>0). The laptop copy is data/resisc45/lists/test.txt; its SHA-256 is
recorded in data/resisc45/lists/split.json (list_sha256.test) and equals the server copy that produced
results/resolution_loop/loop_chains.csv.

    python make_lists.py --split-dir ../data/resisc45\\lists --out-dir lists
    python make_lists.py --split-dir ... --out-dir lists --root ../data/resisc45   # also check files

Writes, refusing to overwrite:
  <out-dir>/test.txt        the test list, byte-identical to the project file (checked by SHA-256)
  <out-dir>/test_quick.txt  the first 2 entries of each class in list order (smoke runs only)
  <out-dir>/lists.json      counts and SHA-256 of both files and of the source
"""
import argparse
import hashlib
import json
import os
import sys


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def parse(text):
    items = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        rel, label = line.rsplit("\t", 1)
        items.append((rel, int(label)))
    return items


def quick_subset(items, per_class=2):
    seen, out = {}, []
    for rel, label in items:
        if seen.get(label, 0) < per_class:
            out.append((rel, label))
            seen[label] = seen.get(label, 0) + 1
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-dir", required=True, help="folder with test.txt and split.json")
    p.add_argument("--out-dir", default="lists")
    p.add_argument("--root", help="optional: data root; every listed image must exist under it")
    p.add_argument("--per-class-quick", type=int, default=2)
    a = p.parse_args(argv)
    src = os.path.join(a.split_dir, "test.txt")
    with open(src, "rb") as f:
        raw = f.read()
    with open(os.path.join(a.split_dir, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    want = split["list_sha256"]["test"]
    got = sha256_bytes(raw)
    if got != want:
        print(f"ERROR: {src} sha256 {got} != split.json {want}", file=sys.stderr)
        return 2
    items = parse(raw.decode("utf-8"))
    n_want = split["rows"]["test"]
    if len(items) != n_want or len({r for r, _ in items}) != len(items):
        print(f"ERROR: {len(items)} entries (unique {len({r for r, _ in items})}), split.json says {n_want}",
              file=sys.stderr)
        return 2
    labels = sorted({lab for _, lab in items})
    if labels != list(range(split["num_classes"])):
        print(f"ERROR: labels {labels[:3]}..{labels[-3:]} are not 0..{split['num_classes'] - 1}", file=sys.stderr)
        return 2
    if a.root:
        missing = [r for r, _ in items if not os.path.isfile(os.path.join(a.root, r))]
        if missing:
            print(f"ERROR: {len(missing)} listed images missing under the root, e.g. {missing[:3]}", file=sys.stderr)
            return 2
    quick = quick_subset(items, a.per_class_quick)
    out = {"test.txt": raw, "test_quick.txt": "".join(f"{r}\t{l}\n" for r, l in quick).encode("utf-8")}
    paths = {k: os.path.join(a.out_dir, k) for k in list(out) + ["lists.json"]}
    clash = [v for v in paths.values() if os.path.exists(v)]
    if clash:
        print(f"ERROR: refusing to overwrite {clash}", file=sys.stderr)
        return 3
    os.makedirs(a.out_dir, exist_ok=True)
    for k, b in out.items():
        with open(paths[k], "xb") as f:
            f.write(b)
    report = {"source": "data/resisc45/lists/test.txt", "source_sha256": got,
              "test.txt": {"n": len(items), "sha256": sha256_bytes(out["test.txt"])},
              "test_quick.txt": {"n": len(quick), "per_class": a.per_class_quick,
                                 "sha256": sha256_bytes(out["test_quick.txt"])},
              "n_classes": len(labels), "root_checked": bool(a.root)}
    with open(paths["lists.json"], "x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
