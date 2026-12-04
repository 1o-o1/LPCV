"""Shared helpers for the Jetson scripts: statistics, CSV output, board state, file lists, preprocessing.

Nothing here imports TensorRT, so every function can be tested on a CPU. The statistics, CSV and board-state
functions follow the Lab 1 bench.py (P50 = statistics.median, P99 = nearest rank, GR3D_FREQ checks).
"""
import csv
import hashlib
import os
import re
import statistics
import sys

import torch

# Course-supplied helpers live here on the board (same variable and default as the Lab 1 common.py).
HELPER_DIR = os.environ.get("LAB1_HELPER_DIR", "/course-data/lab1")
THERMAL_ZONES = ["cpu-thermal", "gpu-thermal", "tj-thermal"]
# Mean/std presets of the training code (data.py). The engine sees exactly this preprocessing.
PRESETS = {"augreg": ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
           "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


# ---------------- course helper ----------------

def import_power_window():
    """Import the UNCHANGED course power_window.py from HELPER_DIR and refuse any other copy.
    Returns (PowerWindow class, telemetry log path, helper file)."""
    if HELPER_DIR not in sys.path:
        sys.path.insert(0, HELPER_DIR)
    import power_window
    helper_file = os.path.abspath(power_window.__file__)
    if os.path.dirname(helper_file) != os.path.abspath(HELPER_DIR):
        raise SystemExit(f"ERROR: power_window was imported from {helper_file}, not from {HELPER_DIR}")
    log = str(getattr(power_window, "DEFAULT_POWER_LOG", "/course-power.log"))
    return power_window.PowerWindow, log, helper_file


# ---------------- files ----------------

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_csv_row(path, columns, row):
    """Append one row, writing the header first if the file is new (as Lab 1 common.append_csv_row)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in columns})


def existing_row(csv_path, **keys):
    """True when csv_path already holds a row whose columns equal all of keys (compared as strings)."""
    if not os.path.exists(csv_path):
        return False
    with open(csv_path, newline="") as f:
        return any(all(r.get(k) == str(v) for k, v in keys.items()) for r in csv.DictReader(f))


def write_new_csv(path, header, rows):
    """Write a CSV that must not exist yet (never overwrites a result)."""
    if os.path.exists(path):
        raise FileExistsError(f"refusing to overwrite {path}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_list(path):
    """File list as written by make_split.py: 'relative/path<TAB>label' or 'relative/path label' per line."""
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if "\t" in line:
                rel, label = line.rsplit("\t", 1)
            else:
                parts = line.rsplit(None, 1)
                if len(parts) != 2:
                    raise ValueError(f"{path}:{n}: no label: {line!r}")
                rel, label = parts
            items.append((rel.strip(), int(label)))
    if not items:
        raise ValueError(f"{path}: empty list")
    return items


def eval_transform(preset="augreg", resize=256, crop=224):
    """Resize (bicubic), center crop, ToTensor, Normalize: the val transform of data.py."""
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    mean, std = PRESETS[preset]
    return transforms.Compose([transforms.Resize(resize, interpolation=InterpolationMode.BICUBIC),
                               transforms.CenterCrop(crop), transforms.ToTensor(),
                               transforms.Normalize(mean, std)])


def load_image(path, transform):
    """One preprocessed image of shape 1x3xHxW, FP32, on the CPU."""
    from PIL import Image
    with Image.open(path) as img:
        return transform(img.convert("RGB")).unsqueeze(0).float().contiguous()


# ---------------- statistics ----------------

def p50(values):
    return statistics.median(values)


def p99_nearest_rank(values):
    """Value of rank ceil(0.99 n) in sorted order, computed in integers (Lab 1 bench.py)."""
    values = sorted(values)
    rank = min(max((99 * len(values) + 99) // 100, 1), len(values))
    return values[rank - 1]


def latency_stats(lat):
    return {"mean": statistics.fmean(lat), "p50": p50(lat), "p99": p99_nearest_rank(lat),
            "min": min(lat), "max": max(lat)}


def exit_fractions(depths, n_exits):
    """Fraction p_k of images that exit at depth k = 1..n_exits. Each entry of depths is one image."""
    if not depths:
        raise ValueError("no exit depths")
    bad = [d for d in depths if not 1 <= d <= n_exits]
    if bad:
        raise ValueError(f"exit depths outside 1..{n_exits}: {sorted(set(bad))}")
    return [sum(d == k for d in depths) / len(depths) for k in range(1, n_exits + 1)]


def expected_energy(fractions, energies):
    """sum_k p_k * E_k. A depth with p_k > 0 and no measured E_k (None) is an error, not a zero."""
    if len(fractions) != len(energies):
        raise ValueError("fractions and energies differ in length")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"exit fractions sum to {sum(fractions)}, not 1")
    missing = [k + 1 for k, (p, e) in enumerate(zip(fractions, energies)) if p > 0 and e is None]
    if missing:
        raise ValueError(f"no fixed-depth energy for depth(s) {missing}")
    return sum(p * e for p, e in zip(fractions, energies) if p > 0)


# ---------------- board state (as Lab 1 bench.py) ----------------

def read_temperatures():
    temps = {z: "" for z in THERMAL_ZONES}
    base = "/sys/class/thermal"
    if not os.path.isdir(base):
        return temps
    for zone in sorted(os.listdir(base)):
        try:
            with open(os.path.join(base, zone, "type")) as f:
                kind = f.read().strip()
            if kind in temps:
                with open(os.path.join(base, zone, "temp")) as f:
                    temps[kind] = round(int(f.read().strip()) / 1000.0, 1)
        except (OSError, ValueError):
            continue
    return temps


def last_gr3d(log_path):
    """GR3D_FREQ (%) of the last complete telemetry line, or None."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 4096))
            lines = f.read().decode("utf-8", errors="replace").split("\n")
    except OSError:
        return None
    for line in reversed(lines[:-1]):
        m = re.search(r"GR3D_FREQ (\d+)%", line)
        if m:
            return int(m.group(1))
    return None


def count_gr3d_nonzero(lines):
    n = 0
    for line in lines:
        m = re.search(r"GR3D_FREQ (\d+)%", line)
        if m and int(m.group(1)) != 0:
            n += 1
    return n


def synchronize(device):
    """Wait until the GPU has finished all queued work (no-op for the CPU tests)."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
