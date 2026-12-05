"""Two-resolution exit loop over two engines of one model, with preprocessing read from the export JSON.
The same loop also runs a depth cascade: two engines at the same resolution, the first one with fewer blocks.

This module does not import TensorRT when it is loaded. TrtEngine is imported only when a loader needs it,
so every other function runs on a CPU.

Exit rule, as in trt_chain.Chain.run_adaptive: the low-resolution engine runs on the low-resolution tensor
of the image. The image exits at path 1 when max softmax >= threshold. Otherwise the 224 engine runs on the
224 tensor of the same image and the image exits at path 2.

The preprocessing comes from the JSON file that export_onnx.py writes next to each ONNX file:
    PIL RGB image -> resize the whole image to RxR, bicubic -> pixel / 255 -> (x - mean) / std -> 1x3xRxR FP32.
torchvision transforms.Resize((R, R), BICUBIC) on a PIL image makes the same PIL call. With ToTensor and
Normalize after it, this equals the validation transform of MultiRes in src/train.py. torchvision is not
needed here.
"""
import json
import os

import numpy as np
import torch

import jcommon
from trt_chain import max_softmax


# ---------------- ONNX metadata and preprocessing ----------------

def engine_stem(path):
    name = os.path.basename(path)
    return name[:-len(".engine")] if name.endswith(".engine") else os.path.splitext(name)[0]


def load_meta(onnx_dir, engine_path):
    """The export JSON <onnx_dir>/<stem>.json of an engine built from <stem>.onnx."""
    path = os.path.join(onnx_dir, engine_stem(engine_path) + ".json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no export JSON {path} for engine {engine_path}")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    pp = meta.get("preprocessing", {})
    for key in ("mean", "std"):
        if len(pp.get(key, [])) != 3:
            raise ValueError(f"{path}: preprocessing.{key} must have 3 values")
    if pp.get("scale") != "pixel / 255" or pp.get("color") != "RGB" or pp.get("layout") != "NCHW":
        raise ValueError(f"{path}: unexpected preprocessing {pp}")
    if not str(pp.get("resize", "")).startswith("whole image to") or "bicubic" not in str(pp.get("resize")):
        raise ValueError(f"{path}: unexpected resize rule {pp.get('resize')!r}")
    if int(meta["resolution"]) <= 0 or list(meta["input_shapes"][0]) != [1, 3, meta["resolution"],
                                                                         meta["resolution"]]:
        raise ValueError(f"{path}: input shape {meta.get('input_shapes')} does not match resolution "
                         f"{meta.get('resolution')}")
    return meta


def preprocess_pil(img, meta):
    """1x3xRxR FP32 tensor on the CPU of one PIL image, preprocessed as the export JSON says."""
    from PIL import Image
    r = int(meta["resolution"])
    pp = meta["preprocessing"]
    im = img.convert("RGB").resize((r, r), Image.BICUBIC)
    x = np.asarray(im, dtype=np.float32) / 255.0                    # H x W x 3
    x = (x - np.asarray(pp["mean"], dtype=np.float32)) / np.asarray(pp["std"], dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0).float().contiguous()


def load_tensors(path, metas):
    """Decode the image file once and return one tensor per meta, in order."""
    from PIL import Image
    with Image.open(path) as img:
        img = img.convert("RGB")
        return [preprocess_pil(img, m) for m in metas]


def check_engine_meta(engine, meta, path):
    """The engine's single input must be 1x3xRxR FP32 with R the JSON resolution, and it must output logits."""
    if len(engine.inputs) != 1:
        raise ValueError(f"{path}: expected one input, got {[i[0] for i in engine.inputs]}")
    name, shape, dtype = engine.inputs[0]
    r = int(meta["resolution"])
    if tuple(shape) != (1, 3, r, r) or dtype != torch.float32:
        raise ValueError(f"{path}: input {name} is {shape} {dtype}, the JSON says 1x3x{r}x{r} float32")
    if "logits" not in {o[0] for o in engine.outputs}:
        raise ValueError(f"{path}: no output 'logits': {[o[0] for o in engine.outputs]}")


# ---------------- the loop ----------------

class ResLoop:
    """Object with the Chain interface (len, run_adaptive) for bench_chain.main and eval_resloop.

    engines: [low] or [low, high]. An input is a tuple with one tensor per engine, low first. With one
    engine every image exits at path 1. This gives the accuracy of a single engine."""

    def __init__(self, engines, metas, paths=None, logits="logits"):
        if not 1 <= len(engines) <= 2 or len(metas) != len(engines):
            raise ValueError("one or two engines, one export JSON each")
        if len(engines) == 2 and engines[0] is engines[1]:
            raise ValueError("the two paths need two independent engine objects")
        paths = paths or [f"engine{k + 1}" for k in range(len(engines))]
        for e, m, p in zip(engines, metas, paths):
            check_engine_meta(e, m, p)
        if len(engines) == 2:
            r0, r1 = int(metas[0]["resolution"]), int(metas[1]["resolution"])
            d0, d1 = metas[0].get("depth"), metas[1].get("depth")
            # A resolution cascade needs r0 < r1. A depth cascade runs both engines at the same resolution,
            # and the first engine has fewer blocks than the second.
            depth_cascade = r0 == r1 and d0 is not None and d1 is not None and int(d0) < int(d1)
            if r0 > r1 or (r0 == r1 and not depth_cascade):
                raise ValueError(f"low resolution {r0} must be below the second engine's {r1}, or the same "
                                 f"resolution with a shallower first engine (depths {d0}, {d1})")
        self.engines, self.metas, self.logits = list(engines), list(metas), logits
        self.image_input = engines[0].inputs[0]

    def __len__(self):
        return len(self.engines)

    def _call(self, k, x):
        eng = self.engines[k]
        return eng({eng.inputs[0][0]: x})[self.logits]

    def run_adaptive(self, xs, threshold):
        """xs = (low tensor, high tensor). Returns (logits, path). With two engines the host waits for the GPU
        once, in max_softmax. With one engine it does not wait."""
        out = self._call(0, xs[0])
        if len(self.engines) == 1:
            return out, 1
        if max_softmax(out) >= threshold:   # The host waits for the GPU here. The exit rule includes the threshold.
            return out, 1
        return self._call(1, xs[1]), 2

    def run_adaptive_info(self, xs, threshold):
        """As run_adaptive, plus the max softmax of the first pass (for the eval CSV)."""
        out = self._call(0, xs[0])
        m1 = max_softmax(out)
        if len(self.engines) == 1 or m1 >= threshold:
            return out, 1, m1
        return self._call(1, xs[1]), 2, m1


def make_loader(onnx_dir, engine_factory=None):
    """Returns load(paths, carry, logits) for bench_chain.main. load builds a ResLoop of separate engines and
    checks each engine against its export JSON. engine_factory replaces trt_chain.TrtEngine in the CPU tests."""
    def load(paths, carry="tokens", logits="logits"):
        if engine_factory is None:
            from trt_chain import TrtEngine
            factory = TrtEngine
        else:
            factory = engine_factory
        metas = [load_meta(onnx_dir, p) for p in paths]
        return ResLoop([factory(p) for p in paths], metas, paths=paths, logits=logits)
    return load


# ---------------- energy ----------------

def path_energies(e_low, e_high):
    """Energy of path 1 (low engine) and path 2 (low engine, then the 224 engine), from the two single-engine
    fixed rows. None stays None."""
    return [e_low, None if e_low is None or e_high is None else e_low + e_high]


def expected_energy(p_exit_low, e_low, e_high):
    """p1 E_low + p2 (E_low + E_high) = E_low + p2 E_high, with p2 = 1 - p1 (jcommon.expected_energy rules)."""
    return jcommon.expected_energy([p_exit_low, 1.0 - p_exit_low], path_energies(e_low, e_high))


def single_engine_energy(csv_path, engine_sha, run_type):
    """energy_mj of the fixed depth-1 single-engine row of this engine file (any name), or None.
    Also None when more than one such row exists, because the choice would be ambiguous."""
    import csv
    if not os.path.exists(csv_path):
        return None
    with open(csv_path, newline="") as f:
        hits = [float(r["energy_mj"]) for r in csv.DictReader(f)
                if r["mode"] == "fixed" and r["depth"] == "1" and r["run_type"] == run_type
                and r["engine_sha256"] == engine_sha]
    if len(hits) > 1:
        print(f"WARNING: {len(hits)} fixed rows for engine sha {engine_sha[:12]}. The expected energy is not computed.")
        return None
    return hits[0] if hits else None
