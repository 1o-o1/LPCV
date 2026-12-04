"""Second, independently written test set for the depth and wloop modes. The slicing rule, the MAC counts
and the exit costs are computed here without the helpers of model_depth_exit.py and macs.py.
CPU only, random weights, no downloads.

Run: python -B tests/test_depth_exit_independent.py
Outputs go to tests/_depth_exit_independent/ and are overwritten per run.
"""
import csv
import getpass
import json
import socket
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

import evaluate as E  # noqa: E402
import macs as M  # noqa: E402
from model_depth_exit import EVAL_EXITS, SCHEDULES, DepthViT, WLoop  # noqa: E402
from model_two_pass import create_vit  # noqa: E402
from train import compute_loss, kd_ce, main as train_main, parser  # noqa: E402

TI, S = "vit_tiny_patch16_224", "vit_small_patch16_224"
OUT = ROOT / "tests" / "_depth_exit_independent"


def _x(b=2, r=224, seed=0):
    return torch.randn(b, 3, r, r, generator=torch.Generator().manual_seed(seed))


def _wloop(seed=0):
    torch.manual_seed(seed)
    m = WLoop(S, 45).eval()
    with torch.no_grad():  # non-trivial LayerNorm and narrow head so a wrong slice would show
        for k, p in m.named_parameters():
            if p.ndim == 1 and ("norm" in k):
                p.normal_(1.0 if k.endswith("weight") else 0.0, 0.2)
        m.head_n.weight.normal_(0, 0.05); m.head_n.bias.normal_(0, 0.05)
    return m


def spec_slice(name, W, d=384, dn=192, hn=768):
    """Narrow slice of the full ViT-S parameter `name`, computed from the slicing rule."""
    if name.endswith("attn.qkv.weight"):
        return torch.cat([W[j * d:j * d + dn, :dn] for j in range(3)])
    if name.endswith("attn.qkv.bias"):
        return torch.cat([W[j * d:j * d + dn] for j in range(3)])
    if name.endswith("mlp.fc1.weight"):
        return W[:hn, :dn]
    if name.endswith("mlp.fc1.bias"):
        return W[:hn]
    if name.endswith("mlp.fc2.weight"):
        return W[:dn, :hn]
    if name.endswith("attn.proj.weight"):
        return W[:dn, :dn]
    if name in ("cls_token", "pos_embed"):
        return W[..., :dn]
    if name.startswith("patch_embed.proj."):
        return W[:dn]
    assert W.ndim == 1 and W.shape[0] == d, name  # LayerNorm params and the d-sized biases
    return W[:dn]


def spec_mask(name, W, d=384, dn=192, hn=768):
    """Boolean mask of the entries of W that belong to the narrow sub-network."""
    m = torch.zeros_like(W, dtype=torch.bool)
    if name.endswith("attn.qkv.weight"):
        for j in range(3):
            m[j * d:j * d + dn, :dn] = True
    elif name.endswith("attn.qkv.bias"):
        for j in range(3):
            m[j * d:j * d + dn] = True
    elif name.endswith("mlp.fc1.weight"):
        m[:hn, :dn] = True
    elif name.endswith("mlp.fc1.bias"):
        m[:hn] = True
    elif name.endswith("mlp.fc2.weight"):
        m[:dn, :hn] = True
    elif name.endswith("attn.proj.weight"):
        m[:dn, :dn] = True
    elif name in ("cls_token", "pos_embed"):
        m[..., :dn] = True
    else:
        m[:dn] = True
    return m


def spec_tiny(m):
    """Standalone timm ViT-Ti built from the reference slices of a WLoop."""
    sd = {k: spec_slice(k, p.detach()) for k, p in m.vit.named_parameters() if not k.startswith(("norm.", "head."))}
    sd.update({"norm.weight": m.norm_n.weight.detach(), "norm.bias": m.norm_n.bias.detach(),
               "head.weight": m.head_n.weight.detach(), "head.bias": m.head_n.bias.detach()})
    t = create_vit(TI, 45, dynamic=False)
    t.load_state_dict(sd, strict=True)
    return t.eval()


def macs_of(fn):
    """MACs of fn() counted by torch's FlopCounterMode (matmul, linear, conv, with 1 MAC = 2 flops)."""
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() // 2


def _unfuse(vit):
    for b in vit.blocks:
        b.attn.fused_attn = False  # explicit matmuls so the counter sees the attention products


# ------------------------------------------------------------------ wloop slicing
@torch.no_grad()
def test_pass1_equals_vit_ti_from_reference_slices():
    m = _wloop()
    a = m.vit.blocks[0].attn
    assert m.nh_n == 3 and m.head_dim == 64 and m.dn == 192 and m.hn == 768 and a.num_heads == 6
    x = _x(seed=11)
    err = (m.pass1(x) - spec_tiny(m)(x)).abs().max().item()
    # the test discriminates: q,k,v taken as the first 576 rows (wrong rule) gives a different network
    wrong = spec_tiny(m)
    for i, b in enumerate(wrong.blocks):
        W = m.vit.blocks[i].attn.qkv
        b.attn.qkv.weight.copy_(W.weight[:576, :192]); b.attn.qkv.bias.copy_(W.bias[:576])
    err_wrong = (m.pass1(x) - wrong(x)).abs().max().item()
    print(f"  max |pass 1 - ViT-Ti from reference slices| = {err:.2e}; with q,k,v = first 576 rows: {err_wrong:.2e}")
    assert err < 1e-5 and err_wrong > 1e-2


def test_narrow_pass_touches_only_slice():
    m = _wloop().train()
    m.pass1(_x(seed=12)).square().mean().backward()
    bad, used = [], 0
    for k, p in m.vit.named_parameters():
        if k.startswith(("norm.", "head.")):
            if p.grad is not None and p.grad.abs().sum() > 0:
                bad.append(k)
            continue
        g = p.grad
        assert g is not None, k
        mask = spec_mask(k, p)
        if g[~mask].abs().sum().item() != 0.0:
            bad.append(k)
        used += int(g[mask].abs().sum().item() > 0)
    n_shared = sum(1 for k, _ in m.vit.named_parameters() if not k.startswith(("norm.", "head.")))
    print(f"  pass-1 gradient outside the slice: {len(bad)} params nonzero; inside: {used}/{n_shared} params get grad")
    assert not bad, bad
    assert used == n_shared and m.norm_n.weight.grad is not None and m.head_n.weight.grad is not None


@torch.no_grad()
def test_tiny_init_round_trip_and_rest_untouched():
    torch.manual_seed(3)
    t = create_vit(TI, 45, dynamic=False).eval()
    with torch.no_grad():
        for p in t.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "tiny.pt"
    torch.save({"model": t.state_dict()}, path)
    m = _wloop()
    before = {k: p.detach().clone() for k, p in m.vit.named_parameters()}
    m.load_tiny(path)
    tsd = t.state_dict()
    for k, p in m.vit.named_parameters():
        if k.startswith(("norm.", "head.")):
            assert torch.equal(p, before[k]), k
            continue
        mask = spec_mask(k, p)
        assert torch.equal(p[~mask], before[k][~mask]), k
        assert torch.equal(spec_slice(k, p), tsd[k]), k
    for k in ("weight", "bias"):
        assert torch.equal(getattr(m.norm_n, k), tsd[f"norm.{k}"]) and torch.equal(getattr(m.head_n, k), tsd[f"head.{k}"])
    x = _x(seed=13)
    err = (m.pass1(x) - t(x)).abs().max().item()
    print(f"  every ViT-Ti tensor lands in its reference slice, rest of ViT-S unchanged; max |pass 1 - ViT-Ti| = {err:.2e}")
    assert err < 1e-5


# ------------------------------------------------------------------ MACs counted by torch
@torch.no_grad()
def test_macs_match_flop_counter():
    x = _x(1)
    rows = []
    # wloop: pass 1 = ViT-Ti/224, pass 2 cumulative = pass 1 + ViT-S/224
    m = _wloop()
    _unfuse(m.vit)
    p1, p2 = macs_of(lambda: m.pass1(x)), macs_of(lambda: m.pass2(x))
    w = M.wloop(384, 224)
    rows.append(("wloop pass1", p1, w["pass1"])); rows.append(("wloop pass2 cum", p1 + p2, w["pass2_cum"]))
    # single at 176 / 192 (dynamic pos embed)
    for arch, d in ((TI, 192), (S, 384)):
        v = create_vit(arch, 45).eval(); _unfuse(v)
        for r in (176, 192, 224):
            rows.append((f"single d{d} r{r}", macs_of(lambda: v(_x(1, r))), M.single(d, r)))
    # depth: leaving at exit j of a schedule = one pass up to that exit with j+1 head evaluations
    for arch, d in ((TI, 192), (S, 384)):
        torch.manual_seed(0)
        dv = DepthViT(arch, 45).eval(); _unfuse(dv.vit)
        for s in SCHEDULES:
            costs = M.depth_schedule(d, 224, s)
            for j in range(len(s)):
                rows.append((f"depth d{d} {s} exit{j}", macs_of(lambda: dv.exits(x, s[:j + 1])), costs[j]))
        for n in EVAL_EXITS:
            rows.append((f"depth d{d} alone n{n}", macs_of(lambda: dv.exits(x, [n])), M.depth_alone(d, 224, n)))
    bad = [r for r in rows if r[1] != r[2]]
    print(f"  {len(rows)} counts compared, {len(bad)} differ; e.g. wloop pass1 {p1:,} vs {w['pass1']:,}, "
          f"ViT-Ti depth (6,8,10,12) rel {[round(c / M.REF, 5) for c in M.depth_schedule(192, 224, (6, 8, 10, 12))]}")
    assert not bad, bad


# ------------------------------------------------------------------ depth training
def test_depth_shared_prefix_gradients_equal_two_passes():
    args = parser().parse_args(["--mode", "depth", "--arch", TI, "--out", "u", "--synthetic", "4"])
    torch.manual_seed(0)
    m = DepthViT(TI, 45).train()
    t = create_vit(TI, 45, dynamic=False).eval()
    for p in t.parameters():
        p.requires_grad_(False)
    x, y = _x(seed=14), torch.tensor([4, 40])
    seen = []
    orig = m.forward
    m.forward = lambda z, n: (seen.append(n), orig(z, n))[1]
    loss, _ = compute_loss(m, t, x, y, args, torch.Generator().manual_seed(5))
    loss.backward()
    ga = {k: p.grad.clone() for k, p in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    n = seen[0]
    # two separate passes: plain timm forward with the first n blocks, and the full model
    v = m.vit
    tok = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
    for b in v.blocks[:n]:
        tok = b(tok)
    ln = v.forward_head(v.norm(tok))
    lf = v(x)
    with torch.no_grad():
        tl = t(x)
    ref = kd_ce(ln, tl, y, args) + kd_ce(lf, tl, y, args)
    ref.backward()
    err = max((ga[k] - p.grad).abs().max().item() / (p.grad.abs().max().item() + 1e-12)
              for k, p in m.named_parameters())
    late = [k for k, p in m.named_parameters() if k.startswith(f"vit.blocks.{n}.")]
    print(f"  n={n}: loss {loss.item():.6f} vs separate {ref.item():.6f}; max rel grad diff {err:.2e}; "
          f"block {n} (after the exit) gets grad from the full pass only: {all(ga[k].abs().sum() > 0 for k in late)}")
    assert abs(loss.item() - ref.item()) < 1e-5 and err < 1e-4


# ------------------------------------------------------------------ evaluation
def _train_ckpt(name, extra):
    out = OUT / name
    common = ["--out", str(out), "--synthetic", "8", "--batch", "4", "--eval-batch", "4", "--epochs", "1",
              "--max-steps", "1", "--device", "cpu", "--no-amp", "--teacher-arch", TI]
    for f in ("log.txt",):
        if (out / f).exists():
            (out / f).unlink()  # The log is opened in append mode. Deleting it keeps one run per file.
    train_main(extra + common)
    return out / "best.pt"


def _crafted(keys, n, seed, good):
    g = np.random.default_rng(seed)
    y = g.integers(0, 45, n)
    out = {}
    for i, k in enumerate(keys):
        L = g.normal(0, 1, (n, 45))
        conf = g.uniform(0, 8, n)
        right = g.random(n) < min(0.95, good + 0.1 * i) * (0.6 + 0.05 * conf)
        p = np.where(right, y, (y + 1 + i) % 45)
        L[np.arange(n), p] += conf + 2 * i
        out[k] = L.astype(np.float16)
    return out, y


def _eval_with(ck, tag, keys, test_seed, targets):
    val = _crafted(keys, 300, 1, 0.8)
    test = _crafted(keys, 300, test_seed, 0.5)
    calls = []

    def fake_run_split(model, a, loader, device, amp, seed):
        calls.append(1)
        return val if len(calls) == 1 else test  # splits run in order val, test

    real = E.run_split
    E.run_split = fake_run_split
    try:
        s = E.main(["--ckpt", str(ck), "--out", str(OUT / f"{tag}_eval"), "--tag", tag, "--synthetic", "3",
                    "--device", "cpu", "--no-amp", "--targets", *map(str, targets)])
    finally:
        E.run_split = real
    return s, OUT / f"{tag}_eval"


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_thresholds_use_val_only_and_curve_matches_sweep():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [("depth", _train_ckpt("check_depth", ["--mode", "depth", "--arch", TI]), [f"exit{n}" for n in EVAL_EXITS]),
             ("wloop", _train_ckpt("check_wloop", ["--mode", "wloop"]), ["pass1", "pass2"])]
    for mode, ck, keys in cases:
        targets = [60, 70, 80]
        s1, d1 = _eval_with(ck, f"{mode}_a", keys, 2, targets)
        s2, d2 = _eval_with(ck, f"{mode}_b", keys, 3, targets)
        sig = lambda s: [(c.get("schedule"), c["target_val_top1"], c["threshold"], c.get("val_top1"),  # noqa: E731
                          c.get("val_mean_rel_macs")) for c in s["chosen"]]
        tests_differ = [c.get("test_top1") for c in s1["chosen"]] != [c.get("test_top1") for c in s2["chosen"]]
        assert sig(s1) == sig(s2), (sig(s1), sig(s2))
        assert tests_differ and any(c["threshold"] not in (None, 0.0, 1.01) for c in s1["chosen"])
        # every chosen row is the cheapest VAL row reaching the target, among sweep rows of its schedule
        sweep, curve = _read(d1 / f"{mode}_a_sweep.csv"), _read(d1 / f"{mode}_a_curve.csv")
        for c in s1["chosen"]:
            if c["threshold"] is None:
                continue
            pool = [r for r in sweep if r.get("schedule") == c.get("schedule") and float(r["val_top1"]) >= c["target_val_top1"]]
            assert float(c["val_mean_rel_macs"]) == min(float(r["val_mean_rel_macs"]) for r in pool)
        # Curve rows equal sweep rows at shared thresholds. Costs are monotone in the threshold.
        n_cmp = 0
        for r in curve:
            match = [q for q in sweep if q.get("schedule") == r.get("schedule") and float(q["threshold"]) == float(r["threshold"])]
            for q in match:
                for col in ("val_top1", "test_top1", "val_mean_rel_macs", "test_mean_rel_macs"):
                    assert float(q[col]) == float(r[col]), (mode, r["threshold"], col)
                n_cmp += 1
        groups = {}
        for r in curve:
            groups.setdefault(r.get("schedule"), []).append(float(r["test_mean_rel_macs"]))
        assert all(all(b >= a for a, b in zip(v, v[1:])) for v in groups.values())
        js = json.loads((d1 / f"{mode}_a_eval.json").read_text(encoding="utf-8"))
        print(f"  {mode}: chosen rows identical when only TEST logits change ({len(s1['chosen'])} rows); "
              f"{n_cmp} curve rows equal their sweep rows; curve thresholds {len(curve) // max(1, len(groups))} "
              f"per schedule; macs_formula has depth-exit text {'Depth exits' in js['macs_formula']}")


def test_wloop_initial_val_logged():
    tiny = OUT / "tiny.pt"
    if not tiny.exists():
        test_tiny_init_round_trip_and_rest_untouched()
    out = OUT / "check_wloop_tiny"
    _train_ckpt("check_wloop_tiny", ["--mode", "wloop", "--narrow-init", "tiny", "--tiny-init", str(tiny)])
    h = json.loads((out / "history.json").read_text(encoding="utf-8"))
    log = (out / "log.txt").read_text(encoding="utf-8")
    iv = h["initial_val"]
    print(f"  initial_val keys {sorted(iv)}, narrow_init {iv['narrow_init']}, EVAL0 in log {'EVAL0' in log}")
    assert iv["narrow_init"] == "tiny" and len(iv["val"]["top1"]) == 2 and "EVAL0" in log
    try:
        train_main(["--mode", "wloop", "--narrow-init", "tiny", "--out", str(OUT / "check_bad"), "--synthetic", "4"])
        raise AssertionError("tiny without --tiny-init must fail")
    except SystemExit:
        pass


def test_one_recipe_for_all_modes():
    keys = ["lr", "min_lr", "batch", "epochs", "warmup_epochs", "weight_decay", "label_smoothing", "kd_weight",
            "kd_temp", "teacher_arch", "amp"]
    base = None
    for mode in ("single", "rloop", "depth", "wloop"):
        a = vars(parser().parse_args(["--mode", mode, "--out", "u"]))
        rec = {k: a[k] for k in keys}
        base = base or rec
        assert rec == base, (mode, rec)
    assert base == {"lr": 5e-5, "min_lr": 1e-6, "batch": 64, "epochs": 10, "warmup_epochs": 1, "weight_decay": 0.05,
                    "label_smoothing": 0.1, "kd_weight": 1.0, "kd_temp": 2.0, "teacher_arch": "vit_base_patch16_224",
                    "amp": True}
    src = (ROOT / "train.py").read_text(encoding="utf-8")
    opt_block = src[src.index("decay, no_decay"):src.index("vgen_seed")]
    assert "args.mode" in opt_block and opt_block.count("args.mode") == 1  # only the depth generator choice
    print(f"  recipe defaults identical for single/rloop/depth/wloop: {base}")


def test_no_user_or_host_names():
    bad = {getpass.getuser(), socket.gethostname()} - {""}
    hits = []
    files = [p for p in ROOT.rglob("*") if p.is_file() and p.name != Path(__file__).name]
    for p in files:
        data = p.read_bytes()
        if any(b.encode() in data or b.encode("utf-16-le") in data for b in bad):
            hits.append(p.relative_to(ROOT).as_posix())
    print(f"  files scanned {len(files)}, hits {len(hits)}")
    assert not hits, hits


if __name__ == "__main__":
    torch.set_num_threads(4)
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as ex:  # noqa
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {ex!r}")
            fails += 1
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
