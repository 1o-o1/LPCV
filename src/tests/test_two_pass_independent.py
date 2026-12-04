"""Second, independently written test set for the two-pass model: attention map, token selection, loss
scaling, threshold choice and gradient paths. CPU only, random weights.

Run: python -B tests/test_two_pass_independent.py
Outputs go to tests/_two_pass_independent/ and are overwritten per run.
"""
import getpass
import importlib.util
import math
import socket
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import evaluate as E  # noqa: E402
import macs as M  # noqa: E402
import model_two_pass as MR  # noqa: E402
from model_two_pass import RLoop, create_vit, n_kept  # noqa: E402
from train import compute_loss, kd_ce, parser, resize  # noqa: E402

ARCH = "vit_small_patch16_224"
OUT_DIR = ROOT / "tests" / "_two_pass_independent"
# Optional second implementation of the MAC formula. The file reference/cascade.py is not included in
# this repository, so test_macs_independent is skipped.
CASCADE = ROOT.parent / "reference" / "cascade.py"


def _model(**kw):
    torch.manual_seed(0)
    return RLoop(ARCH, 45, **kw).eval()


def _x(b=2, r=224, seed=0):
    return torch.randn(b, 3, r, r, generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def test_cls_attention_matches_independent_computation():
    """imp must equal softmax(q_cls k^T * scale) of the LAST block, mean over heads, cls column dropped."""
    m = _model(keep=0.5, carry="none")
    x1 = _x(2, 112)
    cap = {}
    last = m.vit.blocks[-1]
    h = last.attn.qkv.register_forward_hook(lambda mod, i, o: cap.__setitem__("qkv", o))
    _, imp, _ = m.pass1(x1)
    h.remove()
    qkv = cap["qkv"]
    B, N, C3 = qkv.shape
    nh = last.attn.num_heads
    qkv = qkv.reshape(B, N, 3, nh, C3 // 3 // nh).permute(2, 0, 3, 1, 4)
    q, k = last.attn.q_norm(qkv[0]), last.attn.k_norm(qkv[1])
    att = ((q[:, :, :1] * last.attn.scale) @ k.transpose(-2, -1)).softmax(-1)
    ref = att.mean(1)[:, 0, 1:]
    err = (imp - ref).abs().max().item()
    # the captured qkv must come from the last block's call in pass 1 (12 calls total, hook only on last)
    print(f"  max |imp - independent last-block cls attention| = {err:.2e}; row sums {imp.sum(1).tolist()}")
    assert imp.shape == (2, 49) and err < 1e-6
    assert torch.all(imp.sum(1) < 1.0)  # cls->cls mass removed


@torch.no_grad()
def test_orientation_of_grids_and_upsampling():
    """Patch token i is at (row i//g, col i%g) in both grids. A 7x7 peak selects the matching 2x2 block."""
    m = _model(keep=0.5, carry="none")
    for r in (112, 224):
        g = r // 16
        x = torch.zeros(1, 3, r, r)
        base = m.vit.patch_embed(x).reshape(1, g * g, -1)
        rr, cc = 1, g - 2  # off-diagonal, so a transposition would be caught
        x[:, :, rr * 16:(rr + 1) * 16, cc * 16:(cc + 1) * 16] = 1.0
        diff = (m.vit.patch_embed(x).reshape(1, g * g, -1) - base).abs().sum(-1)[0]
        changed = torch.nonzero(diff > 1e-6).flatten().tolist()
        assert changed == [rr * g + cc], (r, changed)
    m2 = _model(keep=4 / 196, carry="none")  # keep exactly 4 tokens
    assert n_kept(224, 4 / 196) == 4
    imp = torch.zeros(1, 49)
    r7, c7 = 1, 5
    imp[0, r7 * 7 + c7] = 1.0
    idx = m2.select_idx(imp)[0].tolist()
    exp = sorted([(2 * r7 + a) * 14 + (2 * c7 + b) for a in (0, 1) for b in (0, 1)])
    print(f"  peak at 7x7 ({r7},{c7}) -> kept 14x14 tokens {idx}, expected {exp}")
    assert idx == exp


def test_random_selection_is_seeded():
    m = _model(keep=0.5, carry="none", select="random")
    imp = torch.rand(3, 49)
    a = m.select_idx(imp, torch.Generator().manual_seed(5))
    b = m.select_idx(imp, torch.Generator().manual_seed(5))
    c = m.select_idx(imp, torch.Generator().manual_seed(6))
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert a.shape == (3, 98) and all(len(set(r.tolist())) == 98 for r in a)
    # independent of the attention map (random control)
    d = m.select_idx(torch.rand(3, 49), torch.Generator().manual_seed(5))
    assert torch.equal(a, d)
    # whole training loss reproducible with the same seed
    args = parser().parse_args(["--mode", "rloop", "--out", "unused", "--synthetic", "4", "--select", "random"])
    t = create_vit("vit_tiny_patch16_224", 45, dynamic=False).eval()
    x, y = _x(2), torch.tensor([1, 2])
    mt = _model(keep=0.5, carry="cls+patch", select="random").train()
    l1, _ = compute_loss(mt, t, x, y, args, torch.Generator().manual_seed(0))
    l2, _ = compute_loss(mt, t, x, y, args, torch.Generator().manual_seed(0))
    l3, _ = compute_loss(mt, t, x, y, args, torch.Generator().manual_seed(1))
    print(f"  loss seed0 {l1.item():.6f} / {l2.item():.6f}, seed1 {l3.item():.6f}")
    assert l1.item() == l2.item() and l1.item() != l3.item()


def test_ce_kd_scaling():
    torch.manual_seed(3)
    s, t = torch.randn(5, 45) * 3, torch.randn(5, 45) * 3
    y = torch.randint(45, (5,))
    args = parser().parse_args(["--mode", "single", "--out", "unused", "--synthetic", "4"])
    got = kd_ce(s, t, y, args).item()
    eps, T = 0.1, 2.0
    logp = s.log_softmax(1)
    ce = ((1 - eps) * -logp[torch.arange(5), y] + eps * -logp.mean(1)).mean()
    pt = (t / T).softmax(1)
    kl = (pt * (pt.log() - (s / T).log_softmax(1))).sum(1).mean() * T * T
    ref = (ce + 1.0 * kl).item()
    print(f"  kd_ce {got:.6f}, manual CE(ls 0.1) + T^2 KL(T=2) {ref:.6f}")
    assert abs(got - ref) < 1e-5


def test_macs_independent():
    if not CASCADE.exists():  # the reference implementation is not included
        print(f"  skipped: {CASCADE.relative_to(ROOT.parent)} not found")
        return
    spec =importlib.util.spec_from_file_location("cascade_ref", CASCADE)
    cas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cas)
    assert M.REF == cas.REF == 17_563_094_784
    for r in (112, 160, 224):
        assert M.single(384, r) == cas.macs("vit_s", r)
    assert M.single(192, 224) == cas.macs("vit_ti", 224)
    d = 384
    for keep in (0.5, 0.7):
        k = int(round(keep * 196))
        for carry, extra in (("none", 0), ("cls", d * d), ("cls+patch", d * d + k * d * d)):
            r = M.rloop(d, 112, 224, keep, carry)
            hand_p1 = 12 * (12 * 50 * d * d + 2 * 50 * 50 * d) + 49 * 768 * d + d * 45
            hand_p2 = 12 * (12 * (k + 1) * d * d + 2 * (k + 1) ** 2 * d) + 196 * 768 * d + d * 45 + extra
            assert r["kept"] == k and r["pass1"] == hand_p1 == cas.macs("vit_s", 112)
            assert r["pass2_only"] == hand_p2 == cas.macs_n("vit_s", 224, k + 1) + extra
            assert r["pass2_cum"] == hand_p1 + hand_p2
            print(f"  keep {keep} carry {carry}: pass1 {r['pass1'] / M.REF:.4f}, cum {r['pass2_cum'] / M.REF:.4f}")
    # the model runs kept+1 tokens in pass 2 and carry Linears of the counted size
    m = _model(keep=0.7, carry="cls+patch")
    cap = []
    h = m.vit.blocks[0].register_forward_hook(lambda mod, i, o: cap.append(o.shape[1]))
    with torch.no_grad():
        m(_x(1, 112), _x(1, 224))
    h.remove()
    assert cap == [50, 138]
    assert m.carry_cls.weight.shape == m.carry_patch.weight.shape == (d, d)


def test_threshold_chosen_on_val_only():
    """Patch run_split with crafted logits. The chosen threshold must depend on VAL only."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targs = parser().parse_args(["--mode", "rloop", "--arch", "vit_tiny_patch16_224", "--out", "unused",
                                 "--synthetic", "4", "--keep", "0.5", "--carry", "cls+patch"])
    ck = OUT_DIR / "tiny.pt"
    torch.manual_seed(0)
    model = RLoop(targs.arch, 45, targs.keep, targs.select, targs.carry)
    torch.save({"model": model.state_dict(), "args": vars(targs), "epoch": 1}, ck)
    rng = np.random.default_rng(0)
    n = 400

    def make(seed):
        g = np.random.default_rng(seed)
        y = g.integers(0, 45, n)
        conf_scale = g.uniform(0, 8, n)
        l1 = g.normal(0, 1, (n, 45)); l2 = g.normal(0, 1, (n, 45))
        right1 = g.random(n) < 0.3 + 0.08 * conf_scale  # confident pass 1 more often right
        p1 = np.where(right1, y, (y + 1) % 45)
        l1[np.arange(n), p1] += conf_scale
        p2 = np.where(g.random(n) < 0.9, y, (y + 2) % 45)
        l2[np.arange(n), p2] += 6
        return {"pass1": l1.astype(np.float16), "pass2": l2.astype(np.float16)}, y

    val = make(1)
    state = {"test": make(2)}

    def fake_run_split(model, a, loader, device, amp, seed):
        split = "val" if len(loader.dataset) == 3 else "test"
        return val if split == "val" else state["test"]

    class DS:
        def __init__(self, nn_, seed, res):
            self.n = 3 if seed == 123 + 3 else 4

        def __len__(self):
            return self.n

    orig_rs, orig_ds = E.run_split, E.SyntheticMultiRes
    E.run_split, E.SyntheticMultiRes = fake_run_split, DS
    try:
        argv = ["--ckpt", str(ck), "--out", str(OUT_DIR / "eval"), "--tag", "check", "--synthetic", "3",
                "--device", "cpu", "--no-amp", "--targets", "60", "75", "85"]
        s1 = E.main(argv)
        state["test"] = make(99)
        s2 = E.main(argv)
    finally:
        E.run_split, E.SyntheticMultiRes = orig_rs, orig_ds
    # independent expected choice on VAL
    c1, c2 = M.rloop(192, 112, 224, 0.5, "cls+patch")["pass1"], M.rloop(192, 112, 224, 0.5, "cls+patch")["pass2_cum"]
    L1 = val[0]["pass1"].astype(np.float32); L2 = val[0]["pass2"].astype(np.float32)
    pr1 = np.exp(L1 - L1.max(1, keepdims=True)); pr1 /= pr1.sum(1, keepdims=True)
    conf, a1, a2 = pr1.max(1), L1.argmax(1), L2.argmax(1)
    for t, ch1, ch2 in zip([60, 75, 85], s1["chosen"], s2["chosen"]):
        best = None
        for th in E.GRID:
            ex = conf >= th
            acc = round(100.0 * (np.where(ex, a1, a2) == val[1]).mean(), 4)
            cost = round(float(np.where(ex, c1, c2).mean()) / M.REF, 5)
            if acc >= t and (best is None or (cost, -acc) < (best[1], -best[2])):
                best = (th, cost, acc)
        print(f"  target {t}: chosen th {ch1['threshold']} (test swap -> {ch2['threshold']}), expected {best[0]}; "
              f"test top1 {ch1['test_top1']} vs {ch2['test_top1']}; exit1 {ch1['test_exit1']}/{ch1['test_n']}")
        assert ch1["threshold"] == ch2["threshold"] == best[0]
        assert ch1["val_top1"] == ch2["val_top1"] == best[2]
        assert ch1["test_exit1"] + ch1["test_exit2"] == ch1["test_n"] == n
    assert any(a["test_top1"] != b["test_top1"] for a, b in zip(s1["chosen"], s2["chosen"]))


def test_teacher_and_student_inputs():
    args = parser().parse_args(["--mode", "rloop", "--out", "unused", "--synthetic", "4"])
    seen = {}

    class T(torch.nn.Module):
        def forward(self, x):
            seen["t"] = x
            return torch.zeros(x.shape[0], 45)

    m = _model(keep=0.5, carry="none").train()
    orig = m.forward

    def fwd(x1, x2, generator=None):
        seen["s1"], seen["s2"] = x1, x2
        return orig(x1, x2, generator)
    m.forward = fwd
    x = _x(2)
    compute_loss(m, T(), x, torch.tensor([0, 1]), args)
    assert seen["t"] is x and seen["s2"].shape[-1] == 224 and torch.equal(seen["s2"], x)
    ref112 = F.interpolate(x, size=(112, 112), mode="bicubic", align_corners=False, antialias=True)
    assert torch.equal(seen["s1"], ref112)
    for res in (112, 160, 224):
        a = parser().parse_args(["--mode", "single", "--res", str(res), "--out", "u", "--synthetic", "4"])
        s = _model(keep=1.0, carry="none")
        s.single = lambda z: (seen.__setitem__("single", z), torch.zeros(z.shape[0], 45))[1]
        compute_loss(s, T(), x, torch.tensor([0, 1]), a)
        assert seen["t"].shape[-1] == 224 and seen["single"].shape[-1] == res
    print("  teacher gets the 224 augmented tensor; pass 1 gets its 112 resize; single baselines get --res")


def test_selection_detached_carry_keeps_gradient():
    x1 = _x(2, 112).requires_grad_(True)
    x2 = _x(2, 224, seed=1)
    m = _model(keep=0.5, carry="none").train()
    _, l2 = m(x1, x2)
    l2.sum().backward()
    g_none = 0.0 if x1.grad is None else x1.grad.abs().sum().item()  # None: no path from x1 at all
    x1.grad = None
    m = _model(keep=0.5, carry="cls+patch").train()
    with torch.no_grad():
        m.carry_cls.weight.normal_(0, 0.02); m.carry_patch.weight.normal_(0, 0.02)
    _, l2 = m(x1, x2)
    l2.sum().backward()
    g_carry = x1.grad.abs().sum().item()
    _, imp, feats = m.pass1(x1)
    print(f"  d logits2/d x1: carry none {g_none:.3e}, carry cls+patch {g_carry:.3e}; imp.requires_grad "
          f"{imp.requires_grad}, feats1.requires_grad {feats.requires_grad}")
    assert g_none == 0.0 and g_carry > 0 and not imp.requires_grad and feats.requires_grad


def test_mixed_precision_paths_run():
    """CPU bf16 autocast runs the same mixed-dtype adds, gathers and casts as CUDA fp16."""
    args = parser().parse_args(["--mode", "rloop", "--out", "unused", "--synthetic", "4", "--select", "attn"])
    m = _model(keep=0.7, carry="cls+patch").train()
    with torch.no_grad():
        m.carry_cls.weight.normal_(0, 0.02); m.carry_patch.weight.normal_(0, 0.02)
    t = create_vit("vit_tiny_patch16_224", 45, dynamic=False).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, outs = compute_loss(m, t, _x(2), torch.tensor([1, 2]), args)
    loss.backward()
    print(f"  bf16 autocast: loss dtype {loss.dtype}, logits dtypes {[o.dtype for o in outs]}, finite {bool(torch.isfinite(loss))}")
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    assert m.carry_patch.weight.grad is not None and torch.isfinite(m.carry_patch.weight.grad).all()


@torch.no_grad()
def test_older_timm_attention_without_new_attributes():
    """Simulate a timm release whose Attention has no attn_dim / norm / gate attributes."""
    m = _model(keep=0.5, carry="none")
    x1 = _x(2, 112)
    ref_l, ref_imp, _ = m.pass1(x1)
    a = m.vit.blocks[-1].attn
    saved = {k: a._modules.pop(k) for k in ("norm", "gate") if k in a._modules}
    saved_attr = {k: a.__dict__.pop(k) for k in ("attn_dim",) if k in a.__dict__}
    try:
        l, imp, _ = m.pass1(x1)
    finally:
        a._modules.update(saved); a.__dict__.update(saved_attr)
    err = max((l - ref_l).abs().max().item(), (imp - ref_imp).abs().max().item())
    print(f"  removed {sorted(saved) + sorted(saved_attr)}: max diff {err:.2e}")
    assert err == 0.0


def test_no_user_or_host_names_in_files():
    bad = {getpass.getuser(), socket.gethostname()} - {""}
    hits = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.name != Path(__file__).name:
            data = p.read_bytes()
            for b in bad:
                if b.encode() in data or b.encode("utf-16-le") in data:
                    hits.append(p.relative_to(ROOT).as_posix())
    print(f"  files scanned under src: {sum(1 for p in ROOT.rglob('*') if p.is_file())}, hits {len(hits)}")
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
