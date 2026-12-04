"""CPU tests of the two-pass model, its MAC counts, exit accounting and dry runs. Random weights, no
downloads.

Run: python -B tests/test_two_pass.py
pytest can also collect this file. Dry-run outputs go to tests/_dryrun/ and are overwritten per run.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import macs as M  # noqa: E402
from evaluate import exit_accounting, main as eval_main  # noqa: E402
from model_two_pass import RLoop, create_vit, n_kept  # noqa: E402
from train import compute_loss, main as train_main, parser  # noqa: E402

ARCH = "vit_small_patch16_224"
TOL = 1e-5
DRY = ROOT / "tests" / "_dryrun"


def _inputs(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, 3, 112, 112, generator=g), torch.randn(b, 3, 224, 224, generator=g)


def _model(**kw):
    torch.manual_seed(0)
    return RLoop(ARCH, 45, **kw).eval()


def _plain(m, dynamic):
    p = create_vit(ARCH, 45, dynamic=dynamic)
    p.load_state_dict(m.vit.state_dict(), strict=True)
    return p.eval()


@torch.no_grad()
def test_pass2_equals_plain_224():
    m = _model(keep=1.0, carry="none")
    x1, x2 = _inputs()
    _, l2 = m(x1, x2)
    ref = _plain(m, dynamic=False)(x2)
    err = (l2 - ref).abs().max().item()
    print(f"  max |pass2 - timm@224| = {err:.2e}")
    assert err < TOL


@torch.no_grad()
def test_pass1_equals_plain_112():
    m = _model(keep=0.5, carry="none")
    x1, x2 = _inputs()
    l1, imp, _ = m.pass1(x1)
    ref = _plain(m, dynamic=True)(x1)
    err = (l1 - ref).abs().max().item()
    print(f"  max |pass1 - timm@112 (resampled pos-embed)| = {err:.2e}; attention map shape {tuple(imp.shape)}")
    assert err < TOL and imp.shape == (2, 49)


@torch.no_grad()
def test_zero_carry_is_identity_at_init():
    x1, x2 = _inputs()
    base = _model(keep=0.5, carry="none")
    for carry in ("cls", "cls+patch"):
        m = _model(keep=0.5, carry=carry)
        m.vit.load_state_dict(base.vit.state_dict())
        _, a = base(x1, x2)
        _, b = m(x1, x2)
        err = (a - b).abs().max().item()
        print(f"  carry {carry}: max |logits2 - no-carry logits2| = {err:.2e}")
        assert err == 0.0


@torch.no_grad()
def test_kept_tokens_have_correct_pos_embed():
    m = _model(keep=0.5, carry="none")
    _, x2 = _inputs()
    k = n_kept(224, 0.5)
    g = torch.Generator().manual_seed(1)
    idx = torch.stack([torch.randperm(196, generator=g)[:k].sort().values for _ in range(2)])
    seq = m.pass2_tokens(x2, idx)
    v = m.vit
    patches = v.patch_embed.proj(x2).flatten(2).transpose(1, 2)  # B,196,d, independent of _pos_embed
    exp_pt = torch.gather(patches, 1, idx[..., None].expand(-1, -1, patches.shape[-1])) + v.pos_embed[0, 1:][idx]
    exp_cls = (v.cls_token + v.pos_embed[:, :1]).expand(2, -1, -1)
    e1 = (seq[:, 1:] - exp_pt).abs().max().item()
    e0 = (seq[:, :1] - exp_cls).abs().max().item()
    print(f"  kept {k} tokens: max patch err {e1:.2e}, cls err {e0:.2e}")
    assert seq.shape[1] == k + 1 and e1 < TOL and e0 < TOL


def test_macs():
    b, s = M.REF, M.single(384, 224)
    print(f"  ViT-B/224 {b:,}  ViT-S/224 {s:,}")
    assert b == 17_563_094_784
    assert abs(s - 4.5985e9) / 4.5985e9 < 1e-3
    r = M.rloop(384, 112, 224, 0.5, "cls+patch")
    assert r["pass2_cum"] == r["pass1"] + r["pass2_only"]
    assert M.rloop(384, keep=0.5, carry="cls+patch")["pass2_only"] - M.rloop(384, keep=0.5, carry="none")[
        "pass2_only"] == 384 * 384 * (1 + 98)


def test_exit_accounting():
    rng = np.random.default_rng(0)
    n = 37
    conf = rng.random(n); p1 = rng.integers(0, 45, n); p2 = rng.integers(0, 45, n)
    pred, n1, n2, cm = exit_accounting(conf, p1, p2, 0.0, 1.0, 3.0)
    assert (n1, n2) == (n, 0) and (pred == p1).all() and cm == 1.0
    pred, n1, n2, cm = exit_accounting(conf, p1, p2, 1.01, 1.0, 3.0)
    assert (n1, n2) == (0, n) and (pred == p2).all() and cm == 3.0
    pred, n1, n2, cm = exit_accounting(conf, p1, p2, 0.5, 1.0, 3.0)
    assert n1 + n2 == n
    print(f"  th 0 -> {n}/0, th 1.01 -> 0/{n}, th 0.5 -> {n1}/{n2}")


def test_gradients():
    args = parser().parse_args(["--mode", "rloop", "--out", "unused", "--synthetic", "4", "--carry", "cls+patch"])
    torch.manual_seed(0)
    m = RLoop(ARCH, 45, 0.5, "attn", "cls+patch").train()
    t = create_vit("vit_tiny_patch16_224", 45, dynamic=False).eval()
    for q in t.parameters():
        q.requires_grad_(False)
    _, x2 = _inputs()
    loss, _ = compute_loss(m, t, x2, torch.tensor([3, 7]), args)
    loss.backward()
    gc, gp = m.carry_cls.weight.grad, m.carry_patch.weight.grad
    gc_n, gp_n = gc.abs().sum().item(), gp.abs().sum().item()
    print(f"  |grad carry_cls.W| = {gc_n:.3e}, |grad carry_patch.W| = {gp_n:.3e}")
    assert gc_n > 0 and gp_n > 0
    assert all(q.grad is None for q in t.parameters())


def _dry(name, extra):
    out = DRY / name
    common = ["--out", str(out), "--synthetic", "8", "--batch", "4", "--eval-batch", "4", "--epochs", "1",
              "--max-steps", "2", "--device", "cpu", "--no-amp", "--teacher-arch", "vit_tiny_patch16_224"]
    r = train_main(extra + common)
    assert r["steps"] == 2 and (out / "best.pt").exists()
    s = eval_main(["--ckpt", str(out / "best.pt"), "--out", str(out / "eval"), "--tag", name,
                   "--synthetic", "6", "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0", "95.5"])
    assert s["per_pass"]["pass1"]["val"]["n"] == 6
    assert s["chosen"][0]["threshold"] is not None or s["mode"] == "single"  # target 0 is always reached
    print(f"  dry run {name}: 2 steps, eval rows {len(s['chosen'])}")


def test_dry_runs():
    _dry("rloop_attn_clspatch", ["--mode", "rloop", "--keep", "0.5", "--select", "attn", "--carry", "cls+patch"])
    _dry("rloop_random_none", ["--mode", "rloop", "--keep", "0.7", "--select", "random", "--carry", "none"])
    _dry("rloop_attn_cls", ["--mode", "rloop", "--keep", "0.7", "--select", "attn", "--carry", "cls"])
    _dry("single_s112", ["--mode", "single", "--res", "112"])
    _dry("single_ti224", ["--mode", "single", "--res", "224", "--arch", "vit_tiny_patch16_224"])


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
