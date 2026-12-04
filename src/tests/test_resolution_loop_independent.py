"""Second, independently written test set for --mode mrloop. The forward pass, the position-embedding
resampling, the MAC counts, the exit accounting and the threshold choice are re-implemented here. They
are not taken from model_resolution_loop.py, macs.py or evaluate.py. Where mrloop must equal single
mode, single mode is the reference. CPU only, random weights, no downloads.

Run: python -B tests/test_resolution_loop_independent.py
Outputs go to tests/_resolution_loop_independent/ and are overwritten per run.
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
import torch.nn.functional as F  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

import evaluate as E  # noqa: E402
import macs as M  # noqa: E402
import train as TR  # noqa: E402
from model_resolution_loop import MRLoop  # noqa: E402
from model_two_pass import create_vit  # noqa: E402
from train import SyntheticMultiRes, build_student, compute_loss, parser  # noqa: E402

TI = "vit_tiny_patch16_224"
OUT = ROOT / "tests" / "_resolution_loop_independent"
REF_B = 17_563_094_784  # ViT-B/16 at 224, hand value


def _x(b=2, r=224, seed=0):
    return torch.randn(b, 3, r, r, generator=torch.Generator().manual_seed(seed))


def _mr(seed=0):
    torch.manual_seed(seed)
    m = MRLoop(TI, 45).eval()
    with torch.no_grad():  # non-trivial pos embed / norms / head so a wrong path shows
        m.vit.pos_embed.normal_(0, 0.5)
        m.vit.cls_token.normal_(0, 0.5)
        m.vit.head.weight.normal_(0, 0.1)
        m.vit.norm.weight.normal_(1, 0.2)
    return m


def _single_student(m, r):
    a = parser().parse_args(["--mode", "single", "--arch", TI, "--res", str(r), "--out", "u", "--synthetic", "4"])
    s = build_student(a)
    s.load_state_dict({f"vit.{k}": v for k, v in m.vit.state_dict().items()}, strict=True)
    return s, a


def _teacher(seed=7):
    torch.manual_seed(seed)
    t = create_vit(TI, 45, dynamic=False).eval()  # A small teacher is enough. The test checks the call path.
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def manual_vit(v, x):
    """ViT forward written from the ViT paper / timm conventions: conv patch embed, cls token, abs pos
    embed resampled bicubic with antialias from the 14x14 grid to r/16 (cls entry kept), pre-norm blocks,
    final LayerNorm, head on the cls token."""
    d, g = v.embed_dim, x.shape[-1] // 16
    pe = v.patch_embed.proj
    t = F.conv2d(x, pe.weight, pe.bias, stride=16).flatten(2).transpose(1, 2)
    pos = v.pos_embed
    grid = pos[:, 1:].reshape(1, 14, 14, d).permute(0, 3, 1, 2)
    if g != 14:
        grid = F.interpolate(grid, size=(g, g), mode="bicubic", align_corners=False, antialias=True)
    grid = grid.permute(0, 2, 3, 1).reshape(1, g * g, d)
    t = torch.cat([v.cls_token.expand(x.shape[0], -1, -1), t], 1) + torch.cat([pos[:, :1], grid], 1)
    for b in v.blocks:
        a = b.attn
        h = F.layer_norm(t, (d,), b.norm1.weight, b.norm1.bias, b.norm1.eps)
        B, N, _ = h.shape
        nh = a.num_heads
        qkv = F.linear(h, a.qkv.weight, a.qkv.bias).reshape(B, N, 3, nh, d // nh).permute(2, 0, 3, 1, 4)
        q, k, vv = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1) / (d // nh) ** 0.5).softmax(-1)
        o = (att @ vv).transpose(1, 2).reshape(B, N, d)
        t = t + F.linear(o, a.proj.weight, a.proj.bias)
        h = F.layer_norm(t, (d,), b.norm2.weight, b.norm2.bias, b.norm2.eps)
        h = F.linear(F.gelu(F.linear(h, b.mlp.fc1.weight, b.mlp.fc1.bias)), b.mlp.fc2.weight, b.mlp.fc2.bias)
        t = t + h
    t = F.layer_norm(t, (d,), v.norm.weight, v.norm.bias, v.norm.eps)
    return F.linear(t[:, 0], v.head.weight, v.head.bias)


def hand_macs(d, r, ncls=45):
    """Formula: N = (r/16)^2 + 1, per block 12 N d^2 + 2 N^2 d, 12 blocks, patch embed p*768*d, head d*ncls."""
    p = (r // 16) ** 2
    n = p + 1
    return 12 * (12 * n * d * d + 2 * n * n * d) + p * 3 * 16 * 16 * d + d * ncls


def hand_chain(d, chain):
    """Leaving after pass j pays every pass so far in full (each pass has its own head = one exit check)."""
    out, s = [], 0
    for r in chain:
        s += hand_macs(d, r)
        out.append(s)
    return out


def counted_macs(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() // 2


def softmax_np(L):
    L = L.astype(np.float64)
    e = np.exp(L - L.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def my_account(logits_list, y, th, costs):
    """Exit rule written for this test: leave at the first pass j < K-1 with max softmax >= th, else at the last pass."""
    n, K = len(y), len(logits_list)
    pr = [softmax_np(L) for L in logits_list]
    correct, cost, counts = 0, 0.0, [0] * K
    for i in range(n):
        j = next((j for j in range(K - 1) if pr[j][i].max() >= th), K - 1)
        counts[j] += 1
        correct += int(pr[j][i].argmax() == y[i])
        cost += costs[j]
    return 100.0 * correct / n, cost / n, counts


# ------------------------------------------------------------------ model
def test_one_weight_set_one_head():
    m = MRLoop(TI, 45)
    plain = create_vit(TI, 45, dynamic=False)
    names = sorted(k for k, _ in m.named_parameters())
    ref = sorted(f"vit.{k}" for k, _ in plain.named_parameters())
    n_m = sum(p.numel() for p in m.parameters())
    n_ref = sum(p.numel() for p in plain.parameters())
    heads = [k for k, mod in m.named_modules() if isinstance(mod, torch.nn.Linear) and mod.out_features == 45]
    norms = [k for k in names if k.endswith("norm.weight") and "blocks" not in k]
    s, _ = _single_student(m, 224)
    same_keys = sorted(s.state_dict()) == sorted(m.state_dict())
    # both passes send gradient into the same tensors
    m.train()
    l224, llow = m(_x(seed=1), _x(seed=1, r=160))
    g224 = torch.autograd.grad(l224.sum(), list(m.parameters()), retain_graph=True)
    glow = torch.autograd.grad(llow.sum(), list(m.parameters()))
    both = sum(int(a.abs().sum() > 0 and b.abs().sum() > 0) for a, b in zip(g224, glow))
    print(f"  params {n_m:,} (plain timm ViT-Ti/45 {n_ref:,}); heads {heads}; final norms {norms}; "
          f"state_dict keys equal single mode {same_keys}; tensors with grad from both passes {both}/{len(g224)}")
    assert names == ref and n_m == n_ref and heads == ["vit.head"] and norms == ["vit.norm.weight"] and same_keys
    assert both == len(g224)


@torch.no_grad()
def test_forward_and_pos_embed_resampling():
    m = _mr(1)
    plain = create_vit(TI, 45, dynamic=False).eval()
    plain.load_state_dict(m.vit.state_dict(), strict=True)
    x = _x(seed=2)
    rows = []
    e224 = max((m.single(x) - plain(x)).abs().max().item(), (m(x, x[..., :160, :160])[0] - plain(x)).abs().max().item())
    for r in (160, 176, 192, 208, 224):
        xr = x if r == 224 else F.interpolate(x, size=(r, r), mode="bicubic", align_corners=False, antialias=True)
        s, _ = _single_student(m, r)
        s.eval()
        e_single = (m.single(xr) - s.single(xr)).abs().max().item()
        e_manual = (m.single(xr) - manual_vit(m.vit, xr)).abs().max().item()
        # a pos embed NOT resampled (for example truncated to the first g*g entries) must give a different output
        rows.append((r, e_single, e_manual))
    v = m.vit
    g = 10
    trunc = v.pos_embed[:, :g * g + 1]
    t = torch.cat([v.cls_token.expand(2, -1, -1), v.patch_embed(_x(seed=2, r=160)).reshape(2, -1, 192)], 1) + trunc
    for b in v.blocks:
        t = b(t)
    wrong = v.forward_head(v.norm(t))
    diff_wrong = (wrong - m.single(_x(seed=2, r=160))).abs().max().item()
    print(f"  224 pass vs plain timm {e224:.2e}; per r (single-mode err, manual err): "
          f"{[(r, f'{a:.1e}', f'{b:.1e}') for r, a, b in rows]}; truncated pos embed differs by {diff_wrong:.2e}")
    assert e224 < 1e-5 and all(a == 0.0 and b < 1e-4 for _, a, b in rows) and diff_wrong > 1e-2


# ------------------------------------------------------------------ training loss
def test_loss_and_grads_equal_two_single_mode_losses():
    t = _teacher()
    x, y = _x(seed=3), torch.tensor([3, 30])
    for extra in ([], ["--mr-self-kd"]):
        args = parser().parse_args(["--mode", "mrloop", "--arch", TI, "--out", "u", "--synthetic", "4",
                                    "--mr-res", "192", "160", "176", *extra])
        m = _mr(2).train()
        tin = []
        orig_t = t.forward
        t.forward = lambda z: (tin.append(z.detach().clone()), orig_t(z))[1]
        try:
            loss, _ = compute_loss(m, t, x, y, args, torch.Generator().manual_seed(9))
        finally:
            t.forward = orig_t
        # draw written for this test: uniform over the given set (sorted or not, the draw must land in the set)
        r = sorted([192, 160, 176])[int(torch.randint(3, (1,), generator=torch.Generator().manual_seed(9)))]
        tot, lg = 0.0, {}
        for res in (224, r):
            s, a = _single_student(m, res)
            s.train()
            ls, outs = compute_loss(s, t, x, y, a)
            lg[res] = outs[0]
            tot = tot + ls
        if extra:
            T = 2.0
            tot = tot + F.kl_div(F.log_softmax(lg[r] / T, 1), F.softmax(lg[224].detach() / T, 1),
                                 reduction="batchmean") * T * T
        print(f"  {'self-KD' if extra else 'plain  '}: drawn r {r}; teacher inputs {[tuple(z.shape) for z in tin]}, "
              f"equal to the 224 crop {all(torch.equal(z, x) for z in tin)}; mrloop loss {loss.item():.6f} vs "
              f"single-mode 224 + single-mode r{' + self-KD' if extra else ''} {float(tot):.6f}")
        assert len(tin) == 1 and torch.equal(tin[0], x) and abs(loss.item() - float(tot)) < 1e-4


def test_gradients_equal_sum_of_single_mode_gradients():
    t = _teacher()
    x, y = _x(seed=4), torch.tensor([5, 6])
    args = parser().parse_args(["--mode", "mrloop", "--arch", TI, "--out", "u", "--synthetic", "4", "--mr-res", "176"])
    m = _mr(3).train()
    loss, _ = compute_loss(m, t, x, y, args, torch.Generator().manual_seed(0))
    loss.backward()
    ga = {k[4:]: p.grad for k, p in m.named_parameters()}
    gsum = {k: torch.zeros_like(v) for k, v in ga.items()}
    for res in (224, 176):
        s, a = _single_student(m, res)
        s.train()
        ls, _ = compute_loss(s, t, x, y, a)
        ls.backward()
        for k, p in s.named_parameters():
            gsum[k[4:]] += p.grad
    err = max((ga[k] - gsum[k]).abs().max().item() / (gsum[k].abs().max().item() + 1e-12) for k in ga)
    print(f"  max rel diff between mrloop grads and summed single-mode (224 + 176) grads: {err:.2e} over {len(ga)} tensors")
    assert err < 1e-4


def test_resolution_draw_uniform_and_seeded():
    args = parser().parse_args(["--mode", "mrloop", "--arch", TI, "--out", "u", "--mr-res", "192", "160", "176"])
    draw = lambda s, n: [TR.draw_res(args, g) for g in [torch.Generator().manual_seed(s)] for _ in range(n)]  # noqa: E731
    a, b, c = draw(0, 3000), draw(0, 3000), draw(1, 3000)
    counts = [a.count(r) for r in (160, 176, 192)]
    print(f"  3000 draws, counts 160/176/192 {counts}; same seed identical {a == b}; other seed differs {a != c}")
    assert a == b and a != c and set(a) == {160, 176, 192} and all(900 < k < 1100 for k in counts)
    for bad in (["224"], ["150"], ["160", "160"]):
        try:
            TR.main(["--mode", "mrloop", "--arch", TI, "--out", str(OUT / "bad"), "--synthetic", "4", "--mr-res", *bad])
            raise AssertionError(f"--mr-res {bad} accepted")
        except SystemExit:
            pass


# ------------------------------------------------------------------ checkpoint selection
def test_checkpoint_on_val_224_pass():
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "sel"
    if (out / "log.txt").exists():
        (out / "log.txt").unlink()
    # fake VAL results: low-res passes best in epoch 1 and 3, 224 pass best in epoch 2
    sched = [[90.0, 90.0, 50.0], [10.0, 10.0, 60.0], [99.0, 99.0, 55.0]]
    calls, real = [], TR.evaluate

    def fake(student, loader, args, device, amp, gen=None):
        assert loader.dataset is not None
        top = sched[len(calls)]
        calls.append(1)
        return {"n": 4, "correct": [int(v) for v in top], "top1": top}
    TR.evaluate = fake
    try:
        TR.main(["--mode", "mrloop", "--arch", TI, "--mr-res", "160", "192", "--out", str(out), "--synthetic", "8",
                 "--batch", "4", "--eval-batch", "4", "--epochs", "3", "--device", "cpu", "--no-amp",
                 "--teacher-arch", TI])
    finally:
        TR.evaluate = real
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    # the val set used during training must be the VAL split (synthetic: seed + 1), never test
    src = (ROOT / "train.py").read_text(encoding="utf-8")
    print(f"  saved epoch {ck['epoch']} (224-pass val {ck['val']['top1'][-1]}); 'test' appears in train.py: "
          f"{'test' in src.replace('tests', '')}")
    assert ck["epoch"] == 2 and ck["mode"] == "mrloop" and len(calls) == 3
    assert "\"test\"" not in src and "'test'" not in src


# ------------------------------------------------------------------ MACs
@torch.no_grad()
def test_macs_match_flop_counter_and_hand_formula():
    v = create_vit(TI, 45).eval()
    for b in v.blocks:
        b.attn.fused_attn = False
    m = MRLoop(TI, 45).eval()
    m.vit = v
    cnt = {r: counted_macs(lambda: m.single(_x(1, r))) for r in (160, 176, 192, 224)}
    rows = [(f"single r{r}", cnt[r], hand_macs(192, r), M.single(192, r)) for r in cnt]
    for ch in ((160, 224), (176, 224), (192, 224), (160, 192, 224)):
        counted = list(np.cumsum([cnt[r] for r in ch]))
        rows.append((f"chain {ch}", [int(c) for c in counted], hand_chain(192, ch), M.mrloop_chain(192, ch)))
    bad = [r for r in rows if not (r[1] == r[2] == r[3])]
    assert M.REF == REF_B == hand_macs(768, 224)
    rel = {r[0]: [round(c / REF_B, 5) for c in (r[3] if isinstance(r[3], list) else [r[3]])] for r in rows}
    print(f"  {len(rows)} counts: FlopCounterMode == hand formula == macs.py for all: {not bad}; rel MACs {rel}")
    assert not bad, bad


# ------------------------------------------------------------------ evaluation
def _train_ckpt(name, extra):
    out = OUT / name
    if (out / "log.txt").exists():
        (out / "log.txt").unlink()
    TR.main(["--mode", "mrloop", "--arch", TI, "--out", str(out), "--synthetic", "8", "--batch", "4",
             "--eval-batch", "4", "--epochs", "1", "--max-steps", "1", "--device", "cpu", "--no-amp",
             "--teacher-arch", TI, *extra])
    return out / "best.pt"


def test_saved_logits_are_the_named_resolution():
    ck = _train_ckpt("logits", ["--mr-res", "192", "160"])  # unsorted on purpose
    ev = OUT / "logits_eval"
    E.main(["--ckpt", str(ck), "--out", str(ev), "--tag", "t", "--synthetic", "5", "--device", "cpu", "--no-amp",
            "--batch", "2"])
    with torch.no_grad():
        _check_saved_logits(ck, ev)


def _check_saved_logits(ck, ev):
    st = torch.load(ck, map_location="cpu", weights_only=False)
    m = MRLoop(TI, 45)
    m.load_state_dict(st["model"])
    m.eval()
    errs = {}
    for split in ("val", "test"):
        ds = SyntheticMultiRes(5, 123 + len(split), [160, 192, 224])
        for j, r in enumerate((160, 192, 224)):
            x = torch.stack([ds[i][0][j] for i in range(5)])
            assert x.shape[-1] == r
            ref = manual_vit(m.vit, x).numpy()
            got = np.load(ev / "logits" / f"t_r{r}_{split}.npy").astype(np.float32)
            errs[f"{split} r{r}"] = float(np.abs(got - ref).max())
    print(f"  max |saved logits - own forward at the named resolution| {errs}")
    assert all(e < 2e-2 for e in errs.values())  # float16 storage


def _crafted(keys, n, seed, base):
    g = np.random.default_rng(seed)
    y = g.integers(0, 45, n)
    out = {}
    for i, k in enumerate(keys):
        L = g.normal(0, 1, (n, 45))
        conf = g.uniform(0, 7, n)
        right = g.random(n) < (base + 0.08 * i) * (0.55 + 0.06 * conf)
        p = np.where(right, y, (y + 1 + i) % 45)
        L[np.arange(n), p] += conf + i
        out[k] = L.astype(np.float16)
    return out, y


def test_thresholds_and_val_match_from_val_only():
    ck = _train_ckpt("sel_eval", ["--mr-res", "160", "192"])
    keys = ["r160", "r192", "r224"]
    val = _crafted(keys, 400, 1, 0.75)
    res = []
    for test_seed in (2, 3):
        test = _crafted(keys, 400, test_seed, 0.4)
        calls = []

        def fake(model, a, loader, device, amp, seed, val=val, test=test, calls=calls):
            calls.append(1)
            return val if len(calls) == 1 else test
        real = E.run_split
        E.run_split = fake
        try:
            res.append(E.main(["--ckpt", str(ck), "--out", str(OUT / f"sel_eval_{test_seed}"), "--tag", "s",
                               "--synthetic", "3", "--device", "cpu", "--no-amp", "--targets", "60", "70", "80",
                               "--val-match", "65"]))
        finally:
            E.run_split = real
    sig = lambda s: [(c.get("loop"), c["target_val_top1"], c["threshold"], c.get("val_top1"),  # noqa: E731
                      c.get("val_mean_rel_macs"), c.get("note")) for c in s["chosen"]]
    assert sig(res[0]) == sig(res[1])
    assert [c.get("test_top1") for c in res[0]["chosen"]] != [c.get("test_top1") for c in res[1]["chosen"]]
    # brute force over the GRID written for this test, using VAL only and hand MACs
    yv = val[1]
    n_checked, nontrivial = 0, 0
    for c in res[0]["chosen"]:
        ch = [int(r) for r in c["loop"].split("/")]
        costs = hand_chain(192, ch)
        best = None
        for th in E.GRID:
            acc, cm, _ = my_account([val[0][f"r{r}"] for r in ch], yv, th, costs)
            if round(acc, 4) >= c["target_val_top1"] and (best is None or round(cm / REF_B, 5) < best[1]):
                best = (th, round(cm / REF_B, 5), round(acc, 4))
        if best is None:
            assert c["threshold"] is None
        else:
            assert c["threshold"] == best[0] and c["val_mean_rel_macs"] == best[1] and c["val_top1"] == best[2], (c, best)
            nontrivial += int(c["threshold"] not in (0.0, 1.01))
        n_checked += 1
    vm = [c for c in res[0]["chosen"] if "val-match" in str(c.get("note"))]
    print(f"  {n_checked} chosen rows identical across two TEST sets and equal to own VAL-only brute force "
          f"({nontrivial} with an interior threshold); val-match rows {[(c['loop'], c['threshold']) for c in vm]}")
    assert len(vm) == 3 and nontrivial >= 3 and any(c["threshold"] not in (None, 0.0, 1.01) for c in vm)


def test_curve_matches_own_accounting():
    ck = OUT / "sel_eval" / "best.pt"
    if not ck.exists():
        ck = _train_ckpt("sel_eval", ["--mr-res", "160", "192"])
    d = OUT / "sel_eval_2"
    if not (d / "s_curve.csv").exists():
        test_thresholds_and_val_match_from_val_only()
    keys = ["r160", "r192", "r224"]
    val, test = _crafted(keys, 400, 1, 0.75), _crafted(keys, 400, 2, 0.4)
    with open(d / "s_curve.csv", newline="") as f:
        curve = list(csv.DictReader(f))
    ths = sorted({float(r["threshold"]) for r in curve})
    assert ths == [round(0.01 * i, 2) for i in range(101)] + [1.01]
    bad = 0
    for r in curve:
        ch = [int(v) for v in r["loop"].split("/")]
        for split, (lg, y) in (("val", val), ("test", test)):
            acc, cm, counts = my_account([lg[f"r{k}"] for k in ch], y, float(r["threshold"]), hand_chain(192, ch))
            ok = (abs(float(r[f"{split}_top1"]) - acc) < 1e-3 and float(r[f"{split}_mean_rel_macs"]) == round(cm / REF_B, 5)
                  and r[f"{split}_exit_counts"] == "/".join(map(str, counts)))
            bad += int(not ok)
    js = json.loads((d / "s_eval.json").read_text(encoding="utf-8"))
    print(f"  {len(curve)} curve rows ({sorted({r['loop'] for r in curve})}) checked against own accounting, "
          f"{bad} differ; val_match stored {js.get('val_match')}")
    assert js.get("val_match") == 65.0
    assert bad == 0 and len(curve) == 3 * 102


# ------------------------------------------------------------------ recipe and other modes
def test_recipe_and_other_modes():
    keys = ["lr", "min_lr", "batch", "epochs", "warmup_epochs", "weight_decay", "label_smoothing", "kd_weight",
            "kd_temp", "teacher_arch", "amp", "seed", "eval_batch", "init", "teacher"]
    a_s = vars(parser().parse_args(["--mode", "single", "--out", "u"]))
    a_m = vars(parser().parse_args(["--mode", "mrloop", "--out", "u"]))
    assert {k: a_s[k] for k in keys} == {k: a_m[k] for k in keys}
    # same optimiser groups as single mode (same rule, same tensors)
    m = MRLoop(TI, 45)
    s, _ = _single_student(m, 224)

    def groups(mod):
        dec, nod = [], []
        for k, p in mod.named_parameters():
            (dec if p.ndim >= 2 and not k.endswith(("cls_token", "pos_embed", "reg_token")) else nod).append(k)
        return dec, nod
    assert groups(m) == groups(s)
    # mr flags are ignored by single mode: loss identical with and without them
    t = _teacher()
    x, y = _x(seed=5), torch.tensor([1, 2])
    torch.manual_seed(0)
    st = build_student(parser().parse_args(["--mode", "single", "--arch", TI, "--res", "176", "--out", "u"])).train()
    l0, _ = compute_loss(st, t, x, y, parser().parse_args(["--mode", "single", "--arch", TI, "--res", "176", "--out", "u"]))
    l1, _ = compute_loss(st, t, x, y, parser().parse_args(["--mode", "single", "--arch", TI, "--res", "176", "--out", "u",
                                                           "--mr-self-kd", "--mr-res", "160"]))
    assert l0.item() == l1.item()
    for mode, exp in (("single", [224]), ("rloop", [112, 224]), ("depth", [224]), ("wloop", [224])):
        assert TR.eval_res(parser().parse_args(["--mode", mode, "--out", "u"])) == exp
    print(f"  recipe defaults equal single mode; optimiser groups equal ({len(groups(m)[0])} decay / "
          f"{len(groups(m)[1])} no decay); mr flags do not change single-mode loss; eval_res of the other modes is unchanged")


def test_no_user_or_host_names():
    bad = {getpass.getuser(), socket.gethostname()} - {""}
    hits, files = [], [p for p in ROOT.rglob("*") if p.is_file() and p.name != Path(__file__).name]
    for p in files:
        data = p.read_bytes()
        if any(b.encode() in data or b.encode("utf-16-le") in data for b in bad):
            hits.append(p.relative_to(ROOT).as_posix())
    print(f"  files scanned {len(files)} (README included), hits {len(hits)}")
    assert not hits, hits


if __name__ == "__main__":
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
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
