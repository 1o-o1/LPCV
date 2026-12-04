"""Second, independently written test set for the merge and timm-single models, export_onnx.py and
bench_latency.py. The reference merge, forward pass and MAC counters are written here. They are only
compared with model_merge_and_timm.py and macs.py. CPU only, random weights, no downloads.

Run: python -B tests/test_merge_and_timm_independent.py
Outputs go to tests/_merge_and_timm_independent/ and are overwritten per run.
"""
import getpass
import json
import math
import os
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

import bench_latency as BL  # noqa: E402
import evaluate as ER  # noqa: E402
import export_onnx as EX  # noqa: E402
import macs as M  # noqa: E402
import train as TR  # noqa: E402
import model_merge_and_timm as merge_timm  # noqa: E402

TI, S = "vit_tiny_patch16_224", "vit_small_patch16_224"
OUT = ROOT / "tests" / "_merge_and_timm_independent"
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ------------------------------------------------------------------ independent references
def ref_merge(x, size, keys, r):
    """Per-sample loop version of the merge rule in the model_merge_and_timm.py docstring. x (B, N, C), cls at 0."""
    B, N, C = x.shape
    P = N - 1
    r = min(r, P // 2)
    xs, ss = [], []
    for b in range(B):
        ia = list(range(1, N, 2))       # patch positions 0, 2, 4, ... (A)
        ib = list(range(2, N, 2))       # patch positions 1, 3, 5, ... (B)
        kk = keys[b].double()
        kk = kk / kk.norm(dim=-1, keepdim=True)
        best = []
        for a in ia:
            sims = [float(kk[a] @ kk[j]) for j in ib]
            jb = max(range(len(ib)), key=lambda t: sims[t])
            best.append((sims[jb], a, ib[jb]))
        ranked = sorted(best, key=lambda t: -t[0])
        merged = ranked[:r]
        gone = {a for _, a, _ in merged}
        acc = {j: (x[b, j].double() * size[b, j].double(), size[b, j].double()) for j in ib}
        for _, a, j in merged:
            assert a != j and a != 0 and j != 0
            w, s = acc[j]
            acc[j] = (w + x[b, a].double() * size[b, a].double(), s + size[b, a].double())
        rows, sz = [x[b, 0].double()], [size[b, 0].double()]
        for a in ia:
            if a not in gone:
                rows.append(x[b, a].double()); sz.append(size[b, a].double())
        for j in ib:
            w, s = acc[j]
            rows.append(w / s); sz.append(s)
        xs.append(torch.stack(rows)); ss.append(torch.stack(sz))
    return torch.stack(xs).to(x.dtype), torch.stack(ss).float()


def ref_forward(vit, x, r, start, depth=None):
    """Hand-written forward of a timm ViT with the merge schedule and the log(size) attention bias."""
    t = vit.norm_pre(vit._pos_embed(vit.patch_embed(x)))
    size = torch.ones(t.shape[:2])
    for i, blk in enumerate(vit.blocks[:depth]):
        a = blk.attn
        h = blk.norm1(t)
        Bn, N, C = h.shape
        H = a.num_heads
        qkv = h @ a.qkv.weight.t() + a.qkv.bias
        q, k, v = qkv.split(C, -1)
        sp = lambda z: z.view(Bn, N, H, C // H).transpose(1, 2)  # noqa: E731
        att = (sp(q) @ sp(k).transpose(-1, -2)) / math.sqrt(C // H) + size.log()[:, None, None, :]
        o = (att.softmax(-1) @ sp(v)).transpose(1, 2).reshape(Bn, N, C)
        t = t + (o @ a.proj.weight.t() + a.proj.bias)
        if r > 0 and i >= start:
            t, size = ref_merge(t, size, k, r)
        t = t + blk.mlp(blk.norm2(t))
    t = vit.norm(t)
    return vit.head(t[:, 0]), size


def hand_macs_merge(d, res, r, start, depth=12, k=45):
    p = (res // 16) ** 2
    n, tot = p + 1, 3 * 16 * 16 * p * d + d * k
    for i in range(depth):
        tot += 4 * n * d * d + 2 * n * n * d
        if r > 0 and i >= start:
            P = n - 1
            m = min(r, P // 2)
            tot += math.ceil(P / 2) * (P // 2) * d
            n -= m
        tot += 2 * 4 * d * d * n
    return tot


def hook_macs(model, res):
    """Conv2d and Linear MACs from forward hooks (no matmul ops inside attention)."""
    tot = [0]

    def conv(m, i, o):
        tot[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin(m, i, o):
        tot[0] += o.numel() * m.in_features

    hs = [m.register_forward_hook(conv) for m in model.modules() if isinstance(m, nn.Conv2d)]
    hs += [m.register_forward_hook(lin) for m in model.modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        model.eval()(torch.zeros(1, 3, res, res))
    for h in hs:
        h.remove()
    return tot[0]


def dry_train(mode, arch, name, extra=()):
    out = OUT / name
    argv = ["--mode", mode, "--arch", arch, "--out", str(out), "--synthetic", "4", "--batch", "2",
            "--eval-batch", "2", "--epochs", "1", "--max-steps", "1", "--device", "cpu", "--workers", "0",
            "--teacher-arch", TI] + list(extra)
    TR.main(argv)
    return out


def args_from_log(out):
    for line in (out / "log.txt").read_text(encoding="utf-8").splitlines()[::-1]:
        if line.startswith("ARGS "):
            return json.loads(line[5:])
    raise AssertionError("no ARGS line")


# ------------------------------------------------------------------ tests
@torch.no_grad()
def test_merge_matches_reference_and_structure():
    g = torch.Generator().manual_seed(3)
    for N, r in ((197, 8), (170, 12), (11, 50), (10, 3), (197, 98)):
        x = torch.randn(3, N, 16, generator=g)
        size = torch.randint(1, 5, (3, N), generator=g).float()
        size[:, 0] = 1
        keys = torch.randn(3, N, 24, generator=g)
        xo, so = merge_timm.bipartite_merge(x, size, keys, r)
        xr, sr = ref_merge(x, size, keys, r)
        err = (xo - xr).abs().max().item()
        assert xo.shape == xr.shape and err < 1e-5 and torch.equal(so, sr), (N, r, err)
        assert torch.equal(xo[:, 0], x[:, 0]) and torch.equal(so[:, 0], size[:, 0])
        assert torch.allclose(so.sum(1), size.sum(1))
    # identity features: every output token must be the size-weighted mean of a set of originals,
    # the sets partition the patches, cls is its own set, and two steps compose correctly
    N = 197
    x = torch.eye(N)[None].repeat(2, 1, 1)
    size = torch.ones(2, N)
    keys = torch.randn(2, N, 32, generator=g)
    x1, s1 = merge_timm.bipartite_merge(x, size, keys, 16)
    keys2 = torch.randn(2, x1.shape[1], 32, generator=g)
    x2, s2 = merge_timm.bipartite_merge(x1, s1, keys2, 16)
    for b in range(2):
        supp = x2[b] > 0
        assert torch.equal(supp.sum(0), torch.ones(N, dtype=torch.long)), "patches not partitioned"
        assert supp[0, 0] and supp[0].sum() == 1 and supp[1:, 0].sum() == 0, "cls merged"
        assert torch.equal(supp.sum(1).float(), s2[b]), "size != number of originals"
        assert torch.allclose(x2[b][supp], (1.0 / s2[b])[:, None].expand(-1, N)[supp], atol=1e-6), "not a uniform mean"
    print(f"  reference loop matches on 5 shapes (odd and even patch counts, caps); 2-step partition "
          f"{tuple(x2.shape)} with sizes summing to {int(s2[0].sum())}")


@torch.no_grad()
def test_many_into_one_weighted_mean():
    # keys: B token at patch position 1 is the best partner for A tokens 0, 2, 4 (distinct strengths)
    N, C = 9, 2                                    # cls + 8 patches: A = pos 0,2,4,6  B = pos 1,3,5,7
    keys = torch.zeros(1, N, 4)
    keys[0, :, 3] = 0.01 * torch.arange(N)         # break ties
    keys[0, 2, 0] = 1.0                            # B pos 1
    for pos, s in ((0, 1.0), (2, 0.9), (4, 0.8)):
        keys[0, 1 + pos, 0], keys[0, 1 + pos, 1] = s, 1 - s
    keys[0, 1 + 6, 2] = 1.0                        # A pos 6 far from everything
    for j in (3, 5, 7):
        keys[0, 1 + j, 1] = 1.0
    x = torch.arange(N * C, dtype=torch.float32).view(1, N, C)
    size = torch.tensor([[1, 2, 3, 1, 1, 4, 1, 1, 1]], dtype=torch.float32)
    xo, so = merge_timm.bipartite_merge(x, size, keys, 3)
    w = size[0, [2, 1, 3, 5]]                       # B pos 1 (idx 2) + A pos 0, 2, 4 (idx 1, 3, 5)
    expect = (x[0, [2, 1, 3, 5]] * w[:, None]).sum(0) / w.sum()
    # output order: cls, kept A (pos 6 -> idx 7), B pos 1, 3, 5, 7
    assert so[0].tolist() == [1, 1, float(w.sum()), 1, 1, 1], so
    assert torch.allclose(xo[0, 2], expect) and torch.equal(xo[0, 1], x[0, 7]) and torch.equal(xo[0, 0], x[0, 0])
    print(f"  3 A tokens into one B token: size {w.sum().item():.0f}, mean {expect.tolist()} PASS")


@torch.no_grad()
def test_full_model_vs_hand_forward():
    for arch, r, start, res, depth in ((TI, 8, 0, 224, None), (TI, 13, 3, 208, None), (S, 16, 2, 224, 9)):
        torch.manual_seed(5)
        m = merge_timm.MergeViT(arch, 45, r, start).eval()
        for p in m.parameters():  # random biases/norm params so nothing is trivially zero
            p.add_(0.02 * torch.randn_like(p))
        x = torch.randn(2, 3, res, res)
        for fused in (True, False):
            merge_timm.set_fused_attn(m, fused)
            got = m(x, depth)
            exp, sz = ref_forward(m.vit, x, r, start, depth)
            err = (got - exp).abs().max().item()
            assert err < 2e-4, (arch, r, start, fused, err)
            assert torch.equal(m.last_size, sz), "sizes carried differently"
        counts = [b for _, b in m.last_counts]
        assert counts == [b for _, b in M.merge_counts(res, r, start, depth or 12)]
        print(f"  {arch} r{r} s{start} res {res} depth {depth or 12}: max |model - hand| {err:.1e}, "
              f"final tokens {counts[-1]}, size sum {int(sz[0].sum())}")


def test_macs_independent():
    cases = ((192, 224, 8, 0), (192, 224, 16, 4), (384, 224, 8, 0), (192, 208, 13, 3), (192, 192, 0, 0))
    for d, res, r, start in cases:
        assert M.merge(d, res, r, start) == hand_macs_merge(d, res, r, start)
    assert M.merge(192, 224, 0, 0) == M.single(192, 224) == 1_253_499_840
    torch.manual_seed(0)
    for arch, d, res, r, start in ((TI, 192, 224, 8, 0), (TI, 192, 208, 13, 3)):
        m = merge_timm.MergeViT(arch, 45, r, start).eval()
        merge_timm.set_fused_attn(m, False)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(torch.zeros(1, 3, res, res))
        fcm = fc.get_total_flops() // 2
        assert fcm == hand_macs_merge(d, res, r, start), (fcm, hand_macs_merge(d, res, r, start))
    print(f"  macs.merge == own formula on 5 cases; FlopCounterMode == own formula, e.g. Ti208 r13 s3 {fcm:,}")


def test_timm_macs_eval_mode_and_convention():
    vit = merge_timm.create_vit(TI, 45, dynamic=False).train()
    assert M.flop_macs(vit, 224) == M.single(192, 224), "ViT-Ti convention"
    assert vit.training, "flop_macs did not restore train mode"
    rows = []
    for arch in ("repvit_m0_9", "fastvit_t8", "efficientformerv2_s1"):
        torch.manual_seed(0)
        ts = merge_timm.TimmSingle(arch, 45)
        dep = ts.deploy_copy()
        assert not any(m.training for m in dep.modules()), "deploy copy not in eval mode"
        a = M.flop_macs(dep, 224)
        hk = hook_macs(dep, 224)
        attn_extra = a - hk
        if arch != "efficientformerv2_s1":
            assert attn_extra == 0, (arch, a, hk)
        else:
            assert 0 <= attn_extra < 0.1 * a, (arch, a, hk)
        # eval vs train mode: with BatchNorm in train mode the count must not change (MACs only)
        ts.net.train()
        assert M.flop_macs(ts.net, 224) == M.flop_macs(ts.net.eval(), 224)
        rows.append(f"{arch} {a:,} ({a / M.REF:.5f}), conv+linear hooks {hk:,}, attention matmuls {attn_extra:,}")
    print("  " + "\n  ".join(rows))


@torch.no_grad()
def test_student_and_teacher_normalisation():
    torch.manual_seed(0)
    st = merge_timm.TimmSingle("repvit_m0_9", 45).eval()
    assert tuple(st.renorm.mean) == IMNET_MEAN and tuple(st.renorm.std) == IMNET_STD
    seen = {}
    st.net.register_forward_pre_hook(lambda m, inp: seen.__setitem__("student", inp[0].clone()))

    class Teacher(nn.Module):
        def forward(self, x):
            seen["teacher"] = x.clone()
            return torch.zeros(x.shape[0], 45)

    a = TR.parser().parse_args(["--mode", "timm-single", "--arch", "repvit_m0_9", "--out", "u", "--synthetic", "1"])
    pix = torch.rand(2, 3, 224, 224)
    x = (pix - 0.5) / 0.5                                  # the recipe crop, as TrainDS produces it
    TR.compute_loss(st, Teacher(), x, torch.tensor([0, 1]), a)
    mean, std = torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), torch.tensor(IMNET_STD).view(1, 3, 1, 1)
    assert torch.equal(seen["teacher"], x), "teacher input changed"
    e1 = (seen["student"] - (pix - mean) / std).abs().max().item()
    assert e1 < 1e-5, e1
    # the deployed graph applies the same conversion and equals the model in eval mode
    dep = st.deploy_copy()
    e2 = (dep(x) - st(x)).abs().max().item()
    assert e2 < 1e-3, e2
    # the ViT modes and the teacher keep mean = std = 0.5 (no conversion)
    assert not hasattr(merge_timm.MergeViT(TI, 45, 8, 0), "renorm")
    print(f"  student net input == ImageNet-normalised crop (max err {e1:.1e}); teacher input == recipe crop; "
          f"deploy copy vs model {e2:.1e}")


def test_schedule_consistent_train_eval_export_bench():
    ck_dir = dry_train("merge", TI, "merge_r12s3", ["--merge-r", "12", "--merge-start", "3"])
    ck = torch.load(ck_dir / "best.pt", map_location="cpu", weights_only=False)
    assert ck["args"]["merge_r"] == 12 and ck["args"]["merge_start"] == 3
    hand = hand_macs_merge(192, 224, 12, 3)
    s = ER.main(["--ckpt", str(ck_dir / "best.pt"), "--out", str(OUT / "eval_merge"), "--tag", "m",
                 "--synthetic", "4", "--batch", "2", "--device", "cpu", "--workers", "0"])
    assert s["macs"]["single"] == hand
    assert all(r["val_mean_rel_macs"] == hand / M.REF for r in s["chosen"])
    info = EX.main(["--ckpt", str(ck_dir / "best.pt"), "--out-dir", str(OUT / "onnx"), "--n-check", "8"])
    assert info["merge"]["r"] == 12 and info["merge"]["start"] == 3 and info["macs"] == hand
    assert info["check"]["passed"] in (True, None)
    # ONNX output equals the model rebuilt from the training args (not from export's own loader)
    a = ER.load_args(ck)
    m = TR.build_student(a); m.load_state_dict(ck["model"], strict=True); m.eval()
    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT / "onnx" / info["file"]), providers=["CPUExecutionProvider"])
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        ref = m(x).numpy()
    diff = abs(sess.run(None, {"input": x.numpy()})[0] - ref).max()
    assert diff < 1e-3, diff
    rec = BL.main(["--ckpt", str(ck_dir / "best.pt"), "--warmup", "1", "--iters", "2", "--device", "cpu"])
    assert rec["merge"] == {"r": 12, "start": 3} and rec["macs"] == hand
    print(f"  r12 s3: ckpt args, eval MACs, ONNX JSON and bench all {hand:,}; ONNX vs train-built model {diff:.1e}")


def test_recipe_identical_across_modes():
    keys = ["lr", "min_lr", "batch", "epochs", "warmup_epochs", "weight_decay", "label_smoothing", "kd_weight",
            "kd_temp", "teacher_arch", "res", "amp"]
    base = vars(TR.parser().parse_args(["--mode", "single", "--out", "u"]))
    for mode in ("merge", "timm-single"):
        a = vars(TR.parser().parse_args(["--mode", mode, "--out", "u"]))
        assert {k: a[k] for k in keys} == {k: base[k] for k in keys}, mode
    assert (base["lr"], base["batch"], base["epochs"], base["warmup_epochs"], base["label_smoothing"],
            base["kd_temp"], base["kd_weight"], base["teacher_arch"]) == (5e-5, 64, 10, 1, 0.1, 2.0, 1.0,
                                                                          "vit_base_patch16_224")
    out = dry_train("timm-single", "fastvit_t8", "timm_fastvit")
    logged = args_from_log(out)
    assert logged["timm_pretrained"] is False and logged["mode"] == "timm-single"
    # no test split in training or checkpoint selection
    src = Path(TR.__file__).read_text(encoding="utf-8")
    assert '"test"' not in src and "'test'" not in src
    print("  merge / timm-single share every recipe default with single; training reads train + val only")


def test_bench_all_modes_depths_resolutions():
    recs = []
    for res in (160, 176, 192, 224):
        for dep in (6, 8, 10, 12):
            r = BL.main(["--mode", "single", "--arch", TI, "--res", str(res), "--depth", str(dep),
                         "--warmup", "1", "--iters", "2", "--device", "cpu"])
            assert r["macs"] == M.depth_alone(192, res, dep) and r["res"] == res
            recs.append(r)
    for argv in (["--mode", "merge", "--merge-r", "8", "--depth", "8"], ["--mode", "depth", "--res", "192"],
                 ["--mode", "mrloop", "--res", "160"], ["--mode", "timm-single", "--arch", "efficientformerv2_s1"],
                 ["--mode", "timm-single", "--arch", "repvit_m0_9", "--no-reparam"], ["--mode", "rloop"],
                 ["--mode", "wloop", "--arch", S, "--wloop-pass", "2"]):
        if "--arch" not in argv:
            argv = argv + ["--arch", TI]
        r = BL.main(argv + ["--warmup", "1", "--iters", "2", "--device", "cpu"])
        assert r["median_ms"] > 0 and r["macs"] > 0
    rm = BL.main(["--mode", "merge", "--arch", TI, "--merge-r", "8", "--depth", "8", "--warmup", "1", "--iters", "2",
                  "--device", "cpu"])
    assert rm["macs"] == hand_macs_merge(192, 224, 8, 0, depth=8)
    print(f"  16 single runs (res x depth) with MACs == depth_alone, 7 other modes, merge depth 8 MACs {rm['macs']:,}")


def test_export_json_privacy_and_timm_conversion():
    out = dry_train("timm-single", "repvit_m0_9", "timm_repvit")
    info = EX.main(["--ckpt", str(out / "best.pt"), "--out-dir", str(OUT / "onnx"), "--n-check", "8"])
    assert info["check"]["passed"] in (True, None), info["check"]
    conv = info["preprocessing"]["in_graph_conversion"]
    assert tuple(conv["model_mean"]) == IMNET_MEAN and info["preprocessing"]["mean"] == [0.5] * 3
    home = os.path.expanduser("~")
    user = getpass.getuser()
    for p in (OUT / "onnx").glob("*.json"):
        txt = p.read_text(encoding="utf-8")
        assert home not in txt and home.replace("\\", "/") not in txt and home.replace("\\", "\\\\") not in txt, p
        assert user.lower() not in txt.lower() and "Users" not in txt, p
    print(f"  {len(list((OUT / 'onnx').glob('*.json')))} JSON files: no home path or user name; "
          f"repvit max diff {info['check'].get('max_abs_logit_diff')}")


def test_weight_decay_groups():
    captured = []
    real = torch.optim.AdamW

    def spy(groups, **kw):
        captured.append([(g["weight_decay"], {id(p) for p in g["params"]}) for g in groups])
        return real(groups, **kw)

    torch.optim.AdamW = spy
    try:
        dry_train("timm-single", "efficientformerv2_s1", "wd_eff")
        dry_train("merge", TI, "wd_merge")
    finally:
        torch.optim.AdamW = real
    # rebuild the same students to map ids -> names (same construction, same order)
    for (groups, mode, arch) in zip(captured, ("timm-single", "merge"), ("efficientformerv2_s1", TI)):
        a = TR.parser().parse_args(["--mode", mode, "--arch", arch, "--out", "u", "--synthetic", "1"])
        assert [wd for wd, _ in groups] == [0.05, 0.0]
        n_dec, n_all = len(groups[0][1]), len(groups[0][1]) + len(groups[1][1])
        m = TR.build_student(a)
        if mode == "timm-single":
            exp = sum(1 for mod in m.modules() if isinstance(mod, (nn.Conv2d, nn.Linear)))
            nb = sum(1 for n, _ in m.named_parameters() if n.endswith("attention_biases"))
            assert n_dec == exp and nb > 0, (n_dec, exp)
        else:
            exp = sum(1 for n, p in m.named_parameters() if p.ndim >= 2 and not n.endswith(("cls_token", "pos_embed")))
            assert n_dec == exp, (n_dec, exp)
        assert n_all == len(list(m.parameters()))
        print(f"  {mode} {arch}: {n_dec} decayed tensors of {n_all}")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    OUT.mkdir(parents=True, exist_ok=True)
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        print(name)
        try:
            fn()
            print("  PASS")
        except Exception:
            fails += 1
            traceback.print_exc()
            print("  FAIL")
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
