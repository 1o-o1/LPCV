"""Tests of merge mode, timm-single mode, export_onnx.py, bench_latency.py (CPU, random weights,
no downloads). Run: python -B tests/test_merge_and_timm.py. Outputs go to tests/_merge_and_timm/ (overwritten per run).
"""
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import bench_latency as BL  # noqa: E402
import evaluate as ER  # noqa: E402
import export_onnx as EX  # noqa: E402
import macs as M  # noqa: E402
import train as TR  # noqa: E402
from model_merge_and_timm import MergeViT, TimmSingle, bipartite_merge, merge_attention, set_fused_attn  # noqa: E402
from model_two_pass import create_vit  # noqa: E402
from train import build_student, parser  # noqa: E402

TI, S = "vit_tiny_patch16_224", "vit_small_patch16_224"
TIMM_MODELS = ["repvit_m0_9", "fastvit_t8", "efficientformerv2_s1"]
TOL = 1e-5
OUT = ROOT / "tests" / "_merge_and_timm"


def _x(b=2, r=224, seed=0):
    return torch.randn(b, 3, r, r, generator=torch.Generator().manual_seed(seed))


def _merge(arch=TI, r=8, start=0, seed=0, **kw):
    torch.manual_seed(seed)
    return MergeViT(arch, 45, r, start, **kw).eval()


def _hand_merge_macs(d, res, r, start, depth=12, k=45):
    """Independent hand formula: patch embed + head + per block qkv/proj, attention, MLP, similarity."""
    p = (res // 16) ** 2
    n, tot = p + 1, p * 768 * d + d * k
    for i in range(depth):
        rem = min(r, (n - 1) // 2) if (r > 0 and i >= start) else 0
        tot += 3 * n * d * d + n * d * d          # qkv, proj
        tot += n * n * d + n * n * d              # q k^T, attn v
        if rem:
            na, nb = (n - 1 + 1) // 2, (n - 1) // 2
            tot += na * nb * d                    # cosine similarity A x B on the keys
        n -= rem
        tot += 4 * n * d * d + 4 * n * d * d      # fc1, fc2 on the reduced set
    return tot


# ------------------------------------------------------------------ merge model
@torch.no_grad()
def test_h1_r0_equals_plain_timm():
    for arch in (TI, S):
        m = _merge(arch, r=0)
        plain = create_vit(arch, 45, dynamic=False)
        plain.load_state_dict(m.vit.state_dict(), strict=True)
        plain.eval()
        x = _x(seed=1)
        err = (m(x) - plain(x)).abs().max().item()
        set_fused_attn(m, False)
        err2 = (m(x) - plain(x)).abs().max().item()
        print(f"  {arch}: max |merge r=0 - plain timm| = {err:.2e} (SDPA path), {err2:.2e} (explicit path)")
        assert err < TOL and err2 < TOL
    # the merge-mode student from build_student loads the same state dict as the single-mode student
    a = parser().parse_args(["--mode", "single", "--arch", TI, "--out", "u", "--synthetic", "4"])
    b = parser().parse_args(["--mode", "merge", "--arch", TI, "--merge-r", "0", "--out", "u", "--synthetic", "4"])
    s, mm = build_student(a).eval(), build_student(b).eval()
    mm.load_state_dict(s.state_dict(), strict=True)  # same keys as the single-mode student
    assert (mm.single(_x(1, seed=2)) - s.single(_x(1, seed=2))).abs().max().item() < TOL


@torch.no_grad()
def test_h2_token_count_follows_schedule():
    for arch, res, r, start in ((TI, 224, 8, 0), (TI, 224, 16, 4), (TI, 192, 8, 2), (TI, 224, 50, 0),
                                (TI, 224, 0, 0), (S, 224, 8, 0)):
        m = _merge(arch, r, start)
        m(_x(2, res))
        exp = M.merge_counts(res, r, start)
        assert m.last_counts == exp, (arch, res, r, start, m.last_counts, exp)
        print(f"  {arch} res {res} r {r} start {start}: tokens after each block {[c[1] for c in m.last_counts]}")
    # depth-truncated forward follows the first blocks of the same schedule
    m = _merge(TI, 8, 0)
    m(_x(1), 6)
    assert m.last_counts == M.merge_counts(224, 8, 0, 6)


def _example():
    """Hand-made 6-token example: cls + patches p0..p4, 2-d features, 2-d keys, sizes."""
    x = torch.tensor([[[9., 9.], [1., 2.], [3., 5.], [7., 1.], [2., 8.], [4., 4.]]])
    keys = torch.tensor([[[1., 0.], [1., 0.], [1., .1], [0., 1.], [.3, 1.], [-1., .2]]])  # cls key = p0 key
    size = torch.tensor([[1., 2., 3., 1., 4., 5.]])
    return x, size, keys


def test_h3_size_weighted_mean_by_hand():
    x, size, keys = _example()
    # A = p0, p2, p4; B = p1, p3. Cosine: p0-p1 0.995, p2-p3 0.958, p4 best is p3 at -0.09.
    xo, so = bipartite_merge(x, size, keys, 2)
    exp = torch.tensor([[[9., 9.], [4., 4.],
                         [(2 * 1 + 3 * 3) / 5, (2 * 2 + 3 * 5) / 5],
                         [(1 * 7 + 4 * 2) / 5, (1 * 1 + 4 * 8) / 5]]])
    print(f"  r=2 output {xo.tolist()} sizes {so.tolist()}")
    assert torch.allclose(xo, exp, atol=1e-6) and so.tolist() == [[1., 5., 5., 5.]]
    xo, so = bipartite_merge(x, size, keys, 1)   # only p0 -> p1; kept A tokens p2, p4 in order
    exp = torch.tensor([[[9., 9.], [7., 1.], [4., 4.], [(2 * 1 + 3 * 3) / 5, (2 * 2 + 3 * 5) / 5], [2., 8.]]])
    assert torch.allclose(xo, exp, atol=1e-6) and so.tolist() == [[1., 1., 5., 5., 4.]]
    xo, so = bipartite_merge(x, size, keys, 9)   # capped at (6 - 1) // 2 = 2
    assert xo.shape[1] == 4 and so.sum().item() == size.sum().item()


@torch.no_grad()
def test_h4_cls_never_merged_and_size_conserved():
    x, size, keys = _example()
    keys[:, 0] = keys[:, 2]                      # cls key identical to p1 (a B token): still not merged
    for r in (1, 2):
        xo, so = bipartite_merge(x, size, keys, r)
        assert torch.equal(xo[:, 0], x[:, 0]) and so[0, 0].item() == 1.0
    for arch, r, start in ((TI, 8, 0), (TI, 50, 0), (S, 16, 3)):
        m = _merge(arch, r, start)
        m(_x(3, seed=5))
        sz = m.last_size
        print(f"  {arch} r {r} start {start}: final tokens {sz.shape[1]}, cls size {sz[:, 0].tolist()}, "
              f"size sums {sz.sum(1).tolist()}")
        assert (sz[:, 0] == 1).all() and torch.allclose(sz.sum(1), torch.full((3,), 197.0))
    # the cls token's path equals a run where the cls token is tracked explicitly through every merge
    m = _merge(TI, 8, 0)
    t = m.embed(_x(1, seed=6))
    size = torch.ones(1, t.shape[1])
    for i, blk in enumerate(m.vit.blocks):
        h, k = merge_attention(blk.attn, blk.norm1(t), size)
        t1 = t + h
        t2, s2 = bipartite_merge(t1, size, k, 8)
        assert torch.equal(t2[:, 0], t1[:, 0])
        t, size = m.block(blk, i, t, size)
        assert torch.allclose(t[:, :1], (t2 + blk.mlp(blk.norm2(t2)))[:, :1], atol=1e-6)


@torch.no_grad()
def test_h5_log_size_bias_applied():
    torch.manual_seed(0)
    m = _merge(TI, 8, 0)
    a = m.vit.blocks[3].attn
    t = torch.randn(2, 9, 192)
    size = torch.tensor([[1., 2., 1., 5., 1., 3., 1., 1., 7.], [1., 1., 4., 1., 2., 1., 1., 9., 1.]])
    # manual reference: softmax(q k^T * scale + log size_key) v, then proj
    B, N, C = t.shape
    q, k, v = a.qkv(t).reshape(B, N, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    att = (q * a.scale) @ k.transpose(-2, -1) + size.log()[:, None, None, :]
    ref = a.proj((att.softmax(-1) @ v).transpose(1, 2).reshape(B, N, C))
    errs = []
    for fused in (True, False):
        a.fused_attn = fused
        o, keys = merge_attention(a, t, size)
        errs.append((o - ref).abs().max().item())
        assert torch.allclose(keys, k.transpose(1, 2).reshape(B, N, C))
    no_bias, _ = merge_attention(a, t, None)
    # a token of size s acts like s identical copies of it in plain attention
    dup = torch.cat([t[:, :3], t[:, 3:4].expand(-1, 5, -1), t[:, 4:]], 1)   # token 3 as 5 copies
    s1 = torch.ones(2, 9); s1[:, 3] = 5.0
    o_b, _ = merge_attention(a, t, s1)
    o_d, _ = merge_attention(a, dup, None)
    keep = list(range(3)) + [3] + list(range(8, 13))
    dup_err = (o_b - o_d[:, keep]).abs().max().item()
    print(f"  max |merge attention - manual biased| fused/explicit {errs}; |biased - unbiased| "
          f"{(no_bias - ref).abs().max().item():.3f}; size-5 token vs 5 copies {dup_err:.2e}")
    assert max(errs) < 1e-5 and (no_bias - ref).abs().max().item() > 1e-3 and dup_err < 1e-5
    # in the full model, turning the bias off changes the output only when tokens were merged
    x = _x(2, seed=7)
    on, off = _merge(TI, 8, 0)(x), _merge(TI, 8, 0, prop_attn=False)(x)
    on0, off0 = _merge(TI, 0, 0)(x), _merge(TI, 0, 0, prop_attn=False)(x)
    print(f"  model r=8: |bias on - off| {(on - off).abs().max().item():.2e}; r=0: {(on0 - off0).abs().max().item():.2e}")
    assert (on - off).abs().max().item() > 1e-5 and (on0 - off0).abs().max().item() < 1e-6


def test_h6_gradients_flow():
    m = _merge(TI, 8, 2).train()
    x, y = _x(2, seed=8), torch.tensor([3, 4])
    F.cross_entropy(m(x), y).backward()
    names = ["vit.patch_embed.proj.weight", "vit.cls_token", "vit.pos_embed", "vit.blocks.0.attn.qkv.weight",
             "vit.blocks.5.mlp.fc1.weight", "vit.blocks.11.mlp.fc2.weight", "vit.head.weight"]
    P = dict(m.named_parameters())
    g = {n: P[n].grad.abs().sum().item() for n in names}
    print(f"  grad L1 norms {({k.split('.', 1)[1]: round(v, 4) for k, v in g.items()})}")
    assert all(math.isfinite(v) and v > 0 for v in g.values())
    none = [n for n, p in m.named_parameters() if p.grad is None]
    assert not none, none


# ------------------------------------------------------------------ MACs
def test_h7_macs_hand_formula_and_flop_counter():
    for d, res, r, start in ((192, 224, 8, 0), (192, 224, 16, 4), (192, 192, 8, 2), (384, 224, 8, 0),
                             (384, 224, 12, 3), (192, 224, 50, 0)):
        assert M.merge(d, res, r, start) == _hand_merge_macs(d, res, r, start), (d, res, r, start)
    assert M.merge(192, 224, 0, 0) == M.single(192, 224) and M.merge(384, 176, 0, 0) == M.single(384, 176)
    rows = []
    for arch, res, r, start in ((TI, 224, 8, 0), (TI, 224, 16, 4), (TI, 192, 8, 2), (S, 224, 8, 0), (TI, 224, 0, 0)):
        m = _merge(arch, r, start)
        fc = M.flop_macs(m, res)
        d = m.vit.embed_dim
        f = M.merge(d, res, r, start)
        rows.append((arch.split("_")[1], res, r, start, f, fc, round(f / M.REF, 5)))
        assert fc == f, (arch, res, r, start, fc, f)
        assert m.vit.blocks[0].attn.fused_attn  # flag restored after counting
    print("  (arch, res, r, start, formula, FlopCounterMode, rel) " + "; ".join(map(str, rows)))
    # FlopCounterMode helper against the existing analytic ViT-Ti/224 number
    plain = create_vit(TI, 45, dynamic=False).eval()
    fc, an = M.flop_macs(plain, 224), M.single(192, 224)
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as c:
        plain(torch.zeros(1, 3, 224, 224))
    fused = c.get_total_flops() // 2
    print(f"  ViT-Ti/224: FlopCounterMode {fc:,} vs analytic {an:,} (diff {100 * (fc - an) / an:+.4f} %); "
          f"with timm fused SDPA left on the counter gives {fused:,} (misses the 12 x 2 N^2 d attention matmuls "
          f"= {12 * 2 * 197 ** 2 * 192:,})")
    assert abs(fc - an) / an < 0.01 and fc == an
    assert an - fused == 12 * 2 * 197 ** 2 * 192


# ------------------------------------------------------------------ timm-single
def test_h8_timm_single_build_and_dry_run():
    for arch in TIMM_MODELS:
        torch.manual_seed(0)
        m = TimmSingle(arch, 45).eval()
        with torch.no_grad():
            y = m.single(_x(2, seed=9))
        dc = m.deploy_copy()
        with torch.no_grad():
            yd = dc(_x(2, seed=9))
        mt, mr = M.flop_macs(m.net, 224), M.flop_macs(dc, 224)
        print(f"  {arch}: out {tuple(y.shape)}, params {sum(p.numel() for p in m.parameters()):,} "
              f"(reparam {sum(p.numel() for p in dc.parameters()):,}), MACs train form {mt:,} "
              f"({mt / M.REF:.5f}), reparameterised {mr:,} ({mr / M.REF:.5f}), |reparam - train| "
              f"{(y - yd).abs().max().item():.1e}")
        assert y.shape == (2, 45) and (y - yd).abs().max().item() < 1e-3
        out = OUT / f"ts_{arch}"
        r = TR.main(["--mode", "timm-single", "--arch", arch, "--out", str(out), "--synthetic", "8", "--batch", "4",
                     "--eval-batch", "4", "--epochs", "1", "--max-steps", "2", "--device", "cpu", "--no-amp",
                     "--teacher-arch", TI])
        assert r["steps"] == 2 and (out / "best.pt").exists()
    s = ER.main(["--ckpt", str(OUT / "ts_repvit_m0_9" / "best.pt"), "--out", str(OUT / "ts_eval"), "--tag", "ts",
                 "--synthetic", "4", "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0"])
    assert s["macs"]["single"] == M.flop_macs(TimmSingle("repvit_m0_9", 45).deploy_copy(), 224)
    assert len(s["chosen"]) == 1 and s["chosen"][0]["test_n"] == 4
    try:  # without --synthetic, --init or --timm-pretrained is required
        TR.main(["--mode", "timm-single", "--arch", "repvit_m0_9", "--out", str(OUT / "x"), "--teacher", "t.pt"])
        raise AssertionError("accepted timm-single without init")
    except SystemExit:
        pass


def test_h9_merge_dry_run_and_eval():
    out = OUT / "merge"
    r = TR.main(["--mode", "merge", "--arch", TI, "--merge-r", "8", "--merge-start", "1", "--out", str(out),
                 "--synthetic", "8", "--batch", "4", "--eval-batch", "4", "--epochs", "1", "--max-steps", "2",
                 "--device", "cpu", "--no-amp", "--teacher-arch", TI])
    assert r["steps"] == 2
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert ck["args"]["merge_r"] == 8 and ck["args"]["merge_start"] == 1 and ck["mode"] == "merge"
    s = ER.main(["--ckpt", str(out / "best.pt"), "--out", str(out / "eval"), "--tag", "mg", "--synthetic", "4",
                 "--device", "cpu", "--no-amp", "--batch", "4", "--targets", "0"])
    assert s["macs"]["single"] == M.merge(192, 224, 8, 1)
    assert abs(s["per_pass"]["pass1"]["test"]["rel_macs"] - M.merge(192, 224, 8, 1) / M.REF) < 1e-12
    # the loss path uses the merging forward in training
    m = build_student(TR.parser().parse_args(["--mode", "merge", "--arch", TI, "--out", "u", "--synthetic", "2"]))
    t = create_vit(TI, 45, dynamic=False).eval()
    a = TR.parser().parse_args(["--mode", "merge", "--arch", TI, "--out", "u", "--synthetic", "2"])
    TR.compute_loss(m.train(), t, _x(2), torch.tensor([0, 1]), a)
    assert m.last_counts == M.merge_counts(224, 8, 0)
    print(f"  merge dry run ok; rel MACs r=8 start 1: {M.merge(192, 224, 8, 1) / M.REF:.5f}")


# ------------------------------------------------------------------ export and latency
def _save_ckpt(mode, extra, name):
    a = parser().parse_args(["--mode", mode, "--arch", TI, "--out", f"~/lpcv/runs/{name}", "--synthetic", "4", *extra])
    torch.manual_seed(1)
    m = build_student(a)
    path = OUT / f"{name}.pt"
    torch.save({"model": m.state_dict(), "mode": mode, "args": vars(a), "epoch": 1}, path)
    return path


@torch.no_grad()
def test_h10a_deploy_graph_equals_model():
    from model_merge_and_timm import deploy
    x = {r: _x(2, r, seed=11) for r in (112, 160, 176, 224)}
    errs = {}
    for mode, extra, res, depth in (("single", [], 176, None), ("mrloop", [], 160, None), ("depth", [], 224, 8),
                                    ("merge", ["--merge-r", "8"], 176, None), ("rloop", [], None, None)):
        a = parser().parse_args(["--mode", mode, "--arch", TI, "--out", "u", "--synthetic", "2", *extra])
        torch.manual_seed(2)
        m = build_student(a).eval()
        if mode == "rloop":
            ref = m(x[112], x[224])
        elif mode == "depth":
            ref = m.exits(x[res], [depth])[0]
        else:
            ref = m.single(x[res])
        dep = deploy(m, a, res, depth)
        got = dep["module"](x[112], x[224]) if mode == "rloop" else dep["module"](x[res])
        ref, got = (ref, got) if mode == "rloop" else ((ref,), (got,))
        errs[mode] = max((r_ - g_).abs().max().item() for r_, g_ in zip(ref, got))
    print(f"  max |deploy graph (cached position table) - training-time forward| {errs}")
    assert max(errs.values()) < TOL


def test_h10_export_onnx():
    try:
        import onnxruntime  # noqa: F401
        have_ort = True
    except ImportError:
        have_ort = False
        print("  onnxruntime is not installed: the PyTorch comparison is skipped")
    od = OUT / "onnx"
    cases = [(_save_ckpt("single", ["--res", "224"], "ti_single"), []),
             (_save_ckpt("mrloop", ["--mr-res", "160", "176", "192"], "mr_ti"), ["--res", "176"]),
             (OUT / "merge" / "best.pt", []),
             (OUT / "merge" / "best.pt", ["--merge-r", "12", "--merge-start", "0", "--name", "merge_r12"]),
             (_save_ckpt("single", ["--res", "224"], "ti_single_d8"), ["--depth", "8"]),
             (OUT / "ts_repvit_m0_9" / "best.pt", []),
             (_save_ckpt("rloop", [], "rl_ti"), [])]
    secrets = [s for s in {os.environ.get("USERNAME"), os.environ.get("USER"), os.environ.get("COMPUTERNAME"),
                           str(Path.home())} if s]
    for ck, extra in cases:
        info = EX.main(["--ckpt", str(ck), "--out-dir", str(od), "--n-check", "64", *extra])
        js = (od / info["file"].replace(".onnx", ".json")).read_text(encoding="utf-8")
        assert (od / info["file"]).exists()
        for s in secrets:
            assert s.lower() not in js.lower(), "user or host name written to the JSON"
        for k in ("mode", "architecture", "resolution", "params", "macs", "preprocessing", "source_run", "check"):
            assert k in info, k
        assert info["preprocessing"]["mean"] == [0.5] * 3 and info["preprocessing"]["std"] == [0.5] * 3
        c = info["check"]
        print(f"  {info['file']}: params {info['params']:,}, rel MACs {info['rel_macs_vs_vit_b_224']:.5f}, "
              f"check max diff {c.get('max_abs_logit_diff')}, argmax equal {c.get('argmax_equal')}/{c.get('n_inputs')}")
        if have_ort:
            assert c["passed"] is True, c
    single = json.loads((od / "ti_single_single_r224.json").read_text(encoding="utf-8"))
    assert single["macs"] == M.single(192, 224) and single["source_run"] == "ti_single"
    mr = json.loads((od / "mr_ti_mrloop_r176.json").read_text(encoding="utf-8"))
    assert mr["macs"] == M.single(192, 176) and mr["input_shapes"] == [[1, 3, 176, 176]]
    mg = json.loads((od / "merge_r12.json").read_text(encoding="utf-8"))
    assert mg["macs"] == M.merge(192, 224, 12, 0) and mg["merge"]["trained_r"] == 8
    d8 = json.loads((od / "ti_single_d8_single_r224_d8.json").read_text(encoding="utf-8"))
    assert d8["macs"] == M.depth_alone(192, 224, 8)
    import onnx
    g = onnx.load(str(od / "ti_single_single_r224.onnx"))
    dims = [d.dim_value for d in g.graph.input[0].type.tensor_type.shape.dim]
    assert dims == [1, 3, 224, 224] and g.opset_import[0].version == 17


def test_h11_bench_latency_cpu_smoke():
    common = ["--device", "cpu", "--warmup", "1", "--iters", "5", "--out", str(OUT / "bench.jsonl")]
    if (OUT / "bench.jsonl").exists():
        (OUT / "bench.jsonl").unlink()
    runs = [["--mode", "single", "--res", "160", "--depth", "6"],
            ["--mode", "depth", "--res", "176", "--depth", "8"],
            ["--mode", "single", "--res", "192", "--depth", "10"],
            ["--mode", "single", "--res", "224", "--depth", "12"],
            ["--mode", "mrloop", "--res", "176"],
            ["--mode", "merge", "--merge-r", "8", "--res", "224"],
            ["--mode", "merge", "--arch", S, "--merge-r", "8", "--merge-start", "2"],
            ["--mode", "timm-single", "--arch", "fastvit_t8"],
            ["--mode", "wloop", "--arch", S, "--wloop-pass", "1"],
            ["--mode", "rloop", "--arch", S],
            ["--ckpt", str(OUT / "merge" / "best.pt")]]
    for r in runs:
        rec = BL.main(r + common)
        assert rec["iters"] == 5 and rec["median_ms"] > 0 and rec["p99_ms"] >= rec["median_ms"] * 0.0
        print(f"  {rec['mode']} {rec['arch']} res {rec['res']} depth {rec['depth']}: median {rec['median_ms']:.1f} ms "
              f"(CPU fp32, smoke only), rel MACs {rec['rel_macs_vs_vit_b_224']:.5f}")
    lines = (OUT / "bench.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(runs)
    recs = [json.loads(s) for s in lines]
    assert recs[0]["macs"] == M.depth_alone(192, 160, 6) and recs[3]["macs"] == M.single(192, 224)
    assert recs[5]["macs"] == M.merge(192, 224, 8, 0) and recs[9]["macs"] == M.rloop(384)["pass2_cum"]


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
