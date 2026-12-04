"""MAC counts (analytic formula for plain ViTs).

N = (r/16)^2 + 1 tokens (pass 2: N = kept + 1); per block 12*N*d^2 + 2*N^2*d; 12 blocks;
plus patch embed (r/16)^2*768*d over the full grid, plus head d*45.
Pass 2 additionally counts the carry Linears: cls d^2, patch kept*d^2 (biases ignored, as elsewhere).
Pass-2 cost is cumulative: it always includes the pass-1 cost.
LayerNorm, softmax, GELU, biases, pos-embed resampling and bilinear upsampling are ignored.
"""
from model_two_pass import n_kept

DIM = {"vit_tiny_patch16_224": 192, "vit_small_patch16_224": 384, "vit_base_patch16_224": 768}


def blocks(d, n, depth=12):
    return depth * (12 * n * d * d + 2 * n * n * d)


def single(d, r, num_classes=45):
    p = (r // 16) ** 2
    return blocks(d, p + 1) + p * 768 * d + d * num_classes


REF = single(768, 224)  # ViT-B/16 at 224 = 17,563,094,784


def carry_macs(d, kept, carry):
    return (d * d if carry in ("cls", "cls+patch") else 0) + (kept * d * d if carry == "cls+patch" else 0)


def rloop(d, r1=112, r2=224, keep=0.5, carry="cls+patch", num_classes=45):
    """Returns pass-1 MACs and cumulative MACs after pass 2."""
    k = n_kept(r2, keep)
    p2 = (r2 // 16) ** 2
    m1 = single(d, r1, num_classes)
    m2 = blocks(d, k + 1) + p2 * 768 * d + d * num_classes + carry_macs(d, k, carry)
    return {"pass1": m1, "pass2_only": m2, "pass2_cum": m1 + m2, "kept": k}


def depth_alone(d, r, n, num_classes=45):
    """One exit after n blocks and nothing else: patch embed + n blocks + one head."""
    p = (r // 16) ** 2
    return blocks(d, p + 1, n) + p * 768 * d + d * num_classes


def depth_schedule(d, r, schedule, num_classes=45):
    """Cumulative MACs when an image leaves at the j-th exit of `schedule` (block counts, increasing).
    A later exit continues from the earlier state, so blocks are not recomputed. Every exit check
    costs one head (the final norm is ignored, as in single()), so exit j pays j+1 heads."""
    s = [int(e) for e in schedule]
    assert s == sorted(set(s)) and s[0] >= 1 and s[-1] <= 12
    p = (r // 16) ** 2
    return [blocks(d, p + 1, e) + p * 768 * d + (j + 1) * d * num_classes for j, e in enumerate(s)]


def wloop(d, r=224, num_classes=45):
    """Nested-width loop on a width-d ViT: pass 1 = width d/2 sub-network (same formula, so for
    d=384 it equals ViT-Ti at r), pass 2 = the full width-d model. pass2_cum includes pass 1."""
    dn = d // 2
    m1, m2 = single(dn, r, num_classes), single(d, r, num_classes)
    return {"pass1": m1, "pass2_only": m2, "pass2_cum": m1 + m2, "narrow_dim": dn}


def mrloop_chain(d, chain, num_classes=45):
    """Shared-weight resolution loop. Cumulative MACs when an image leaves after pass j of `chain`
    (resolutions, increasing): every pass so far pays patch embed + 12 blocks at its own resolution,
    plus one head per exit check (j+1 heads). Equal to the running sum of single(d, r)."""
    rs = [int(r) for r in chain]
    assert rs == sorted(set(rs)) and all(r % 16 == 0 for r in rs)
    out, body = [], 0
    for j, r in enumerate(rs):
        p = (r // 16) ** 2
        body += blocks(d, p + 1) + p * 768 * d
        out.append(body + (j + 1) * d * num_classes)
    return out


# The module docstring is data. evaluate.py writes it into every eval JSON as "macs_formula".
FORMULA = __doc__.strip()
FORMULA_DEPTH_EXIT = FORMULA + ("\nDepth exits: exit j of a schedule pays patch embed + blocks up to that exit + "
                             "(j+1) heads. WLoop: pass 1 = single(d/2, r), pass 2 cumulative = single(d/2, r) "
                             "+ single(d, r).")
FORMULA_RESOLUTION_LOOP = FORMULA + ("\nMRLoop (one weight set, resolution chain r_0 < ... < 224): leaving after pass j "
                           "pays sum over i <= j of [patch embed + 12 blocks at r_i] + (j+1) heads, "
                           "i.e. the running sum of single(d, r_i).")

def merge_counts(r_img, r, start=0, depth=12):
    """Token merging: [(tokens into attention, tokens into MLP) for each block] at image size r_img.
    Block i >= start removes min(r, (n - 1) // 2) tokens (cls excluded) between attention and MLP."""
    n, out = (r_img // 16) ** 2 + 1, []
    for i in range(depth):
        rem = max(0, min(r, (n - 1) // 2)) if (r > 0 and i >= start) else 0
        out.append((n, n - rem))
        n -= rem
    return out


def merge(d, r_img=224, r=8, start=0, depth=12, num_classes=45):
    """Token-merging ViT MACs: per block 4*n_in*d^2 (qkv, proj) + 2*n_in^2*d (attention) + 8*n_out*d^2
    (MLP, ratio 4). A merging block adds the A x B key similarity product nA*nB*d with
    nA = ceil(P/2), nB = floor(P/2), P = n_in - 1 patch tokens. Plus patch embed and head.
    Ignored, as in single(): LayerNorm, softmax, GELU, biases, key normalisation, the size-weighted mean
    (elementwise), argmax/sort and the log(size) bias addition. With r = 0 it equals single(d, r_img)."""
    p = (r_img // 16) ** 2
    tot = p * 768 * d + d * num_classes
    for n_in, n_out in merge_counts(r_img, r, start, depth):
        tot += 4 * n_in * d * d + 2 * n_in * n_in * d + 8 * n_out * d * d
        if n_out < n_in:
            P = n_in - 1
            tot += ((P + 1) // 2) * (P // 2) * d
    return tot


def flop_macs(model, r_img=224):
    """MACs measured by torch.utils.flop_counter.FlopCounterMode (FLOPs / 2) on a 1x3xRxR zero input in
    eval mode, no grad. Fused attention (timm fused_attn, which calls SDPA) is switched off during the
    count, because FlopCounterMode on CPU does not count the CPU SDPA kernel. The explicit matmul path
    is the same arithmetic. The flag is restored afterwards. The counter counts matmul and convolution
    MACs only. Biases, norms, activations and elementwise operations are not counted."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    saved = [(m, m.fused_attn) for m in model.modules() if hasattr(m, "fused_attn")]
    was_training = model.training
    p = next(model.parameters())
    try:
        for m, _ in saved:
            m.fused_attn = False
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(torch.zeros(1, 3, r_img, r_img, device=p.device, dtype=p.dtype))
        return int(fc.get_total_flops()) // 2
    finally:
        for m, f in saved:
            m.fused_attn = f
        model.train(was_training)


FORMULA_MERGE_AND_TIMM = FORMULA + ("\nToken merging (merge mode): per block 4*n_in*d^2 + 2*n_in^2*d + 8*n_out*d^2, n_in/n_out = "
                           "tokens before/after the merge in that block, plus nA*nB*d for the key similarity in merging "
                           "blocks. timm-single: torch FlopCounterMode on the reparameterised model in eval mode "
                           "(1x3x224x224), MACs = FLOPs / 2.")

def moe_step(d, n, k, hard=False, hidden=None):
    """One MoELoop step on n tokens: attention 4*n*d^2 + 2*n^2*d, one MLP pass 2*n*d*h (h = 4d), the
    per-image weight mixing k * (MLP parameter count 2*d*h + h + d) (zero when hard or k = 1), and the
    gate Linear d*k on the cls token (zero when k = 1: no router)."""
    h = 4 * d if hidden is None else hidden
    mix = 0 if (hard or k == 1) else k * (2 * d * h + h + d)
    gate = d * k if k > 1 else 0
    return 4 * n * d * d + 2 * n * n * d + 2 * n * d * h + mix + gate


def moeloop_alone(d, r, steps, k, hard=False, num_classes=45):
    """MoELoop run for `steps` steps with one head: patch embed + steps * moe_step + head.
    With k = 1 it equals depth_alone(d, r, steps)."""
    p = (r // 16) ** 2
    return p * 768 * d + steps * moe_step(d, p + 1, k, hard) + d * num_classes


def moeloop_schedule(d, r, schedule, k, hard=False, num_classes=45):
    """Cumulative MACs when an image leaves at the j-th exit of `schedule` (steps, increasing). A later
    exit continues from the earlier state. Every exit check costs one head, so exit j pays j+1 heads."""
    s = [int(e) for e in schedule]
    assert s == sorted(set(s)) and s[0] >= 1 and s[-1] <= 12
    p = (r // 16) ** 2
    return [p * 768 * d + e * moe_step(d, p + 1, k, hard) + (j + 1) * d * num_classes for j, e in enumerate(s)]


FORMULA_MOE_LOOP = FORMULA + ("\nMoELoop (moeloop mode): per step 4*n*d^2 + 2*n^2*d (attention) + 8*n*d^2 (one MLP pass) "
                           "+ K*(2*d*4d + 4d + d) per image for mixing the K expert MLPs (0 with --moe-hard at "
                           "evaluation or K = 1) + d*K for the gate on the cls token (0 for K = 1). Exit j of a "
                           "schedule pays patch embed + steps up to that exit + (j+1) heads.")


def recloop_exit_head(d, num_classes=45):
    """RecLoop exit head: Linear(2d, num_classes) on concat(cls, mean of patch tokens). The token mean
    and the LayerNorm are not counted (elementwise operations and reductions, as LayerNorm in single())."""
    return 2 * d * num_classes


def recloop_alone(d, r, exit_rec=None, num_classes=45):
    """RecLoop leaving at one output and checking nothing else: patch embed + (1 + exit_rec) blocks +
    one exit head. exit_rec=None is the final output (12 blocks + final head = single(d, r)).
    Shared or per-recursion weights do not change MACs. LoRA is folded (no extra MACs)."""
    p = (r // 16) ** 2
    if exit_rec is None:
        return single(d, r, num_classes)
    e = int(exit_rec)
    assert 1 <= e <= 9
    return blocks(d, p + 1, 1 + e) + p * 768 * d + recloop_exit_head(d, num_classes)


def recloop_schedule(d, r, exit_recs, num_classes=45):
    """Cumulative MACs when an image leaves at the j-th exit of the schedule exit_recs (+ final):
    patch embed + blocks up to that exit (computed once) + every exit head checked so far (j + 1
    exit heads). Leaving at the final output pays 12 blocks + all len(exit_recs) exit heads + the
    final head."""
    s = [int(e) for e in exit_recs]
    assert s == sorted(set(s)) and all(1 <= e <= 9 for e in s)
    p = (r // 16) ** 2
    base, hx = p * 768 * d, recloop_exit_head(d, num_classes)
    out = [base + blocks(d, p + 1, 1 + e) + (j + 1) * hx for j, e in enumerate(s)]
    out.append(base + blocks(d, p + 1, 12) + len(s) * hx + d * num_classes)
    return out


def kv_saving(d, n):
    """MACs skipped per attention that reuses keys and values: the k and v projections, 2*n*d^2."""
    return 2 * n * d * d


def blockloop_alone(d, r, cfg, loops, kv_reuse=False, num_classes=45):
    """BlockLoop (H, M, L, Tn) run for `loops` passes, tail once, one head: patch embed + (H + loops*M +
    Tn) blocks - kv saving on the (loops - 1)*M reusing attentions + head. loops = L gives 12 blocks."""
    H, M, L, Tn = (int(v) for v in cfg)
    assert H + M * L + Tn == 12 and 1 <= int(loops) <= L
    p = (r // 16) ** 2
    n = p + 1
    tot = p * 768 * d + blocks(d, n, H + int(loops) * M + Tn) + d * num_classes
    return tot - (kv_saving(d, n) * (int(loops) - 1) * M if kv_reuse else 0)


def blockloop_schedule(d, r, cfg, loop_counts, kv_reuse=False, num_classes=45):
    """Loop-count exit: cumulative MACs when an image leaves at the j-th checked loop count of
    loop_counts (increasing, last = the deepest pass run). The middle block runs once per pass. Its
    state is carried and never recomputed. The tail blocks and the head run every time a loop count is
    checked, so leaving at check j pays (j + 1) tails and (j + 1) heads."""
    H, M, L, Tn = (int(v) for v in cfg)
    s = [int(c) for c in loop_counts]
    assert H + M * L + Tn == 12 and s == sorted(set(s)) and s[0] >= 1 and s[-1] <= L
    p = (r // 16) ** 2
    n = p + 1
    out = []
    for j, c in enumerate(s):
        tot = p * 768 * d + blocks(d, n, H + c * M) + (j + 1) * (blocks(d, n, Tn) + d * num_classes)
        out.append(tot - (kv_saving(d, n) * (c - 1) * M if kv_reuse else 0))
    return out


FORMULA_SHARED_LOOPS = FORMULA + ("\nRecLoop (recloop mode): every recursion is one full block (12*n*d^2 + 2*n^2*d); exit heads "
                           "Linear(2d, 45) = 2*d*45 MACs (token mean and LayerNorm not counted); LoRA folded, no "
                           "extra MACs. Leaving at the j-th exit of a schedule pays patch embed + blocks up to it + "
                           "(j+1) exit heads; the final output pays 12 blocks + all exit heads + d*45. BlockLoop "
                           "(blockloop mode): head, middle passes and tail are full blocks; kv reuse removes 2*n*d^2 "
                           "per middle attention in passes 2..L; with the loop-count exit every check runs the tail "
                           "blocks and the head again (cumulative).")


if __name__ == "__main__":
    print(f"ViT-B/224 {REF:,}  ViT-S/224 {single(384, 224):,}  ViT-Ti/224 {single(192, 224):,}")
    for keep in (0.5, 0.7):
        for carry in ("none", "cls", "cls+patch"):
            r = rloop(384, keep=keep, carry=carry)
            print(f"ViT-S RLoop keep {keep} carry {carry}: pass1 {r['pass1'] / REF:.4f}, "
                  f"pass2 cumulative {r['pass2_cum'] / REF:.4f} of ViT-B/224")
