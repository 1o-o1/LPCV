"""Token-merging ViT (--mode merge) and a wrapper for any timm classifier (--mode timm-single).
The function deploy() builds the fixed inference graph of any mode for export and timing.

MergeViT:
  One timm ViT with dynamic_img_size=True. The model and the state-dict keys are the same as in
  single mode.
  Every block i runs attention on the current tokens. log(size) of each key token is added to the
  attention logits. size is the number of original patches that a token stands for, so the bias is
  log 1 = 0 before any merge.
  If merge_r > 0 and i >= merge_start, the tokens are merged between the attention and the MLP
  sub-layer:
    1. The cls token is excluded and stays token 0.
    2. The patch tokens are split by position into set A (patch positions 0, 2, 4, ...) and set B
       (1, 3, 5, ...).
    3. The attention keys of the block (the key vector of each token, all heads concatenated) give
       a cosine similarity A x B. Every A token is matched to its most similar B token.
    4. The r A tokens with the highest match similarity are merged into their B partner by the
       size-weighted mean. Their sizes are added to the size of the partner.
  r is capped at (number of patch tokens) // 2. Output order: cls, the kept A tokens in their
  original order, the B tokens. The MLP then runs on the reduced set. Merging is active in training
  and in evaluation with the same schedule. Classification uses the cls token, as in timm.

TimmSingle: timm.create_model(arch, num_classes=45). For deployment (ONNX, latency, MACs), models
  with a reparameterisation (RepViT, FastViT) are converted by timm.utils.reparameterize_model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_two_pass import create_vit

FULL_RES = 224


# ------------------------------------------------------------------ token merging
def merge_attention(a, x, size=None):
    """timm Attention on x with log(size) added to the logits of every key. Returns (output, keys).
    keys are the key vectors per token with all heads concatenated (B, N, heads * head_dim).
    Uses SDPA when a.fused_attn is set, as timm does. Otherwise it uses the explicit softmax path."""
    assert getattr(a, "gate", None) is None, "gated attention not supported"
    B, N, C = x.shape
    qkv = a.qkv(x).reshape(B, N, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = a.q_norm(q), a.k_norm(k)
    bias = None if size is None else size.log()[:, None, None, :]
    if getattr(a, "fused_attn", False):
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias.to(q.dtype),
                                           dropout_p=a.attn_drop.p if a.training else 0.0)
    else:
        att = (q * a.scale) @ k.transpose(-2, -1)
        if bias is not None:
            att = att + bias.to(att.dtype)
        o = a.attn_drop(att.softmax(-1)) @ v
    o = o.transpose(1, 2).reshape(B, N, -1)
    o = a.norm(o) if getattr(a, "norm", None) is not None else o
    keys = k.transpose(1, 2).reshape(B, N, -1)
    return a.proj_drop(a.proj(o)), keys


def merge_r_eff(n_tokens, r):
    """Tokens removed by one merge step on n_tokens (cls included)."""
    return max(0, min(int(r), (n_tokens - 1) // 2))


def bipartite_merge(x, size, keys, r):
    """x (B, N, C) with cls at index 0, size (B, N) float, keys (B, N, Ck). Returns (x', size') with
    N - merge_r_eff(N, r) tokens. Weighted sums are computed in float32 and cast back to x.dtype."""
    B, N, C = x.shape
    r = merge_r_eff(N, r)
    if r == 0:
        return x, size
    px, ps = x[:, 1:].float(), size[:, 1:].float()
    kn = F.normalize(keys[:, 1:].float(), dim=-1)
    ka, kb = kn[:, 0::2], kn[:, 1::2]
    sim = ka @ kb.transpose(1, 2)                      # B, nA, nB cosine similarity
    best, match = sim.max(-1)                           # B, nA
    order = best.argsort(-1, descending=True)
    src = order[:, :r]                                  # A tokens merged away
    keep = order[:, r:].sort(-1).values                 # A tokens kept, original order
    dst = match.gather(1, src)                          # their B partners
    xa, xb, sa, sb = px[:, 0::2], px[:, 1::2], ps[:, 0::2], ps[:, 1::2]
    wa = xa * sa[..., None]
    num = (xb * sb[..., None]).scatter_add(1, dst[..., None].expand(-1, -1, C), wa.gather(1, src[..., None].expand(-1, -1, C)))
    sb_new = sb.scatter_add(1, dst, sa.gather(1, src))
    xb_new = num / sb_new[..., None]
    xa_keep = xa.gather(1, keep[..., None].expand(-1, -1, C))
    sa_keep = sa.gather(1, keep)
    x_out = torch.cat([x[:, :1], xa_keep.to(x.dtype), xb_new.to(x.dtype)], 1)
    s_out = torch.cat([size[:, :1].float(), sa_keep, sb_new], 1)
    return x_out, s_out


class MergeViT(nn.Module):
    def __init__(self, arch="vit_tiny_patch16_224", num_classes=45, r=8, start=0, prop_attn=True):
        super().__init__()
        self.vit = create_vit(arch, num_classes)
        m = self.vit
        assert m.global_pool == "token" and m.num_prefix_tokens == 1, "merge needs one cls token, token pooling"
        assert int(r) >= 0 and 0 <= int(start) <= len(m.blocks)
        self.r, self.start, self.prop_attn = int(r), int(start), bool(prop_attn)
        self.last_counts, self.last_size = None, None

    def load_vit(self, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.vit.load_state_dict(st.get("model", st), strict=True)

    def embed(self, x):
        m = self.vit
        return m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(x))))

    def block(self, blk, i, t, size):
        h, keys = merge_attention(blk.attn, blk.norm1(t), size if self.prop_attn else None)
        t = t + blk.drop_path1(blk.ls1(h))
        if self.r > 0 and i >= self.start:
            t, size = bipartite_merge(t, size, keys, self.r)
        t = t + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(t))))
        return t, size

    def forward_features(self, x, depth=None):
        m = self.vit
        t = self.embed(x)
        size = torch.ones(t.shape[0], t.shape[1], device=t.device, dtype=torch.float32)
        counts = []
        for i, blk in enumerate(m.blocks[:depth]):
            n_in = t.shape[1]
            t, size = self.block(blk, i, t, size)
            counts.append((int(n_in), int(t.shape[1])))
        self.last_counts, self.last_size = counts, size
        return m.norm(t)

    def forward(self, x, depth=None):
        return self.vit.forward_head(self.forward_features(x, depth))

    def single(self, x):
        return self.forward(x)


# ------------------------------------------------------------------ any timm classifier
RECIPE_MEAN = RECIPE_STD = (0.5, 0.5, 0.5)  # normalisation of every input in the recipe (teacher included)


class Renorm(nn.Module):
    """Maps an input normalised with the recipe statistics (mean = std = 0.5) to the normalisation
    of the model: x_own = (pixel - mean) / std with pixel = x * 0.5 + 0.5. Buffers are
    non-persistent, so the state-dict keys stay the same. Elementwise only (not counted as MACs)."""

    def __init__(self, mean, std):
        super().__init__()
        m, s = torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)
        rm, rs = torch.tensor(RECIPE_MEAN), torch.tensor(RECIPE_STD)
        self.mean, self.std = [float(v) for v in mean], [float(v) for v in std]
        self.register_buffer("scale", (rs / s).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("shift", ((rm - m) / s).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        return x * self.scale.to(x.dtype) + self.shift.to(x.dtype)


def timm_norm(net):
    cfg = getattr(net, "pretrained_cfg", None) or {}
    return tuple(cfg.get("mean", RECIPE_MEAN)), tuple(cfg.get("std", RECIPE_STD))


class TimmSingle(nn.Module):
    """Wrapper for a timm classifier. The student receives the same recipe-normalised crop as the
    teacher. Inside forward it converts the crop to its own timm normalisation (mean and std of
    pretrained_cfg). Training, evaluation, export and timing therefore use the same conversion."""

    def __init__(self, arch, num_classes=45, pretrained=False):
        super().__init__()
        import timm
        self.arch = arch
        self.net = timm.create_model(arch, pretrained=bool(pretrained), num_classes=num_classes)
        self.renorm = Renorm(*timm_norm(self.net))

    def load_vit(self, path):  # Same name as in the ViT students, so that train.main can call it.
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.net.load_state_dict(st.get("model", st), strict=True)

    def single(self, x):
        return self.net(self.renorm(x))

    def forward(self, x):
        return self.net(self.renorm(x))

    def deploy_copy(self):
        """Fresh copy (built from the state dict, eval mode) with timm reparameterisation applied,
        preceded by the same input conversion (Renorm) as forward."""
        import timm
        from timm.utils.model import reparameterize_model
        net = timm.create_model(self.arch, pretrained=False, num_classes=self.net.num_classes)
        net.load_state_dict(self.net.state_dict(), strict=True)
        net = reparameterize_model(net.eval(), inplace=True).eval()
        return nn.Sequential(Renorm(self.renorm.mean, self.renorm.std), net).eval()


@torch.no_grad()
def pos_table(vit, res):
    """[cls_token + pos[0], pos for every patch] at resolution res, as timm _pos_embed builds it. timm
    resamples the 224 table with bicubic antialias interpolation, which ONNX cannot export. The table
    is computed once, so a deployed graph at a fixed resolution holds it as a constant."""
    g, d = res // 16, vit.embed_dim
    z = torch.zeros(1, g, g, d) if getattr(vit, "dynamic_img_size", False) else torch.zeros(1, g * g, d)
    z = z.to(vit.pos_embed.device, vit.pos_embed.dtype)
    was = vit.training
    vit.eval()
    t = vit._pos_embed(z).detach().clone()
    vit.train(was)
    assert t.shape == (1, g * g + 1, d)
    return t


def embed_with_table(vit, x, table):
    """Same result as vit.norm_pre(vit.patch_drop(vit._pos_embed(vit.patch_embed(x)))) in eval mode."""
    t = vit.patch_embed(x)
    t = t.reshape(t.shape[0], -1, t.shape[-1])
    t = torch.cat([table[:, :1].expand(t.shape[0], -1, -1), t + table[:, 1:]], 1)
    return vit.norm_pre(vit.patch_drop(t))


def fix_embed(model, *res):
    """Deployment only: replace model.embed (models with an embed method) by a version that uses a cached
    position table for each given resolution. Tables are non-persistent buffers, so .to(device) moves them."""
    for r in res:
        model.register_buffer(f"deploy_pos_r{r}", pos_table(model.vit, r), persistent=False)
    model.embed = lambda x: embed_with_table(model.vit, x, getattr(model, f"deploy_pos_r{x.shape[-1]}"))
    return model


class TruncViT(nn.Module):
    """timm ViT truncated after n blocks: embed, blocks[:n], final norm, head (as DepthViT.exits).
    With res given, the position table for res is computed once (pos_table)."""

    def __init__(self, vit, n, res=None):
        super().__init__()
        self.vit, self.n = vit, int(n)
        assert 1 <= self.n <= len(vit.blocks)
        self.register_buffer("pos", pos_table(vit, res) if res else None, persistent=False)

    def forward(self, x):
        m = self.vit
        if self.pos is not None:
            t = embed_with_table(m, x, self.pos)
        else:
            t = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(x))))
        for blk in m.blocks[:self.n]:
            t = blk(t)
        return m.forward_head(m.norm(t))


class _Call(nn.Module):
    def __init__(self, owner, fn):
        super().__init__()
        self.owner, self.fn = owner, fn

    def forward(self, *xs):
        return self.fn(*xs)


def set_fused_attn(module, flag):
    for mod in module.modules():
        if hasattr(mod, "fused_attn"):
            mod.fused_attn = bool(flag)


def n_params(module):
    return int(sum(p.numel() for p in module.parameters()))


def deploy(model, a, res=None, depth=None, wloop_pass=2):
    """Inference graph of a model built by train.build_student, fixed to one input resolution.
    ViT position tables are computed once for that resolution. Models with an embed method are
    modified in place, so use a model loaded for this purpose. Returns dict(module, inputs (list of
    shapes), macs (absolute), params, desc)."""
    import macs as M
    mode = a.mode
    if mode == "moeloop":  # fixed number of steps, soft or hard as set in model.hard
        from model_moe_loop import deploy_moeloop
        return deploy_moeloop(model, a, res, depth)
    if mode in ("recloop", "blockloop"):  # fixed exit (recloop) or fixed loop count (blockloop)
        from model_shared_loops import deploy_shared_loops
        return deploy_shared_loops(model, a, res, depth)
    if mode == "timm-mr":  # reparameterised copy at one resolution
        from model_multires import deploy_timm_mr
        return deploy_timm_mr(model, a, res, depth)
    res =int(res or (a.res if mode not in ("rloop",) else a.r2))
    nblk = len(model.vit.blocks) if hasattr(model, "vit") else None
    if depth is not None and mode in ("timm-single", "wloop", "rloop"):
        raise ValueError(f"--depth is not supported for mode {mode}")
    if depth is not None and not 1 <= int(depth) <= nblk:
        raise ValueError(f"depth must lie in 1..{nblk}")
    out = {"res": res, "depth": None if depth is None else int(depth)}
    if mode == "timm-single":
        net = model.deploy_copy()
        out.update(module=net, inputs=[(1, 3, res, res)], params=n_params(net),
                   macs=M.flop_macs(net, res), desc=f"{a.arch} reparameterised (timm), one pass at {res}")
        out["macs_train_form"] = M.flop_macs(model.net.eval(), res)
        return out
    d = model.vit.embed_dim
    if mode == "merge":
        dep = nblk if depth is None else int(depth)
        fix_embed(model, res)
        mod = _Call(model, lambda x: model(x, dep))
        out.update(module=mod, inputs=[(1, 3, res, res)], params=n_params(model),
                   macs=M.merge(d, res, model.r, model.start, dep),
                   token_counts=M.merge_counts(res, model.r, model.start, dep),
                   desc=f"{a.arch} token merging r={model.r} start={model.start}, {dep} blocks at {res}")
        return out
    if mode in ("single", "mrloop", "depth"):
        dep = nblk if depth is None else int(depth)
        mod = TruncViT(model.vit, dep, res)
        out.update(module=mod, inputs=[(1, 3, res, res)], params=n_params(model.vit),
                   macs=M.depth_alone(d, res, dep), desc=f"{a.arch} {dep} blocks, one pass at {res}")
        return out
    if mode == "wloop":
        if int(wloop_pass) == 1:
            if res != FULL_RES:
                raise ValueError("wloop pass 1 runs at 224 only")
            mod = _Call(model, model.pass1)
            p = sum(v.numel() for v in model.narrow_state_dict().values())
            out.update(module=mod, inputs=[(1, 3, res, res)], params=int(p), macs=M.single(d // 2, res),
                       desc=f"{a.arch} narrow (pass 1) slice at {res}")
        else:
            out.update(module=TruncViT(model.vit, len(model.vit.blocks), res), inputs=[(1, 3, res, res)],
                       params=n_params(model.vit),
                       macs=M.single(d, res), desc=f"{a.arch} full width (pass 2) at {res}")
        return out
    if mode == "rloop":
        if model.select != "attn":
            raise ValueError("rloop export/timing needs --select attn (random selection is not a fixed graph)")
        fix_embed(model, model.r1, model.r2)
        mod = _Call(model, lambda x1, x2: model(x1, x2))
        mc = M.rloop(d, model.r1, model.r2, model.keep, model.carry)
        out.update(module=mod, inputs=[(1, 3, model.r1, model.r1), (1, 3, model.r2, model.r2)],
                   params=n_params(model), macs=mc["pass2_cum"], res=model.r2,
                   desc=f"{a.arch} rloop both passes ({model.r1} then {model.r2}), outputs logits1, logits2")
        return out
    raise ValueError(f"unknown mode {mode}")


__all__ = ["MergeViT", "TimmSingle", "TruncViT", "bipartite_merge", "merge_attention", "merge_r_eff", "deploy",
           "set_fused_attn", "n_params"]
