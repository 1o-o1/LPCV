"""Two-pass ViT (--mode rloop): pass 1 at low resolution selects the patch tokens that pass 2
processes at high resolution. Both passes use the same weights (class RLoop).

Pass 1: image at r1 (default 112). timm resamples the position embedding (dynamic_img_size=True).
        Returns logits1, the cls-to-patch attention of the last block (mean over heads, detached)
        and the final normalised tokens (not detached, used by the carry path).
Pass 2: image at r2 (default 224). Keeps the top-k patch tokens ranked by the pass-1 attention map,
        which is bilinearly upsampled from the r1/16 grid to the r2/16 grid. With --select random
        it keeps k random tokens. Position embeddings are added before selection, so every kept
        token has the embedding of its own grid position. Optional latent carry, zero-initialised:
          cls:       pass-1 final cls token -> Linear -> added to the pass-2 cls token
          cls+patch: also pass-1 final patch tokens, upsampled to the r2/16 grid, gathered at the
                     kept positions -> second Linear -> added to the kept patch tokens
        The carry is added after norm_pre, before block 0.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CARRY_CHOICES = ("none", "cls", "cls+patch")
SELECT_CHOICES = ("attn", "random")


def create_vit(arch, num_classes=45, dynamic=True):
    import timm
    return timm.create_model(arch, pretrained=False, num_classes=num_classes, dynamic_img_size=dynamic)


def n_kept(r2, keep):
    g2 = (r2 // 16) ** 2
    return g2 if keep >= 1.0 else max(1, int(round(keep * g2)))


def _attn_with_cls(a, x):
    """Same computation as timm Attention.forward (non-fused path). Also returns the cls-to-patch
    attention. Attributes added in later timm releases (gate, attn_dim, norm) are optional, so older
    timm releases work."""
    B, N, C = x.shape
    gate = a.gate(x).sigmoid() if getattr(a, "gate", None) is not None else None
    head_dim = getattr(a, "head_dim", C // a.num_heads)
    qkv = a.qkv(x).reshape(B, N, 3, a.num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = a.q_norm(q), a.k_norm(k)
    att = ((q * a.scale) @ k.transpose(-2, -1)).softmax(-1)
    cls_att = att[:, :, 0, 1:].float().mean(1)  # B, N-1
    att = a.attn_drop(att)
    o = (att @ v).transpose(1, 2).reshape(B, N, getattr(a, "attn_dim", a.num_heads * head_dim))
    if getattr(a, "norm", None) is not None:
        o = a.norm(o)
    if gate is not None:
        o = o * gate
    return a.proj_drop(a.proj(o)), cls_att


def _block_with_cls(blk, x):
    y, cls_att = _attn_with_cls(blk.attn, blk.norm1(x))
    x = x + blk.drop_path1(blk.ls1(y))
    x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
    return x, cls_att


class RLoop(nn.Module):
    def __init__(self, arch="vit_small_patch16_224", num_classes=45, keep=0.5, select="attn",
                 carry="cls+patch", r1=112, r2=224):
        super().__init__()
        assert select in SELECT_CHOICES and carry in CARRY_CHOICES and 0 < keep <= 1.0
        self.vit = create_vit(arch, num_classes)
        self.keep, self.select, self.carry, self.r1, self.r2 = keep, select, carry, r1, r2
        d = self.vit.embed_dim
        self.carry_cls = nn.Linear(d, d) if carry in ("cls", "cls+patch") else None
        self.carry_patch = nn.Linear(d, d) if carry == "cls+patch" else None
        for lin in (self.carry_cls, self.carry_patch):
            if lin is not None:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def load_vit(self, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        st = st.get("model", st)
        self.vit.load_state_dict(st, strict=True)

    def embed(self, x):
        m = self.vit
        t = m._pos_embed(m.patch_embed(x))
        return m.norm_pre(m.patch_drop(t))

    def pass1(self, x1):
        m = self.vit
        t = self.embed(x1)
        for blk in m.blocks[:-1]:
            t = blk(t)
        t, cls_att = _block_with_cls(m.blocks[-1], t)
        t = m.norm(t)
        return m.forward_head(t), cls_att.detach(), t

    def select_idx(self, imp, generator=None):
        B = imp.shape[0]
        g1, g2 = int(math.isqrt(imp.shape[1])), self.r2 // 16
        k = n_kept(self.r2, self.keep)
        if k == g2 * g2:
            return torch.arange(k, device=imp.device).expand(B, k)
        if self.select == "attn":
            score = F.interpolate(imp.reshape(B, 1, g1, g1), size=(g2, g2), mode="bilinear",
                                  align_corners=False).flatten(1)
        else:
            score = torch.rand(B, g2 * g2, device=imp.device, generator=generator)
        return score.topk(k, dim=1).indices.sort(1).values

    def pass2_tokens(self, x2, idx, feats1=None):
        """Token sequence fed to block 0: cls + kept patches (with carry if enabled)."""
        t = self.embed(x2)
        cls, pt = t[:, :1], t[:, 1:]
        d = pt.shape[-1]
        pt = torch.gather(pt, 1, idx[..., None].expand(-1, -1, d))
        if self.carry_cls is not None and feats1 is not None:
            cls = cls + self.carry_cls(feats1[:, :1])
        if self.carry_patch is not None and feats1 is not None:
            p1 = feats1[:, 1:]
            B, n1, _ = p1.shape
            g1, g2 = int(math.isqrt(n1)), self.r2 // 16
            up = F.interpolate(p1.transpose(1, 2).reshape(B, d, g1, g1), size=(g2, g2), mode="bilinear",
                               align_corners=False).flatten(2).transpose(1, 2)
            up = torch.gather(up, 1, idx[..., None].expand(-1, -1, d))
            pt = pt + self.carry_patch(up)
        return torch.cat([cls, pt], 1)

    def pass2(self, x2, idx, feats1=None):
        m = self.vit
        t = self.pass2_tokens(x2, idx, feats1)
        for blk in m.blocks:
            t = blk(t)
        return m.forward_head(m.norm(t))

    def forward(self, x1, x2, generator=None):
        logits1, imp, feats1 = self.pass1(x1)
        idx = self.select_idx(imp, generator)
        logits2 = self.pass2(x2, idx, feats1 if self.carry != "none" else None)
        return logits1, logits2

    def single(self, x):
        return self.vit(x)
