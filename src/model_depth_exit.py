"""Depth-exit ViT (--mode depth) and nested-width two-pass ViT (--mode wloop).

DepthViT: one timm ViT at 224. exits(x, ns) runs the blocks once. After block n, for every n in ns,
          it applies the shared final norm and head to the tokens (timm forward_head pools the cls
          token). A later exit continues from the state of the earlier one, so nothing is recomputed.
WLoop:    one timm ViT-S. Its first D/2 channels, first H/2 heads and first half of the MLP hidden
          units form a narrow sub-network that has the shape of ViT-Ti (192 channels, 3 heads of 64,
          MLP 768). Every narrow weight is a differentiable slice of the full weight, so gradients
          reach the shared parameters. Sliced tensors: patch embed, cls token, pos embed, qkv per
          head, proj, fc1, fc2, LayerNorm weight and bias.
          The narrow pass has its own 192-d final norm (norm_n) and head (head_n).
          Pass 1 is the narrow sub-network at the input resolution. Pass 2 is the full-width model
          (plain timm).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_two_pass import create_vit

EVAL_EXITS = (6, 8, 10, 12)
SCHEDULES = ((8, 12), (6, 12), (6, 8, 10, 12))


def _load_state(path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    return st.get("model", st)


class DepthViT(nn.Module):
    def __init__(self, arch="vit_tiny_patch16_224", num_classes=45):
        super().__init__()
        self.vit = create_vit(arch, num_classes)
        self.depth = len(self.vit.blocks)

    def load_vit(self, path):
        self.vit.load_state_dict(_load_state(path), strict=True)

    def head(self, t):
        m = self.vit
        return m.forward_head(m.norm(t))

    def exits(self, x, ns):
        """Returns [logits after block n for n in sorted(ns)] from one forward pass."""
        ns = sorted(set(int(n) for n in ns))
        assert ns and 1 <= ns[0] and ns[-1] <= self.depth
        m = self.vit
        t = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(x))))
        out = []
        for i, blk in enumerate(m.blocks[:ns[-1]]):
            t = blk(t)
            if i + 1 in ns:
                out.append(self.head(t))
        return out

    def forward(self, x, n):
        """Training pass: (logits truncated after n blocks, logits of the full model)."""
        if n == self.depth:
            lg = self.exits(x, [n])[0]
            return lg, lg
        return tuple(self.exits(x, [n, self.depth]))

    def single(self, x):
        return self.vit(x)


def _assert_plain_vit(m):
    ident = nn.Identity
    assert m.global_pool == "token" and m.num_prefix_tokens == 1 and not m.no_embed_class
    for mod in (m.norm_pre, m.fc_norm, m.patch_embed.norm):
        assert isinstance(mod, ident)
    for b in m.blocks:
        a = b.attn
        for mod in (b.ls1, b.ls2, a.q_norm, a.k_norm, getattr(a, "norm", ident()), b.mlp.norm):
            assert isinstance(mod, ident), "wloop supports plain ViT blocks only"
        assert getattr(a, "gate", None) is None


class WLoop(nn.Module):
    def __init__(self, arch="vit_small_patch16_224", num_classes=45):
        super().__init__()
        self.vit = create_vit(arch, num_classes)
        m = self.vit
        _assert_plain_vit(m)
        D, H, nh = m.embed_dim, m.blocks[0].mlp.fc1.out_features, m.blocks[0].attn.num_heads
        assert D % 2 == 0 and H % 2 == 0 and nh % 2 == 0
        self.D, self.H, self.dn, self.hn, self.nh_n = D, H, D // 2, H // 2, nh // 2
        self.head_dim = m.blocks[0].attn.head_dim
        assert self.nh_n * self.head_dim == self.dn
        self.norm_n = nn.LayerNorm(self.dn, eps=m.norm.eps)
        self.head_n = nn.Linear(self.dn, num_classes)
        self.reset_narrow_head_from_slice()

    # ---- slicing -------------------------------------------------------------------------------
    def _dim_index(self, size, device):
        D, dn, H, hn = self.D, self.dn, self.H, self.hn
        if size == 3 * D:  # qkv rows: [q heads | k heads | v heads], keep the first nh/2 heads of each
            return torch.cat([torch.arange(j * D, j * D + dn, device=device) for j in range(3)])
        if size == D:
            return torch.arange(dn, device=device)
        if size == H:
            return torch.arange(hn, device=device)
        return None

    def nar(self, p):
        """Differentiable narrow view of full parameter p (index_select per sliced dim)."""
        for dim, size in enumerate(p.shape):
            idx = self._dim_index(size, p.device)
            if idx is not None:
                p = p.index_select(dim, idx)
        return p

    def _narrow_names(self):
        """Names of the shared full-model parameters used by pass 1 (final norm and head excluded)."""
        return [k for k, _ in self.vit.named_parameters() if not k.startswith(("norm.", "head."))]

    @torch.no_grad()
    def narrow_state_dict(self):
        """State dict of a standalone narrow timm ViT (for example vit_tiny_patch16_224) equal to pass 1."""
        P = dict(self.vit.named_parameters())
        sd = {k: self.nar(P[k]).detach().clone() for k in self._narrow_names()}
        sd.update({"norm.weight": self.norm_n.weight.detach().clone(), "norm.bias": self.norm_n.bias.detach().clone(),
                   "head.weight": self.head_n.weight.detach().clone(), "head.bias": self.head_n.bias.detach().clone()})
        return sd

    @torch.no_grad()
    def reset_narrow_head_from_slice(self):
        m = self.vit
        self.norm_n.weight.copy_(m.norm.weight[:self.dn]); self.norm_n.bias.copy_(m.norm.bias[:self.dn])
        self.head_n.weight.copy_(m.head.weight[:, :self.dn]); self.head_n.bias.copy_(m.head.bias)

    @torch.no_grad()
    def load_narrow(self, sd):
        """Write a narrow state dict (shape of ViT-Ti) into the slice and into norm_n and head_n."""
        P = dict(self.vit.named_parameters())
        names = self._narrow_names()
        extra = set(sd) - set(names) - {"norm.weight", "norm.bias", "head.weight", "head.bias"}
        missing = set(names) - set(sd)
        assert not extra and not missing, (sorted(extra), sorted(missing))
        for k in names:
            p, w = P[k], sd[k]
            idx = [self._dim_index(s, p.device) for s in p.shape]
            idx = [torch.arange(s, device=p.device) if ix is None else ix for s, ix in zip(p.shape, idx)]
            assert tuple(len(ix) for ix in idx) == tuple(w.shape), (k, tuple(w.shape))
            p[torch.meshgrid(*idx, indexing="ij")] = w.to(p.dtype)
        self.norm_n.weight.copy_(sd["norm.weight"]); self.norm_n.bias.copy_(sd["norm.bias"])
        self.head_n.weight.copy_(sd["head.weight"]); self.head_n.bias.copy_(sd["head.bias"])

    def load_vit(self, path):
        """Load the full model from a fine-tuned checkpoint. The narrow norm and head are sliced from it again."""
        self.vit.load_state_dict(_load_state(path), strict=True)
        self.reset_narrow_head_from_slice()

    def load_tiny(self, path):
        self.load_narrow(_load_state(path))

    # ---- passes --------------------------------------------------------------------------------
    def pass1(self, x):
        m, nar, dn = self.vit, self.nar, self.dn
        pe = m.patch_embed.proj
        t = F.conv2d(x, nar(pe.weight), nar(pe.bias), stride=pe.stride, padding=pe.padding)
        t = t.flatten(2).transpose(1, 2)
        B, N = t.shape[0], t.shape[1] + 1
        pos = nar(m.pos_embed)
        assert pos.shape[1] == N, "wloop pass 1 runs at the pos-embed resolution only"
        t = torch.cat([nar(m.cls_token).expand(B, -1, -1), t], 1) + pos
        for blk in m.blocks:
            a = blk.attn
            h = F.layer_norm(t, (dn,), nar(blk.norm1.weight), nar(blk.norm1.bias), blk.norm1.eps)
            qkv = F.linear(h, nar(a.qkv.weight), nar(a.qkv.bias))
            q, k, v = qkv.reshape(B, N, 3, self.nh_n, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
            att = ((q * a.scale) @ k.transpose(-2, -1)).softmax(-1)
            o = (a.attn_drop(att) @ v).transpose(1, 2).reshape(B, N, dn)
            t = t + a.proj_drop(F.linear(o, nar(a.proj.weight), nar(a.proj.bias)))
            h = F.layer_norm(t, (dn,), nar(blk.norm2.weight), nar(blk.norm2.bias), blk.norm2.eps)
            mlp = blk.mlp
            h = mlp.drop1(mlp.act(F.linear(h, nar(mlp.fc1.weight), nar(mlp.fc1.bias))))
            t = t + mlp.drop2(F.linear(h, nar(mlp.fc2.weight), nar(mlp.fc2.bias)))
        return self.head_n(m.head_drop(self.norm_n(t)[:, 0]))

    def pass2(self, x):
        return self.vit(x)

    def forward(self, x):
        return self.pass1(x), self.pass2(x)

    def single(self, x):
        return self.vit(x)
