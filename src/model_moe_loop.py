"""MoE loop (--mode moeloop): a 12-step ViT with shared attention groups and K expert MLPs that a
router mixes per image (class MoELoop).

Step t (0-based) of the T = 12 steps:
  x = x + s_attn[t] * Attn_{g(t)}(LN1_t(x))             attention group g(t) = floor(t * A / T)
  a = softmax(table[t] + Gate(x[:, 0]))                  per image. x[:, 0] is the cls token after the
                                                         attention sub-layer (residual stream, not
                                                         normalised)
  W = sum_k a_k W_k (fc1 and fc2 weights and biases)     one mixed MLP per image
  x = x + s_mlp[t] * fc2_W(GELU(fc1_W(LN2_t(x))))        one batched-matmul MLP pass over all tokens
All steps share the K expert MLPs (d -> 4d -> d, with biases). The steps of a group share one of the
A attention modules. Every step keeps its own two LayerNorms and two scalar residual scales (init 1).
With K = 1 there is no router: no table and no gate Linear, because a softmax over one expert is
constant.
hard=True (evaluation only, model.eval()): every image uses the arg-max expert of the same gate
logits in place of the mixture. Training always mixes.
Exits: every step n in exit_steps (T is always included) has its own final LayerNorm and Linear head
on the cls token. A later exit continues from the state of the earlier one.

Initialisation from a fine-tuned timm ViT (init_from_vit):
  The patch embed, the cls token and the pos embed are copied.
  LN1_t and LN2_t are norm1 and norm2 of block t. The scales are 1.
  Attention group j and expert j are the mean (init="mean") or the first member (init="first") of
  the blocks in the contiguous group {t : floor(t * n_groups / T) = j}.
  table[t, expert group of t] = gate_init (default 16). Every other table entry and the gate Linear
  are 0.
  Every exit norm and head is a copy of the final norm and head.
  With K = A = 12 this is the plain ViT up to the softmax leak 1 - p = 11 / (11 + e^g) per step,
  which is 1.2e-6 at g = 16. The default 16 keeps the logit difference to the plain ViT below 1e-4.
  With 12 the leak is 6.8e-5 per step and the difference reached 1.2e-4 on a ViT-Ti with random
  weights.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_depth_exit import _assert_plain_vit
from model_two_pass import create_vit

ATTN_GROUP_CHOICES = (12, 6, 4, 3, 2, 1)
INIT_CHOICES = ("mean", "first")
DEPLOY_STEPS = (6, 8, 10, 12)


def group_of(t, n_groups, T=12):
    """Contiguous group index of step t (0-based) when T steps are split into n_groups groups."""
    return (int(t) * int(n_groups)) // int(T)


def group_members(j, n_groups, T=12):
    return [t for t in range(T) if group_of(t, n_groups, T) == j]


def moe_schedules(exits):
    """Exit schedules swept at evaluation: all exits, and every (e, T) pair."""
    ex = sorted(set(int(e) for e in exits))
    out = [tuple(ex)]
    for e in ex[:-1]:
        if (e, ex[-1]) not in out:
            out.append((e, ex[-1]))
    return out


def _load_state(path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    return st.get("model", st)


class MoELoop(nn.Module):
    NO_DECAY_SUFFIXES = ("gate_table", "fc1_b", "fc2_b", "scale_attn", "scale_mlp")

    def __init__(self, arch="vit_tiny_patch16_224", num_classes=45, k=12, attn_groups=12, exit_steps=None,
                 init="mean", gate_init=16.0, hard=False):
        super().__init__()
        src = create_vit(arch, num_classes)
        _assert_plain_vit(src)
        T = len(src.blocks)
        assert init in INIT_CHOICES and 1 <= int(k) <= T and 1 <= int(attn_groups) <= T
        d, hdim = src.embed_dim, src.blocks[0].mlp.fc1.out_features
        assert isinstance(src.blocks[0].mlp.act, nn.GELU) and src.blocks[0].mlp.act.approximate == "none"
        self.arch, self.num_classes, self.T, self.K, self.A = arch, num_classes, T, int(k), int(attn_groups)
        self.d, self.hdim, self.init_mode, self.gate_init, self.hard = d, hdim, init, float(gate_init), bool(hard)
        ex = sorted(set(int(e) for e in (exit_steps or [])) | {T})
        assert 1 <= ex[0] and ex[-1] == T, ex
        self.exit_steps = tuple(ex)
        self.attn_index = [group_of(t, self.A, T) for t in range(T)]
        self.expert_index = [group_of(t, self.K, T) for t in range(T)]
        self.attn = nn.ModuleList(copy.deepcopy(src.blocks[group_members(j, self.A, T)[0]].attn)
                                  for j in range(self.A))
        self.norm1 = nn.ModuleList(copy.deepcopy(b.norm1) for b in src.blocks)
        self.norm2 = nn.ModuleList(copy.deepcopy(b.norm2) for b in src.blocks)
        self.scale_attn = nn.Parameter(torch.ones(T))
        self.scale_mlp = nn.Parameter(torch.ones(T))
        K = self.K
        self.fc1_w = nn.Parameter(torch.zeros(K, hdim, d))
        self.fc1_b = nn.Parameter(torch.zeros(K, hdim))
        self.fc2_w = nn.Parameter(torch.zeros(K, d, hdim))
        self.fc2_b = nn.Parameter(torch.zeros(K, d))
        if K > 1:
            self.gate_table = nn.Parameter(torch.zeros(T, K))
            self.gate = nn.Linear(d, K)
        else:
            self.gate_table, self.gate = None, None
        self.exit_norm = nn.ModuleDict({str(n): copy.deepcopy(src.norm) for n in ex})
        self.exit_head = nn.ModuleDict({str(n): copy.deepcopy(src.head) for n in ex})
        self.vit = src
        self.init_from_vit(src)
        # The embedding stays in self.vit. Its blocks, final norm and head are not used and are removed.
        src.blocks, src.norm, src.head = nn.ModuleList(), nn.Identity(), nn.Identity()

    # ---- initialisation ------------------------------------------------------------------------
    @torch.no_grad()
    def init_from_vit(self, vit, init=None):
        """Copy or merge a fine-tuned plain timm ViT into the loop. See the module docstring."""
        init = init or self.init_mode
        assert init in INIT_CHOICES
        blocks, T = vit.blocks, self.T
        assert len(blocks) == T and vit.embed_dim == self.d

        def pick(ts):
            return torch.stack([t.detach().float() for t in ts]).mean(0) if init == "mean" else ts[0].detach().clone()

        if vit is not self.vit:
            self.vit.patch_embed.load_state_dict(vit.patch_embed.state_dict(), strict=True)
            self.vit.cls_token.copy_(vit.cls_token)
            self.vit.pos_embed.copy_(vit.pos_embed)
        for t, b in enumerate(blocks):
            self.norm1[t].load_state_dict(b.norm1.state_dict(), strict=True)
            self.norm2[t].load_state_dict(b.norm2.state_dict(), strict=True)
        self.scale_attn.fill_(1.0)
        self.scale_mlp.fill_(1.0)
        for j in range(self.A):
            sds = [blocks[t].attn.state_dict() for t in group_members(j, self.A, T)]
            self.attn[j].load_state_dict({k: pick([s[k] for s in sds]) for k in sds[0]}, strict=True)
        for j in range(self.K):
            mem = [blocks[t].mlp for t in group_members(j, self.K, T)]
            self.fc1_w[j] = pick([m.fc1.weight for m in mem])
            self.fc1_b[j] = pick([m.fc1.bias for m in mem])
            self.fc2_w[j] = pick([m.fc2.weight for m in mem])
            self.fc2_b[j] = pick([m.fc2.bias for m in mem])
        if self.K > 1:
            self.gate_table.zero_()
            for t in range(T):
                self.gate_table[t, self.expert_index[t]] = self.gate_init
            self.gate.weight.zero_()
            self.gate.bias.zero_()
        for n in self.exit_steps:
            self.exit_norm[str(n)].load_state_dict(vit.norm.state_dict(), strict=True)
            self.exit_head[str(n)].load_state_dict(vit.head.state_dict(), strict=True)

    def load_vit(self, path):
        """Initialise from a fine-tuned plain ViT checkpoint (same arch)."""
        v = create_vit(self.arch, self.num_classes)
        v.load_state_dict(_load_state(path), strict=True)
        self.init_from_vit(v)

    # ---- forward -------------------------------------------------------------------------------
    def embed(self, x):
        m = self.vit
        return m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(x))))

    def gate_logits(self, t, cls):
        return self.gate_table[t] + self.gate(cls)

    def mixed_weights(self, t, cls):
        """(w1, b1, w2, b2) for step t. K = 1: the expert itself (2-D weights). Otherwise one set per
        image (B, ...): the soft mixture, or the arg-max expert when hard and in eval mode."""
        if self.K == 1:
            return self.fc1_w[0], self.fc1_b[0], self.fc2_w[0], self.fc2_b[0]
        lg = self.gate_logits(t, cls)
        if self.hard and not self.training:
            i = lg.argmax(-1)
            return self.fc1_w[i], self.fc1_b[i], self.fc2_w[i], self.fc2_b[i]
        a = lg.float().softmax(-1)
        return (torch.einsum("bk,khd->bhd", a, self.fc1_w), a @ self.fc1_b,
                torch.einsum("bk,kdh->bdh", a, self.fc2_w), a @ self.fc2_b)

    @staticmethod
    def mlp(h, w1, b1, w2, b2):
        if w1.dim() == 2:
            return F.linear(F.gelu(F.linear(h, w1, b1)), w2, b2)
        z = torch.bmm(h, w1.transpose(1, 2).to(h.dtype)) + b1[:, None, :].to(h.dtype)
        z = F.gelu(z)
        return torch.bmm(z, w2.transpose(1, 2).to(z.dtype)) + b2[:, None, :].to(z.dtype)

    def step(self, t, x):
        x = x + self.scale_attn[t] * self.attn[self.attn_index[t]](self.norm1[t](x))
        w = self.mixed_weights(t, x[:, 0])
        return x + self.scale_mlp[t] * self.mlp(self.norm2[t](x), *w)

    def head(self, n, x):
        k = str(int(n))
        return self.exit_head[k](self.exit_norm[k](x[:, 0]))

    def exits(self, x, ns=None):
        """Logits after step n for n in sorted(ns) (default: every exit), one pass."""
        ns = self.exit_steps if ns is None else sorted(set(int(n) for n in ns))
        assert ns and all(str(n) in self.exit_head for n in ns), (ns, self.exit_steps)
        t, out = self.embed(x), []
        for s in range(ns[-1]):
            t = self.step(s, t)
            if s + 1 in ns:
                out.append(self.head(s + 1, t))
        return out

    def forward(self, x, steps=None):
        """Fixed number of steps. Uses the exit head of that step, or the step-T head if it has none."""
        n = self.T if steps is None else int(steps)
        assert 1 <= n <= self.T
        t = self.embed(x)
        for s in range(n):
            t = self.step(s, t)
        return self.head(n if str(n) in self.exit_head else self.T, t)

    def single(self, x):
        return self.forward(x)


def deploy_moeloop(model, a, res=None, depth=None):
    """Fixed-step inference graph (position table cached for res, model modified in place). Soft or
    hard as set in model.hard. Returns the same dict as model_merge_and_timm.deploy."""
    import macs as M
    from model_merge_and_timm import _Call, fix_embed, n_params
    res = int(res or a.res)
    n = model.T if depth is None else int(depth)
    if not 1 <= n <= model.T:
        raise ValueError(f"depth (steps) must lie in 1..{model.T}")
    fix_embed(model, res)
    mod = _Call(model, lambda x: model(x, n))
    head = n if n in model.exit_steps else model.T
    mix = "hard (arg-max expert)" if (model.hard and model.K > 1) else "soft" if model.K > 1 else "single expert"
    return {"res": res, "depth": n, "module": mod, "inputs": [(1, 3, res, res)], "params": n_params(model),
            "macs": M.moeloop_alone(model.d, res, n, model.K, hard=model.hard, num_classes=model.num_classes),
            "desc": f"{a.arch} moeloop K={model.K} A={model.A} {mix}, {n} steps at {res}, head of step {head}"}
