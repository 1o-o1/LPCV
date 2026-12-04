"""Shared-weight ViT-Ti loops (width D = 192): RecLoop (--mode recloop) and BlockLoop (--mode blockloop),
with their losses, MAC summary and deploy wrapper.

RecLoop (--mode recloop):
  Block 1 (head) and block 12 (tail) are the unshared timm blocks. Blocks 2..11 become 10
  recursions k = 1..10. Recursion k runs the attention half (LN1, qkv, proj) of attention group
  ga(k) and the FFN half (LN2, fc1, fc2) of expert e(k). Both come from fixed contiguous tables
  (rec_table). The assignment is hard. There is no router and nothing is mixed at run time.
    E = --rec-experts in {1, 2, 4, 5, 10}. E = 4 uses the groups 1-2, 3-4, 5-6, 7-10.
    A = --rec-attn in {1, 2, 5, 10}. A = 1 is one shared attention. A = 10 is unshared.
  --rec-step-norm: every recursion has its own LN1 and LN2, taken from its own original block.
  Without this option a recursion uses the LN of its attention group and of its expert.
  --rec-step-lora r: recursion k uses the qkv weight W_qkv + B_qkv[k] A_qkv[k] and the proj weight
  W_proj + B_proj[k] A_proj[k] (rank r, B = 0 at init, A with the default init of nn.Linear).
  fold_lora() stores the summed weights per recursion for deployment (no extra MACs).
  --rec-step-lora-ffn r: the same on the FFN half. Recursion k uses the fc1 weight
  W_fc1 + B_fc1[k] A_fc1[k] and the fc2 weight W_fc2 + B_fc2[k] A_fc2[k], with W from expert e(k)
  (rank r, same init, also folded by fold_lora()). The biases stay shared in both options.
  --rec-lora-init svd (default zero): after the groups are initialised from the plain ViT (after the
  select search), B[k] A[k] is set to the best rank-r approximation (truncated SVD) of (weight of
  block k+1 - group weight used by recursion k), for every weight that has a LoRA. At full rank
  (192 for ViT-Ti) recursion k then has the weight of block k+1.
  Exits follow the recursions in --exit-recs (default 2 4 6, which is after 3, 5 and 7 blocks). An
  exit head is LayerNorm(2D) + Linear(2D, 45) on concat(cls, mean of patch tokens). The Linear is
  zero-initialised. Final output: the tail block, then the final norm and head of the ViT (cls
  token).
  Initialisation from a plain fine-tuned ViT-Ti (init_from_vit):
    "select": every attention group copies the attention half of ONE member block. Every expert
    group copies the FFN half of ONE member block. With a loader (a fixed subset of the TRAINING
    split) a greedy search chooses the member. Groups are visited in order of their first recursion,
    attention before FFN at equal position. Every member is tried with all other groups at their
    current choice, which is the first member at the start. The member with the highest accuracy of
    the final output on the subset is kept. Ties go to the lower block index. The search uses
    forward passes only. Without a loader every group takes its first member.
    "mean": every group is the element-wise mean of the tensors of its member blocks.
  With E = A = 10 both give exactly the plain ViT. The exits are extra outputs.

BlockLoop (--mode blockloop):
  12 block applications: H head blocks (unshared), a middle block of M distinct layers applied L
  times, Tn tail blocks (unshared), H + M*L + Tn = 12. Application j (0-based) has original depth j.
  Middle layer m in pass p = 0 uses the shared weights W_shared(m), from original block H + m.
  Annealed tying (anneal=True): pass p >= 1 uses W = (1 - alpha) W_own(p, m) + alpha W_shared(m).
  W_own(p, m) is initialised from original block H + p*M + m. The trainer sets alpha. drop_own()
  removes the own weights (alpha = 1). With anneal=False the model is built hard-tied.
  Tied tensors: qkv, proj, fc1, fc2 (weights and biases), plus LN1 and LN2 when step_norm is off.
  step_norm (default on): every middle application keeps its own LN1 and LN2, from its original
  block.
  gate (default on): every middle application has a per-channel vector g (init 1) and returns
  h + g * (layer(h) - h). Head and tail blocks are plain timm blocks without a gate.
  kv_reuse: in pass p >= 1 middle layer m uses the keys and values that the same layer computed in
  pass 0. Only the query projection is computed.
  loop_exit: after each pass p < L the state goes through the same tail blocks, final norm and head.
  This is a functional copy. The state that continues is not changed.

Shared helpers: loss terms (0.5 CE + 0.5 T^2 KL), the layer-matching feature term with LayerNorm
without affine parameters, the block outputs of the feature teacher, and the deploy wrapper.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_depth_exit import _assert_plain_vit
from model_two_pass import create_vit

SHARED_LOOP_MODES = ("recloop", "blockloop")
N_BLOCKS = 12
N_REC = 10
REC_EXPERT_CHOICES = (1, 2, 4, 5, 10)
REC_ATTN_CHOICES = (1, 2, 5, 10)
REC_INIT_CHOICES = ("select", "mean")
REC_LORA_INIT_CHOICES = ("zero", "svd")
LORA_ATTN, LORA_FFN = ("qkv", "proj"), ("fc1", "fc2")
DEFAULT_EXIT_RECS = (2, 4, 6)
BL_CONFIGS = ((3, 3, 2, 3), (2, 4, 2, 2), (2, 2, 4, 2), (1, 5, 2, 1), (1, 2, 5, 1))
LN0_EPS = 1e-6


def rec_table(n_groups, n_rec=N_REC):
    """Contiguous recursion -> group table (0-based). 4 groups: 1-2, 3-4, 5-6, 7-10."""
    n_groups = int(n_groups)
    if n_groups == 4 and n_rec == 10:
        return [0, 0, 1, 1, 2, 2, 3, 3, 3, 3]
    assert n_rec % n_groups == 0, (n_groups, n_rec)
    size = n_rec // n_groups
    return [k // size for k in range(n_rec)]


def _attention(x, w_qkv, b_qkv, w_proj, b_proj, nh, fused, kv=None):
    """Multi-head self-attention as timm Attention (plain ViT). kv=(k, v) reuses the given keys and
    values and computes only the query projection. Returns (output, (k, v))."""
    B, N, C = x.shape
    hd = C // nh
    if kv is None:
        q, k, v = F.linear(x, w_qkv, b_qkv).reshape(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
    else:
        q = F.linear(x, w_qkv[:C], b_qkv[:C]).reshape(B, N, nh, hd).transpose(1, 2)
        k, v = kv
    if fused:
        o = F.scaled_dot_product_attention(q, k, v)
    else:
        o = ((q * hd ** -0.5) @ k.transpose(-2, -1)).softmax(-1) @ v
    o = o.transpose(1, 2).reshape(B, N, C)
    return F.linear(o, w_proj, b_proj), (k, v)


def _ffn(x, w1, b1, w2, b2):
    return F.linear(F.gelu(F.linear(x, w1, b1)), w2, b2)


def _load_state(path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    return st.get("model", st)


def _check_src(src):
    _assert_plain_vit(src)
    assert len(src.blocks) == N_BLOCKS, "recloop and blockloop expect a 12-block ViT"
    act = src.blocks[0].mlp.act
    assert isinstance(act, nn.GELU) and act.approximate == "none"


def _embed(vit, x):
    return vit.norm_pre(vit.patch_drop(vit._pos_embed(vit.patch_embed(x))))


@torch.no_grad()
def block_outputs(vit, x):
    """Token outputs of every block of a plain timm ViT (the feature teacher): list of 12 tensors."""
    t, out = _embed(vit, x), []
    for blk in vit.blocks:
        t = blk(t)
        out.append(t)
    return out


def _copy_non_block_state(dst_vit, src_vit):
    sd = {k: v for k, v in src_vit.state_dict().items() if not k.startswith("blocks.")}
    dst_vit.load_state_dict(sd, strict=True)


def _mean(ts):
    return torch.stack([t.detach().float() for t in ts]).mean(0)


# ====================================================================================== RecLoop
class _AttnCore(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.qkv, self.proj, self.num_heads = nn.Linear(d, 3 * d), nn.Linear(d, d), nh


class _FFNCore(nn.Module):
    def __init__(self, d, hdim):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, hdim), nn.Linear(hdim, d)


def _exit_head(d, num_classes, eps):
    h = nn.Sequential(nn.LayerNorm(2 * d, eps=eps), nn.Linear(2 * d, num_classes))
    _reset_exit_head(h)
    return h


@torch.no_grad()
def _reset_exit_head(h):
    h[0].weight.fill_(1.0); h[0].bias.zero_()
    h[1].weight.zero_(); h[1].bias.zero_()


class RecLoop(nn.Module):
    NO_DECAY_SUFFIXES = ()
    WARM_TRAINABLE = ("attn.", "ffn.", "norm1.", "norm2.", "lora_")

    def __init__(self, arch="vit_tiny_patch16_224", num_classes=45, experts=4, attn=1, step_norm=False,
                 lora_rank=0, exit_recs=DEFAULT_EXIT_RECS, lora_rank_ffn=0, lora_init="zero"):
        super().__init__()
        src = create_vit(arch, num_classes)
        _check_src(src)
        E, A, r, rf = int(experts), int(attn), int(lora_rank), int(lora_rank_ffn)
        assert E in REC_EXPERT_CHOICES and A in REC_ATTN_CHOICES and r >= 0 and rf >= 0, (E, A, r, rf)
        assert lora_init in REC_LORA_INIT_CHOICES, lora_init
        ex = tuple(sorted(set(int(e) for e in (exit_recs or []))))
        assert all(1 <= e <= N_REC - 1 for e in ex), ex
        b0 = src.blocks[0]
        d, nh, hdim, eps = src.embed_dim, b0.attn.num_heads, b0.mlp.fc1.out_features, b0.norm1.eps
        self.arch, self.num_classes, self.n_rec = arch, num_classes, N_REC
        self.E, self.A, self.step_norm, self.lora_rank = E, A, bool(step_norm), r
        self.lora_rank_ffn, self.lora_init = rf, lora_init
        self.d, self.nh, self.hdim, self.eps = d, nh, hdim, eps
        self.expert_index, self.attn_index = rec_table(E), rec_table(A)
        self.exit_recs = ex
        self.exit_names = tuple(f"rec{e}" for e in ex) + ("final",)
        self.head_block = copy.deepcopy(src.blocks[0])
        self.tail_block = copy.deepcopy(src.blocks[-1])
        self.attn = nn.ModuleList(_AttnCore(d, nh) for _ in range(A))
        self.ffn = nn.ModuleList(_FFNCore(d, hdim) for _ in range(E))
        self.norm1 = nn.ModuleList(nn.LayerNorm(d, eps=eps) for _ in range(N_REC if self.step_norm else A))
        self.norm2 = nn.ModuleList(nn.LayerNorm(d, eps=eps) for _ in range(N_REC if self.step_norm else E))
        if r > 0:
            self.lora_qkv_A = nn.Parameter(torch.empty(N_REC, r, d))
            self.lora_qkv_B = nn.Parameter(torch.zeros(N_REC, 3 * d, r))
            self.lora_proj_A = nn.Parameter(torch.empty(N_REC, r, d))
            self.lora_proj_B = nn.Parameter(torch.zeros(N_REC, d, r))
        if rf > 0:
            self.lora_fc1_A = nn.Parameter(torch.empty(N_REC, rf, d))
            self.lora_fc1_B = nn.Parameter(torch.zeros(N_REC, hdim, rf))
            self.lora_fc2_A = nn.Parameter(torch.empty(N_REC, rf, hdim))
            self.lora_fc2_B = nn.Parameter(torch.zeros(N_REC, d, rf))
        self.reset_lora()
        self.exit_heads = nn.ModuleDict({str(e): _exit_head(d, num_classes, eps) for e in ex})
        self.fused_attn = True
        self.folded = False
        self.init_info = None
        blocks = src.blocks
        src.blocks = nn.ModuleList()
        self.vit = src  # keeps the patch embed, cls token, pos embed, final norm and head
        self._init_blocks(blocks, "select", None)

    # ---- groups and initialisation ----------------------------------------------------------
    def groups(self):
        """[(kind, j, recursions (0-based))] in visiting order: first recursion, attention first."""
        out = [("attn", j, [k for k in range(N_REC) if self.attn_index[k] == j]) for j in range(self.A)]
        out += [("ffn", j, [k for k in range(N_REC) if self.expert_index[k] == j]) for j in range(self.E)]
        return sorted(out, key=lambda g: (g[2][0], 0 if g[0] == "attn" else 1, g[1]))

    @torch.no_grad()
    def _set_group(self, blocks, kind, j, src_block):
        """Group (kind, j) <- one block index (0-based) or 'mean' over its member blocks."""
        recs = [k for k in range(N_REC) if (self.attn_index if kind == "attn" else self.expert_index)[k] == j]
        mem = [blocks[k + 1] for k in recs]
        if kind == "attn":
            pairs = [(self.attn[j].qkv, [b.attn.qkv for b in mem]), (self.attn[j].proj, [b.attn.proj for b in mem])]
            if not self.step_norm:
                pairs.append((self.norm1[j], [b.norm1 for b in mem]))
        else:
            pairs = [(self.ffn[j].fc1, [b.mlp.fc1 for b in mem]), (self.ffn[j].fc2, [b.mlp.fc2 for b in mem])]
            if not self.step_norm:
                pairs.append((self.norm2[j], [b.norm2 for b in mem]))
        for dst, srcs in pairs:
            for name in ("weight", "bias"):
                if src_block == "mean":
                    val = _mean([getattr(s, name) for s in srcs])
                else:
                    assert int(src_block) - 1 in recs, (kind, j, src_block)
                    val = getattr(srcs[recs.index(int(src_block) - 1)], name)
                getattr(dst, name).copy_(val)

    @torch.no_grad()
    def _init_blocks(self, blocks, method, choice=None):
        assert len(blocks) == N_BLOCKS
        self.head_block.load_state_dict(blocks[0].state_dict(), strict=True)
        self.tail_block.load_state_dict(blocks[-1].state_dict(), strict=True)
        if self.step_norm:
            for k in range(N_REC):
                self.norm1[k].load_state_dict(blocks[k + 1].norm1.state_dict(), strict=True)
                self.norm2[k].load_state_dict(blocks[k + 1].norm2.state_dict(), strict=True)
        table = {}
        for kind, j, recs in self.groups():
            b = "mean" if method == "mean" else (choice or {}).get((kind, j), recs[0] + 1)
            self._set_group(blocks, kind, j, b)
            table[(kind, j)] = b
        for h in self.exit_heads.values():
            _reset_exit_head(h)
        for n in self.lora_targets():
            getattr(self, f"lora_{n}_B").zero_()
        self.folded = False
        return table

    # ---- per-recursion LoRA -----------------------------------------------------------------
    def lora_targets(self):
        """Weights with a per-recursion LoRA: qkv, proj (lora_rank) and fc1, fc2 (lora_rank_ffn)."""
        return (LORA_ATTN if self.lora_rank else ()) + (LORA_FFN if self.lora_rank_ffn else ())

    def group_linear(self, k, name):
        """The shared Linear (qkv, proj, fc1 or fc2) that recursion k (0-based) uses."""
        if name in LORA_ATTN:
            return getattr(self.attn[self.attn_index[k]], name)
        return getattr(self.ffn[self.expert_index[k]], name)

    @torch.no_grad()
    def reset_lora(self):
        for n in self.lora_targets():
            A = getattr(self, f"lora_{n}_A")
            for k in range(N_REC):
                nn.init.kaiming_uniform_(A[k], a=math.sqrt(5))
            getattr(self, f"lora_{n}_B").zero_()

    @torch.no_grad()
    def svd_lora(self, blocks):
        """B[k] A[k] <- best rank-r approximation (truncated SVD, float64 on the CPU) of (weight of block
        k+1 - group weight used by recursion k), for every weight with a LoRA. A singular direction with
        value 0 (recursion k already has the weight of its own block) keeps its A row and gets B = 0, so
        it can still train. Returns per weight the mean over the recursions of
        ||block weight - recursion weight|| / ||block weight|| (Frobenius), without and with the LoRA."""
        src = {"qkv": lambda b: b.attn.qkv, "proj": lambda b: b.attn.proj,
               "fc1": lambda b: b.mlp.fc1, "fc2": lambda b: b.mlp.fc2}
        out = {}
        for n in self.lora_targets():
            A, B = getattr(self, f"lora_{n}_A"), getattr(self, f"lora_{n}_B")
            r, e0, e1 = A.shape[1], 0.0, 0.0
            for k in range(N_REC):
                w = src[n](blocks[k + 1]).weight.detach().double().cpu()
                diff = w - self.group_linear(k, n).weight.detach().double().cpu()
                U, S, Vh = torch.linalg.svd(diff, full_matrices=False)
                wn = float(w.norm())
                q = int((S[:r] > 1e-9 * wn).sum())
                s = S[:q].sqrt()
                B[k].zero_()
                B[k, :, :q].copy_(U[:, :q] * s)
                A[k, :q].copy_(s[:, None] * Vh[:q])
                e0 += float(S.norm()) / wn / N_REC
                e1 += float(S[q:].norm()) / wn / N_REC
            out[n] = {"rank": r, "weight_err_rank0": e0, "weight_err": e1}
        return out

    @torch.no_grad()
    def init_from_vit(self, vit, method="select", loader=None, device=None, amp=False, log=None):
        """Initialise from a plain (fine-tuned) ViT. Returns a JSON-able record of the chosen table and,
        for select with a loader, every candidate's accuracy on the loader (training subset). With
        lora_init "svd" the LoRA is then set by svd_lora (record key "lora_svd")."""
        assert method in REC_INIT_CHOICES
        _copy_non_block_state(self.vit, vit)
        blocks = vit.blocks
        table = self._init_blocks(blocks, method)
        info = {"method": method, "search": None}
        if method == "select" and loader is not None:
            info["search"] = greedy_select(self, blocks, loader, device, amp, log)
            table = {(s["kind"], s["group"]): s["chosen_block"] for s in info["search"]}
        if self.lora_init == "svd" and self.lora_targets():
            info["lora_svd"] = self.svd_lora(blocks)
        info["table"] = [{"kind": kind, "group": j + 1, "recursions": [k + 1 for k in recs],
                          "member_blocks": [k + 2 for k in recs],
                          "source_block": table[(kind, j)] if table[(kind, j)] == "mean" else int(table[(kind, j)]) + 1}
                         for kind, j, recs in self.groups()]
        info["note"] = ("blocks numbered 1..12 (block 1 = head, 12 = tail); recursion k is block k+1; "
                        "source_block is the block copied (or 'mean')")
        self.init_info = info
        return info

    def load_vit(self, path, method="select"):
        v = create_vit(self.arch, self.num_classes)
        v.load_state_dict(_load_state(path), strict=True)
        return self.init_from_vit(v, method)

    # ---- warm phase -------------------------------------------------------------------------
    def set_warm(self, warm):
        """warm=True: only the recursions (shared attention, experts, recursion norms, LoRA) train.
        The embedding, the head and tail blocks, the final norm and head and the exit heads are frozen."""
        for name, p in self.named_parameters():
            p.requires_grad_(True if not warm else name.startswith(self.WARM_TRAINABLE))

    # ---- LoRA folding -----------------------------------------------------------------------
    @torch.no_grad()
    def fold_lora(self):
        """Deployment: store the summed weights per recursion (qkv and proj, fc1 and fc2, whichever has a
        LoRA) as non-persistent buffers fold_<name>."""
        names = self.lora_targets()
        if not names:
            return
        for n in names:
            A, B = getattr(self, f"lora_{n}_A"), getattr(self, f"lora_{n}_B")
            w = torch.stack([self.group_linear(k, n).weight + B[k] @ A[k] for k in range(N_REC)])
            self.register_buffer(f"fold_{n}", w.detach().clone(), persistent=False)
        self.folded = True

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.folded = False  # the folded weights belong to the old state. Fold again after loading
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def attn_weights(self, k):
        core = self.attn[self.attn_index[k]]
        if self.folded and self.lora_rank:
            return self.fold_qkv[k], core.qkv.bias, self.fold_proj[k], core.proj.bias
        wq, wp = core.qkv.weight, core.proj.weight
        if self.lora_rank:
            wq = wq + self.lora_qkv_B[k] @ self.lora_qkv_A[k]
            wp = wp + self.lora_proj_B[k] @ self.lora_proj_A[k]
        return wq, core.qkv.bias, wp, core.proj.bias

    def ffn_weights(self, k):
        f = self.ffn[self.expert_index[k]]
        if self.folded and self.lora_rank_ffn:
            return self.fold_fc1[k], f.fc1.bias, self.fold_fc2[k], f.fc2.bias
        w1, w2 = f.fc1.weight, f.fc2.weight
        if self.lora_rank_ffn:
            w1 = w1 + self.lora_fc1_B[k] @ self.lora_fc1_A[k]
            w2 = w2 + self.lora_fc2_B[k] @ self.lora_fc2_A[k]
        return w1, f.fc1.bias, w2, f.fc2.bias

    # ---- forward ----------------------------------------------------------------------------
    def embed(self, x):
        return _embed(self.vit, x)

    def rec(self, k, t):
        n1 = self.norm1[k if self.step_norm else self.attn_index[k]]
        n2 = self.norm2[k if self.step_norm else self.expert_index[k]]
        wq, bq, wp, bp = self.attn_weights(k)
        y, _ = _attention(n1(t), wq, bq, wp, bp, self.nh, self.fused_attn)
        t = t + y
        return t + _ffn(n2(t), *self.ffn_weights(k))

    def exit_logits(self, j, t):
        pooled = torch.cat([t[:, 0], t[:, 1:].mean(1)], -1)
        return self.exit_heads[str(int(j))](pooled)

    def final_logits(self, t):
        t = self.tail_block(t)
        return self.vit.forward_head(self.vit.norm(t))

    def run(self, x, exits=True, feats=False, final=True):
        """Returns (logits at every exit in exit_names order [only those computed], recursion outputs
        h_1..h_10 if feats). final=False stops after recursion 10 (no tail, no final logits)."""
        t = self.head_block(self.embed(x))
        outs, hs = [], []
        for k in range(N_REC):
            t = self.rec(k, t)
            if feats:
                hs.append(t)
            if exits and (k + 1) in self.exit_recs:
                outs.append(self.exit_logits(k + 1, t))
        if final:
            outs.append(self.final_logits(t))
        return outs, hs

    def exits(self, x):
        return self.run(x)[0]

    def forward(self, x, depth=None):
        """Fixed exit: depth = blocks run (1 + exit recursion, for example 3, 5, 7) or 12 (final output)."""
        n = N_BLOCKS if depth is None else int(depth)
        t = self.head_block(self.embed(x))
        if n == N_BLOCKS:
            for k in range(N_REC):
                t = self.rec(k, t)
            return self.final_logits(t)
        j = n - 1
        assert j in self.exit_recs, f"no exit after {n} blocks (exit recursions {self.exit_recs})"
        for k in range(j):
            t = self.rec(k, t)
        return self.exit_logits(j, t)

    def single(self, x):
        return self.forward(x)

    def feature_pairs(self, hs, tfeats):
        """(student, teacher) pairs: recursion k (1-based) against teacher block k+1 (index k)."""
        assert len(hs) == N_REC and len(tfeats) == N_BLOCKS
        return [(hs[k - 1], tfeats[k]) for k in range(1, N_REC + 1)]


@torch.no_grad()
def subset_accuracy(model, loader, device=None, amp=False):
    """Final-output top-1 (percent) on a loader of (x, y, ...) or ([x], y, ...) batches."""
    was = model.training
    model.eval()
    corr = n = 0
    for batch in loader:
        x, y = batch[0], batch[1]
        if isinstance(x, (list, tuple)):
            x = x[0]
        if device is not None:
            x, y = x.to(device), y.to(device)
        ctx = torch.autocast("cuda", dtype=torch.float16) if amp else _Null()
        with ctx:
            lg = model.run(x, exits=False)[0][-1]
        corr += int((lg.argmax(1) == y).sum()); n += int(y.numel())
    model.train(was)
    return 100.0 * corr / max(1, n)


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@torch.no_grad()
def greedy_select(model, blocks, loader, device=None, amp=False, log=None):
    """Greedy one-block-per-group search (see module docstring). Returns one record per group."""
    out = []
    for kind, j, recs in model.groups():
        members = [k + 1 for k in recs]  # 0-based block indices
        accs = {}
        if len(members) == 1:
            model._set_group(blocks, kind, j, members[0])
            best = members[0]
        else:
            for b in members:
                model._set_group(blocks, kind, j, b)
                accs[b] = subset_accuracy(model, loader, device, amp)
            best = max(members, key=lambda b: (accs[b], -b))
            model._set_group(blocks, kind, j, best)
        rec = {"kind": kind, "group": j, "member_blocks": [b + 1 for b in members], "chosen_block": best,
               "subset_top1": {str(b + 1): a for b, a in accs.items()}}
        out.append(rec)
        if log is not None:
            log(f"SELECT {kind} group {j + 1}: members (blocks) {[b + 1 for b in members]}, "
                f"subset top-1 {rec['subset_top1'] or 'single member, no search'}, chosen block {best + 1}")
    return out


# ====================================================================================== BlockLoop
class _LayerCore(nn.Module):
    TIED = ("qkv.weight", "qkv.bias", "proj.weight", "proj.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")

    def __init__(self, d, hdim, eps, with_norm):
        super().__init__()
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, hdim), nn.Linear(hdim, d)
        self.with_norm = bool(with_norm)
        if with_norm:
            self.norm1, self.norm2 = nn.LayerNorm(d, eps=eps), nn.LayerNorm(d, eps=eps)

    def names(self):
        return self.TIED + (("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias") if self.with_norm else ())

    def tensors(self):
        P = dict(self.named_parameters())
        return {k: P[k] for k in self.names()}

    @torch.no_grad()
    def load_block(self, blk):
        src = {"qkv": blk.attn.qkv, "proj": blk.attn.proj, "fc1": blk.mlp.fc1, "fc2": blk.mlp.fc2,
               "norm1": blk.norm1, "norm2": blk.norm2}
        for k in self.names():
            mod, attr = k.split(".")
            dict(self.named_parameters())[k].copy_(getattr(src[mod], attr))


class BlockLoop(nn.Module):
    NO_DECAY_SUFFIXES = ("gate",)
    WARM_TRAINABLE = ("shared.", "own.", "app_norm1.", "app_norm2.", "gate")

    def __init__(self, arch="vit_tiny_patch16_224", num_classes=45, head=2, mid=4, loops=2, tail=2, anneal=True,
                 step_norm=True, gate=True, kv_reuse=False, loop_exit=False):
        super().__init__()
        H, M, L, Tn = int(head), int(mid), int(loops), int(tail)
        assert H >= 1 and M >= 1 and L >= 1 and Tn >= 1 and H + M * L + Tn == N_BLOCKS, (H, M, L, Tn)
        src = create_vit(arch, num_classes)
        _check_src(src)
        b0 = src.blocks[0]
        d, nh, hdim, eps = src.embed_dim, b0.attn.num_heads, b0.mlp.fc1.out_features, b0.norm1.eps
        self.arch, self.num_classes = arch, num_classes
        self.H, self.M, self.L, self.Tn = H, M, L, Tn
        self.d, self.nh, self.hdim, self.eps = d, nh, hdim, eps
        self.step_norm, self.use_gate, self.kv_reuse, self.loop_exit = bool(step_norm), bool(gate), bool(kv_reuse), bool(loop_exit)
        self.exit_names = tuple(f"loop{p}" for p in range(1, L + 1)) if self.loop_exit else (f"loop{L}",)
        self.head_blocks = nn.ModuleList(copy.deepcopy(src.blocks[i]) for i in range(H))
        self.tail_blocks = nn.ModuleList(copy.deepcopy(src.blocks[N_BLOCKS - Tn + i]) for i in range(Tn))
        wn = not self.step_norm
        self.shared = nn.ModuleList(_LayerCore(d, hdim, eps, wn) for _ in range(M))
        self.own = nn.ModuleList(_LayerCore(d, hdim, eps, wn) for _ in range((L - 1) * M)) if (anneal and L > 1) else None
        if self.step_norm:
            self.app_norm1 = nn.ModuleList(nn.LayerNorm(d, eps=eps) for _ in range(L * M))
            self.app_norm2 = nn.ModuleList(nn.LayerNorm(d, eps=eps) for _ in range(L * M))
        if self.use_gate:
            self.gate = nn.Parameter(torch.ones(L * M, d))
        self.alpha = 0.0 if self.own is not None else 1.0
        self.fused_attn = True
        blocks = src.blocks
        src.blocks = nn.ModuleList()
        self.vit = src
        self._init_blocks(blocks)

    # ---- structure ----------------------------------------------------------------------------
    def schedule(self):
        """Application order: [('head', i)] + [('mid', p, m) for p for m] + [('tail', i)], 12 entries."""
        return ([("head", i) for i in range(self.H)] + [("mid", p, m) for p in range(self.L) for m in range(self.M)]
                + [("tail", i) for i in range(self.Tn)])

    def original_depth(self, app):
        if app[0] == "head":
            return app[1]
        if app[0] == "mid":
            return self.H + app[1] * self.M + app[2]
        return self.H + self.L * self.M + app[1]

    @property
    def tied(self):
        return self.own is None

    @torch.no_grad()
    def _init_blocks(self, blocks):
        assert len(blocks) == N_BLOCKS
        for i, b in enumerate(self.head_blocks):
            b.load_state_dict(blocks[i].state_dict(), strict=True)
        for i, b in enumerate(self.tail_blocks):
            b.load_state_dict(blocks[N_BLOCKS - self.Tn + i].state_dict(), strict=True)
        for m in range(self.M):
            self.shared[m].load_block(blocks[self.H + m])
        if self.own is not None:
            for p in range(1, self.L):
                for m in range(self.M):
                    self.own[(p - 1) * self.M + m].load_block(blocks[self.H + p * self.M + m])
        if self.step_norm:
            for p in range(self.L):
                for m in range(self.M):
                    b = blocks[self.H + p * self.M + m]
                    self.app_norm1[p * self.M + m].load_state_dict(b.norm1.state_dict(), strict=True)
                    self.app_norm2[p * self.M + m].load_state_dict(b.norm2.state_dict(), strict=True)
        if self.use_gate:
            self.gate.fill_(1.0)

    @torch.no_grad()
    def init_from_vit(self, vit):
        _copy_non_block_state(self.vit, vit)
        self._init_blocks(vit.blocks)
        if self.own is not None:
            self.alpha = 0.0
        return {"method": "copy", "head_blocks": list(range(1, self.H + 1)),
                "middle_pass1_blocks": [self.H + m + 1 for m in range(self.M)],
                "tail_blocks": [N_BLOCKS - self.Tn + i + 1 for i in range(self.Tn)],
                "own_blocks": None if self.own is None else [self.H + p * self.M + m + 1 for p in range(1, self.L)
                                                             for m in range(self.M)]}

    def load_vit(self, path):
        v = create_vit(self.arch, self.num_classes)
        v.load_state_dict(_load_state(path), strict=True)
        return self.init_from_vit(v)

    def set_alpha(self, a):
        self.alpha = float(min(1.0, max(0.0, a))) if self.own is not None else 1.0

    def drop_own(self):
        """End of the anneal: the own weights are removed. Only shared weights remain."""
        if self.own is not None:
            del self.own
            self.own = None
        self.alpha = 1.0

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if self.own is not None and not any(k.startswith("own.") for k in state_dict):
            self.drop_own()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def set_warm(self, warm):
        for name, p in self.named_parameters():
            p.requires_grad_(True if not warm else name.startswith(self.WARM_TRAINABLE))

    # ---- forward ------------------------------------------------------------------------------
    def embed(self, x):
        return _embed(self.vit, x)

    def layer_tensors(self, p, m):
        """Tensors of middle layer m in pass p. Pass 0 or tied: the shared Parameters themselves."""
        s = self.shared[m].tensors()
        if p == 0 or self.own is None:
            return s
        o = self.own[(p - 1) * self.M + m].tensors()
        a = self.alpha
        return {k: (1.0 - a) * o[k] + a * s[k] for k in s}

    def mid(self, p, m, t, kv_cache):
        P = self.layer_tensors(p, m)
        i = p * self.M + m
        if self.step_norm:
            h1 = self.app_norm1[i](t)
        else:
            h1 = F.layer_norm(t, (self.d,), P["norm1.weight"], P["norm1.bias"], self.eps)
        reuse = self.kv_reuse and p > 0
        y, kv = _attention(h1, P["qkv.weight"], P["qkv.bias"], P["proj.weight"], P["proj.bias"], self.nh,
                           self.fused_attn, kv=kv_cache[m] if reuse else None)
        if self.kv_reuse and p == 0:
            kv_cache[m] = kv
        u = t + y
        if self.step_norm:
            h2 = self.app_norm2[i](u)
        else:
            h2 = F.layer_norm(u, (self.d,), P["norm2.weight"], P["norm2.bias"], self.eps)
        u = u + _ffn(h2, P["fc1.weight"], P["fc1.bias"], P["fc2.weight"], P["fc2.bias"])
        if self.use_gate:
            u = t + self.gate[i] * (u - t)
        return u

    def tail_logits(self, t):
        for blk in self.tail_blocks:
            t = blk(t)
        return self.vit.forward_head(self.vit.norm(t)), t

    def run(self, x, loops=None, exits=True, feats=False):
        """Returns (logits list, application outputs). loops = passes of the middle block (default L).
        exits (with loop_exit): also return logits after every pass p < loops. The tail then runs on a
        copy of the state."""
        L = self.L if loops is None else int(loops)
        assert 1 <= L <= self.L
        t, hs, outs, kv = self.embed(x), [], [], {}
        for blk in self.head_blocks:
            t = blk(t)
            if feats:
                hs.append(t)
        for p in range(L):
            for m in range(self.M):
                t = self.mid(p, m, t, kv)
                if feats:
                    hs.append(t)
            if exits and self.loop_exit and p < L - 1:
                outs.append(self.tail_logits(t)[0])
        u = t
        for blk in self.tail_blocks:
            u = blk(u)
            if feats:
                hs.append(u)
        outs.append(self.vit.forward_head(self.vit.norm(u)))
        return outs, hs

    def exits(self, x):
        return self.run(x)[0]

    def forward(self, x, depth=None):
        """Fixed loop count depth (1..L, default L): head, depth passes, tail once, final norm and head."""
        return self.run(x, loops=depth, exits=False)[0][-1]

    def single(self, x):
        return self.forward(x)

    def feature_pairs(self, hs, tfeats):
        """Application j against teacher block j output, j = 1..12."""
        assert len(hs) == N_BLOCKS and len(tfeats) == N_BLOCKS
        return list(zip(hs, tfeats))


# ====================================================================================== losses
def ln0(x):
    return F.layer_norm(x.float(), (x.shape[-1],), eps=LN0_EPS)


def feature_term(pairs):
    """(1/K) sum_k mean over (batch, tokens) of || LN0(h_k) - LN0(t_k) ||^2 (squared L2 over channels)."""
    terms = [((ln0(h) - ln0(t.detach())) ** 2).sum(-1).mean() for h, t in pairs]
    return torch.stack(terms).mean()


def logit_loss(z, tl, y, T=2.0, label_smoothing=0.1, ce_w=0.5, kd_w=0.5):
    """ce_w CE(y, z) (label smoothing) + kd_w T^2 KL(teacher || z). The default weights are 0.5 and 0.5."""
    ce = F.cross_entropy(z.float(), y, label_smoothing=label_smoothing)
    kd = F.kl_div(F.log_softmax(z.float() / T, 1), F.softmax(tl.float() / T, 1), reduction="batchmean") * T * T
    return ce_w * ce + kd_w * kd


def self_kd(z, zf, T=2.0):
    return F.kl_div(F.log_softmax(z.float() / T, 1), F.softmax(zf.detach().float() / T, 1),
                    reduction="batchmean") * T * T


def exit_weights(n, w_last=1.0):
    """Weights over n exits that sum to 1. The raw weight of the last exit is w_last, the others are 1."""
    raw = [1.0] * (n - 1) + [float(w_last)]
    s = sum(raw)
    return [r / s for r in raw]


def logit_term(student, outs, tl, y, args):
    T, ls = args.kd_temp, args.label_smoothing
    # --ce-weight and --kd-weight (default 1 and 1) scale the weights 0.5 and 0.5
    cw, kw = 0.5 * getattr(args, "ce_weight", 1.0), 0.5 * getattr(args, "kd_weight", 1.0)
    if isinstance(student, RecLoop):
        w = exit_weights(len(outs), args.exit_w_last)
        return sum(wj * logit_loss(z, tl, y, T, ls, cw, kw) for wj, z in zip(w, outs))
    zf = outs[-1]
    loss = logit_loss(zf, tl, y, T, ls, cw, kw)
    for z in outs[:-1]:
        loss = loss + logit_loss(z, tl, y, T, ls, cw, kw) + 0.5 * self_kd(z, zf, T)
    return loss


def compute_loss(student, teacher, x, y, args, ctx):
    """Training loss of recloop and blockloop. ctx holds fteacher (frozen plain ViT-Ti), beta (None = set
    automatically on this call) and warm (feature term only). Returns (loss, logits list)."""
    fteacher = ctx["fteacher"]
    if ctx.get("beta") is None:
        set_auto_beta(student, teacher, fteacher, x, y, args, ctx)
    beta = float(ctx["beta"])
    if ctx.get("warm"):
        tf = block_outputs(fteacher, x)
        _, hs = student.run(x, exits=False, feats=True, **({"final": False} if isinstance(student, RecLoop) else {}))
        feat = feature_term(student.feature_pairs(hs, tf))
        ctx["last"] = {"feat": float(feat.detach()), "logit": None}
        return beta * feat, []
    outs, hs = student.run(x, feats=beta > 0)
    with torch.no_grad():
        tl = teacher(x)
    loss = logit_term(student, outs, tl, y, args)
    ctx["last"] = {"logit": float(loss.detach()), "feat": None}
    if beta > 0:
        feat = feature_term(student.feature_pairs(hs, block_outputs(fteacher, x)))
        ctx["last"]["feat"] = float(feat.detach())
        loss = loss + beta * feat
    return loss, outs


@torch.no_grad()
def set_auto_beta(student, teacher, fteacher, x, y, args, ctx):
    """beta = logit term / feature term on this batch with the current weights (step 0). BlockLoop
    during the anneal: measured at alpha = 1 (at alpha = 0 the student equals the feature teacher).
    A zero feature term (student equal to the teacher) gives beta = 1 and a note."""
    if args.feat_beta is not None:
        ctx["beta"] = float(args.feat_beta)
        ctx["beta_info"] = {"beta": ctx["beta"], "source": "--feat-beta"}
        return
    a0 = getattr(student, "alpha", None)
    if isinstance(student, BlockLoop) and student.own is not None:
        student.alpha = 1.0
    outs, hs = student.run(x, feats=True)
    lt = float(logit_term(student, outs, teacher(x), y, args))
    ft = float(feature_term(student.feature_pairs(hs, block_outputs(fteacher, x))))
    if a0 is not None:
        student.alpha = a0
    if ft > 1e-12:
        beta, note = lt / ft, "logit term / feature term on the first training batch"
    else:
        beta, note = 1.0, "feature term was zero at step 0 (student equals the feature teacher): beta = 1"
    if isinstance(student, BlockLoop) and student.own is not None:
        note += "; measured at alpha = 1 (hard-tied weights)"
    ctx["beta"] = beta
    ctx["beta_info"] = {"beta": beta, "logit_term_step0": lt, "feature_term_step0": ft, "source": "auto", "note": note}


# ====================================================================================== MACs / deploy
def schedules(names):
    """Exit schedules over the model's outputs (names in order, last = final): all, and each (e, final)."""
    names = list(names)
    out = [tuple(names)]
    for n in names[:-1]:
        if (n, names[-1]) not in out:
            out.append((n, names[-1]))
    return out


def macs_info(model, res, num_classes=None):
    import macs as M
    C = model.num_classes if num_classes is None else num_classes
    d = model.d
    if isinstance(model, RecLoop):
        alone = {f"rec{e}": M.recloop_alone(d, res, e, C) for e in model.exit_recs}
        alone["final"] = M.recloop_alone(d, res, None, C)
        sch = {}
        for s in schedules(model.exit_names):
            recs = [int(n[3:]) for n in s[:-1]]
            sch["/".join(s)] = M.recloop_schedule(d, res, recs, C)
        extra = {"experts": model.E, "attn_groups": model.A, "step_norm": model.step_norm, "lora_rank": model.lora_rank,
                 "lora_rank_ffn": model.lora_rank_ffn}
    else:
        cfg = (model.H, model.M, model.L, model.Tn)
        alone = {f"loop{p}": M.blockloop_alone(d, res, cfg, p, model.kv_reuse, C) for p in range(1, model.L + 1)}
        alone = {k: v for k, v in alone.items() if k in model.exit_names}
        sch = {}
        for s in schedules(model.exit_names):
            sch["/".join(s)] = M.blockloop_schedule(d, res, cfg, [int(n[4:]) for n in s], model.kv_reuse, C)
        extra = {"config_h_m_l_t": list(cfg), "kv_reuse": model.kv_reuse, "loop_exit": model.loop_exit,
                 "step_norm": model.step_norm, "gate": model.use_gate}
    return {"exit_alone": alone, "schedules": sch, "params_unique": int(sum(p.numel() for p in model.parameters())),
            **extra}


def deploy_shared_loops(model, a, res=None, depth=None):
    """Fixed-exit inference graph. The model is modified in place: position table cached, LoRA folded,
    BlockLoop own weights dropped. recloop: depth = blocks run (3, 5, 7 for the exits, 12 = final).
    blockloop: depth = loop count 1..L. Returns the same dict as model_merge_and_timm.deploy."""
    import macs as M
    from model_merge_and_timm import _Call, fix_embed, n_params
    res = int(res or a.res)
    if isinstance(model, RecLoop):
        n = N_BLOCKS if depth is None else int(depth)
        if n != N_BLOCKS and (n - 1) not in model.exit_recs:
            raise ValueError(f"recloop: depth must be 12 or 1 + an exit recursion {model.exit_recs}")
        params = n_params(model)
        model.fold_lora()
        macs = M.recloop_alone(model.d, res, None if n == N_BLOCKS else n - 1, model.num_classes)
        desc = (f"{a.arch} recloop E={model.E} A={model.A} step_norm={model.step_norm} lora={model.lora_rank} "
                f"lora_ffn={model.lora_rank_ffn}, {n} blocks at {res}, "
                + ("final head" if n == N_BLOCKS else f"exit head after recursion {n - 1}"))
    else:
        n = model.L if depth is None else int(depth)
        if not 1 <= n <= model.L:
            raise ValueError(f"blockloop: depth (loop count) must lie in 1..{model.L}")
        model.drop_own()
        params = n_params(model)
        macs = M.blockloop_alone(model.d, res, (model.H, model.M, model.L, model.Tn), n, model.kv_reuse,
                                 model.num_classes)
        desc = (f"{a.arch} blockloop H={model.H} M={model.M} L={model.L} T={model.Tn} kv_reuse={model.kv_reuse}, "
                f"{n} loop passes at {res}, tail once")
    fix_embed(model, res)
    mod = _Call(model, lambda x: model(x, n))
    return {"res": res, "depth": n, "module": mod, "inputs": [(1, 3, res, res)], "params": params, "macs": macs,
            "desc": desc}
