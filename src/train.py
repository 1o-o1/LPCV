"""Train one student model with knowledge distillation from a fine-tuned ViT-B teacher.

The option --mode selects the model family. All modes share one training recipe.

Recipe (all modes):
  Start weights: --init, a fine-tuned checkpoint of the student architecture. timm-single and
    timm-mr can start from --timm-pretrained in its place.
  Teacher: a frozen ViT-B. It runs at 224 on the same augmented image as the student.
  Loss per pass: CE (label smoothing 0.1) + 1.0 * KL(T=2) * T^2. The shared-loop modes weight the
    two terms with 0.5 each and add a feature term (see their section).
  Optimiser: AdamW, lr 5e-5, batch 64. --lr sets the peak learning rate. Weight decay 0.05 applies
    to weight matrices only. 1-D parameters, cls_token and pos_embed get none.
  Schedule: 10 epochs. Linear warmup per iteration during 1 epoch, then cosine decay to 1e-6.
    The number of steps is --epochs times the steps per epoch.
  Precision: AMP fp16 on CUDA. Every random draw is seeded.
  Training augmentation: RandomResizedCrop 224 with scale (0.5, 1) and bicubic interpolation,
    horizontal flip, vertical flip, mean = std = 0.5. A student input below 224 is a bicubic
    (antialias) resize of that 224 tensor.
  Validation (VAL) during training: the whole image resized to r with PIL bicubic.
  Checkpoint: the epoch with the best VAL top-1 of the pass named in the mode section.

Single and two-pass modes (model_two_pass.py):
  --mode single: one ViT, one pass at --res. Checkpoint: best VAL top-1 of that pass.
  --mode rloop: one ViT applied twice with the same weights. Pass 1 at --r1 gives logits and an
    attention map. Pass 2 at --r2 processes the fraction --keep of the patch tokens. They are chosen
    by that map (--select attn) or at random (--select random). --carry adds pass-1 tokens to the
    pass-2 input (see model_two_pass.py). Loss = CE+KD(pass 1) + CE+KD(pass 2).
    Checkpoint: best VAL top-1 of pass 2.

Depth-exit and nested-width modes (model_depth_exit.py):
  --mode depth: one ViT at --res (224). Each batch runs the full 12-block pass and a pass truncated
    after n blocks. n is drawn per batch from --depth-train-exits (default 6 8 10) with a generator
    seeded by --seed. The shared prefix is computed once, which gives the same loss and gradients
    as two separate passes. Loss = CE+KD(truncated) + CE+KD(full).
    Checkpoint: best VAL top-1 of the 12-block exit.
  --mode wloop: one ViT-S. Pass 1 is the narrow slice (shape of ViT-Ti) at --res. Pass 2 is the full
    width at --res. Loss = CE+KD(pass 1) + CE+KD(pass 2). --narrow-init slice (default) keeps the
    slice of the fine-tuned ViT-S. --narrow-init tiny copies --tiny-init (a fine-tuned ViT-Ti) into
    the slice and into the narrow norm and head. The VAL accuracy of both passes before the first
    step is logged (EVAL0) and saved in history.json as "initial_val".
    Checkpoint: best VAL top-1 of pass 2.

Resolution-loop mode (model_resolution_loop.py):
  --mode mrloop: one ViT (--init as in single mode) used at several resolutions. Each batch runs one
    pass at 224 and one pass at r. r is drawn per batch from --mr-res with a CPU generator seeded
    by --seed. The r input is the same augmented 224 crop resized to r (bicubic, antialias). The
    teacher runs once at 224. Loss = CE+KD(224) + CE+KD(r). --mr-self-kd adds
    --mr-self-kd-weight * KL(T=--kd-temp) * T^2 from the detached 224 student logits to the r
    logits. VAL is evaluated at every r in --mr-res and at 224.
    Checkpoint: best VAL top-1 of the 224 pass.

Token-merging and timm modes (model_merge_and_timm.py). Both run one pass at --res. They are trained
and checkpointed as single mode:
  --mode merge: a timm ViT (--init as in single mode) with token merging between the attention and
    the MLP of every block i >= --merge-start. --merge-r tokens are removed per block. The attention
    gets a log(size) bias. Training and evaluation use the same schedule.
  --mode timm-single: any timm classifier named by --arch (for example repvit_m0_9, fastvit_t8,
    efficientformerv2_s1) with a 45-class head. Start weights: --init (a checkpoint of this
    architecture) or --timm-pretrained (timm weights, downloaded on first use, with a new
    classifier head). --res sets the input resolution (for example 160, 192, 224).

MoE-loop mode (model_moe_loop.py):
  --mode moeloop: a ViT (--init is a fine-tuned plain ViT of --arch) run for 12 steps with
    --attn-groups shared attention modules and --moe-k shared expert MLPs. A router mixes the
    experts per image (see model_moe_loop.py). --exit-steps adds exits with their own norm and
    head. Loss = CE+KD on the final step. Each earlier exit adds CE+KD(teacher) + KL(T)*T^2 from
    the detached final-step logits, with weight 1 each. VAL is evaluated at every exit. Before the
    first step VAL is evaluated with soft mixing and with the arg-max expert (EVAL0, history.json
    "initial_val"). --epochs 0 gives only this evaluation. --moe-hard uses the arg-max expert at
    evaluation. Training always mixes. Weight decay applies to the expert weights and to the gate
    Linear weight. It does not apply to expert biases, the gate table, scales and norms.
    Checkpoint: best VAL top-1 of the final step.

Shared-loop modes (model_shared_loops.py). Loss:
  L = sum_j w_j [0.5 CE(y, z_j) + 0.5 T^2 KL(teacher || z_j)] + beta * feature term
  CE uses --label-smoothing. T is --kd-temp. The logit teacher is the --teacher ViT-B.
  Feature term = (1/K) sum_k mean over (batch, tokens) || LN0(h_k) - LN0(t_k) ||^2. The targets t_k
  come from the frozen plain ViT-Ti given by --init (or --feat-teacher). LN0 is a LayerNorm without
  affine parameters.
  beta is --feat-beta. Without that option beta is set automatically to logit term / feature term
  on the first training batch (model_shared_loops.set_auto_beta). beta = 0 disables the feature term.
  --feat-warm-epochs N: the first N epochs use beta * feature term only. The embedding, the unshared
  first and last blocks, the final norm, the classifier and the exit heads are frozen in these
  epochs (requires_grad False).
  --mode recloop: blocks 1 and 12 keep their own weights. Blocks 2..11 are 10 recursions with
    --rec-attn A attention groups and --rec-experts E FFN experts (fixed contiguous tables). Options:
    --rec-step-norm, --rec-step-lora r (per-recursion LoRA on qkv and proj), --rec-step-lora-ffn r
    (per-recursion LoRA on fc1 and fc2) and --rec-lora-init. With --rec-lora-init zero, B starts at
    0. With svd, the LoRA starts as the best rank-r approximation of the weight of the own block of
    the recursion minus its group weight, set after --rec-init. Exits follow the recursions in
    --exit-recs (default 2 4 6). The raw weights w_j are 1, except --exit-w-last for the final output.
    They are normalised to sum 1.
    Initialisation (--rec-init): "select" is a greedy search with one block per group. It runs on a
    fixed subset of --select-n images of the TRAINING split (eval transform, drawn with
    --select-seed) and writes select_table.json. "mean" takes the group mean.
    Feature pairs: recursion k against teacher block k+1.
  --mode blockloop: --bl-head H --bl-mid M --bl-loops L --bl-tail Tn (H + M*L + Tn = 12).
    The tying is annealed over --bl-tie-epochs N epochs: alpha = step / (N * steps per epoch),
    updated per step. At alpha = 1 the own weights and their optimizer state are dropped.
    Checkpoints are written only after that, for the tied model. N = 0 is hard tying from step 0.
    Options: --bl-step-norm, --bl-gate (default on), --bl-kv-reuse and --bl-exit.
    --bl-exit gives logits after every pass. Its loss is 0.5 CE + 0.5 KD on the final pass. Each
    earlier pass adds 0.5 CE + 0.5 KD(teacher) + 0.5 T^2 KL from the detached final logits.
    Feature pairs: application j against teacher block j, j = 1..12.
  Both modes: EVAL0 before the first step (history.json "initial_val"), VAL at every output,
  checkpoint by VAL top-1 of the final output.

Multi-resolution timm mode (model_multires.py):
  --mode timm-mr: a timm classifier named by --arch. Start weights and input normalisation are as
    in timm-single. Training is as in mrloop: each batch runs one pass at 224 and one pass at r
    drawn from --mr-res (same crop resized, bicubic antialias). The teacher runs once at 224.
    CE+KD applies to both passes. --mr-self-kd and --mr-self-kd-weight work as in mrloop. All
    resolutions share the BN running statistics. VAL is evaluated at every r in --mr-res and at
    224. Checkpoint: best VAL top-1 of the 224 pass.

Continuation and recipe options (every default keeps the recipe above):
  --init-ckpt PATH: start from a train.py checkpoint. The student is built from the given options.
    The options that fix the structure must equal the ones saved in the checkpoint. Its "model" is
    loaded with strict=True in place of --init. recloop and blockloop skip init_from_vit, the select
    search and the blockloop anneal, because the checkpoint is already tied. --init (or
    --feat-teacher) is still the feature teacher. Without --feat-beta, beta is beta_info.beta of the
    original run, read from history.json next to the checkpoint. The run stops if it is missing.
    EVAL0 runs in every mode and is stored in history.json "initial_val" next to the VAL of the
    checkpoint.
  --crop-scale-min F: RandomResizedCrop scale (F, 1).
  --rot90: random rotation by k * 90 degrees after the flips.
  --mixup-alpha A, --cutmix-prob P: per batch on the device, CutMix with probability P, else mixup,
    with lambda ~ Beta(A, A). The student and every teacher get the same mixed image. The label is
    the mixed one-hot target. CE is linear in the target, so this is
    lam * CE(y_a) + (1 - lam) * CE(y_b), both with label smoothing.
  --mix-off-frac F: no mixing in the last floor(F * epochs + 0.5) epochs.
  --ce-weight, --kd-weight: CE and T^2 KL weights per output. Most modes use
    ce_weight * CE + kd_weight * KD. recloop and blockloop use 0.5 * ce_weight * CE +
    0.5 * kd_weight * KD, so the defaults 1 and 1 give the 0.5 and 0.5 weights above.
  --grad-clip G: clip the gradient norm to G.
  --ema D: exponential moving average of the student weights after every optimizer step. Buffers
    are copied. VAL and best.pt use the EMA weights. last.pt holds the EMA weights of the last epoch.
"""
import argparse
import copy
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model_depth_exit import EVAL_EXITS, DepthViT, WLoop
from model_resolution_loop import FULL_RES, MRLoop, check_mr_res
from model_merge_and_timm import MergeViT, TimmSingle
from model_moe_loop import ATTN_GROUP_CHOICES, INIT_CHOICES, MoELoop
import model_shared_loops as shared_loops
from model_shared_loops import SHARED_LOOP_MODES, BlockLoop, RecLoop
from model_multires import TimmMR
from model_two_pass import CARRY_CHOICES, SELECT_CHOICES, RLoop, create_vit

DEFAULT_DATA = os.environ.get("LPCV_DATA", "data/resisc45")  # folder with the RESISC45 images and lists/


def read_list(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rel, lab = line.rsplit("\t", 1)
            out.append((rel.strip(), int(lab)))
    return out


class RandomRot90:
    """Rotate a CHW tensor by k * 90 degrees, k uniform in 0..3. Uses the torch RNG, as the torchvision flips."""

    def __call__(self, t):
        k = int(torch.randint(4, (1,)))
        return torch.rot90(t, k, dims=(-2, -1)).contiguous() if k else t

    def __repr__(self):
        return "RandomRot90()"


class TrainDS(Dataset):
    def __init__(self, root, scale_min=0.5, rot90=False):
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        self.root = Path(root)
        self.items = read_list(self.root / "lists" / "train.txt")
        tfs = [transforms.RandomResizedCrop(224, scale=(scale_min, 1.0), interpolation=InterpolationMode.BICUBIC),
               transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.ToTensor()]
        if rot90:
            tfs.append(RandomRot90())  # after the flips
        self.tf = transforms.Compose(tfs + [transforms.Normalize([0.5] * 3, [0.5] * 3)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        rel, lab = self.items[i]
        with Image.open(self.root / rel) as im:
            im = im.convert("RGB")
        return self.tf(im), lab


class MultiRes(Dataset):
    """Returns ([image at r for r in res], label, index)."""

    def __init__(self, root, split, res):
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        self.root = Path(root)
        self.items = read_list(self.root / "lists" / f"{split}.txt")
        norm = transforms.Normalize([0.5] * 3, [0.5] * 3)
        self.tf = [transforms.Compose([transforms.Resize((r, r), interpolation=InterpolationMode.BICUBIC),
                                       transforms.ToTensor(), norm]) for r in res]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        rel, lab = self.items[i]
        with Image.open(self.root / rel) as im:
            im = im.convert("RGB")
        return [t(im) for t in self.tf], lab, i


class SyntheticTrain(Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 3, 224, 224, generator=g)
        self.y = torch.randint(45, (n,), generator=g)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


class SyntheticMultiRes(SyntheticTrain):
    def __init__(self, n, seed, res):
        super().__init__(n, seed)
        self.res = res

    def __getitem__(self, i):
        x = self.x[i][None]
        ims = [x[0] if r == 224 else resize(x, r)[0] for r in self.res]
        return ims, int(self.y[i]), i


def tilde(v):
    """Replace the home directory by ~ so that no user name is written to files."""
    if isinstance(v, str):
        home = os.path.expanduser("~")
        return v.replace(home, "~") if home not in ("~", "") else v
    return v


def resize(x, r):
    return x if x.shape[-1] == r else F.interpolate(x, size=(r, r), mode="bicubic", align_corners=False,
                                                    antialias=True)


def eval_res(args):
    if args.mode in ("mrloop", "timm-mr"):  # low resolutions ascending, 224 last (the selection pass)
        return check_mr_res(args.mr_res) + [FULL_RES]
    return [args.r1, args.r2] if args.mode == "rloop" else [args.res]


def build_student(args):
    if args.mode == "mrloop":
        return MRLoop(args.arch, 45)
    if args.mode == "rloop":
        return RLoop(args.arch, 45, args.keep, args.select, args.carry, args.r1, args.r2)
    if args.mode == "depth":
        return DepthViT(args.arch, 45)
    if args.mode == "wloop":
        return WLoop(args.arch, 45)
    if args.mode == "merge":
        return MergeViT(args.arch, 45, args.merge_r, args.merge_start)
    if args.mode == "timm-single":
        return TimmSingle(args.arch, 45, pretrained=getattr(args, "timm_pretrained", False))
    if args.mode == "timm-mr":
        return TimmMR(args.arch, 45, pretrained=getattr(args, "timm_pretrained", False), mr_res=args.mr_res)
    if args.mode == "moeloop":
        return MoELoop(args.arch, 45, args.moe_k, args.attn_groups, args.exit_steps, args.moe_init,
                       args.moe_gate_init, args.moe_hard)
    if args.mode == "recloop":
        # getattr: args of checkpoints saved before these options existed
        return RecLoop(args.arch, 45, args.rec_experts, args.rec_attn, args.rec_step_norm, args.rec_step_lora,
                       args.exit_recs, lora_rank_ffn=getattr(args, "rec_step_lora_ffn", 0),
                       lora_init=getattr(args, "rec_lora_init", "zero"))
    if args.mode == "blockloop":
        return BlockLoop(args.arch, 45, args.bl_head, args.bl_mid, args.bl_loops, args.bl_tail,
                         anneal=float(args.bl_tie_epochs) > 0, step_norm=args.bl_step_norm, gate=args.bl_gate,
                         kv_reuse=args.bl_kv_reuse, loop_exit=args.bl_exit)
    return RLoop(args.arch, 45, 1.0, "attn", "none", args.res, args.res)


def autocast(amp):
    return torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext()


def kd_ce(logits, tl, y, args):
    T = args.kd_temp
    ce = F.cross_entropy(logits.float(), y, label_smoothing=args.label_smoothing)
    kd = F.kl_div(F.log_softmax(logits.float() / T, 1), F.softmax(tl.float() / T, 1),
                  reduction="batchmean") * T * T
    return getattr(args, "ce_weight", 1.0) * ce + args.kd_weight * kd


def mix_batch(x, y, args, rng, num_classes=45):
    """Mixup or CutMix on a device batch (rng: numpy Generator). Returns the mixed images, the mixed
    one-hot target (B, num_classes) and an info dict. The student and the teachers all receive the
    returned images."""
    a = float(args.mixup_alpha)
    lam = float(rng.beta(a, a))
    perm = torch.from_numpy(rng.permutation(x.shape[0])).to(x.device)
    info = {"kind": "mixup", "perm": perm}
    if rng.random() < float(args.cutmix_prob):
        H, W = x.shape[-2:]
        cut = math.sqrt(1.0 - lam)
        ch, cw = int(H * cut), int(W * cut)
        cy, cx = int(rng.integers(H)), int(rng.integers(W))
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
        lam = 1.0 - (y2 - y1) * (x2 - x1) / float(H * W)  # the area actually pasted
        info.update(kind="cutmix", box=(y1, y2, x1, x2))
    else:
        x = lam * x + (1.0 - lam) * x[perm]
    oh = F.one_hot(y, num_classes).float()
    info["lam"] = lam
    return x, lam * oh + (1.0 - lam) * oh[perm], info


class ModelEMA:
    """Exponential moving average of a model. After every optimizer step the parameters are updated as
    p_ema <- d p_ema + (1 - d) p. The buffers (BatchNorm statistics) are copied from the model."""

    def __init__(self, model, decay):
        self.decay = float(decay)
        self.model = copy.deepcopy(model).eval()
        for q in self.model.parameters():
            q.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        ep, eb = dict(self.model.named_parameters()), dict(self.model.named_buffers())
        for n, q in model.named_parameters():
            ep[n].lerp_(q.detach(), 1.0 - self.decay)
        for n, b in model.named_buffers():
            if n in eb:
                eb[n].copy_(b)


def self_kd(low, full, args):
    """KL(T) * T^2 from the student's own 224 logits (detached: no gradient reaches them) to low."""
    T = args.kd_temp
    return F.kl_div(F.log_softmax(low.float() / T, 1), F.softmax(full.detach().float() / T, 1),
                    reduction="batchmean") * T * T


def draw_res(args, gen):
    """mrloop: low resolution for this batch, drawn with the CPU generator."""
    ch = check_mr_res(args.mr_res)
    return ch[int(torch.randint(len(ch), (1,), generator=gen))]


def compute_loss(student, teacher, x, y, args, gen=None, ctx=None):
    """x: augmented batch at 224. Returns (loss, list of per-pass logits). ctx: recloop and blockloop only."""
    if args.mode in SHARED_LOOP_MODES:
        return shared_loops.compute_loss(student, teacher, resize(x, args.res), y, args, ctx)
    with torch.no_grad():
        tl = teacher(x)
    if args.mode in ("mrloop", "timm-mr"):
        r = draw_res(args, gen)
        lf = student.single(x)
        lr = student.single(resize(x, r))
        loss = kd_ce(lf, tl, y, args) + kd_ce(lr, tl, y, args)
        if args.mr_self_kd:
            loss = loss + args.mr_self_kd_weight * self_kd(lr, lf, args)
        return loss, [lr, lf]
    if args.mode == "rloop":
        l1, l2 = student(resize(x, args.r1), resize(x, args.r2), generator=gen)
        return kd_ce(l1, tl, y, args) + kd_ce(l2, tl, y, args), [l1, l2]
    if args.mode == "moeloop":
        outs = student.exits(resize(x, args.res))
        lf = outs[-1]
        loss = kd_ce(lf, tl, y, args)
        for ln in outs[:-1]:
            loss = loss + kd_ce(ln, tl, y, args) + self_kd(ln, lf, args)
        return loss, outs
    if args.mode == "depth":
        ch = list(args.depth_train_exits)
        n = ch[int(torch.randint(len(ch), (1,), generator=gen))]
        ln, lf = student(resize(x, args.res), n)
        return kd_ce(ln, tl, y, args) + kd_ce(lf, tl, y, args), [ln, lf]
    if args.mode == "wloop":
        l1, l2 = student(resize(x, args.res))
        return kd_ce(l1, tl, y, args) + kd_ce(l2, tl, y, args), [l1, l2]
    lg = student.single(resize(x, args.res))
    return kd_ce(lg, tl, y, args), [lg]


@torch.no_grad()
def evaluate(student, loader, args, device, amp, gen=None):
    student.eval()
    npass = {"rloop": 2, "wloop": 2, "depth": len(EVAL_EXITS)}.get(args.mode, 1)
    if args.mode in ("mrloop", "timm-mr"):
        npass = len(eval_res(args))
    if args.mode == "moeloop":
        npass = len(student.exit_steps)
    if args.mode in SHARED_LOOP_MODES:
        npass = len(student.exit_names)
    correct, seen = [0] * npass, []
    for ims, y, idx in loader:
        y = y.to(device)
        ims = [t.to(device, non_blocking=True) for t in ims]
        with autocast(amp):
            if args.mode == "rloop":
                outs = list(student(ims[0], ims[1], generator=gen))
            elif args.mode == "depth":
                outs = student.exits(ims[0], EVAL_EXITS)
            elif args.mode == "wloop":
                outs = list(student(ims[0]))
            elif args.mode in ("mrloop", "timm-mr"):
                outs = [student.single(im) for im in ims]
            elif args.mode in ("moeloop",) + SHARED_LOOP_MODES:
                outs = student.exits(ims[0])
            else:
                outs = [student.single(ims[0])]
        for k, o in enumerate(outs):
            correct[k] += int((o.argmax(1) == y).sum())
        seen += idx.tolist()
    student.train()
    n = len(seen)
    if n != len(set(seen)) or n != len(loader.dataset):
        raise AssertionError("evaluation did not visit every sample exactly once")
    return {"n": n, "correct": correct, "top1": [100.0 * c / n for c in correct]}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["rloop", "single", "depth", "wloop", "mrloop", "merge", "timm-single",
                                      "moeloop", "recloop", "blockloop", "timm-mr"], required=True)
    p.add_argument("--arch", default="vit_small_patch16_224")
    p.add_argument("--init", help="fine-tuned checkpoint of the student architecture")
    p.add_argument("--teacher-arch", default="vit_base_patch16_224")
    p.add_argument("--teacher", help="fine-tuned ViT-B checkpoint")
    p.add_argument("--out", required=True)
    p.add_argument("--data-root", default=DEFAULT_DATA)
    p.add_argument("--res", type=int, default=224,
                   help="input resolution of single, depth, wloop, merge, timm-single and moeloop. "
                        "recloop and blockloop accept 224 only")
    p.add_argument("--r1", type=int, default=112)
    p.add_argument("--r2", type=int, default=224)
    p.add_argument("--keep", type=float, default=0.5)
    p.add_argument("--select", choices=SELECT_CHOICES, default="attn")
    p.add_argument("--carry", choices=CARRY_CHOICES, default="cls+patch")
    p.add_argument("--depth-train-exits", type=int, nargs="+", default=[6, 8, 10],
                   help="depth mode: truncation depths sampled per batch")
    p.add_argument("--narrow-init", choices=["slice", "tiny"], default="slice",
                   help="wloop: start of the narrow slice. slice = keep the slice of --init, tiny = copy --tiny-init")
    p.add_argument("--tiny-init", help="wloop --narrow-init tiny: fine-tuned ViT-Ti checkpoint")
    p.add_argument("--mr-res", type=int, nargs="+", default=[160, 176, 192],
                   help="mrloop and timm-mr: low resolutions, one drawn per batch")
    p.add_argument("--mr-self-kd", action="store_true",
                   help="mrloop and timm-mr: add KL from the detached 224 logits to the low-resolution logits")
    p.add_argument("--mr-self-kd-weight", type=float, default=1.0)
    p.add_argument("--merge-r", type=int, default=8, help="merge mode: tokens removed per merging block")
    p.add_argument("--merge-start", type=int, default=0, help="merge mode: first block that merges")
    p.add_argument("--timm-pretrained", action="store_true",
                   help="timm-single and timm-mr: start from timm pretrained weights (downloaded on first use) "
                        "instead of --init")
    p.add_argument("--moe-k", type=int, default=12, help="moeloop: number of expert MLPs (1..12)")
    p.add_argument("--attn-groups", type=int, choices=ATTN_GROUP_CHOICES, default=12,
                   help="moeloop: step t uses attention group floor(t*A/12)")
    p.add_argument("--moe-init", choices=INIT_CHOICES, default="mean",
                   help="moeloop: merged expert / attention = mean of the group's blocks, or its first block")
    p.add_argument("--moe-gate-init", type=float, default=16.0,
                   help="moeloop: initial gate-table logit of each step's own expert group (others 0). "
                        "16 keeps the K=A=12 start within 1e-4 of the plain ViT.")
    p.add_argument("--moe-hard", action="store_true", help="moeloop: arg-max expert at evaluation")
    p.add_argument("--exit-steps", type=int, nargs="+", default=None,
                   help="moeloop: exits (steps 1..12, 12 always added), each with its own norm and head")
    # recloop and blockloop (model_shared_loops.py)
    p.add_argument("--rec-experts", type=int, choices=shared_loops.REC_EXPERT_CHOICES, default=4, help="recloop: FFN experts E")
    p.add_argument("--rec-attn", type=int, choices=shared_loops.REC_ATTN_CHOICES, default=1, help="recloop: attention groups A")
    p.add_argument("--rec-step-norm", action="store_true", help="recloop: own LN1/LN2 per recursion")
    p.add_argument("--rec-step-lora", type=int, default=0, help="recloop: per-recursion LoRA rank on qkv and proj (0 off)")
    p.add_argument("--rec-step-lora-ffn", type=int, default=0,
                   help="recloop: per-recursion LoRA rank on fc1 and fc2 (0 off)")
    p.add_argument("--rec-lora-init", choices=shared_loops.REC_LORA_INIT_CHOICES, default="zero",
                   help="recloop: zero = LoRA B starts at 0 (no change at the start). svd = after --rec-init the LoRA "
                        "is the best rank-r approximation of (own block weight - group weight) per recursion")
    p.add_argument("--rec-init", choices=shared_loops.REC_INIT_CHOICES, default="select",
                   help="recloop: select = greedy one-block-per-group search on a training subset. mean = group mean")
    p.add_argument("--select-n", type=int, default=1000, help="recloop select: training-subset size")
    p.add_argument("--select-seed", type=int, default=0, help="recloop select: seed of the training-subset draw")
    p.add_argument("--exit-recs", type=int, nargs="*", default=list(shared_loops.DEFAULT_EXIT_RECS),
                   help="recloop: exits after these recursions (1..9). No value = final output only")
    p.add_argument("--exit-w-last", type=float, default=1.0,
                   help="recloop: raw loss weight of the final output (others 1), weights normalised to sum 1")
    p.add_argument("--feat-beta", type=float, default=None,
                   help="recloop/blockloop: feature-term weight. Default: set automatically at step 0, or with "
                        "--init-ckpt the value of the original run. 0 disables the feature term")
    p.add_argument("--feat-warm-epochs", type=int, default=0,
                   help="recloop/blockloop: first N epochs train the feature term only (head/tail/exits frozen)")
    p.add_argument("--feat-teacher", help="recloop/blockloop: plain ViT checkpoint for the feature term (default: --init)")
    p.add_argument("--bl-head", type=int, default=2, help="blockloop: unshared head blocks H")
    p.add_argument("--bl-mid", type=int, default=4, help="blockloop: distinct middle layers M")
    p.add_argument("--bl-loops", type=int, default=2, help="blockloop: passes of the middle block L")
    p.add_argument("--bl-tail", type=int, default=2, help="blockloop: unshared tail blocks Tn")
    p.add_argument("--bl-tie-epochs", type=float, default=2.0,
                   help="blockloop: anneal length in epochs (alpha goes from 0 to 1, updated per step). "
                        "0 = hard tying from step 0")
    p.add_argument("--bl-step-norm", action=argparse.BooleanOptionalAction, default=True,
                   help="blockloop: own LN1/LN2 per middle application")
    p.add_argument("--bl-gate", action=argparse.BooleanOptionalAction, default=True,
                   help="blockloop: per-application per-channel write-back gate (init 1)")
    p.add_argument("--bl-kv-reuse", action="store_true", help="blockloop: passes 2..L reuse pass-1 keys and values")
    p.add_argument("--bl-exit", action="store_true",
                   help="blockloop: output after every pass of the middle blocks. The last blocks, the final norm "
                        "and the classifier run for each output")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--eval-batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=0.05, help="weight matrices only")
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--kd-weight", type=float, default=1.0)
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--synthetic", type=int, default=0,
                   help="N > 0: random tensors (N train, N/2 val), and random weights are allowed. For tests only")
    p.add_argument("--max-steps", type=int, help="stop after this many steps (for short trial runs)")
    # continuation and recipe options (the defaults keep the recipe above)
    p.add_argument("--init-ckpt", help="train.py checkpoint to continue from (strict load in place of --init)")
    p.add_argument("--crop-scale-min", type=float, default=0.5, help="RandomResizedCrop scale lower bound")
    p.add_argument("--rot90", action="store_true", help="random rotation by 0, 90, 180 or 270 degrees")
    p.add_argument("--mixup-alpha", type=float, default=0.0, help="mixup/CutMix lambda ~ Beta(a, a). 0 = off")
    p.add_argument("--cutmix-prob", type=float, default=0.0, help="probability of CutMix instead of mixup")
    p.add_argument("--mix-off-frac", type=float, default=0.1, help="no mixing in the last fraction of epochs")
    p.add_argument("--ce-weight", type=float, default=1.0,
                   help="CE weight per output (recloop and blockloop multiply the CE and KD weights by 0.5)")
    p.add_argument("--grad-clip", type=float, default=0.0, help="clip the gradient norm (0 = off)")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay of the student weights (0 = off)")
    return p


STRUCT_KEYS = {  # options that fix the structure of the student or its evaluation. --init-ckpt requires them equal
    "rloop": ("arch", "r1", "r2", "keep", "select", "carry"),
    "single": ("arch", "res"), "depth": ("arch", "res"), "wloop": ("arch", "res"),
    "mrloop": ("arch", "mr_res"), "timm-mr": ("arch", "mr_res"),
    "merge": ("arch", "res", "merge_r", "merge_start"), "timm-single": ("arch", "res"),
    "moeloop": ("arch", "res", "moe_k", "attn_groups", "exit_steps", "moe_hard"),
    "recloop": ("arch", "res", "rec_experts", "rec_attn", "rec_step_norm", "rec_step_lora", "rec_step_lora_ffn",
                "exit_recs"),
    "blockloop": ("arch", "res", "bl_head", "bl_mid", "bl_loops", "bl_tail", "bl_step_norm", "bl_gate",
                  "bl_kv_reuse", "bl_exit")}


def load_init_ckpt(student, args):
    """--init-ckpt: compare the structure options with the saved args of the checkpoint (a missing key
    takes the parser default), then load its "model" with strict=True. Returns the checkpoint."""
    ck = torch.load(os.path.expanduser(args.init_ckpt), map_location="cpu", weights_only=False)
    saved = ck["args"]
    if ck.get("mode", saved.get("mode")) != args.mode:
        raise SystemExit(f"--init-ckpt is a {ck.get('mode')} checkpoint, --mode is {args.mode}")
    defaults = vars(parser().parse_args(["--mode", args.mode, "--out", "unused"]))
    norm = lambda v: list(v) if isinstance(v, (list, tuple)) else v  # noqa: E731
    bad = {k: (norm(saved.get(k, defaults[k])), norm(getattr(args, k))) for k in STRUCT_KEYS[args.mode]
           if norm(saved.get(k, defaults[k])) != norm(getattr(args, k))}
    if bad:
        raise SystemExit(f"--init-ckpt: options differ from the checkpoint (saved, given): {bad}")
    student.load_state_dict(ck["model"], strict=True)
    return ck


def init_ckpt_beta(path):
    """recloop and blockloop with --init-ckpt and without --feat-beta: the feature weight of the original
    run, read from history.json next to the checkpoint. The checkpoint does not store beta."""
    hp = Path(os.path.expanduser(path)).parent / "history.json"
    try:
        beta = float(json.loads(hp.read_text(encoding="utf-8"))["beta_info"]["beta"])
    except (OSError, KeyError, TypeError, ValueError):
        raise SystemExit(f"--init-ckpt: no beta_info.beta in {tilde(str(hp))}. Pass --feat-beta")
    return beta, {"beta": beta, "source": "init-ckpt history.json", "history": tilde(str(hp))}


def _plain_state(path):
    st = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
    return st.get("model", st)


def select_subset_loader(args, workers):
    """recloop select init: fixed subset of the TRAINING split (eval transform: whole image resized to
    --res), --select-n images drawn with --select-seed. Never validation or test."""
    from torch.utils.data import Subset
    if args.synthetic:
        ds = SyntheticMultiRes(args.synthetic, args.seed, [args.res])  # the synthetic training images
    else:
        ds = MultiRes(Path(os.path.expanduser(args.data_root)), "train", [args.res])
    g = torch.Generator().manual_seed(args.select_seed)
    idx = torch.randperm(len(ds), generator=g)[:min(args.select_n, len(ds))].tolist()
    return DataLoader(Subset(ds, idx), batch_size=args.eval_batch, shuffle=False, num_workers=workers), idx


def prune_optimizer(opt, model):
    """Remove parameters that are no longer in the model (blockloop own weights) and their state."""
    live = {id(p) for p in model.parameters()}
    for g in opt.param_groups:
        for p in g["params"]:
            if id(p) not in live:
                opt.state.pop(p, None)
        g["params"] = [p for p in g["params"] if id(p) in live]


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def main(argv=None):
    args = parser().parse_args(argv)
    # --init-ckpt replaces --init. recloop and blockloop still need --init as the feature teacher when the
    # feature term is used.
    init_needed = args.init_ckpt is None or (args.mode in SHARED_LOOP_MODES and args.feat_beta != 0
                                             and not args.feat_teacher)
    if args.mode in ("timm-single", "timm-mr"):
        if not args.synthetic and (args.teacher is None or (args.init is None and not args.timm_pretrained
                                                            and args.init_ckpt is None)):
            raise SystemExit(f"{args.mode} needs --teacher and --init or --timm-pretrained "
                             "(random weights only with --synthetic)")
    elif not args.synthetic and (args.teacher is None or (args.init is None and init_needed)):
        raise SystemExit("--init and --teacher are required (random weights only with --synthetic)")
    if not 0 < args.crop_scale_min <= 1 or args.mixup_alpha < 0 or not 0 <= args.cutmix_prob <= 1:
        raise SystemExit("--crop-scale-min must lie in (0, 1], --mixup-alpha >= 0, --cutmix-prob in [0, 1]")
    if args.cutmix_prob > 0 and args.mixup_alpha <= 0:
        raise SystemExit("--cutmix-prob needs --mixup-alpha > 0 (lambda ~ Beta(alpha, alpha))")
    if not 0 <= args.mix_off_frac <= 1 or args.ce_weight < 0 or args.grad_clip < 0 or not 0 <= args.ema <= 1:
        raise SystemExit("--mix-off-frac and --ema must lie in [0, 1], --ce-weight and --grad-clip >= 0")
    if args.mode == "merge" and (args.merge_r < 0 or not 0 <= args.merge_start < 12):
        raise SystemExit("--merge-r must be >= 0 and --merge-start in 0..11")
    if args.mode == "wloop" and args.narrow_init == "tiny" and not args.tiny_init:
        raise SystemExit("--narrow-init tiny needs --tiny-init")
    if args.mode == "depth" and (max(args.depth_train_exits) >= 12 or min(args.depth_train_exits) < 1):
        raise SystemExit("--depth-train-exits must lie in 1..11")
    if args.mode in ("mrloop", "timm-mr"):
        try:
            check_mr_res(args.mr_res)
        except ValueError as ex:
            raise SystemExit(str(ex))
    if args.mode == "moeloop":
        if not 1 <= args.moe_k <= 12:
            raise SystemExit("--moe-k must lie in 1..12")
        if args.exit_steps is not None and (min(args.exit_steps) < 1 or max(args.exit_steps) > 12):
            raise SystemExit("--exit-steps must lie in 1..12")
    if args.mode in SHARED_LOOP_MODES:
        if args.res != 224:
            raise SystemExit("recloop and blockloop train at --res 224 (the teachers run on the same input)")
        if args.feat_warm_epochs < 0 or args.feat_warm_epochs > args.epochs:
            raise SystemExit("--feat-warm-epochs must lie in 0..--epochs")
        if args.feat_warm_epochs > 0 and args.feat_beta is not None and args.feat_beta <= 0:
            raise SystemExit("--feat-warm-epochs needs a positive feature weight (--feat-beta > 0 or automatic)")
        if args.feat_beta is not None and args.feat_beta < 0:
            raise SystemExit("--feat-beta must be >= 0")
    if args.mode == "recloop":
        if any(not 1 <= e <= 9 for e in args.exit_recs):
            raise SystemExit("--exit-recs must lie in 1..9")
        if args.rec_step_lora < 0:
            raise SystemExit("--rec-step-lora must be >= 0")
        if args.rec_step_lora_ffn < 0:
            raise SystemExit("--rec-step-lora-ffn must be >= 0")
        if args.rec_lora_init == "svd" and args.rec_step_lora == 0 and args.rec_step_lora_ffn == 0:
            raise SystemExit("--rec-lora-init svd needs --rec-step-lora or --rec-step-lora-ffn > 0")
    if args.mode == "blockloop":
        if (min(args.bl_head, args.bl_mid, args.bl_loops, args.bl_tail) < 1
                or args.bl_head + args.bl_mid * args.bl_loops + args.bl_tail != 12):
            raise SystemExit("blockloop needs H, M, L, Tn >= 1 and H + M*L + Tn = 12")
        if args.bl_tie_epochs < 0 or (args.epochs > 0 and args.bl_tie_epochs > args.epochs):
            raise SystemExit("--bl-tie-epochs must lie in 0..--epochs")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    amp = bool(args.amp and device.type == "cuda")
    out = Path(os.path.expanduser(args.out)); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a", encoding="utf-8")

    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    student = build_student(args)
    ck0 = None
    if args.init_ckpt:
        ck0 = load_init_ckpt(student, args)
        say(f"INIT-CKPT {tilde(args.init_ckpt)}: epoch {ck0.get('epoch')}, step {ck0.get('step')}, "
            f"saved val top1 {(ck0.get('val') or {}).get('top1')}")
    elif args.init and args.mode not in SHARED_LOOP_MODES:
        # recloop and blockloop are initialised further down, because the select search needs data.
        student.load_vit(os.path.expanduser(args.init))
    if args.mode == "wloop" and args.narrow_init == "tiny" and not args.init_ckpt:
        student.load_tiny(os.path.expanduser(args.tiny_init))
    student = student.to(device).train()
    teacher = create_vit(args.teacher_arch, 45, dynamic=False)
    if args.teacher:
        st = torch.load(os.path.expanduser(args.teacher), map_location="cpu", weights_only=False)
        teacher.load_state_dict(st.get("model", st), strict=True)
    teacher = teacher.to(device).eval()
    for q in teacher.parameters():
        q.requires_grad_(False)

    res = eval_res(args)
    if args.synthetic:
        train_ds = SyntheticTrain(args.synthetic, args.seed)
        val_ds = SyntheticMultiRes(max(1, args.synthetic // 2), args.seed + 1, res)
        workers = 0
    else:
        root = Path(os.path.expanduser(args.data_root))
        train_ds, val_ds, workers = (TrainDS(root, args.crop_scale_min, args.rot90), MultiRes(root, "val", res),
                                     args.workers)
    dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=workers, drop_last=True,
                    generator=torch.Generator().manual_seed(args.seed), worker_init_fn=seed_worker,
                    persistent_workers=workers > 0, pin_memory=device.type == "cuda")
    vdl = DataLoader(val_ds, batch_size=args.eval_batch, shuffle=False, num_workers=workers)

    loop_ctx, loop_init = None, None
    if args.mode in SHARED_LOOP_MODES:
        src = create_vit(args.arch, 45)  # plain ViT: init source and feature teacher (random only with --synthetic)
        if args.init:
            src.load_state_dict(_plain_state(args.init), strict=True)
        fsrc = src
        if args.feat_teacher:
            fsrc = create_vit(args.arch, 45)
            fsrc.load_state_dict(_plain_state(args.feat_teacher), strict=True)
        if args.init_ckpt:  # weights loaded above: no init_from_vit, no select search, no anneal (tied)
            loop_init = {"method": "init-ckpt", "ckpt": tilde(args.init_ckpt), "ckpt_epoch": ck0.get("epoch"),
                         "ckpt_step": ck0.get("step")}
            say("INIT " + json.dumps(loop_init))
        elif args.mode == "recloop":
            sel_dl = None
            if args.rec_init == "select":
                sel_dl, sel_idx = select_subset_loader(args, workers)
            loop_init = student.init_from_vit(src, args.rec_init, sel_dl, device, amp, say)
            if sel_dl is not None:
                loop_init["subset"] = {"split": "train", "n": len(sel_idx), "seed": args.select_seed,
                                     "transform": "whole image resized (eval transform), no augmentation",
                                     "indices_in_train_list": sel_idx}
            (out / "select_table.json").write_text(json.dumps(loop_init, indent=1), encoding="utf-8")
            say("INIT " + json.dumps({k: v for k, v in loop_init.items() if k not in ("subset",)}))
        else:
            loop_init = student.init_from_vit(src)
            say("INIT " + json.dumps(loop_init))
        fteacher = copy.deepcopy(fsrc).to(device).eval()
        for q in fteacher.parameters():
            q.requires_grad_(False)
        loop_ctx = {"fteacher": fteacher, "beta": args.feat_beta, "warm": False}
        if args.feat_beta is not None:
            loop_ctx["beta_info"] = {"beta": args.feat_beta, "source": "--feat-beta"}
        elif args.init_ckpt:  # a continuation keeps the beta of the original run and does not measure it again
            loop_ctx["beta"], loop_ctx["beta_info"] = init_ckpt_beta(args.init_ckpt)

    decay, no_decay = [], []
    # timm models: only Conv and Linear weights get weight decay. Layer-scale gammas and attention-bias
    # tables have 2 or more dimensions but are not weight matrices.
    # ViT models: every parameter with 2 or more dimensions except cls_token, pos_embed and reg_token.
    conv_lin = {id(mod.weight) for mod in student.modules() if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear))}
    timm_rule = isinstance(student, TimmSingle)
    for name, prm in student.named_parameters():
        is_matrix = prm.ndim >= 2 and not name.endswith(("cls_token", "pos_embed", "reg_token"))
        if timm_rule:
            is_matrix = id(prm) in conv_lin
        if isinstance(student, MoELoop):
            is_matrix = is_matrix and not name.endswith(MoELoop.NO_DECAY_SUFFIXES)
        if isinstance(student, (RecLoop, BlockLoop)) and student.NO_DECAY_SUFFIXES:
            is_matrix = is_matrix and not name.endswith(student.NO_DECAY_SUFFIXES)
        (decay if is_matrix else no_decay).append(prm)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    spe = len(dl)
    total = args.epochs * spe
    warm = min(args.warmup_epochs * spe, total)
    floor = args.min_lr / args.lr

    def lr_scale(i):  # Linear warmup per iteration, then cosine decay to min_lr.
        if i < warm:
            return (i + 1) / max(1, warm)
        prog = (i - warm) / max(1, total - warm - 1)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = ModelEMA(student, args.ema) if args.ema > 0 else None
    mix_rng = np.random.default_rng(args.seed + 3000) if args.mixup_alpha > 0 else None  # own RNG, for mixing only
    # mixing in epochs 1..mix_epochs. Adding 0.5 rounds .5 up (Python round() gives 0 for 0.5)
    mix_epochs = args.epochs - int(math.floor(args.mix_off_frac * args.epochs + 0.5))
    gen = torch.Generator(device=device).manual_seed(args.seed)  # rloop: generator for --select random
    if args.mode in ("depth", "mrloop", "timm-mr"):
        gen = torch.Generator().manual_seed(args.seed)  # CPU generator: truncation depth / low resolution
    vgen_seed = args.seed + 1000
    serial = {k: tilde(v) for k, v in vars(args).items()}
    say("ARGS " + json.dumps(serial))
    say(f"steps/epoch {spe}, total steps {total}, warmup {warm}, train n {len(train_ds)}, val n {len(val_ds)}")
    extra_hist = {}
    if args.mode == "wloop":
        v0 = evaluate(student, vdl, args, device, amp, torch.Generator(device=device).manual_seed(vgen_seed))
        extra_hist["initial_val"] = {"val": v0, "passes": ["pass1 (narrow)", "pass2 (full)"],
                                     "narrow_init": args.narrow_init}
        say("EVAL0 before training " + json.dumps(extra_hist["initial_val"]))
    if args.mode == "moeloop":
        init0 = {"exits": list(student.exit_steps), "moe_k": args.moe_k, "attn_groups": args.attn_groups,
                 "moe_init": args.moe_init, "gate_init": args.moe_gate_init}
        hard0 = student.hard
        for name, hard in (("soft", False), ("hard", True)):
            student.hard = hard
            init0[f"val_{name}"] = evaluate(student, vdl, args, device, amp)
        student.hard = hard0
        extra_hist["initial_val"] = init0
        say("EVAL0 before training " + json.dumps(init0))
        (out / "history.json").write_text(json.dumps({"steps_per_epoch": spe, "total_steps": total, "history": [],
                                                       **extra_hist}, indent=1), encoding="utf-8")
    anneal_steps = 0
    if args.mode == "blockloop" and student.own is not None:
        anneal_steps = max(1, int(round(float(args.bl_tie_epochs) * spe)))

    def update_anneal(i):
        """blockloop: alpha = i / anneal_steps before step i. At alpha = 1 the own weights are dropped."""
        if args.mode != "blockloop" or student.own is None:
            return
        student.set_alpha(i / anneal_steps)
        if ema is not None:
            ema.model.set_alpha(i / anneal_steps)
        if i >= anneal_steps:
            student.drop_own()
            if ema is not None:
                ema.model.drop_own()
            prune_optimizer(opt, student)
            say(f"ANNEAL done at step {i}: own weights dropped, params {sum(q.numel() for q in student.parameters()):,}")

    if args.mode in SHARED_LOOP_MODES:
        v0 = evaluate(student, vdl, args, device, amp)
        extra_hist["initial_val"] = {"val": v0, "outputs": list(student.exit_names), "init": loop_init,
                                     "params_unique": int(sum(q.numel() for q in student.parameters()))}
        if args.mode == "blockloop":
            extra_hist["initial_val"].update(alpha=student.alpha, anneal_steps=anneal_steps)
        say("EVAL0 before training " + json.dumps({"val": v0, "outputs": list(student.exit_names)}))
        (out / "history.json").write_text(json.dumps({"steps_per_epoch": spe, "total_steps": total, "history": [],
                                                       **extra_hist}, indent=1, default=str), encoding="utf-8")
    if args.init_ckpt:  # EVAL0 in every mode, next to the VAL of the checkpoint
        if "initial_val" not in extra_hist:
            v0 = evaluate(student, vdl, args, device, amp, torch.Generator(device=device).manual_seed(vgen_seed))
            extra_hist["initial_val"] = {"val": v0}
        extra_hist["initial_val"]["init_ckpt"] = {"path": tilde(args.init_ckpt), "epoch": ck0.get("epoch"),
                                                  "step": ck0.get("step"), "val": ck0.get("val")}
        say("EVAL0 init-ckpt " + json.dumps({"val_top1": extra_hist["initial_val"].get("val", {}).get("top1"),
                                             "ckpt_val_top1": (ck0.get("val") or {}).get("top1")}))
        (out / "history.json").write_text(json.dumps({"steps_per_epoch": spe, "total_steps": total, "history": [],
                                                       **extra_hist}, indent=1, default=str), encoding="utf-8")
    best, hist, step, stop, t0 = -1.0, [], 0, False, time.time()
    last = None
    for epoch in range(1, args.epochs + 1):
        loss_sum, nb = 0.0, 0
        if loop_ctx is not None:
            loop_ctx["warm"] = epoch <= args.feat_warm_epochs
            student.set_warm(loop_ctx["warm"])
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if mix_rng is not None and epoch <= mix_epochs:
                x, y, _ = mix_batch(x, y, args, mix_rng)  # y: mixed one-hot target
            update_anneal(step)
            with autocast(amp):
                loss, _ = compute_loss(student, teacher, x, y, args, gen, ctx=loop_ctx)
            if loop_ctx is not None and "beta_info" in loop_ctx and "beta_info" not in extra_hist:
                extra_hist["beta_info"] = loop_ctx["beta_info"]
                say("BETA " + json.dumps(loop_ctx["beta_info"]))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step + 1}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            scaler.step(opt); scaler.update(); sched.step()
            if ema is not None:
                ema.update(student)
            step += 1; loss_sum += loss.item(); nb += 1
            if step % 50 == 0:
                say(f"step {step} epoch {epoch} loss {loss.item():.4f} lr {opt.param_groups[0]['lr']:.2e} "
                    f"t={time.time() - t0:.0f}s")
            if args.max_steps is not None and step >= args.max_steps:
                stop = True
                break
        update_anneal(step)
        vgen = torch.Generator(device=device).manual_seed(vgen_seed)
        net = student if ema is None else ema.model  # --ema: validate and save the EMA weights
        v = evaluate(net, vdl, args, device, amp, vgen)
        sel = v["top1"][-1]
        rec = {"epoch": epoch, "step": step, "train_loss": loss_sum / max(1, nb), "val": v,
               "selection_metric": {"rloop": "val top1 of pass 2", "wloop": "val top1 of pass 2",
                                    "depth": "val top1 of the 12-block exit",
                                    "mrloop": "val top1 of the 224 pass",
                                    "timm-mr": "val top1 of the 224 pass",
                                    "moeloop": "val top1 of the final step",
                                    "recloop": "val top1 of the final output",
                                    "blockloop": "val top1 of the final output (tied model only)"}.get(
                                        args.mode, "val top1"),
               "seconds": time.time() - t0}
        eligible = True
        if loop_ctx is not None:
            rec["outputs"] = list(student.exit_names)
            rec["feature_warm_epoch"] = bool(loop_ctx["warm"])
            if args.mode == "blockloop":
                rec["alpha"] = student.alpha
                rec["tied"] = eligible = student.own is None
        if ema is not None:
            rec["weights"] = "ema"
        if mix_rng is not None:
            rec["mixing"] = epoch <= mix_epochs
        hist.append(rec)
        say("EVAL " + json.dumps(rec))
        if not eligible:
            say("not saved: anneal not finished (own weights still present)")
        if eligible and sel > best:
            best = sel
            torch.save({"model": net.state_dict(), "mode": args.mode, "args": serial, "epoch": epoch,
                        "step": step, "val": v}, out / "best.pt")
            say(f"saved best (val {sel:.3f})")
        if ema is not None and eligible:  # written every epoch: at the end it holds the EMA weights of the last epoch
            torch.save({"model": net.state_dict(), "mode": args.mode, "args": serial, "epoch": epoch,
                        "step": step, "val": v}, out / "last.pt")
            last = {"epoch": epoch, "val": sel}
        (out / "history.json").write_text(json.dumps({"steps_per_epoch": spe, "total_steps": total,
                                                       "stopped_by_max_steps": stop, "history": hist,
                                                       **extra_hist},
                                                      indent=1, default=str), encoding="utf-8")
        if stop:
            break
    if last is not None:
        say(f"last.pt: EMA weights of epoch {last['epoch']} (val {last['val']:.3f})")
    if loop_ctx is not None:
        student.set_warm(False)
    say("TRAINING DONE")
    log.close()
    return {"best_val": best, "steps": step, "out": str(out), **extra_hist}


if __name__ == "__main__":
    main()
