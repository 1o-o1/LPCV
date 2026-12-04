"""Train RLoop (--mode rloop) or a one-pass baseline (--mode single) with one shared recipe.

Recipe (every row): init from a fine-tuned checkpoint; frozen ViT-B teacher run at 224 on the same
augmented image; loss per pass = CE (label smoothing 0.1) + 1.0 * KL(T=2) * T^2; rloop sums the
pass-1 and pass-2 losses. AdamW lr 5e-5, weight decay 0.05 on weight matrices only (none on 1-D
params, cls_token, pos_embed), batch 64, 10 epochs, 1 warmup epoch (per-iteration linear), cosine to
1e-6, AMP fp16 on CUDA, seeded. The number of steps is fixed by --epochs (no wall-clock logic).
Train aug: RandomResizedCrop 224 scale (0.5, 1) bicubic,
hflip, vflip, mean = std = 0.5; lower-resolution student inputs are bicubic (antialias) resizes of
that 224 tensor. VAL during training: whole image resized to r with PIL bicubic.
Checkpoint: best VAL top-1 of pass 2 (rloop) or of the single pass (single).

Depth-exit modes (same recipe, model_depth_exit.py):
  --mode depth: one ViT at --res (224). Each batch: the full 12-block pass plus a pass truncated after
    n blocks, n drawn per batch from --depth-train-exits (default 6 8 10) with a generator seeded by
    --seed; the shared prefix is computed once (same loss and gradients as two separate passes).
    Loss = CE+KD(truncated) + CE+KD(full). Checkpoint: best VAL top-1 of the 12-block exit.
  --mode wloop: one ViT-S; pass 1 = narrow (ViT-Ti-shaped) slice at --res, pass 2 = full width at --res.
    Loss = CE+KD(pass 1) + CE+KD(pass 2). --narrow-init slice (default) keeps the slice of the fine-tuned
    ViT-S; --narrow-init tiny copies --tiny-init (fine-tuned ViT-Ti) into the slice and the narrow
    norm/head. The VAL accuracy of both passes before the first step is logged (EVAL0) and saved in
    history.json as "initial_val". Checkpoint: best VAL top-1 of pass 2.

Resolution-loop mode (same recipe, model_resolution_loop.py):
  --mode mrloop: one ViT (init from --init as single mode) used at several resolutions. Each batch: one
    pass at 224 and one pass at r, r drawn per batch from --mr-res with a CPU generator seeded by --seed;
    the r input is the same augmented 224 crop resized to r (bicubic, antialias); the teacher runs once
    at 224. Loss = CE+KD(224) + CE+KD(r); --mr-self-kd adds --mr-self-kd-weight * KL(T=--kd-temp) * T^2
    from the detached 224 student logits to the r logits. VAL is evaluated at every r in --mr-res and
    at 224. Checkpoint: best VAL top-1 of the 224 pass.

Token-merging and timm modes (same recipe, model_merge_and_timm.py; both are one pass at --res, trained and checkpointed as single):
  --mode merge: timm ViT (init from --init as single mode) with token merging between the attention and
    the MLP of every block i >= --merge-start, --merge-r tokens removed per block, log(size) attention
    bias. The same schedule is used in training and evaluation.
  --mode timm-single: any timm classifier by --arch (e.g. repvit_m0_9, fastvit_t8, efficientformerv2_s1),
    45-class head. Init: --init (a checkpoint of this architecture) or --timm-pretrained (timm weights,
    downloaded on first use; the classifier head is new). --res sets the input resolution (e.g. 160,
    192, 224) as in single mode; --lr sets the peak learning rate in every mode.

MoE-loop mode (same recipe, model_moe_loop.py):
  --mode moeloop: a ViT (init from --init, a fine-tuned plain ViT of --arch) run for 12 steps with
    --attn-groups shared attention modules and --moe-k shared expert MLPs mixed per image by a router
    (see model_moe_loop). --exit-steps adds exits with their own norm and head. Loss = CE+KD on the final
    step, plus for each earlier exit CE+KD(teacher) + KL(T)*T^2 from the detached final-step logits
    (weight 1 each). VAL is evaluated at every exit; before the first step it is evaluated with soft
    mixing and with the arg-max expert (EVAL0, history.json "initial_val"; --epochs 0 gives only
    this). --moe-hard uses the arg-max expert at evaluation (training always mixes). Weight decay:
    expert weights and the gate Linear weight; none on expert biases, gate table, scales, norms.
    Checkpoint: best VAL top-1 of the final step.

Shared-loop modes (model_shared_loops.py), loss:
  L = sum_j w_j [0.5 CE(y, z_j) + 0.5 T^2 KL(teacher || z_j)] + beta * feature term
  (CE with --label-smoothing, T = --kd-temp, logit teacher = --teacher ViT-B). Feature term =
  (1/K) sum_k mean over (batch, tokens) || LN0(h_k) - LN0(t_k) ||^2 against the frozen plain ViT-Ti
  given by --init (or --feat-teacher); LN0 = LayerNorm without affine parameters. beta: --feat-beta,
  or automatic (None): logit term / feature term on the first training batch (model_shared_loops.set_auto_beta);
  0 disables. --feat-warm-epochs N: the first N epochs use beta * feature term only, with the
  embedding, head/tail blocks, final norm/head and exit heads frozen (requires_grad False).
  --mode recloop: block 1 and 12 dense, blocks 2..11 = 10 recursions with --rec-attn A attention
    groups and --rec-experts E FFN experts (fixed contiguous tables), --rec-step-norm, --rec-step-lora r,
    exits after --exit-recs (default 2 4 6), w_j equal (raw weight of the final output --exit-w-last).
    Init (--rec-init): select = greedy one-block-per-group search on a fixed --select-n image subset of
    the TRAINING split (eval transform, drawn with --select-seed), written to select_table.json; mean =
    group mean. Feature pairs: recursion k against teacher block k+1.
  --mode blockloop: --bl-head H --bl-mid M --bl-loops L --bl-tail Tn (H + M*L + Tn = 12). Annealed
    tying over --bl-tie-epochs N (alpha = step / (N * steps per epoch), per step); at alpha = 1 the own
    weights are dropped (optimizer state included). Checkpoints are written only after that (tied
    model); N = 0 is hard tying from step 0. --bl-step-norm, --bl-gate (default on), --bl-kv-reuse,
    --bl-exit (logits after every pass; loss: final 0.5 CE + 0.5 KD plus, for each earlier pass,
    0.5 CE + 0.5 KD(teacher) + 0.5 T^2 KL from the detached final logits). Feature pairs: application j
    against teacher block j, j = 1..12.
  Both: EVAL0 before the first step (history.json "initial_val"), VAL at every output, checkpoint by
  VAL top-1 of the final output.

Multi-resolution timm mode (model_multires.py):
  --mode timm-mr: a timm classifier by --arch (init as timm-single: --init or --timm-pretrained; per-model
    normalisation as TimmSingle) trained as mrloop: each batch one pass at 224 and one at r drawn from
    --mr-res (same crop resized, bicubic antialias), teacher once at 224, CE+KD on both passes,
    --mr-self-kd / --mr-self-kd-weight as mrloop. BN running statistics shared by all resolutions.
    VAL at every r in --mr-res and 224; checkpoint by VAL top-1 of the 224 pass.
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
import model_shared_loops as H7
from model_shared_loops import SHARED_LOOP_MODES, BlockLoop, RecLoop
from model_multires import TimmMR
from model_two_pass import CARRY_CHOICES, SELECT_CHOICES, RLoop, create_vit

DEFAULT_DATA = os.environ.get("LPCV_DATA", "~/lpcv/data/resisc45")  # folder with the RESISC45 images and lists/


def read_list(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rel, lab = line.rsplit("\t", 1)
            out.append((rel.strip(), int(lab)))
    return out


class TrainDS(Dataset):
    def __init__(self, root):
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        self.root = Path(root)
        self.items = read_list(self.root / "lists" / "train.txt")
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.5, 1.0), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
            transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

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
    """Replace the home directory by ~ so no user name is written to files."""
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
        return RecLoop(args.arch, 45, args.rec_experts, args.rec_attn, args.rec_step_norm, args.rec_step_lora,
                       args.exit_recs)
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
    return ce + args.kd_weight * kd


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
        return H7.compute_loss(student, teacher, resize(x, args.res), y, args, ctx)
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
    p.add_argument("--init", help="fine-tuned student checkpoint (dense_ft_s16/best.pt for ViT-S)")
    p.add_argument("--teacher-arch", default="vit_base_patch16_224")
    p.add_argument("--teacher", help="fine-tuned ViT-B checkpoint")
    p.add_argument("--out", required=True)
    p.add_argument("--data-root", default=DEFAULT_DATA)
    p.add_argument("--res", type=int, default=224, help="single mode input resolution")
    p.add_argument("--r1", type=int, default=112)
    p.add_argument("--r2", type=int, default=224)
    p.add_argument("--keep", type=float, default=0.5)
    p.add_argument("--select", choices=SELECT_CHOICES, default="attn")
    p.add_argument("--carry", choices=CARRY_CHOICES, default="cls+patch")
    p.add_argument("--depth-train-exits", type=int, nargs="+", default=[6, 8, 10],
                   help="depth mode: truncation depths sampled per batch")
    p.add_argument("--narrow-init", choices=["slice", "tiny"], default="slice", help="wloop mode")
    p.add_argument("--tiny-init", help="wloop --narrow-init tiny: fine-tuned ViT-Ti checkpoint")
    p.add_argument("--mr-res", type=int, nargs="+", default=[160, 176, 192],
                   help="mrloop: low resolutions, one drawn per batch")
    p.add_argument("--mr-self-kd", action="store_true", help="mrloop: KL from detached 224 logits to low-res")
    p.add_argument("--mr-self-kd-weight", type=float, default=1.0)
    p.add_argument("--merge-r", type=int, default=8, help="merge mode: tokens removed per merging block")
    p.add_argument("--merge-start", type=int, default=0, help="merge mode: first block that merges")
    p.add_argument("--timm-pretrained", action="store_true",
                   help="timm-single mode: start from timm pretrained weights (download) instead of --init")
    p.add_argument("--moe-k", type=int, default=12, help="moeloop: number of expert MLPs (1..12)")
    p.add_argument("--attn-groups", type=int, choices=ATTN_GROUP_CHOICES, default=12,
                   help="moeloop: step t uses attention group floor(t*A/12)")
    p.add_argument("--moe-init", choices=INIT_CHOICES, default="mean",
                   help="moeloop: merged expert / attention = mean of the group's blocks, or its first block")
    p.add_argument("--moe-gate-init", type=float, default=16.0,
                   help="moeloop: initial gate-table logit of each step's own expert group (others 0); "
                        "16 keeps the K=A=12 start within 1e-4 of the plain ViT (12 did not)")
    p.add_argument("--moe-hard", action="store_true", help="moeloop: arg-max expert at evaluation")
    p.add_argument("--exit-steps", type=int, nargs="+", default=None,
                   help="moeloop: exits (steps 1..12, 12 always added), each with its own norm and head")
    # recloop and blockloop (model_shared_loops.py)
    p.add_argument("--rec-experts", type=int, choices=H7.REC_EXPERT_CHOICES, default=4, help="recloop: FFN experts E")
    p.add_argument("--rec-attn", type=int, choices=H7.REC_ATTN_CHOICES, default=1, help="recloop: attention groups A")
    p.add_argument("--rec-step-norm", action="store_true", help="recloop: own LN1/LN2 per recursion")
    p.add_argument("--rec-step-lora", type=int, default=0, help="recloop: per-recursion LoRA rank on qkv and proj (0 off)")
    p.add_argument("--rec-init", choices=H7.REC_INIT_CHOICES, default="select",
                   help="recloop: select = greedy one-block-per-group search on a training subset; mean = group mean")
    p.add_argument("--select-n", type=int, default=1000, help="recloop select: training-subset size")
    p.add_argument("--select-seed", type=int, default=0, help="recloop select: seed of the training-subset draw")
    p.add_argument("--exit-recs", type=int, nargs="*", default=list(H7.DEFAULT_EXIT_RECS),
                   help="recloop: exits after these recursions (1..9); none = final output only")
    p.add_argument("--exit-w-last", type=float, default=1.0,
                   help="recloop: raw loss weight of the final output (others 1), weights normalised to sum 1")
    p.add_argument("--feat-beta", type=float, default=None,
                   help="recloop/blockloop: feature-term weight (default: automatic at step 0; 0 disables)")
    p.add_argument("--feat-warm-epochs", type=int, default=0,
                   help="recloop/blockloop: first N epochs train the feature term only (head/tail/exits frozen)")
    p.add_argument("--feat-teacher", help="recloop/blockloop: plain ViT checkpoint for the feature term (default: --init)")
    p.add_argument("--bl-head", type=int, default=2, help="blockloop: unshared head blocks H")
    p.add_argument("--bl-mid", type=int, default=4, help="blockloop: distinct middle layers M")
    p.add_argument("--bl-loops", type=int, default=2, help="blockloop: passes of the middle block L")
    p.add_argument("--bl-tail", type=int, default=2, help="blockloop: unshared tail blocks Tn")
    p.add_argument("--bl-tie-epochs", type=float, default=2.0,
                   help="blockloop: anneal length in epochs (alpha 0 -> 1 per step); 0 = hard tying from step 0")
    p.add_argument("--bl-step-norm", action=argparse.BooleanOptionalAction, default=True,
                   help="blockloop: own LN1/LN2 per middle application")
    p.add_argument("--bl-gate", action=argparse.BooleanOptionalAction, default=True,
                   help="blockloop: per-application per-channel write-back gate (init 1)")
    p.add_argument("--bl-kv-reuse", action="store_true", help="blockloop: passes 2..L reuse pass-1 keys and values")
    p.add_argument("--bl-exit", action="store_true", help="blockloop: loop-count exit (tail + head after every pass)")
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
                   help="N>0: random tensors (N train, N/2 val), random weights allowed; tests only")
    p.add_argument("--max-steps", type=int, help="smoke runs only: stop after this many steps")
    return p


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
    if args.mode in ("timm-single", "timm-mr"):
        if not args.synthetic and (args.teacher is None or (args.init is None and not args.timm_pretrained)):
            raise SystemExit(f"{args.mode} needs --teacher and --init or --timm-pretrained "
                             "(random weights only with --synthetic)")
    elif not args.synthetic and (args.init is None or args.teacher is None):
        raise SystemExit("--init and --teacher are required (random weights only with --synthetic)")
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
    if args.init and args.mode not in SHARED_LOOP_MODES:  # recloop/blockloop: initialised below (select search needs data)
        student.load_vit(os.path.expanduser(args.init))
    if args.mode == "wloop" and args.narrow_init == "tiny":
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
        train_ds, val_ds, workers = TrainDS(root), MultiRes(root, "val", res), args.workers
    dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=workers, drop_last=True,
                    generator=torch.Generator().manual_seed(args.seed), worker_init_fn=seed_worker,
                    persistent_workers=workers > 0, pin_memory=device.type == "cuda")
    vdl = DataLoader(val_ds, batch_size=args.eval_batch, shuffle=False, num_workers=workers)

    h7ctx, h7_init = None, None
    if args.mode in SHARED_LOOP_MODES:
        src = create_vit(args.arch, 45)  # plain ViT: init source and feature teacher (random only with --synthetic)
        if args.init:
            src.load_state_dict(_plain_state(args.init), strict=True)
        fsrc = src
        if args.feat_teacher:
            fsrc = create_vit(args.arch, 45)
            fsrc.load_state_dict(_plain_state(args.feat_teacher), strict=True)
        if args.mode == "recloop":
            sel_dl = None
            if args.rec_init == "select":
                sel_dl, sel_idx = select_subset_loader(args, workers)
            h7_init = student.init_from_vit(src, args.rec_init, sel_dl, device, amp, say)
            if sel_dl is not None:
                h7_init["subset"] = {"split": "train", "n": len(sel_idx), "seed": args.select_seed,
                                     "transform": "whole image resized (eval transform), no augmentation",
                                     "indices_in_train_list": sel_idx}
            (out / "select_table.json").write_text(json.dumps(h7_init, indent=1), encoding="utf-8")
            say("INIT " + json.dumps({k: v for k, v in h7_init.items() if k not in ("subset",)}))
        else:
            h7_init = student.init_from_vit(src)
            say("INIT " + json.dumps(h7_init))
        fteacher = copy.deepcopy(fsrc).to(device).eval()
        for q in fteacher.parameters():
            q.requires_grad_(False)
        h7ctx = {"fteacher": fteacher, "beta": args.feat_beta, "warm": False}
        if args.feat_beta is not None:
            h7ctx["beta_info"] = {"beta": args.feat_beta, "source": "--feat-beta"}

    decay, no_decay = [], []
    # TimmSingle: weight matrices = Conv/Linear weights only (layer-scale gammas and attention-bias
    # tables are >= 2-D but are not weight matrices). ViT students: unchanged rule.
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

    def lr_scale(i):  # same per-iteration warmup + cosine-to-floor as code/finetune_dense.py
        if i < warm:
            return (i + 1) / max(1, warm)
        prog = (i - warm) / max(1, total - warm - 1)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator(device=device).manual_seed(args.seed)  # random token selection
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
        """blockloop: alpha = i / anneal_steps before step i; at alpha = 1 the own weights are dropped."""
        if args.mode != "blockloop" or student.own is None:
            return
        student.set_alpha(i / anneal_steps)
        if i >= anneal_steps:
            student.drop_own()
            prune_optimizer(opt, student)
            say(f"ANNEAL done at step {i}: own weights dropped, params {sum(q.numel() for q in student.parameters()):,}")

    if args.mode in SHARED_LOOP_MODES:
        v0 = evaluate(student, vdl, args, device, amp)
        extra_hist["initial_val"] = {"val": v0, "outputs": list(student.exit_names), "init": h7_init,
                                     "params_unique": int(sum(q.numel() for q in student.parameters()))}
        if args.mode == "blockloop":
            extra_hist["initial_val"].update(alpha=student.alpha, anneal_steps=anneal_steps)
        say("EVAL0 before training " + json.dumps({"val": v0, "outputs": list(student.exit_names)}))
        (out / "history.json").write_text(json.dumps({"steps_per_epoch": spe, "total_steps": total, "history": [],
                                                       **extra_hist}, indent=1, default=str), encoding="utf-8")
    best, hist, step, stop, t0 = -1.0, [], 0, False, time.time()
    for epoch in range(1, args.epochs + 1):
        loss_sum, nb = 0.0, 0
        if h7ctx is not None:
            h7ctx["warm"] = epoch <= args.feat_warm_epochs
            student.set_warm(h7ctx["warm"])
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            update_anneal(step)
            with autocast(amp):
                loss, _ = compute_loss(student, teacher, x, y, args, gen, ctx=h7ctx)
            if h7ctx is not None and "beta_info" in h7ctx and "beta_info" not in extra_hist:
                extra_hist["beta_info"] = h7ctx["beta_info"]
                say("BETA " + json.dumps(h7ctx["beta_info"]))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step + 1}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            step += 1; loss_sum += loss.item(); nb += 1
            if step % 50 == 0:
                say(f"step {step} epoch {epoch} loss {loss.item():.4f} lr {opt.param_groups[0]['lr']:.2e} "
                    f"t={time.time() - t0:.0f}s")
            if args.max_steps is not None and step >= args.max_steps:
                stop = True
                break
        update_anneal(step)
        vgen = torch.Generator(device=device).manual_seed(vgen_seed)
        v = evaluate(student, vdl, args, device, amp, vgen)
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
        if h7ctx is not None:
            rec["outputs"] = list(student.exit_names)
            rec["feature_warm_epoch"] = bool(h7ctx["warm"])
            if args.mode == "blockloop":
                rec["alpha"] = student.alpha
                rec["tied"] = eligible = student.own is None
        hist.append(rec)
        say("EVAL " + json.dumps(rec))
        if not eligible:
            say("not saved: anneal not finished (own weights still present)")
        if eligible and sel > best:
            best = sel
            torch.save({"model": student.state_dict(), "mode": args.mode, "args": serial, "epoch": epoch,
                        "step": step, "val": v}, out / "best.pt")
            say(f"saved best (val {sel:.3f})")
        (out / "history.json").write_text(json.dumps({"steps_per_epoch": spe, "total_steps": total,
                                                       "stopped_by_max_steps": stop, "history": hist,
                                                       **extra_hist},
                                                      indent=1, default=str), encoding="utf-8")
        if stop:
            break
    if h7ctx is not None:
        student.set_warm(False)
    say("TRAINING DONE")
    log.close()
    return {"best_val": best, "steps": step, "out": str(out), **extra_hist}


if __name__ == "__main__":
    main()
