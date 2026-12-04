# Run record

This file lists the training runs of each model family with their exact `src/train.py` arguments. The arguments are copied from the original run lists. Only the table layout is added. The results of most runs are in the `results/` folder named in each section.

How a table row becomes a command:

- The placeholders `S16`, `TI16`, `INIT0`, `INIT1` and `INIT2` are replaced by checkpoint paths, and `--teacher <ViT-B/16 checkpoint>` (the fine-tuned ViT-B/16 teacher) is appended.
- Training: `python -B src/train.py <arguments> --seed <seed> --out runs/<run>`. Evaluation: `python -B src/evaluate.py` on `runs/<run>/best.pt`.
- `S16` = fine-tuned ViT-S/16 checkpoint (`dense_ft_s16/best.pt`). `TI16` = fine-tuned ViT-Ti/16 checkpoint (`dense_ft_ti16/best.pt`).
- `INIT0`, `INIT1`, `INIT2` = the checkpoint files `init/t224_vit.pt`, `init/t224_s1_vit.pt` and `init/t224_s2_vit.pt`.
- No checkpoint is included in this repository.
- Kind (MoE-loop and multi-resolution runs) is the evaluation type that the original job script used for the run: `single`, `moe`, `moeex` or `mr`. The job script is not included.

## Depth exits and width loop (results in `results/depth_exits/`)

Batch 1:

| Run | Seed | train.py arguments |
|---|---|---|
| `h5_wloop_tiny` | 0 | `--mode wloop --res 224 --init S16 --narrow-init tiny --tiny-init TI16` |
| `h6_wloop_slice` | 0 | `--mode wloop --res 224 --init S16 --narrow-init slice` |
| `h4_sdepth` | 0 | `--mode depth --res 224 --init S16` |
| `h3_tdepth` | 0 | `--mode depth --res 224 --arch vit_tiny_patch16_224 --init TI16` |
| `h1_t192` | 0 | `--mode single --res 192 --arch vit_tiny_patch16_224 --init TI16` |
| `h2_t176` | 0 | `--mode single --res 176 --arch vit_tiny_patch16_224 --init TI16` |

Batch 2:

| Run | Seed | train.py arguments |
|---|---|---|
| `h2_t176_s1` | 1 | `--mode single --res 176 --arch vit_tiny_patch16_224 --init TI16` |
| `h2_t176_s2` | 2 | `--mode single --res 176 --arch vit_tiny_patch16_224 --init TI16` |
| `h3_tdepth_s1` | 1 | `--mode depth --res 224 --arch vit_tiny_patch16_224 --init TI16` |
| `h3_tdepth_s2` | 2 | `--mode depth --res 224 --arch vit_tiny_patch16_224 --init TI16` |

## Resolution loop (results in `results/resolution_loop/`)

Batch 1:

| Run | Seed | train.py arguments |
|---|---|---|
| `m1_r176` | 0 | `--mode mrloop --mr-res 176 --arch vit_tiny_patch16_224 --init TI16` |
| `m2_r176_skd` | 0 | `--mode mrloop --mr-res 176 --mr-self-kd --arch vit_tiny_patch16_224 --init TI16` |
| `m3_r3_skd` | 0 | `--mode mrloop --mr-res 160 176 192 --mr-self-kd --arch vit_tiny_patch16_224 --init TI16` |
| `m4_r160_skd` | 0 | `--mode mrloop --mr-res 160 --mr-self-kd --arch vit_tiny_patch16_224 --init TI16` |
| `c1_t224_e20` | 0 | `--mode single --res 224 --epochs 20 --arch vit_tiny_patch16_224 --init TI16` |
| `c2_t176_e20` | 0 | `--mode single --res 176 --epochs 20 --arch vit_tiny_patch16_224 --init TI16` |

Batch 2:

| Run | Seed | train.py arguments |
|---|---|---|
| `m4_r160_skd_s1` | 1 | `--mode mrloop --mr-res 160 --mr-self-kd --arch vit_tiny_patch16_224 --init TI16` |
| `m3_r3_skd_s1` | 1 | `--mode mrloop --mr-res 160 176 192 --mr-self-kd --arch vit_tiny_patch16_224 --init TI16` |
| `m4_r160_skd_s2` | 2 | `--mode mrloop --mr-res 160 --mr-self-kd --arch vit_tiny_patch16_224 --init TI16` |
| `m3_r3_skd_s2` | 2 | `--mode mrloop --mr-res 160 176 192 --mr-self-kd --arch vit_tiny_patch16_224 --init TI16` |

## Single models: timm classifiers and token merging (results in `results/single_models/`)

Batch 1:

| Run | Seed | train.py arguments |
|---|---|---|
| `ts_effv2_lr5e5` | 0 | `--mode timm-single --arch efficientformerv2_s1 --timm-pretrained --lr 5e-5` |
| `ts_effv2_lr2e4` | 0 | `--mode timm-single --arch efficientformerv2_s1 --timm-pretrained --lr 2e-4` |
| `ts_fastvit_lr5e5` | 0 | `--mode timm-single --arch fastvit_t8 --timm-pretrained --lr 5e-5` |
| `ts_fastvit_lr2e4` | 0 | `--mode timm-single --arch fastvit_t8 --timm-pretrained --lr 2e-4` |
| `ts_repvit_lr5e5` | 0 | `--mode timm-single --arch repvit_m0_9 --timm-pretrained --lr 5e-5` |
| `ts_repvit_lr2e4` | 0 | `--mode timm-single --arch repvit_m0_9 --timm-pretrained --lr 2e-4` |
| `mg_s_r16` | 0 | `--mode merge --arch vit_small_patch16_224 --init S16 --merge-r 16 --merge-start 0` |
| `mg_s_r32` | 0 | `--mode merge --arch vit_small_patch16_224 --init S16 --merge-r 32 --merge-start 0` |
| `mg_t_r7` | 0 | `--mode merge --arch vit_tiny_patch16_224 --init TI16 --merge-r 7 --merge-start 0` |
| `mg_t_r12` | 0 | `--mode merge --arch vit_tiny_patch16_224 --init TI16 --merge-r 12 --merge-start 0` |

Batch 2:

| Run | Seed | train.py arguments |
|---|---|---|
| `ts_effv2_lr2e4_s1` | 1 | `--mode timm-single --arch efficientformerv2_s1 --timm-pretrained --lr 2e-4` |
| `ts_effv2_lr2e4_s2` | 2 | `--mode timm-single --arch efficientformerv2_s1 --timm-pretrained --lr 2e-4` |
| `mg_t_r7_s1` | 1 | `--mode merge --arch vit_tiny_patch16_224 --init TI16 --merge-r 7 --merge-start 0` |
| `mg_t_r7_s2` | 2 | `--mode merge --arch vit_tiny_patch16_224 --init TI16 --merge-r 7 --merge-start 0` |

## MoE loop and its baselines (results not included)

Batch 1:

| Run | Seed | Kind | train.py arguments |
|---|---|---|---|
| `h6_ti_lr2e4` | 0 | single | `--mode single --res 224 --arch vit_tiny_patch16_224 --init TI16 --lr 2e-4` |
| `h6_ti_lr2e4_s1` | 1 | single | `--mode single --res 224 --arch vit_tiny_patch16_224 --init TI16 --lr 2e-4` |
| `h6_ti_lr2e4_s2` | 2 | single | `--mode single --res 224 --arch vit_tiny_patch16_224 --init TI16 --lr 2e-4` |
| `h6_ti_lr1e4` | 0 | single | `--mode single --res 224 --arch vit_tiny_patch16_224 --init TI16 --lr 1e-4` |
| `h6_fastvit_lr2e4_s1` | 1 | single | `--mode timm-single --arch fastvit_t8 --timm-pretrained --lr 2e-4` |
| `h6_fastvit_lr2e4_s2` | 2 | single | `--mode timm-single --arch fastvit_t8 --timm-pretrained --lr 2e-4` |
| `h6_fastvit_r192_lr2e4` | 0 | single | `--mode timm-single --arch fastvit_t8 --timm-pretrained --res 192 --lr 2e-4` |

Batch 2:

| Run | Seed | Kind | train.py arguments |
|---|---|---|---|
| `h6_moe_k12a12` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 12 --attn-groups 12 --moe-init mean` |
| `h6_moe_k6a12` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 6 --attn-groups 12 --moe-init first` |
| `h6_moe_k4a12` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 4 --attn-groups 12 --moe-init mean` |
| `h6_moe_k12a6` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 12 --attn-groups 6 --moe-init mean` |
| `h6_moe_k12a1` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 12 --attn-groups 1 --moe-init mean` |
| `h6_moe_k6a6` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 6 --attn-groups 6 --moe-init first` |
| `h6_moe_k4a3` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 4 --attn-groups 3 --moe-init first` |
| `h6_moe_k4a1` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 4 --attn-groups 1 --moe-init first` |
| `h6_moe_k1a1` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 1 --attn-groups 1 --moe-init first` |
| `h6_moe_k4a3_g4` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 4 --attn-groups 3 --moe-init first --moe-gate-init 4` |
| `h6_moe_k6a6_g4` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 6 --attn-groups 6 --moe-init first --moe-gate-init 4` |

Batch 3 (repeats several batch 1 and 2 runs, adds `h6_moeex_k12a12`):

| Run | Seed | Kind | train.py arguments |
|---|---|---|---|
| `h6_moeex_k12a12` | 0 | moeex | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 12 --attn-groups 12 --moe-init mean --exit-steps 6 8 10 12` |
| `h6_moe_k1a1` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 1 --attn-groups 1 --moe-init first` |
| `h6_moe_k4a1` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 4 --attn-groups 1 --moe-init first` |
| `h6_moe_k12a1` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 12 --attn-groups 1 --moe-init mean` |
| `h6_moe_k4a3` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 4 --attn-groups 3 --moe-init first` |
| `h6_moe_k4a3_g4` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 4 --attn-groups 3 --moe-init first --moe-gate-init 4` |
| `h6_moe_k6a6` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 6 --attn-groups 6 --moe-init first` |
| `h6_moe_k6a6_g4` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 6 --attn-groups 6 --moe-init first --moe-gate-init 4` |
| `h6_moe_k12a6` | 0 | moe | `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0 --moe-k 12 --attn-groups 6 --moe-init mean` |
| `h6_ti_lr2e4_s1` | 1 | single | `--mode single --res 224 --arch vit_tiny_patch16_224 --init TI16 --lr 2e-4` |
| `h6_ti_lr2e4_s2` | 2 | single | `--mode single --res 224 --arch vit_tiny_patch16_224 --init TI16 --lr 2e-4` |
| `h6_ti_lr1e4` | 0 | single | `--mode single --res 224 --arch vit_tiny_patch16_224 --init TI16 --lr 1e-4` |
| `h6_fastvit_r192_lr2e4` | 0 | single | `--mode timm-single --arch fastvit_t8 --timm-pretrained --res 192 --lr 2e-4` |
| `h6_fastvit_lr2e4_s1` | 1 | single | `--mode timm-single --arch fastvit_t8 --timm-pretrained --lr 2e-4` |
| `h6_fastvit_lr2e4_s2` | 2 | single | `--mode timm-single --arch fastvit_t8 --timm-pretrained --lr 2e-4` |

## Shared loops: recloop and blockloop (results in `results/shared_loops/`)

| Run | Seed | train.py arguments |
|---|---|---|
| `h7_W1_e4a1` | 0 | `--mode recloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --rec-experts 4 --rec-attn 1 --rec-init select --feat-warm-epochs 3 --exit-recs` |
| `h7_B1_2422` | 0 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --bl-head 2 --bl-mid 4 --bl-loops 2 --bl-tail 2 --bl-tie-epochs 8` |
| `h7_W2_e10a1` | 0 | `--mode recloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --rec-experts 10 --rec-attn 1 --rec-init select --feat-warm-epochs 3 --exit-recs` |
| `h7_B2_3323` | 0 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --bl-head 3 --bl-mid 3 --bl-loops 2 --bl-tail 3 --bl-tie-epochs 8` |
| `h7_W3_e4a10` | 0 | `--mode recloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --rec-experts 4 --rec-attn 10 --rec-init select --feat-warm-epochs 3 --exit-recs` |
| `h7_B3_2242` | 0 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --bl-head 2 --bl-mid 2 --bl-loops 4 --bl-tail 2 --bl-tie-epochs 8` |
| `h7_W4_e1a1` | 0 | `--mode recloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --rec-experts 1 --rec-attn 1 --rec-init select --feat-warm-epochs 3 --exit-recs` |
| `h7_B4_1251` | 0 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --bl-head 1 --bl-mid 2 --bl-loops 5 --bl-tail 1 --bl-tie-epochs 8` |
| `h7_W5_e4a1_nofeat` | 0 | `--mode recloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --rec-experts 4 --rec-attn 1 --rec-init select --feat-beta 0 --feat-warm-epochs 0 --exit-recs` |
| `h7_B5_2422_hardtie` | 0 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --bl-head 2 --bl-mid 4 --bl-loops 2 --bl-tail 2 --bl-tie-epochs 0` |
| `h7_W6_e4a1_mean` | 0 | `--mode recloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --rec-experts 4 --rec-attn 1 --rec-init mean --feat-warm-epochs 3 --exit-recs` |
| `h7_B6_2422_kv` | 0 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --bl-head 2 --bl-mid 4 --bl-loops 2 --bl-tail 2 --bl-tie-epochs 8 --bl-kv-reuse` |
| `h7_W7_e4a1_snlora8` | 0 | `--mode recloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --rec-experts 4 --rec-attn 1 --rec-init select --rec-step-norm --rec-step-lora 8 --feat-warm-epochs 3 --exit-recs` |

`--exit-recs` with no value gives a recloop model without intermediate exits (the option takes zero or more values).

Runs added after the list above:

| Run | Seed | train.py arguments |
|---|---|---|
| `h7_X1_2422_exit` | 0 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --bl-head 2 --bl-mid 4 --bl-loops 2 --bl-tail 2 --bl-tie-epochs 8 --bl-exit` |
| `h7_X2_3323_exit` | 0 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 20 --bl-head 3 --bl-mid 3 --bl-loops 2 --bl-tail 3 --bl-tie-epochs 8 --bl-exit` |
| `h7_X2_3323_exit_s1` | 1 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT1 --epochs 20 --bl-head 3 --bl-mid 3 --bl-loops 2 --bl-tail 3 --bl-tie-epochs 8 --bl-exit` |
| `h7_X2_3323_exit_s2` | 2 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT2 --epochs 20 --bl-head 3 --bl-mid 3 --bl-loops 2 --bl-tail 3 --bl-tie-epochs 8 --bl-exit` |
| `h7_B2_3323_e40` | 0 | `--mode blockloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 40 --bl-head 3 --bl-mid 3 --bl-loops 2 --bl-tail 3 --bl-tie-epochs 8` |
| `h7_W3_e4a10_e40` | 0 | `--mode recloop --arch vit_tiny_patch16_224 --init INIT0 --epochs 40 --rec-experts 4 --rec-attn 10 --rec-init select --feat-warm-epochs 3 --exit-recs` |

The two `_e40` runs repeat their base run with `--epochs 40` instead of `--epochs 20`. The run `h7_X2_3323_exit_s2` was removed from the list before it started, so that the multi-resolution seeds 1 and 2 could run first.

## Multi-resolution timm model (results in `results/multires/`)

| Run | Seed | Kind | train.py arguments |
|---|---|---|---|
| `h8_R1_mr_s0` | 0 | mr | `--mode timm-mr --arch fastvit_t8 --timm-pretrained --lr 2e-4 --epochs 10 --mr-res 160 192 --mr-self-kd` |
| `h8_R2_r192_s0` | 0 | single | `--mode timm-single --arch fastvit_t8 --timm-pretrained --lr 2e-4 --epochs 10 --res 192` |
| `h8_R3_r160_s0` | 0 | single | `--mode timm-single --arch fastvit_t8 --timm-pretrained --lr 2e-4 --epochs 10 --res 160` |
| `h8_R1_mr_s1` | 1 | mr | `--mode timm-mr --arch fastvit_t8 --timm-pretrained --lr 2e-4 --epochs 10 --mr-res 160 192 --mr-self-kd` |
| `h8_R1_mr_s2` | 2 | mr | `--mode timm-mr --arch fastvit_t8 --timm-pretrained --lr 2e-4 --epochs 10 --mr-res 160 192 --mr-self-kd` |
