# Training runs

This file lists each training run with its `src/train.py` arguments.

## How to read the tables

Each section has one line of common arguments and one table. The full command of a run is:

```bash
python -B src/train.py <common arguments> <arguments of the row> --seed <seed> \
    --teacher <teacher checkpoint> --out runs/<run>
```

The evaluation command is:

```bash
python -B src/evaluate.py --ckpt runs/<run>/best.pt --out <output folder> --tag <run>
```

Options that are not listed keep the defaults of `train.py`, for example 10 epochs and a learning rate of 5e-5.

Placeholders in the arguments:

| Placeholder | Checkpoint |
|---|---|
| `S16` | A ViT-S/16 fine-tuned on RESISC45 without distillation (`init/vit_small_finetuned.pt`). |
| `TI16` | A ViT-Ti/16 fine-tuned on RESISC45 without distillation (`init/vit_tiny_finetuned.pt`). |
| `INIT0`, `INIT1`, `INIT2` | The weights from `best.pt` of the runs `vit_tiny_r224_seed0`, `vit_tiny_r224_seed1` and `vit_tiny_r224_seed2`, stored as `init/vit_tiny_r224_seed<n>_vit.pt`. |
| teacher checkpoint | The fine-tuned ViT-B/16 teacher. |

No checkpoint is included in this repository.

The Results column gives the folder under `results/` that holds the files of the run. "not included" means that no run folder is included. `results/summary/results_main.csv` still holds summary rows for some of these runs.

## Single ViT models

Common arguments: `--mode single --arch vit_tiny_patch16_224 --init TI16`

| Run | Seed | Results | Arguments |
|---|---|---|---|
| `vit_tiny_r224_seed0` | 0 | not included | `--res 224` |
| `vit_tiny_r224_seed1` | 1 | not included | `--res 224` |
| `vit_tiny_r224_seed2` | 2 | not included | `--res 224` |
| `vit_tiny_r192_seed0` | 0 | `results/depth_exits/` | `--res 192` |
| `vit_tiny_r176_seed0` | 0 | `results/depth_exits/` | `--res 176` |
| `vit_tiny_r176_seed1` | 1 | `results/depth_exits/` | `--res 176` |
| `vit_tiny_r176_seed2` | 2 | `results/depth_exits/` | `--res 176` |
| `vit_tiny_r224_e20_seed0` | 0 | `results/resolution_loop/` | `--res 224 --epochs 20` |
| `vit_tiny_r176_e20_seed0` | 0 | `results/resolution_loop/` | `--res 176 --epochs 20` |
| `vit_tiny_r224_lr2e4_seed0` | 0 | not included | `--res 224 --lr 2e-4` |
| `vit_tiny_r224_lr2e4_seed1` | 1 | not included | `--res 224 --lr 2e-4` |
| `vit_tiny_r224_lr2e4_seed2` | 2 | not included | `--res 224 --lr 2e-4` |
| `vit_tiny_r224_lr1e4_seed0` | 0 | not included | `--res 224 --lr 1e-4` |

The runs `vit_tiny_r224_seed0` to `vit_tiny_r224_seed2` give the checkpoints `INIT0` to `INIT2`.

## Single timm models

Common arguments: `--mode timm-single --timm-pretrained`

| Run | Seed | Results | Arguments |
|---|---|---|---|
| `fastvit_t8_r224_lr2e4_seed0` | 0 | `results/single_models/` | `--arch fastvit_t8 --lr 2e-4` |
| `fastvit_t8_r224_lr2e4_seed1` | 1 | not included | `--arch fastvit_t8 --lr 2e-4` |
| `fastvit_t8_r224_lr2e4_seed2` | 2 | not included | `--arch fastvit_t8 --lr 2e-4` |
| `fastvit_t8_r224_lr5e5_seed0` | 0 | `results/single_models/` | `--arch fastvit_t8 --lr 5e-5` |
| `fastvit_t8_r192_seed0` | 0 | `results/multires/` | `--arch fastvit_t8 --lr 2e-4 --epochs 10 --res 192` |
| `fastvit_t8_r192_seed0_run2` | 0 | not included | `--arch fastvit_t8 --res 192 --lr 2e-4` |
| `fastvit_t8_r160_seed0` | 0 | `results/multires/` | `--arch fastvit_t8 --lr 2e-4 --epochs 10 --res 160` |
| `efficientformerv2_s1_r224_lr2e4_seed0` | 0 | `results/single_models/` | `--arch efficientformerv2_s1 --lr 2e-4` |
| `efficientformerv2_s1_r224_lr2e4_seed1` | 1 | `results/single_models/` | `--arch efficientformerv2_s1 --lr 2e-4` |
| `efficientformerv2_s1_r224_lr2e4_seed2` | 2 | `results/single_models/` | `--arch efficientformerv2_s1 --lr 2e-4` |
| `efficientformerv2_s1_r224_lr5e5_seed0` | 0 | `results/single_models/` | `--arch efficientformerv2_s1 --lr 5e-5` |
| `repvit_m0_9_r224_lr2e4_seed0` | 0 | `results/single_models/` | `--arch repvit_m0_9 --lr 2e-4` |
| `repvit_m0_9_r224_lr5e5_seed0` | 0 | `results/single_models/` | `--arch repvit_m0_9 --lr 5e-5` |

The run `fastvit_t8_r192_seed0_run2` has the same training setting as `fastvit_t8_r192_seed0`, because 10 is the default of `--epochs`.

## Token merging

Common arguments: `--mode merge --merge-start 0`

| Run | Seed | Results | Arguments |
|---|---|---|---|
| `vit_tiny_token_merge_7_seed0` | 0 | `results/single_models/` | `--arch vit_tiny_patch16_224 --init TI16 --merge-r 7` |
| `vit_tiny_token_merge_7_seed1` | 1 | `results/single_models/` | `--arch vit_tiny_patch16_224 --init TI16 --merge-r 7` |
| `vit_tiny_token_merge_7_seed2` | 2 | `results/single_models/` | `--arch vit_tiny_patch16_224 --init TI16 --merge-r 7` |
| `vit_tiny_token_merge_12_seed0` | 0 | `results/single_models/` | `--arch vit_tiny_patch16_224 --init TI16 --merge-r 12` |
| `vit_small_token_merge_16_seed0` | 0 | `results/single_models/` | `--arch vit_small_patch16_224 --init S16 --merge-r 16` |
| `vit_small_token_merge_32_seed0` | 0 | `results/single_models/` | `--arch vit_small_patch16_224 --init S16 --merge-r 32` |

## Resolution loop on ViT-Ti/16

Common arguments: `--mode mrloop --arch vit_tiny_patch16_224 --init TI16`

| Run | Seed | Results | Arguments |
|---|---|---|---|
| `vit_tiny_resolution_loop_160_176_192_224_seed0` | 0 | `results/resolution_loop/` | `--mr-res 160 176 192 --mr-self-kd` |
| `vit_tiny_resolution_loop_160_176_192_224_seed1` | 1 | `results/resolution_loop/` | `--mr-res 160 176 192 --mr-self-kd` |
| `vit_tiny_resolution_loop_160_176_192_224_seed2` | 2 | `results/resolution_loop/` | `--mr-res 160 176 192 --mr-self-kd` |
| `vit_tiny_resolution_loop_160_224_seed0` | 0 | `results/resolution_loop/` | `--mr-res 160 --mr-self-kd` |
| `vit_tiny_resolution_loop_160_224_seed1` | 1 | `results/resolution_loop/` | `--mr-res 160 --mr-self-kd` |
| `vit_tiny_resolution_loop_160_224_seed2` | 2 | `results/resolution_loop/` | `--mr-res 160 --mr-self-kd` |
| `vit_tiny_resolution_loop_176_224_seed0` | 0 | `results/resolution_loop/` | `--mr-res 176 --mr-self-kd` |
| `vit_tiny_resolution_loop_176_224_no_self_kd_seed0` | 0 | `results/resolution_loop/` | `--mr-res 176` |

## Depth exits and width loop

Common arguments: `--res 224`

| Run | Seed | Results | Arguments |
|---|---|---|---|
| `vit_tiny_depth_exit_seed0` | 0 | `results/depth_exits/` | `--mode depth --arch vit_tiny_patch16_224 --init TI16` |
| `vit_tiny_depth_exit_seed1` | 1 | `results/depth_exits/` | `--mode depth --arch vit_tiny_patch16_224 --init TI16` |
| `vit_tiny_depth_exit_seed2` | 2 | `results/depth_exits/` | `--mode depth --arch vit_tiny_patch16_224 --init TI16` |
| `vit_small_depth_exit_seed0` | 0 | `results/depth_exits/` | `--mode depth --init S16` |
| `vit_small_width_loop_slice_init_seed0` | 0 | `results/depth_exits/` | `--mode wloop --init S16 --narrow-init slice` |
| `vit_small_width_loop_tiny_init_seed0` | 0 | `results/depth_exits/` | `--mode wloop --init S16 --narrow-init tiny --tiny-init TI16` |

The default of `--arch` is `vit_small_patch16_224`.

## MoE loop

Common arguments: `--mode moeloop --arch vit_tiny_patch16_224 --init INIT0`

| Run | Seed | Results | Arguments |
|---|---|---|---|
| `vit_tiny_moe_loop_k12_a12_seed0` | 0 | not included | `--moe-k 12 --attn-groups 12 --moe-init mean` |
| `vit_tiny_moe_loop_k12_a12_exits_seed0` | 0 | not included | `--moe-k 12 --attn-groups 12 --moe-init mean --exit-steps 6 8 10 12` |
| `vit_tiny_moe_loop_k12_a6_seed0` | 0 | not included | `--moe-k 12 --attn-groups 6 --moe-init mean` |
| `vit_tiny_moe_loop_k12_a1_seed0` | 0 | not included | `--moe-k 12 --attn-groups 1 --moe-init mean` |
| `vit_tiny_moe_loop_k6_a12_seed0` | 0 | not included | `--moe-k 6 --attn-groups 12 --moe-init first` |
| `vit_tiny_moe_loop_k6_a6_seed0` | 0 | not included | `--moe-k 6 --attn-groups 6 --moe-init first` |
| `vit_tiny_moe_loop_k6_a6_gate_init4_seed0` | 0 | not included | `--moe-k 6 --attn-groups 6 --moe-init first --moe-gate-init 4` |
| `vit_tiny_moe_loop_k4_a12_seed0` | 0 | not included | `--moe-k 4 --attn-groups 12 --moe-init mean` |
| `vit_tiny_moe_loop_k4_a3_seed0` | 0 | not included | `--moe-k 4 --attn-groups 3 --moe-init first` |
| `vit_tiny_moe_loop_k4_a3_gate_init4_seed0` | 0 | not included | `--moe-k 4 --attn-groups 3 --moe-init first --moe-gate-init 4` |
| `vit_tiny_moe_loop_k4_a1_seed0` | 0 | not included | `--moe-k 4 --attn-groups 1 --moe-init first` |
| `vit_tiny_moe_loop_k1_a1_seed0` | 0 | not included | `--moe-k 1 --attn-groups 1 --moe-init first` |

## Shared loops: recurrent loop

Common arguments: `--mode recloop --arch vit_tiny_patch16_224 --init INIT0 --exit-recs`

`--exit-recs` takes zero or more values. With no value it gives a model without intermediate exits.

| Run | Seed | Results | Arguments |
|---|---|---|---|
| `vit_tiny_recurrent_loop_experts4_attn1_seed0` | 0 | `results/shared_loops/` | `--epochs 20 --rec-experts 4 --rec-attn 1 --rec-init select --feat-warm-epochs 3` |
| `vit_tiny_recurrent_loop_experts4_attn1_mean_init_seed0` | 0 | not included | `--epochs 20 --rec-experts 4 --rec-attn 1 --rec-init mean --feat-warm-epochs 3` |
| `vit_tiny_recurrent_loop_experts4_attn1_no_feature_loss_seed0` | 0 | not included | `--epochs 20 --rec-experts 4 --rec-attn 1 --rec-init select --feat-beta 0 --feat-warm-epochs 0` |
| `vit_tiny_recurrent_loop_experts4_attn1_step_norm_lora8_seed0` | 0 | not included | `--epochs 20 --rec-experts 4 --rec-attn 1 --rec-init select --rec-step-norm --rec-step-lora 8 --feat-warm-epochs 3` |
| `vit_tiny_recurrent_loop_experts1_attn1_seed0` | 0 | not included | `--epochs 20 --rec-experts 1 --rec-attn 1 --rec-init select --feat-warm-epochs 3` |
| `vit_tiny_recurrent_loop_experts10_attn1_seed0` | 0 | `results/shared_loops/` | `--epochs 20 --rec-experts 10 --rec-attn 1 --rec-init select --feat-warm-epochs 3` |
| `vit_tiny_recurrent_loop_experts4_attn10_seed0` | 0 | `results/shared_loops/` | `--epochs 20 --rec-experts 4 --rec-attn 10 --rec-init select --feat-warm-epochs 3` |
| `vit_tiny_recurrent_loop_experts4_attn10_e40_seed0` | 0 | `results/shared_loops/` | `--epochs 40 --rec-experts 4 --rec-attn 10 --rec-init select --feat-warm-epochs 3` |

The folder of `vit_tiny_recurrent_loop_experts10_attn1_seed0` holds only `history.json`. The run has no evaluation.

## Shared loops: block loop

Common arguments: `--mode blockloop --arch vit_tiny_patch16_224`

| Run | Seed | Results | Arguments |
|---|---|---|---|
| `vit_tiny_block_loop_2_4_2_2_seed0` | 0 | `results/shared_loops/` | `--init INIT0 --epochs 20 --bl-head 2 --bl-mid 4 --bl-loops 2 --bl-tail 2 --bl-tie-epochs 8` |
| `vit_tiny_block_loop_2_4_2_2_exit_seed0` | 0 | `results/shared_loops/` | `--init INIT0 --epochs 20 --bl-head 2 --bl-mid 4 --bl-loops 2 --bl-tail 2 --bl-tie-epochs 8 --bl-exit` |
| `vit_tiny_block_loop_2_4_2_2_hard_tie_seed0` | 0 | not included | `--init INIT0 --epochs 20 --bl-head 2 --bl-mid 4 --bl-loops 2 --bl-tail 2 --bl-tie-epochs 0` |
| `vit_tiny_block_loop_2_4_2_2_kv_reuse_seed0` | 0 | not included | `--init INIT0 --epochs 20 --bl-head 2 --bl-mid 4 --bl-loops 2 --bl-tail 2 --bl-tie-epochs 8 --bl-kv-reuse` |
| `vit_tiny_block_loop_3_3_2_3_seed0` | 0 | `results/shared_loops/` | `--init INIT0 --epochs 20 --bl-head 3 --bl-mid 3 --bl-loops 2 --bl-tail 3 --bl-tie-epochs 8` |
| `vit_tiny_block_loop_3_3_2_3_e40_seed0` | 0 | `results/shared_loops/` | `--init INIT0 --epochs 40 --bl-head 3 --bl-mid 3 --bl-loops 2 --bl-tail 3 --bl-tie-epochs 8` |
| `vit_tiny_block_loop_3_3_2_3_exit_seed0` | 0 | `results/shared_loops/` | `--init INIT0 --epochs 20 --bl-head 3 --bl-mid 3 --bl-loops 2 --bl-tail 3 --bl-tie-epochs 8 --bl-exit` |
| `vit_tiny_block_loop_3_3_2_3_exit_seed1` | 1 | `results/shared_loops/` | `--init INIT1 --epochs 20 --bl-head 3 --bl-mid 3 --bl-loops 2 --bl-tail 3 --bl-tie-epochs 8 --bl-exit` |
| `vit_tiny_block_loop_2_2_4_2_seed0` | 0 | not included | `--init INIT0 --epochs 20 --bl-head 2 --bl-mid 2 --bl-loops 4 --bl-tail 2 --bl-tie-epochs 8` |
| `vit_tiny_block_loop_1_2_5_1_seed0` | 0 | not included | `--init INIT0 --epochs 20 --bl-head 1 --bl-mid 2 --bl-loops 5 --bl-tail 1 --bl-tie-epochs 8` |

In a block-loop name the four numbers are `--bl-head`, `--bl-mid`, `--bl-loops` and `--bl-tail`. Seed 2 of the run `vit_tiny_block_loop_3_3_2_3_exit` was not trained.

## Multi-resolution FastViT-T8 (main model)

Common arguments: `--mode timm-mr --arch fastvit_t8 --timm-pretrained --lr 2e-4 --epochs 10 --mr-res 160 192 --mr-self-kd`

| Run | Seed | Results | Arguments |
|---|---|---|---|
| `fastvit_t8_multires_seed0` | 0 | `results/multires/` | none |
| `fastvit_t8_multires_seed1` | 1 | `results/multires/` | none |
| `fastvit_t8_multires_seed2` | 2 | not included | none |

The folder of seed 1 holds two `chosen` CSV files only. The results of all three seeds are in `results/summary/multires_chains.csv`.

## Runs without a record

The training arguments of the ViT-S/16 single runs, the two-pass runs and the teacher fine-tuning are not recorded in this repository.

The run `vit_small_r224_seed0` is one of these ViT-S/16 runs. `results/onnx/vit_small_r224_seed0_single_r224.json` records its mode (`single`), architecture and resolution. The run is the second model of `results/depth_exits/cascade_vit_tiny_r224_to_vit_small_r224_seed0` and the ViT-S/16 engine of the board sessions.

The `cascade_*` folders under `results/` hold the evaluation files of the cascades. The `src/cascade.py` commands that wrote them are not recorded.
