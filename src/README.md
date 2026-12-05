# Training and evaluation code

All models are trained by `train.py` with one recipe and evaluated by `evaluate.py`. The `--mode` option selects the model family. Each family has its own model file and its own tests. The docstrings of `train.py` and `evaluate.py` describe each mode.

## Terms

| Term | Meaning |
|---|---|
| VAL | The validation split. Checkpoints and exit thresholds are chosen on it. |
| KD | Knowledge distillation from the ViT-B/16 teacher. |
| MACs | Multiply-accumulate operations for one image. Relative MACs are divided by the MACs of ViT-B/16 at 224 px (17,563,094,784). |
| cls | The class token of a ViT. |
| LN, BN | LayerNorm and BatchNorm. |
| FFN | The feed-forward half of a transformer block. |
| MoE | Mixture of experts. |
| EVAL0 | The validation accuracy that `train.py` logs before the first training step. |
| LoRA | A low-rank update that is added to a weight matrix. |

## Model families

| Model family | `--mode` values | Model file | Tests |
|---|---|---|---|
| Multi-resolution timm classifier (main model) | `timm-mr` | `model_multires.py` | `tests/test_multires.py`, `tests/test_multires_independent.py` |
| Single timm classifiers and token merging | `timm-single`, `merge` | `model_merge_and_timm.py` | `tests/test_merge_and_timm.py`, `tests/test_merge_and_timm_independent.py` |
| ViT trained at several resolutions, one weight set (resolution exit) | `mrloop` | `model_resolution_loop.py` | `tests/test_resolution_loop.py`, `tests/test_resolution_loop_independent.py` |
| Shared loops | `recloop`, `blockloop` | `model_shared_loops.py` | `tests/test_shared_loops.py`, `tests/test_shared_loops_independent.py` |
| MoE loop | `moeloop` | `model_moe_loop.py` | `tests/test_moe_loop.py`, `tests/test_moe_loop_independent.py` |
| Depth exits and width loop | `depth`, `wloop` | `model_depth_exit.py` | `tests/test_depth_exit.py`, `tests/test_depth_exit_independent.py` |
| Two-pass model and single ViT | `rloop`, `single` | `model_two_pass.py` | `tests/test_two_pass.py`, `tests/test_two_pass_independent.py` |

Other files:

- `macs.py`: analytic MAC counts. `python macs.py` prints the numbers of the two-pass table below.
- `cascade.py`: a cascade of two separately trained `single` runs, computed from saved `evaluate.py` logits. CPU only.
- `export_onnx.py`: ONNX export of a checkpoint.
- `bench_latency.py`: batch-1 latency in eager PyTorch.
- `quantize_qdq.py`: explicit INT8 quantisation of an exported ONNX file with Q/DQ pairs for TensorRT. Calibration on training images, comparison of FP32 and Q/DQ top-1 on validation images with onnxruntime. Tests: `tests/test_quantize_qdq.py`.
- `int8_quantize.sh`: runs `quantize_qdq.py` for four variants of one ONNX file.
- `reseed.py`: prints the `train.py` arguments that repeat a finished run with another seed.
- `tests/test_recipe.py`: tests of `--init-ckpt` and of the recipe options of `train.py` (`--crop-scale-min`, `--rot90`, `--mixup-alpha`, `--cutmix-prob`, `--mix-off-frac`, `--ce-weight`, `--grad-clip`, `--ema`).
- `leaderboard_multires.py`, `leaderboard_single_models.py`, `leaderboard_shared_loops.py`: each rebuilds the `leaderboard.csv` of its results folder from the evaluation files in that folder.

The run names and arguments of the recorded runs are in `docs/RUNS.md`.

## Tests

The tests use a CPU and random weights. They need no dataset and no download.

```bash
export CUDA_VISIBLE_DEVICES=-1
cd src
for t in tests/test_*.py; do python -B "$t"; done
```

Each file prints `0 failed`. The run takes about 7 minutes and writes about 2.3 GB.

Each test file writes its dry-run outputs to its own folder under `tests/` (for example `tests/_multires/`) and overwrites it on each run. The two-pass tests write to `tests/_dryrun/` and `tests/_two_pass_independent/`. The dry runs use a ViT-Ti teacher with random weights to save CPU time.

## Common setup

```bash
cd src
DATA=/path/to/resisc45                  # images and lists/{train,val,test}.txt
export LPCV_DATA=$DATA
TEACHER=/path/to/teacher.pt             # fine-tuned ViT-B/16
OUT=/path/to/output
S16=/path/to/vit_small_finetuned.pt     # ViT-S/16 fine-tuned on RESISC45 without distillation
TI16=/path/to/vit_tiny_finetuned.pt     # ViT-Ti/16 fine-tuned on RESISC45 without distillation
VAL_TARGET=96.1587                      # VAL top-1 of ViT-Ti/16 at 224 px, seed 0. The ViT loops below use it.
```

- The scripts read the data folder from `--data-root`. Without this option they use the environment variable `LPCV_DATA`, and then `data/resisc45` relative to the working folder.
- `VAL_TARGET` is the validation top-1 of the plain model trained with the same seed, in percent with four decimals. The plain model of the ViT loops is ViT-Ti/16 at 224 px (seed 0: 96.1587). The plain model of the main model is FastViT-T8 at 224 px (seed 0: 96.2222). `--val-match $VAL_TARGET` adds one chosen row: the threshold with the lowest validation MACs whose validation top-1 is at least the target.
- No checkpoint and no dataset is included in this repository.

Recipe defaults:

- AdamW, learning rate 5e-5, weight decay 0.05 on weight matrices only
- batch 64, 10 epochs, 1 warm-up epoch, cosine schedule to 1e-6
- label smoothing 0.1, KD weight 1.0 at temperature 2
- mixed precision on CUDA, seed 0

`--seed` changes the seed. `--lr` sets the peak learning rate in every mode.

## Multi-resolution timm classifier (`--mode timm-mr`, `model_multires.py`)

This is the main model of the project. A timm classifier (for example `fastvit_t8`) is trained at several input resolutions with one weight set. Each batch runs one pass at 224 and one pass at a resolution drawn from `--mr-res`. The teacher runs once at 224. All resolutions share the BN running statistics.

Evaluation runs the chains r -> 224 for every trained r, and 160 -> 192 -> 224 when both 160 and 192 were trained. An image leaves the chain at the first pass whose highest class probability is at least the threshold. Thresholds are chosen on VAL only.

Options:

- `--mr-res`: the low resolutions used in training.
- `--mr-self-kd`: adds a KL term from the detached 224 logits to the low-resolution logits.
- `--bn-recal` (evaluation): adds a second report with the tag suffix `_bnrecal`. In that report the BN statistics are estimated again for each resolution from `--bn-recal-n` (default 2000) training images before reparameterisation. The fused weights then differ per resolution.

```bash
python train.py --mode timm-mr --arch fastvit_t8 --timm-pretrained --teacher $TEACHER --lr 2e-4 --epochs 10 \
    --mr-res 160 192 --mr-self-kd --seed 0 --out $OUT/runs/fastvit_t8_multires
# 96.2222 is the VAL top-1 of the plain FastViT-T8 at 224 px, seed 0
python evaluate.py --ckpt $OUT/runs/fastvit_t8_multires/best.pt --out $OUT/eval/fastvit_t8_multires \
    --tag fastvit_t8_multires --val-match 96.2222 --bn-recal
```

## Single models (`--mode single`, `--mode timm-single`, `--mode merge`)

- `single` (`model_two_pass.py`): one timm ViT, one pass at `--res`. It starts from `--init`.
- `timm-single` (`model_merge_and_timm.py`): any timm classifier by `--arch` with the same KD recipe. It starts from `--timm-pretrained` (timm weights, downloaded on first use) or from `--init`. MACs come from `macs.flop_macs`, which counts the reparameterised model.
- `merge` (`model_merge_and_timm.py`): token merging inside a ViT at 224.
  - From block `--merge-start` on, `--merge-r` patch tokens are merged between the attention and the MLP of every block.
  - The merge uses bipartite matching on the attention keys and a size-weighted mean. The cls token is never merged.
  - Later blocks add log(size) to the attention logits.
  - Training and evaluation use the same schedule. MACs come from `macs.merge`.

A `timm-single` model receives the same crop as the teacher, with mean = std = 0.5. The model converts it (`model_merge_and_timm.Renorm`) to the normalisation of the timm model. The conversion is part of training, evaluation, the exported ONNX graph and the latency timing. The deployed input is therefore still (pixel/255 - 0.5)/0.5.

```bash
# Plain ViT models
python train.py --mode single --res 224 --init $S16 --teacher $TEACHER --out $OUT/runs/vit_small_r224
python train.py --mode single --res 160 --init $S16 --teacher $TEACHER --out $OUT/runs/vit_small_r160
python train.py --mode single --res 112 --init $S16 --teacher $TEACHER --out $OUT/runs/vit_small_r112
python train.py --mode single --res 224 --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --out $OUT/runs/vit_tiny_r224
python train.py --mode single --res 224 --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --lr 2e-4 --out $OUT/runs/vit_tiny_r224_lr2e4
# timm classifiers
python train.py --mode timm-single --arch repvit_m0_9 --timm-pretrained --teacher $TEACHER --seed 0 --out $OUT/runs/repvit_m0_9_r224
python train.py --mode timm-single --arch fastvit_t8 --timm-pretrained --teacher $TEACHER --seed 0 --out $OUT/runs/fastvit_t8_r224
python train.py --mode timm-single --arch efficientformerv2_s1 --timm-pretrained --teacher $TEACHER --seed 0 --out $OUT/runs/efficientformerv2_s1_r224
python train.py --mode timm-single --arch fastvit_t8 --timm-pretrained --teacher $TEACHER --res 192 --lr 2e-4 --out $OUT/runs/fastvit_t8_r192
# Token merging
python train.py --mode merge --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --merge-r 8 --seed 0 --out $OUT/runs/vit_tiny_token_merge_8
python train.py --mode merge --arch vit_small_patch16_224 --init $S16 --teacher $TEACHER --merge-r 8 --seed 0 --out $OUT/runs/vit_small_token_merge_8
# Evaluation: one call per run folder
python evaluate.py --ckpt $OUT/runs/vit_small_r224/best.pt --out $OUT/eval/vit_small_r224 --tag vit_small_r224
python evaluate.py --ckpt $OUT/runs/vit_small_r160/best.pt --out $OUT/eval/vit_small_r160 --tag vit_small_r160
python evaluate.py --ckpt $OUT/runs/vit_tiny_token_merge_8/best.pt --out $OUT/eval/vit_tiny_token_merge_8 --tag vit_tiny_token_merge_8
# Cascade of two single runs
python cascade.py --a $OUT/eval/vit_small_r160 vit_small_r160 --b $OUT/eval/vit_small_r224 vit_small_r224 \
    --out $OUT/eval/cascade_s160_s224 --tag cascade_s160_s224
```

## One weight set at several resolutions (`--mode mrloop`, `model_resolution_loop.py`)

One ViT-Ti weight set is used at several input resolutions. A pass runs at a low resolution. The image exits if the highest class probability is at least the threshold. If not, a pass at 224 runs with the same weights.

Training runs one 224 pass and one pass at a resolution drawn per batch from `--mr-res`. `--mr-self-kd` adds a KL term from the detached 224 logits to the low-resolution logits. Evaluation uses the chains r -> 224 for every trained r, and 160 -> 192 -> 224 when both 160 and 192 were trained.

```bash
python train.py --mode mrloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --mr-res 160 176 192 \
    --seed 0 --out $OUT/runs/vit_tiny_160_176_192_224_no_self_kd
python train.py --mode mrloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --mr-res 160 176 192 \
    --mr-self-kd --seed 0 --out $OUT/runs/vit_tiny_160_176_192_224
# VAL_TARGET = VAL top-1 of the ViT-Ti/16 at 224 px with the same seed (seed 0: 96.1587)
python evaluate.py --ckpt $OUT/runs/vit_tiny_160_176_192_224_no_self_kd/best.pt --out $OUT/eval/vit_tiny_160_176_192_224_no_self_kd \
    --tag vit_tiny_160_176_192_224_no_self_kd --val-match $VAL_TARGET
```

## Shared loops (`--mode recloop`, `--mode blockloop`, `model_shared_loops.py`)

Both modes turn a fine-tuned ViT-Ti (`--init`) into a model in which several depth positions share weights. Both train at `--res 224`.

Loss: sum over outputs of w_j [0.5 CE + 0.5 T^2 KL(ViT-B teacher)] + beta x feature term. The feature term matches the outputs of the student layers to the block outputs of the frozen fine-tuned ViT-Ti. Both sides go through a LN without affine parameters.

Loss options:

- `--feat-teacher`: checkpoint of the ViT-Ti for the feature term. The default is `--init`.
- `--feat-beta`: the weight beta. By default beta is logit term / feature term on the first training batch. 0 disables the feature term.
- `--feat-warm-epochs N`: trains the feature term alone for N epochs. During these epochs the embedding, the unshared first and last blocks, the final norm, the classifier and the exit heads are frozen.

`recloop`: block 1 and block 12 stay unshared. Blocks 2 to 11 become 10 recursions.

- `--rec-attn A` and `--rec-experts E`: each recursion uses one of A attention parts and one of E feed-forward parts. Neighbouring recursions share a part. With E=4 the groups are recursions 1-2, 3-4, 5-6 and 7-10.
- `--rec-step-norm` and `--rec-step-lora r`: own LN per recursion and a LoRA of rank r per recursion.
- `--exit-recs`: recursions after which an exit is added (default 2 4 6). Each exit is a LN and a Linear(384, 45) on concat(cls, patch mean).
- `--rec-init select`: keeps one real block per group, chosen by a greedy search on `--select-n` (default 1000) training images. The chosen table is written to `select_table.json`.
- `--rec-init mean`: averages each group.

`blockloop`: the 12 block positions are H first blocks, M middle blocks applied L times, and Tn last blocks.

- `--bl-head H --bl-mid M --bl-loops L --bl-tail Tn`: the layout, with H + M*L + Tn = 12.
- `--bl-tie-epochs`: at the start, each later pass of the middle blocks has its own copy of the weights. During the first `--bl-tie-epochs` epochs (default 2) the copies are blended into the shared weights of the first pass, with a factor that rises from 0 to 1. Then the copies are deleted. With 0 the weights are shared from the first step. Checkpoints are written only after the copies are deleted.
- `--bl-step-norm`: every application of a middle layer has its own LN. On by default.
- `--bl-gate`: every application of a middle layer returns h + g * (layer(h) - h) with one learned vector g. On by default.
- `--bl-kv-reuse`: passes 2 to L reuse the keys and values of pass 1.
- `--bl-exit`: adds an exit after every pass of the middle blocks. The last blocks run at every exit check.

```bash
python train.py --mode recloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --rec-experts 4 --rec-attn 1 \
    --seed 0 --out $OUT/runs/vit_tiny_recurrent_loop_experts4_attn1
python train.py --mode recloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --rec-experts 4 --rec-attn 1 \
    --rec-init mean --seed 0 --out $OUT/runs/vit_tiny_recurrent_loop_experts4_attn1_mean_init
python train.py --mode blockloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --bl-head 2 --bl-mid 4 \
    --bl-loops 2 --bl-tail 2 --bl-tie-epochs 2 --seed 0 --out $OUT/runs/vit_tiny_block_loop_2_4_2_2
python evaluate.py --ckpt $OUT/runs/vit_tiny_recurrent_loop_experts4_attn1/best.pt \
    --out $OUT/eval/vit_tiny_recurrent_loop_experts4_attn1 --tag vit_tiny_recurrent_loop_experts4_attn1 \
    --val-match $VAL_TARGET
```

## MoE loop (`--mode moeloop`, `model_moe_loop.py`)

A ViT-Ti runs for 12 steps. Step t uses attention group floor(t*A/12), its own two LN and two residual scales, and one MLP. The MLP weights are a softmax mixture of K shared expert MLPs, computed per image. The gate is table[t] plus a Linear on the cls token after the attention. With K=1 there is no router.

The weights come from `--init`, a fine-tuned plain ViT-Ti. Every run logs VAL before the first step with soft and hard mixing (`EVAL0`, and `initial_val` in `history.json`).

Options:

- `--attn-groups A` and `--moe-k K`: the numbers of attention groups and expert MLPs.
- `--moe-init mean` or `first`: each expert and attention group starts as the mean or as the first member of its contiguous group of blocks.
- `--moe-gate-init` (default 16): the logit of the one-hot start of the gate table. With 12, the K=A=12 model differs from the plain ViT by up to 1.2e-4 in the logits.
- `--moe-hard`: uses the arg-max expert at evaluation.
- `--exit-steps`: adds exits, each with its own norm and head.
- `--epochs 0`: gives only the evaluation before the first step.

MACs come from `macs.moeloop_alone` and `macs.moeloop_schedule`.

```bash
python train.py --mode moeloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --moe-k 12 --attn-groups 12 \
    --epochs 0 --out $OUT/runs/vit_tiny_moe_loop_k12_a12_eval0
python train.py --mode moeloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --moe-k 4 --attn-groups 3 \
    --exit-steps 6 8 10 --seed 0 --out $OUT/runs/vit_tiny_moe_loop_k4_a3_exits
python evaluate.py --ckpt $OUT/runs/vit_tiny_moe_loop_k4_a3_exits/best.pt --out $OUT/eval/vit_tiny_moe_loop_k4_a3_exits \
    --tag vit_tiny_moe_loop_k4_a3_exits --val-match $VAL_TARGET
python evaluate.py --ckpt $OUT/runs/vit_tiny_moe_loop_k4_a3_exits/best.pt --out $OUT/eval/vit_tiny_moe_loop_k4_a3_exits_hard \
    --tag vit_tiny_moe_loop_k4_a3_exits_hard --moe-mix hard
```

## Depth exits and width loop (`--mode depth`, `--mode wloop`, `model_depth_exit.py`)

- `depth`: one ViT at 224 with exits after blocks 6, 8, 10 and 12. The exits share the final norm and head. Each batch trains the full 12-block pass and one pass truncated after n blocks. n is drawn per batch from `--depth-train-exits` (default 6 8 10). The checkpoint is the best VAL top-1 of the 12-block exit. Evaluation sweeps the exit schedules (8, 12), (6, 12) and (6, 8, 10, 12). The cost is cumulative (`macs.depth_schedule`).
- `wloop`: one ViT-S. Pass 1 is a narrow slice with the shape of ViT-Ti. Pass 2 is the full-width model. Both passes run at `--res`. `--narrow-init slice` (default) keeps the slice of the fine-tuned ViT-S. `--narrow-init tiny` copies `--tiny-init` (a fine-tuned ViT-Ti) into the slice and the narrow norm and head.

```bash
python train.py --mode depth --res 224 --arch vit_tiny_patch16_224 --init $TI16 --teacher $TEACHER --seed 0 \
    --out $OUT/runs/vit_tiny_depth_exit
python train.py --mode wloop --res 224 --init $S16 --narrow-init tiny --tiny-init $TI16 --teacher $TEACHER --seed 0 \
    --out $OUT/runs/vit_small_width_loop_tiny_init
python evaluate.py --ckpt $OUT/runs/vit_tiny_depth_exit/best.pt --out $OUT/eval/vit_tiny_depth_exit --tag vit_tiny_depth_exit
```

## Two-pass model (`--mode rloop`, `model_two_pass.py`)

One ViT-S/16 is applied twice with the same weights. Pass 1 runs at 112 px. The image exits if the highest class probability of pass 1 is at least the threshold. Pass 2 runs at 224 px on a part of the patch tokens. The one-pass baselines of this family are the `single` commands above. They use the same teacher, epochs, augmentation and seed.

Options:

- `--keep`: the fraction of patch tokens that pass 2 processes.
- `--select attn` or `random`: pass 2 takes the tokens with the highest cls attention in pass 1, or a random set.
- `--carry none`, `cls` or `cls+patch`: which pass-1 features go into pass 2. The carry layers start at zero.

```bash
python train.py --mode rloop --init $S16 --teacher $TEACHER --keep 0.5 --select attn --carry cls+patch --out $OUT/runs/vit_small_two_pass_keep50
python train.py --mode rloop --init $S16 --teacher $TEACHER --keep 0.7 --select attn --carry cls+patch --out $OUT/runs/vit_small_two_pass_keep70
# Ablations
python train.py --mode rloop --init $S16 --teacher $TEACHER --keep 0.5 --select random --carry cls+patch --out $OUT/runs/vit_small_two_pass_keep50_random
python train.py --mode rloop --init $S16 --teacher $TEACHER --keep 0.5 --select attn --carry none --out $OUT/runs/vit_small_two_pass_keep50_no_carry
python train.py --mode rloop --init $S16 --teacher $TEACHER --keep 0.5 --select attn --carry cls --out $OUT/runs/vit_small_two_pass_keep50_cls_carry
python evaluate.py --ckpt $OUT/runs/vit_small_two_pass_keep50/best.pt --out $OUT/eval/vit_small_two_pass_keep50 --tag vit_small_two_pass_keep50
```

Relative MACs of the two-pass model. The pass-2 cost includes pass 1 and the carry layers. The patch embedding of pass 2 is counted over the full 14x14 grid.

| Configuration | Pass 1 | Pass 1 + pass 2 |
|---|---|---|
| keep 0.5, carry none | 0.0626 | 0.1907 |
| keep 0.5, carry cls+patch | 0.0626 | 0.1915 |
| keep 0.7, carry none | 0.0626 | 0.2427 |
| keep 0.7, carry cls+patch | 0.0626 | 0.2439 |
| ViT-S at 224 px, single pass | | 0.2618 |

## Export and latency

- `export_onnx.py`: fixed-shape batch-1 FP32 ONNX (opset 17) of a checkpoint. The file is checked with `onnx.checker` and against PyTorch with onnxruntime on 64 random inputs. A JSON file next to it records mode, architecture, resolution, parameters, MACs, preprocessing and the check result. The default output folder is `results/onnx`, which holds the recorded files. Pass `--out-dir` to write elsewhere.
- `bench_latency.py`: batch-1 latency in eager PyTorch. On CUDA it uses FP16 autocast, 200 warm-up calls and 1000 timed calls with a synchronize around each call. It reports median, mean and P99 in ms, and the MACs. Without `--ckpt` it builds the model with random weights from `--mode` and `--arch`.

```bash
python export_onnx.py --ckpt $OUT/runs/vit_tiny_token_merge_8/best.pt --out-dir $OUT/onnx
# One ONNX file per loop resolution
python export_onnx.py --ckpt $OUT/runs/vit_tiny_160_176_192_224_no_self_kd/best.pt --res 176 --out-dir $OUT/onnx
python export_onnx.py --ckpt $OUT/runs/vit_tiny_moe_loop_k4_a3_exits/best.pt --depth 8 --moe-mix hard --out-dir $OUT/onnx
# recloop: --depth is the number of blocks run (3, 5, 7 or 12)
python export_onnx.py --ckpt $OUT/runs/vit_tiny_recurrent_loop_experts4_attn1/best.pt --depth 5 --out-dir $OUT/onnx
# blockloop: --depth is the number of passes of the middle blocks (1 to L)
python export_onnx.py --ckpt $OUT/runs/vit_tiny_block_loop_2_4_2_2/best.pt --depth 1 --out-dir $OUT/onnx
python bench_latency.py --ckpt $OUT/runs/vit_tiny_token_merge_8/best.pt --out $OUT/latency.jsonl
python bench_latency.py --mode single --arch vit_tiny_patch16_224 --res 192 --depth 8 --out $OUT/latency.jsonl
python bench_latency.py --mode moeloop --moe-k 12 --attn-groups 12 --depth 8 --moe-mix soft --out $OUT/latency.jsonl
python bench_latency.py --mode recloop --rec-experts 4 --rec-attn 1 --depth 7 --out $OUT/latency.jsonl
python bench_latency.py --mode blockloop --bl-config 2 4 2 2 --bl-kv-reuse --depth 2 --out $OUT/latency.jsonl
```

## Outputs

- Training writes `best.pt`, `history.json` and `log.txt`. `best.pt` is the epoch with the best VAL top-1 of the pass that the mode uses for selection (see `train.py`).
- Evaluation writes `logits/{tag}_{pass}_{split}.npy`, `logits/labels_{split}.npy`, `{tag}_sweep.csv` (every threshold), `{tag}_chosen.csv` and `{tag}_eval.json`. Multi-exit runs also write `{tag}_curve.csv`. Thresholds are chosen on VAL only. `--targets` sets the VAL accuracies for which a threshold is chosen.
- The recorded results of each family are in a subfolder of `results/` at the repository root. `leaderboard_multires.py`, `leaderboard_single_models.py` and `leaderboard_shared_loops.py` rebuild the `leaderboard.csv` of their family from the files in the repository. The other families ship only their `leaderboard.csv`.
