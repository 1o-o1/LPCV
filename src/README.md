# Training and evaluation code

All models are trained by `train.py` with one shared recipe and evaluated by `evaluate.py`. The `--mode` option selects the model family. Each family has its own model file and its own tests. The docstrings of `train.py`, `evaluate.py` and the model files give the full definitions.

| Model family | `--mode` values | Model file | Tests |
|---|---|---|---|
| Two-pass loop and one-pass baseline | `rloop`, `single` | `model_two_pass.py` | `tests/test_two_pass.py`, `tests/test_review_two_pass.py` |
| Depth exits and width loop | `depth`, `wloop` | `model_depth_exit.py` | `tests/test_depth_exit.py`, `tests/test_review_depth_exit.py` |
| Resolution loop | `mrloop` | `model_resolution_loop.py` | `tests/test_resolution_loop.py`, `tests/test_review_resolution_loop.py` |
| Token merging and timm classifiers | `merge`, `timm-single` | `model_merge_and_timm.py` | `tests/test_merge_and_timm.py`, `tests/test_review_merge_and_timm.py` |
| MoE loop | `moeloop` | `model_moe_loop.py` | `tests/test_moe_loop.py`, `tests/test_review_moe_loop.py` |
| Shared loops | `recloop`, `blockloop` | `model_shared_loops.py` | `tests/test_shared_loops.py`, `tests/test_review_shared_loops.py` |
| Multi-resolution timm classifier | `timm-mr` | `model_multires.py` | `tests/test_multires.py`, `tests/test_review_multires.py` |

Other files:

- `macs.py`: analytic MAC counts. `python macs.py` prints the two-pass table below.
- `cascade.py`: a two-model cascade (two separate `single` runs) from saved `evaluate.py` logits. CPU only.
- `export_onnx.py`: ONNX export of any checkpoint.
- `bench_latency.py`: batch-1 latency in eager PyTorch.
- `leaderboard_*.py`: one leaderboard script per results folder. Each builds `leaderboard.csv` from the copied evaluation files.

The run names and exact arguments of the recorded runs are in `docs/RUNS.md`.

## Tests (CPU, random weights, no downloads)

From this folder:

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
python -B tests\test_two_pass.py
python -B tests\test_review_two_pass.py
python -B tests\test_depth_exit.py
python -B tests\test_multires.py
```

The other test files run the same way. Each test file writes its dry-run outputs to its own folder under `tests\` (for example `tests\_multires\`) and overwrites it on each run. The two-pass tests write to `tests\_dryrun\` and `tests\_review\`. The dry runs use a ViT-Ti teacher with random weights to save CPU time.

## Common setup

The data root defaults to `~/lpcv/data/resisc45`. Set the environment variable `LPCV_DATA` or pass `--data-root $DATA` to change it. The data root holds the images and `lists/{train,val,test}.txt`. Set `TEACHER` to the fine-tuned ViT-B/16 teacher checkpoint and `OUT` to an output folder. Set `S16` and `TI16` to the fine-tuned ViT-S and ViT-Ti checkpoints (`dense_ft_s16/best.pt` and its ViT-Ti counterpart).

```bash
cd src
T=$TEACHER
S16=<path to dense_ft_s16/best.pt>
TI16=<path to the fine-tuned ViT-Ti best.pt>
O=$OUT/runs
```

Recipe defaults: AdamW lr 5e-5, weight decay 0.05 on weight matrices only, batch 64, 10 epochs, 1 warmup epoch, cosine schedule to 1e-6, label smoothing 0.1, KD weight 1.0 at T=2, AMP and seed 0. `--seed` changes the seed. `--lr` sets the peak learning rate in every mode.

## Two-pass loop (`--mode rloop`, `model_two_pass.py`)

One ViT-S/16 is applied twice with the same weights. Pass 1 runs at 112 px. The image exits if the max softmax of pass 1 is at least the threshold. Pass 2 runs at 224 px on the top-k patch tokens ranked by the pass-1 cls attention. A zero-initialised latent carry passes pass-1 features into pass 2. All rows of this family (the loop, its ablations and the one-pass baselines) use the same teacher, epochs, augmentation and seed.

```bash
# Main rows
python train.py --mode rloop --init $S16 --teacher $T --keep 0.5 --select attn --carry cls+patch --out $O/rl_k05_attn_cp
python train.py --mode rloop --init $S16 --teacher $T --keep 0.7 --select attn --carry cls+patch --out $O/rl_k07_attn_cp
# Ablations
python train.py --mode rloop --init $S16 --teacher $T --keep 0.5 --select random --carry cls+patch --out $O/rl_k05_rand_cp
python train.py --mode rloop --init $S16 --teacher $T --keep 0.5 --select attn --carry none --out $O/rl_k05_attn_none
python train.py --mode rloop --init $S16 --teacher $T --keep 0.5 --select attn --carry cls --out $O/rl_k05_attn_cls
# One-pass baselines (same script and recipe)
python train.py --mode single --res 224 --init $S16 --teacher $T --out $O/s_224
python train.py --mode single --res 160 --init $S16 --teacher $T --out $O/s_160
python train.py --mode single --res 112 --init $S16 --teacher $T --out $O/s_112
python train.py --mode single --res 224 --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --out $O/ti_224
# Evaluation: one call per run directory
python evaluate.py --ckpt $O/rl_k05_attn_cp/best.pt --out $OUT/eval/rl_k05_attn_cp --tag rl_k05_attn_cp
# Two-model cascade of two single runs
python cascade.py --a $OUT/eval/s_160 s_160 --b $OUT/eval/s_224 s_224 --out $OUT/eval/casc_160_224 --tag casc_160_224
```

MAC counts relative to ViT-B/224 (17,563,094,784 MACs). The pass-2 cost includes pass 1 and the carry Linears. Patch embedding in pass 2 is counted over the full 14x14 grid.

| Configuration | Pass 1 | Pass 1 + pass 2 |
|---|---|---|
| keep 0.5, carry none | 0.0626 | 0.1907 |
| keep 0.5, carry cls+patch | 0.0626 | 0.1915 |
| keep 0.7, carry none | 0.0626 | 0.2427 |
| keep 0.7, carry cls+patch | 0.0626 | 0.2439 |
| ViT-S/224 single pass | | 0.2618 |

## Depth exits and width loop (`--mode depth`, `--mode wloop`, `model_depth_exit.py`)

- `depth`: one ViT at 224 with exits after blocks 6, 8, 10 and 12. The exits share the final norm and head. Each batch trains the full 12-block pass and one pass truncated after n blocks. n is drawn per batch from `--depth-train-exits` (default 6 8 10). The checkpoint is the best VAL top-1 of the 12-block exit. Evaluation sweeps the exit schedules (8, 12), (6, 12) and (6, 8, 10, 12). The cost is cumulative (`macs.depth_schedule`).
- `wloop`: one ViT-S. Pass 1 is a narrow slice with the shape of ViT-Ti. Pass 2 is the full-width model. Both passes run at `--res`. `--narrow-init slice` (default) keeps the slice of the fine-tuned ViT-S. `--narrow-init tiny` copies `--tiny-init` (a fine-tuned ViT-Ti) into the slice and the narrow norm and head.

```bash
python train.py --mode depth --res 224 --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --seed 0 --out $O/tdepth
python train.py --mode wloop --res 224 --init $S16 --narrow-init tiny --tiny-init $TI16 --teacher $T --seed 0 --out $O/wloop_tiny
python evaluate.py --ckpt $O/tdepth/best.pt --out $OUT/eval/tdepth --tag tdepth
```

## Resolution loop (`--mode mrloop`, `model_resolution_loop.py`)

One ViT-Ti weight set is looped over input resolution. A pass runs at a low resolution. The image exits if the max softmax is at least the threshold. Otherwise a pass at 224 runs with the same weights. Training runs one 224 pass and one pass at a resolution drawn per batch from `--mr-res`. `--mr-self-kd` adds a KL term from the detached 224 logits to the low-resolution logits. Evaluation uses the chains r -> 224 for every trained r, and 160 -> 192 -> 224 when both 160 and 192 were trained.

```bash
python train.py --mode mrloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --mr-res 160 176 192 --seed 0 --out $O/mr_ti
python train.py --mode mrloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --mr-res 160 176 192 --mr-self-kd --seed 0 --out $O/mr_ti_skd
# X = VAL top-1 of the same-seed ViT-Ti/224 KD baseline (seed 0: 96.1587)
python evaluate.py --ckpt $O/mr_ti/best.pt --out $OUT/eval/mr_ti --tag mr_ti --val-match X
```

## Token merging and timm classifiers (`--mode merge`, `--mode timm-single`, `model_merge_and_timm.py`)

- `merge`: token merging inside the ViT at 224 (own implementation). From block `--merge-start` on, `--merge-r` patch tokens are merged between the attention and the MLP of every block. The merge uses bipartite matching on the attention keys and a size-weighted mean. The cls token is never merged. Later blocks add log(size) to the attention logits. Training and evaluation use the same schedule. MACs: `macs.merge` (per-block token counts plus the key similarity product).
- `timm-single`: any timm classifier by `--arch` with the same KD recipe. Start from `--timm-pretrained` (timm weights, downloaded on first use) or `--init`. MACs: `macs.flop_macs` (FlopCounterMode on the reparameterised model, 1x3x224x224).

timm-single receives the same mean = std = 0.5 crop as the teacher. The model converts it (`model_merge_and_timm.Renorm`) to the normalisation of the timm model (its `pretrained_cfg` mean and std, ImageNet statistics for the three models used). The teacher keeps mean = std = 0.5. The conversion is part of training, evaluation, the exported ONNX graph and the latency timing. The deployed input is therefore still (pixel/255 - 0.5)/0.5.

```bash
python train.py --mode merge --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --merge-r 8 --seed 0 --out $O/mg_ti_r8
python train.py --mode merge --arch vit_small_patch16_224 --init $S16 --teacher $T --merge-r 8 --seed 0 --out $O/mg_s_r8
python train.py --mode timm-single --arch repvit_m0_9 --timm-pretrained --teacher $T --seed 0 --out $O/ts_repvit_m0_9
python train.py --mode timm-single --arch fastvit_t8 --timm-pretrained --teacher $T --seed 0 --out $O/ts_fastvit_t8
python train.py --mode timm-single --arch efficientformerv2_s1 --timm-pretrained --teacher $T --seed 0 --out $O/ts_effv2_s1
python evaluate.py --ckpt $O/mg_ti_r8/best.pt --out $OUT/eval/mg_ti_r8 --tag mg_ti_r8
```

## MoE loop (`--mode moeloop`, `model_moe_loop.py`)

A ViT-Ti runs for 12 steps. Step t uses attention group floor(t*A/12) (`--attn-groups A`), its own two LayerNorms and two residual scales, and one MLP. The MLP weights are a per-image softmax mixture of `--moe-k K` shared expert MLPs. The gate is table[t] plus a Linear on the cls token after the attention. `--moe-hard` uses the arg-max expert at evaluation. `--exit-steps` adds exits, each with its own norm and head.

Initialisation comes from `--init` (a fine-tuned plain ViT-Ti). Each expert and attention group is the mean (`--moe-init mean`) or the first member (`first`) of its contiguous group of blocks. The gate table starts one-hot with logit `--moe-gate-init` (default 16). A value of 12 left up to 1.2e-4 logit difference from the plain ViT in the K=A=12 test. With K=1 there is no router. Every run logs VAL before the first step with soft and hard mixing (`EVAL0`, `history.json` "initial_val"). `--epochs 0` gives only that. MACs: `macs.moeloop_alone` and `macs.moeloop_schedule`.

```bash
python train.py --mode moeloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --moe-k 12 --attn-groups 12 --epochs 0 --out $O/moe_k12a12_eval0
python train.py --mode moeloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --moe-k 4 --attn-groups 3 --exit-steps 6 8 10 --seed 0 --out $O/moe_k4a3_ex
python evaluate.py --ckpt $O/moe_k4a3_ex/best.pt --out $OUT/eval/moe_k4a3_ex --tag moe_k4a3_ex --val-match X
python evaluate.py --ckpt $O/moe_k4a3_ex/best.pt --out $OUT/eval/moe_k4a3_ex_hard --tag moe_k4a3_ex_hard --moe-mix hard
python train.py --mode single --res 224 --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --lr 2e-4 --out $O/ti_224_lr2e4
python train.py --mode timm-single --arch fastvit_t8 --timm-pretrained --teacher $T --res 192 --lr 2e-4 --out $O/ts_fastvit_r192
```

## Shared loops (`--mode recloop`, `--mode blockloop`, `model_shared_loops.py`)

Both modes use the loss: sum over outputs of w_j [0.5 CE + 0.5 T^2 KL(ViT-B teacher)] + beta x feature term. The feature term matches the outputs of the student layers to the block outputs of the frozen fine-tuned ViT-Ti (`--init`, or `--feat-teacher`). Both sides go through a LayerNorm without affine parameters. By default beta = logit term / feature term on the first training batch. `--feat-beta` overrides it, and 0 disables the term. `--feat-warm-epochs N` trains the feature term alone for N epochs. During these epochs the embedding, the head and tail blocks, the final norm and head, and the exit heads are frozen. Both modes train at `--res 224`.

- `recloop`: block 1 and block 12 stay dense and unshared. Blocks 2 to 11 become 10 recursions. The recursions are built from fixed contiguous tables of `--rec-attn A` attention halves and `--rec-experts E` FFN halves. `--rec-step-norm` and `--rec-step-lora r` are optional. Exits come after `--exit-recs` (default 2 4 6). Each exit is a LayerNorm and a Linear(384, 45) on concat(cls, patch mean). `--rec-init select` keeps one real block per group, chosen by a greedy search on `--select-n` (default 1000) TRAINING images. The chosen table is written to `select_table.json`. `--rec-init mean` averages each group.
- `blockloop`: `--bl-head H --bl-mid M --bl-loops L --bl-tail Tn` (H + M*L + Tn = 12). The model is converted by annealed tying over `--bl-tie-epochs` (default 2, 0 = hard tying). After the anneal the own weights are dropped. Checkpoints are only written after that. Per-application LayerNorms and write-back gates are on by default. `--bl-kv-reuse` and `--bl-exit` (an exit after every loop, the tail runs at every check) are optional.

```bash
python train.py --mode recloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --rec-experts 4 --rec-attn 1 --seed 0 --out $O/rec_e4a1
python train.py --mode recloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --rec-experts 4 --rec-attn 1 --rec-init mean --seed 0 --out $O/rec_e4a1_mean
python train.py --mode blockloop --arch vit_tiny_patch16_224 --init $TI16 --teacher $T --bl-head 2 --bl-mid 4 --bl-loops 2 --bl-tail 2 --bl-tie-epochs 2 --seed 0 --out $O/bl_2422
python evaluate.py --ckpt $O/rec_e4a1/best.pt --out $OUT/eval/rec_e4a1 --tag rec_e4a1 --val-match X
```

## Multi-resolution timm classifier (`--mode timm-mr`, `model_multires.py`)

A timm classifier (for example `fastvit_t8`) is trained at several input resolutions with one weight set, in the same way as the resolution loop. Each batch runs one pass at 224 and one pass at a resolution drawn from `--mr-res`. The teacher runs once at 224. The BatchNorm running statistics are shared by all resolutions. Evaluation uses the same chains and VAL-only thresholds as `mrloop`. `--bn-recal` adds a second report (`{tag}_bnrecal_*`). In that report the BN statistics are re-estimated per resolution from `--bn-recal-n` (default 2000) TRAINING images before reparameterisation. The fused weights then differ per resolution.

```bash
python train.py --mode timm-mr --arch fastvit_t8 --timm-pretrained --teacher $T --lr 2e-4 --epochs 10 --mr-res 160 192 --mr-self-kd --seed 0 --out $O/mr_fastvit
python evaluate.py --ckpt $O/mr_fastvit/best.pt --out $OUT/eval/mr_fastvit --tag mr_fastvit --val-match X --bn-recal
```

## Export and latency

- `export_onnx.py`: fixed-shape batch-1 FP32 ONNX (opset 17) of any checkpoint. The file is checked with `onnx.checker` and against PyTorch with onnxruntime on 64 random inputs. A JSON file next to it records mode, architecture, resolution, params, MACs, preprocessing and the check result. The default output folder is `results/onnx`.
- `bench_latency.py`: batch-1 latency in eager PyTorch. On CUDA it uses FP16 autocast, 200 warm-up calls and 1000 timed calls with a synchronize around each call. It reports median, mean and p99 in ms, and the MACs. Without `--ckpt` it builds the model with random weights from `--mode` and `--arch`.

```bash
python export_onnx.py --ckpt $O/mg_ti_r8/best.pt --out-dir ../results/onnx
python export_onnx.py --ckpt $O/mr_ti/best.pt --res 176                 # one ONNX per loop resolution
python export_onnx.py --ckpt $O/moe_k4a3_ex/best.pt --depth 8 --moe-mix hard
python export_onnx.py --ckpt $O/rec_e4a1/best.pt --depth 5              # exit after 5 blocks (3, 5, 7 or 12)
python export_onnx.py --ckpt $O/bl_2422/best.pt --depth 1               # loop count 1..L
python bench_latency.py --ckpt $O/mg_ti_r8/best.pt --out $OUT/latency.jsonl
python bench_latency.py --mode single --arch vit_tiny_patch16_224 --res 192 --depth 8 --out $OUT/latency.jsonl
python bench_latency.py --mode moeloop --moe-k 12 --attn-groups 12 --depth 8 --moe-mix soft --out $OUT/latency.jsonl
python bench_latency.py --mode recloop --rec-experts 4 --rec-attn 1 --depth 7 --out $OUT/latency.jsonl
python bench_latency.py --mode blockloop --bl-config 2 4 2 2 --bl-kv-reuse --depth 2 --out $OUT/latency.jsonl
```

## Outputs

- Training writes `best.pt` (best VAL top-1 of the selection pass of the mode, see `train.py`), `history.json` and `log.txt`.
- Evaluation writes `logits/{tag}_{pass}_{split}.npy`, `logits/labels_{split}.npy`, `{tag}_sweep.csv` (every threshold), `{tag}_chosen.csv` and `{tag}_eval.json`. Multi-exit runs also write `{tag}_curve.csv`. Thresholds are chosen on VAL only. The default target VAL accuracies are 95.5, 95.81, 96.0 and 96.5. Change them with `--targets`.
- The recorded results of each family are in a subfolder of `results/` at the repository root. `leaderboard_multires.py`, `leaderboard_single_models.py` and `leaderboard_shared_loops.py` rebuild the `leaderboard.csv` of their family from the files in the repository. The other families ship only their `leaderboard.csv`.
