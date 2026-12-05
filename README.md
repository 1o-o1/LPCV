# Low-power scene classification on RESISC45

This is a course project on low-power computer vision.

This repository holds the code and the results of the project. The task is 45-class scene classification on the NWPU-RESISC45 dataset. Inference runs on a Jetson Orin Nano.

## Task and targets

The project uses the public `timm/resisc45` split of the dataset: 18,900 training, 6,300 validation and 6,300 test images. The split is fixed.

The project has two targets:

- at least 95.5% top-1 accuracy on the test split
- at most 50 mJ net energy per inference on the board

## Result in brief

| Model | Net energy on the board (mJ per inference) | Test top-1 on the board (%) |
|---|---|---|
| Baseline: ViT-B/16 at 224 px | 104.16 | 96.73 |
| Main model: FastViT-T8 at 160 px, then at 224 px if needed | 9.85 | 95.83 |

- The main model is one FastViT-T8 network. It classifies an image at 160 px. If the result is not confident, it classifies the image again at 224 px with the same weights.
- On the board, the baseline uses 10.6 times the energy of the main model (104.16 against 9.85 mJ). The board numbers are for seed 0.
- On the training machine, the three seeds of the main model reach 95.60%, 95.78% and 95.86% test top-1.
- The planned method was a weight-shared loop over depth. It did not reach 95.5%.

## Baseline

The baseline is a ViT-B/16 that was fine-tuned on the training split at 224 px. It is also the teacher for distillation.

- PyTorch test top-1: 96.71% (6,093 of 6,300 images).
- On the board: 96.73% test top-1 and 104.16 mJ per inference.

The checkpoint is `results/checkpoints/teacher_vit_b16.pt` (Git LFS). Its ONNX file is not in this repository.

## Main model

One FastViT-T8 weight set is trained at 160, 192 and 224 px with distillation from the baseline. The low-resolution pass has one more loss term: a KL term toward the 224 px output of the same model (option `--mr-self-kd`). Inference has up to two passes:

1. The model classifies the image at 160 px.
2. If the highest class probability is at least the threshold, this result is final.
3. If not, the model classifies the image again at 224 px. The second result is final.

The threshold is chosen on the validation split. The reference is the plain FastViT-T8 at 224 px with the same seed. Plain means trained at one resolution. A threshold is allowed if the main model has at least as many correct validation images as the reference. The allowed threshold with the lowest mean MACs is used.

Between 82% and 93% of the test images stop at 160 px, depending on the seed. Without the exit, the same weights classify every image at 224 px. The tables list this configuration as "Main model at 224 px only".

## How the numbers were measured

- **Board.** One Jetson Orin Nano in 15 W mode. Every model runs as a TensorRT FP16 engine with batch 1.
- **Net energy.** Net energy per inference is (mean power during inference minus mean idle power) times the busy time, divided by the number of inferences. Each run has a 10 s idle window and a 20 s busy window.
- **Latency.** Latency is per image over 1,000 timed inferences. P50 is the median and P99 is the 99th percentile.
- **MACs.** MACs are multiply-accumulate operations for one image. The tables give MACs divided by the MACs of ViT-B/16 at 224 px (17,563,094,784). This value is called relative MACs. For a model with an exit, it is the mean over the test images.
- **Sessions.** A session is one pass through the list of runs. All five sessions ran on one board within about three hours. Sessions 1 to 3 hold the same 20 configurations. The main model at threshold 0.71 was measured in sessions 3, 4 and 5. Sessions 4 and 5 hold six runs each. The baseline was measured first in sessions 1 to 3 and once more later in the same session (104.16 and 104.23 mJ).
- **Accuracy.** Every exit threshold was chosen on the validation split only. The standard error of one test accuracy is about 0.26 points (6,300 images). Board accuracy is for seed 0 only.

## Board results

Both tables are measured on the board for seed 0. Energy is the mean net energy per inference over the sessions, with the lowest and the highest session in brackets. Top-1 is on the 6,300 test images and is computed on the board. Every model except the baseline was trained with distillation.

Fixed configurations. Every image takes the same path through one engine.

| Model | Energy (mJ), mean (range) | Sessions | P50 (ms) | P99 (ms) | Top-1 (%) | Relative MACs |
|---|---|---|---|---|---|---|
| ViT-B/16, 224 px (baseline) | 104.16 (104.03 to 104.26) | 3 | 5.81 | 6.01 | 96.73 | 1.0000 |
| ViT-S/16, 224 px | 26.36 (26.13 to 26.50) | 3 | 2.81 | 3.05 | not measured | 0.2618 |
| ViT-Ti/16, 224 px | 10.88 (10.84 to 10.91) | 3 | 1.70 | 1.93 | 95.60 | 0.0714 |
| FastViT-T8, 224 px | 13.35 (13.27 to 13.43) | 3 | 2.05 | 2.16 | 95.97 | 0.0298 |
| Main model at 160 px only | 8.17 (8.15 to 8.21) | 5 | 1.52 | 1.79 | 94.84 | 0.0152 |
| Main model at 192 px only | 10.32 (10.29 to 10.35) | 5 | 1.72 | 1.86 | 95.68 | 0.0219 |
| Main model at 224 px only | 13.25 (13.12 to 13.37) | 5 | 2.04 | 2.23 | 95.95 | 0.0298 |
| Block loop 3,3,2,3 with exit, one pass | 8.58 (8.56 to 8.60) | 5 | 1.51 | 1.65 | 94.87 | 0.0539 |
| Block loop 3,3,2,3 with exit, two passes | 10.91 (10.83 to 11.00) | 5 | 1.72 | 1.88 | 94.41 | 0.0714 |

Two-resolution configurations. The second pass runs only when the first result is below the threshold.

| Model | Energy (mJ), mean (range) | Sessions | P50 (ms) | P99 (ms) | Top-1 (%) | Relative MACs |
|---|---|---|---|---|---|---|
| ViT-Ti/16, 192 then 224 px, threshold 0.39 | 8.98 (8.95 to 9.00) | 3 | 1.92 | 3.55 | 95.48 | 0.0516 |
| ViT-Ti/16, 176 then 224 px, threshold 0.58 | 7.71 (7.69 to 7.73) | 3 | 1.56 | 3.58 | 95.44 | 0.0453 |
| **Main model, 160 then 224 px, threshold 0.71** | **9.85 (9.82 to 9.89)** | **3** | **1.58** | **3.90** | **95.83** | **0.0179** |
| Main model, 160 then 224 px, threshold 0.77 | 10.16 (10.12 to 10.18) | 3 | 1.60 | 4.12 | 95.86 | 0.0186 |

Sources: `results/board/board_efficiency.csv` and, per session, `results/board/board_sessions.csv`. The first file holds 8 more rows that these tables leave out. Plot: `results/board/board_energy_vs_accuracy.png`. In the plot, FastViT-T8 MR is the main model.

What the tables show:

- Every model except the baseline is below 50 mJ.
- The main model at threshold 0.71 has the lowest energy among the configurations that are at or above 95.5% on the board.
- The two ViT-Ti/16 two-resolution configurations are below 95.5% on the board (6,015 and 6,013 correct of 6,300).
- MACs do not order the models by energy. FastViT-T8 at 224 px has 2.4 times fewer MACs than ViT-Ti/16 at 224 px and uses more energy (13.35 against 10.88 mJ).

## Accuracy over three seeds

These numbers come from PyTorch on the training machine. Each row is the mean over seeds 0, 1 and 2. Relative MACs have five decimals, as in the source file.

| Model | Validation top-1 (%) | Test top-1 (%) | Test range (%) | Relative MACs |
|---|---|---|---|---|
| ViT-Ti/16, 224 px | 96.29 | 95.67 | 95.52 to 95.86 | 0.07137 |
| ViT-Ti/16, 192 then 224 px | 96.29 | 95.62 | 95.51 to 95.71 | 0.05302 |
| FastViT-T8, 224 px | 96.23 | 95.77 | 95.41 to 95.97 | 0.02984 |
| **Main model, 160 then 224 px** | **96.23** | **95.75** | **95.60 to 95.86** | **0.01862** |
| Main model, 160, 192, then 224 px | 96.28 | 95.74 | 95.63 to 95.86 | 0.01955 |
| Main model at 224 px only | 96.45 | 95.84 | 95.76 to 95.95 | 0.02984 |

Sources: `results/summary/results_main.csv`, `results/summary/multires_chains.csv` and `results/summary/seed_noise_multires.csv`.

Main model per seed (160 then 224 px):

| Seed | Threshold | Test top-1 (%) |
|---|---|---|
| 0 | 0.71 | 95.86 |
| 1 | 0.63 | 95.60 |
| 2 | 0.84 | 95.78 |

Two sets of thresholds exist. `evaluate.py` rounds each validation accuracy to four decimals and then compares it with `--val-match`. The recorded evaluations used a target with more than four decimals (96.22222222 for seed 0). A threshold whose validation accuracy equals the target then fails the comparison, and a higher threshold is chosen: 0.77, 0.63 and 0.87. With a target of four decimals (96.2222), equal accuracy passes. This gives 0.71, 0.63 and 0.84, which is the rule in the section "Main model". `results/summary/multires_chains.csv` lists both sets.

## What did not work

The planned method was a weight-shared loop: one ViT in which several depth positions use the same weights. All loops below are ViT-Ti/16 at 224 px with distillation. The relative MACs are 0.0714 for the full depth and 0.0539 for one pass of the block loop with exit. Each loop starts from the weights of the reference with the same seed.

| Model | Epochs | Seed | Passes | Unique parameters | Validation top-1 (%) | Test top-1 (%) |
|---|---|---|---|---|---|---|
| ViT-Ti/16 without sharing (reference) | 10 | mean of 0, 1, 2 | n/a | 5,533,101 | 96.29 | 95.67 |
| ViT-Ti/16 without sharing (reference) | 10 | 0 | n/a | 5,533,101 | 96.16 | 95.62 |
| ViT-Ti/16 without sharing (reference) | 20 | 0 | n/a | 5,533,101 | 96.57 | 95.84 |
| rec loop E=4 A=1 | 20 | 0 | n/a | 2,418,093 | 92.57 | 91.52 |
| rec loop E=4 A=10 | 20 | 0 | n/a | 3,755,565 | 95.06 | 94.79 |
| rec loop E=4 A=10 | 40 | 0 | n/a | 3,755,565 | 95.86 | 95.14 |
| block loop 2,4,2,2 | 20 | 0 | 2 | 3,758,253 | 95.65 | 94.29 |
| block loop 3,3,2,3 | 20 | 0 | 2 | 4,201,965 | 95.86 | 94.68 |
| block loop 3,3,2,3 | 40 | 0 | 2 | 4,201,965 | 96.17 | 95.06 |
| block loop 3,3,2,3 with exit | 20 | 0 | 1 | 4,201,965 | 95.73 | 94.87 |
| block loop 3,3,2,3 with exit | 20 | 0 | 2 | 4,201,965 | 95.67 | 94.44 |
| block loop 3,3,2,3 with exit | 20 | 1 | 1 | 4,201,965 | 95.71 | 94.70 |
| block loop 3,3,2,3 with exit | 20 | 1 | 2 | 4,201,965 | 95.92 | 94.48 |

- "rec loop E=4 A=1" is a recurrent loop. Blocks 2 to 11 of the ViT become 10 steps that share E feed-forward blocks and A attention blocks. With A=10 every step has its own attention block.
- "block loop a,b,c,d" has a first blocks, b middle blocks that are applied c times, and d last blocks.
- "with exit" adds an output after every pass of the middle blocks. Passes is the number of passes that the row uses. It does not apply to the recurrent loops and the reference.

Source: `results/shared_loops/leaderboard.csv`. The reference rows come from `results/summary/results_main.csv` and `results/summary/seed_noise_vit_tiny_resolution_exit.csv`.

Outcome:

- No weight-shared loop reaches 95.5% test top-1. The loops are 0.5 to 4.1 points below the three-seed reference (95.67%, 10 epochs). The 20-epoch reference with seed 0 reaches 95.84%.
- The second pass of the block loop did not raise test accuracy (94.87% after one pass, 94.44% after two).
- Training for 40 epochs added 0.35 and 0.38 points in the two runs that were repeated.
- On the board, the block loop with exit uses 8.58 mJ for one pass and 10.91 mJ for two passes, at 94.87% and 94.41%.

## MACs against energy

Three models have fewer MACs than ViT-Ti/16 at 224 px and use more energy on the board (ViT-Ti/16: 10.88 mJ):

| Model | Energy (mJ) | Relative MACs |
|---|---|---|
| EfficientFormerV2-S1, 224 px | 18.53 | 0.0371 |
| ViT-Ti/16 with token merging, 7 tokens per block | 15.33 | 0.0557 |
| FastViT-T8, 224 px | 13.35 | 0.0298 |

## Other models that were tested

| Family | Result files | Test top-1 in `results/summary/results_main.csv` |
|---|---|---|
| ViT-Ti/16 trained at several resolutions, one weight set, with a resolution exit | `results/vit_tiny_resolution_exit/` | 95.62% for 192 then 224 px, 95.58% for 176 then 224 px (three seeds) |
| Single models from timm | `results/single_models/` | FastViT-T8 95.77%, EfficientFormerV2-S1 95.38% (three seeds each), RepViT-M0.9 95.71% (one seed) |
| Token merging on ViT-Ti/16 | `results/single_models/` | 95.35% with 7 merged tokens per block (three seeds), 95.19% with 12 (one seed) |
| Cascade of two separate ViT-Ti/16 models, 176 then 224 px | `results/depth_exits/` | 95.63% (three seeds), with two weight sets |
| MoE loop (shared expert feed-forward blocks) | no run folder | 95.49% with 12 experts, 91.79% with 6, 71.48% with 4 (one seed each, 12 attention groups) |
| Depth exits and width loop | `results/depth_exits/` | not in the summary table |
| Two-pass model with token selection | not included | not in the summary table |

## Differences from the project plan

The project plan set the method and the targets before the work started. The plan is not included in this repository. It described a ViT-B/16 that reuses one shared transformer block over depth. The work differs from the plan in four points:

1. The loops were built on ViT-Ti/16 and not on ViT-B/16.
2. The main model reuses one weight set over input resolution and not over depth.
3. The board runtime is TensorRT FP16 for every model and not PyTorch FP16. `results/board/board_efficiency.csv` records the number of FP16 and FP32 layers of each engine.
4. Every model in the tables except the baseline was trained with distillation. The plan asked for distillation only if sharing reduced accuracy, with a comparison with and without it. This comparison was not run.

## Limits

- **Margin.** Seed 1 of the main model is 0.10 points above the accuracy target. This is less than the standard error of the test accuracy.
- **One seed and one board.** Board accuracy exists for seed 0 only. All sessions ran on one board within about three hours.
- **P99 latency.** The P99 of the two-resolution configurations is 3.5 to 4.1 ms, which is 1.8 to 2.6 times the P50. The P99 is set by the images that take both passes.
- **Cost of the exit.** On the board, the exit lowers the energy of the main model from 13.25 mJ (224 px only) to 9.85 mJ. The cost is 8 fewer correct images of 6,300 (0.13 points).
- **Validation and test gap.** The block loops have a gap of 0.9 to 1.4 points between validation and test accuracy. The single-pass models without token merging in `results/summary/results_main.csv` have 0.25 to 1.03 points. ViT-Ti/16 at 224 px has 0.62. The cause of the larger gap is not known.
- **ONNX checks of the main model.** `src/export_onnx.py` compares each ONNX file with PyTorch on random inputs. The three main-model exports record `passed: false` with a maximum logit difference of 6.8e-3 to 8.1e-3 at tolerance 1e-3. On 63 real validation images the arg-max is equal on 63 of 63 and the maximum difference is below 1e-4 (`results/onnx/*_check_val.txt`).
- **ONNX checks of the other models.** The plain FastViT-T8 export records 1.05e-3 on random inputs, which is above the tolerance (`passed: false`), and 4.4e-5 on real images (63 of 63). The EfficientFormerV2-S1 export records a random-input difference of 1284 (`passed: false`) with equal arg-max on 64 of 64 inputs. No real-image check file is included for it, and its board row has energy and latency only.
- **Evaluation files.** The per-run evaluation files of the main model are complete for seed 0. For seed 1 only two `chosen` CSV files are included. For seed 2 no per-run file is included. All three seeds are in `results/summary/multires_chains.csv`.
- **Energy numbers cannot be repeated by an outside reader.** The measurement needs helper files from the course that are not public, the board image used in the course, and 13 ONNX files that are not included. The scripts are published as a record of the protocol.
- **Training cannot be repeated from this repository alone.** The training and validation lists and the script that fine-tuned the teacher are not included. The ViT-S/16 and ViT-Ti/16 start checkpoints and the script that made them are not included. The main model does not need the start checkpoints, because it starts from timm pretrained weights.
- **Scripts of the later sessions.** The row at threshold 0.71 was measured with a variant of `jetson/run_session_extra.sh` in which `TH_A` is 0.71. That variant and the scripts that started sessions 4 and 5 are not included. The scripts that built the tables in `results/board/` and `results/summary/` are not included.

## Not done

- Board accuracy was not measured for seeds 1 and 2 of the main model.
- No run compares training with and without distillation.
- The project plan asked for a comparison model: a ViT-B/16 without weight sharing, with the same training length and the same exits as the loop. It was not built.

## All tested configurations

One row per configuration in `results/summary/results_main.csv`, plus the baseline and the one-pass block loop.

- Test top-1 is from the training server (PyTorch). It is the mean over the seeds, with the range in brackets.
- Relative MACs are multiply-accumulate operations relative to ViT-B/16 at 224 px.
- Board energy is net energy per inference for seed 0, the mean over 3 or 5 sessions with the range in brackets. Source: `results/board/board_efficiency.csv`.
- The last column says whether every trained seed is at or above 95.5%. A row with one seed cannot show this. It is marked n/a when that seed is at or above 95.5%.
- Exit thresholds were chosen on the validation split only.

| Family | Configuration | Seeds | Test top-1 (%), mean (range) | Relative MACs | Board energy (mJ), mean (range) | All seeds at or above 95.5% |
|---|---|---|---|---|---|---|
| Baseline | ViT-B/16, 224 px (teacher) | 1 | 96.71 | 1.0000 | 104.16 (104.03 to 104.26) | n/a |
| Plain ViT, one resolution | ViT-S/16, 224 px | 1 | 96.08 | 0.2618 | 26.36 (26.13 to 26.50) | n/a |
| Plain ViT, one resolution | ViT-S/16, 160 px | 3 | 95.57 (95.35 to 95.70) | 0.1291 | not measured | No |
| Plain ViT, one resolution | ViT-S/16, 112 px | 1 | 94.30 | 0.0626 | not measured | No |
| Plain ViT, one resolution | ViT-Ti/16, 224 px | 3 | 95.67 (95.52 to 95.86) | 0.0714 | 10.88 (10.84 to 10.91) | Yes |
| Plain ViT, one resolution | ViT-Ti/16, 224 px, 20 epochs | 1 | 95.84 | 0.0714 | not measured | n/a |
| Plain ViT, one resolution | ViT-Ti/16, 224 px, learning rate 2e-4 | 3 | 95.56 (95.37 to 95.70) | 0.0714 | not measured | No |
| Plain ViT, one resolution | ViT-Ti/16, 192 px | 1 | 95.24 | 0.0505 | not measured | No |
| Plain ViT, one resolution | ViT-Ti/16, 176 px | 3 | 94.88 (94.78 to 94.97) | 0.0418 | 7.08 (7.06 to 7.10) | No |
| Plain ViT, one resolution | ViT-Ti/16, 176 px, 20 epochs | 1 | 95.06 | 0.0418 | not measured | No |
| Mobile model, one resolution | FastViT-T8, 224 px | 3 | 95.77 (95.41 to 95.97) | 0.0298 | 13.35 (13.27 to 13.43) | No |
| Mobile model, one resolution | FastViT-T8, 192 px | 1 | 95.16 | 0.0219 | not measured | No |
| Mobile model, one resolution | FastViT-T8, 160 px | 1 | 94.95 | 0.0152 | not measured | No |
| Mobile model, one resolution | RepViT-M0.9, 224 px | 1 | 95.71 | 0.0464 | not measured | n/a |
| Mobile model, one resolution | EfficientFormerV2-S1, 224 px | 3 | 95.38 (95.25 to 95.48) | 0.0371 | 18.53 (18.41 to 18.76) | No |
| Token merging | ViT-Ti/16, 224 px, merge r=7 | 3 | 95.35 (95.19 to 95.48) | 0.0557 | 15.33 (15.17 to 15.46) | No |
| Token merging | ViT-Ti/16, 224 px, merge r=12 | 1 | 95.19 | 0.0444 | not measured | No |
| Token merging | ViT-S/16, 224 px, merge r=16 | 1 | 95.84 | 0.1314 | not measured | n/a |
| Token merging | ViT-S/16, 224 px, merge r=32 | 1 | 92.56 | 0.0703 | not measured | No |
| Cascade of two separate models | ViT-Ti at 176 px, then ViT-Ti at 224 px | 3 | 95.63 (95.43 to 95.89) | 0.0506 | not measured | No |
| Cascade of two separate models | ViT-Ti at 192 px, then ViT-Ti at 224 px | 1 | 95.60 | 0.0531 | not measured | n/a |
| ViT-Ti/16 with resolution exit, one weight set | 192 then 224 px | 3 | 95.62 (95.51 to 95.71) | 0.0530 | 8.98 (8.95 to 9.00) | Yes on the server. 95.48 on the board for seed 0 |
| ViT-Ti/16 with resolution exit, one weight set | 176 then 224 px | 3 | 95.58 (95.41 to 95.67) | 0.0477 | 7.71 (7.69 to 7.73) | No |
| ViT-Ti/16 with resolution exit, one weight set | 160, 192, then 224 px | 3 | 95.56 (95.27 to 95.70) | 0.0439 | not measured | No |
| ViT-Ti/16 with resolution exit, one weight set | 160 then 224 px | 3 | 95.51 (95.25 to 95.67) | 0.0427 | not measured | No |
| Control without weight sharing | Expert feed-forward blocks, 12 experts for 12 blocks, started from the trained ViT-Ti/224 | 1 | 95.49 | 0.0738 | not measured | No |
| Control without weight sharing | Same, with exits after 6, 8, 10 and 12 blocks | 1 | 94.97 | 0.0738 | not measured | No |
| Expert feed-forward loop over depth | 6 experts, 12 attention blocks | 1 | 91.79 | 0.0726 | not measured | No |
| Expert feed-forward loop over depth | 4 experts, 12 attention blocks | 1 | 71.48 | 0.0722 | not measured | No |
| Recurrent loop over depth | 4 shared feed-forward blocks, 10 attention blocks, 40 epochs | 1 | 95.14 | 0.0714 | not measured | No |
| Recurrent loop over depth | 4 shared feed-forward blocks, 10 attention blocks | 1 | 94.79 | 0.0714 | not measured | No |
| Recurrent loop over depth | 4 shared feed-forward blocks, 1 shared attention block | 1 | 91.52 | 0.0714 | not measured | No |
| Block loop over depth | 3,3,2,3: 3 first, 3 middle twice, 3 last blocks, 40 epochs | 1 | 95.06 | 0.0714 | not measured | No |
| Block loop over depth | 3,3,2,3: 3 first, 3 middle twice, 3 last blocks | 1 | 94.68 | 0.0714 | not measured | No |
| Block loop over depth | 2,4,2,2: 2 first, 4 middle twice, 2 last blocks | 1 | 94.29 | 0.0714 | not measured | No |
| Block loop over depth | 3,3,2,3 with exit, two passes | 2 | 94.46 (94.44 to 94.48) | 0.0714 | 10.91 (10.83 to 11.00) | No |
| Block loop over depth | 3,3,2,3 with exit, one pass (seed 0) | 1 | 94.87 | 0.0539 | 8.58 (8.56 to 8.60) | No |
| Block loop over depth | 2,4,2,2 with exit, two passes | 1 | 94.44 | 0.0714 | not measured | No |
| FastViT-T8 multi-resolution, one weight set | 160 px only | 3 | 94.62 (94.48 to 94.84) | 0.0152 | 8.17 (8.15 to 8.21) | No |
| FastViT-T8 multi-resolution, one weight set | 192 px only | 3 | 95.52 (95.46 to 95.65) | 0.0219 | 10.32 (10.29 to 10.35) | No |
| FastViT-T8 multi-resolution, one weight set | 224 px only | 3 | 95.84 (95.76 to 95.95) | 0.0298 | 13.25 (13.12 to 13.37) | Yes |
| FastViT-T8 multi-resolution, one weight set | **160 then 224 px (main model)** | 3 | 95.75 (95.60 to 95.86) | 0.0186 | 9.85 (9.82 to 9.89) | Yes |
| FastViT-T8 multi-resolution, one weight set | 192 then 224 px | 3 | 95.64 (95.46 to 95.76) | 0.0226 | not measured | No |
| FastViT-T8 multi-resolution, one weight set | 160, 192, then 224 px | 3 | 95.74 (95.63 to 95.86) | 0.0196 | not measured | Yes |

## Repository layout

| Path | Content |
|---|---|
| `src/` | Training, evaluation, models, MAC counting, ONNX export, latency script and tests. See `src/README.md`. |
| `jetson/` | Board scripts for TensorRT engines, accuracy, latency and energy. See `jetson/README.md` and `jetson/CHECKLIST.md`. |
| `docs/RUNS.md` | Every training run with its `src/train.py` arguments. |
| `results/README.md` | Folders, file types and columns of the result files. |
| `results/board/` | Board measurements: one table over sessions, one table per session, and the plot. |
| `results/summary/` | Tables over seeds. |
| `results/multires/` | Main model (multi-resolution FastViT-T8) and FastViT-T8 at 160 and 192 px. |
| `results/single_models/` | Single timm models and token merging. |
| `results/vit_tiny_resolution_exit/` | ViT-Ti/16 trained at several resolutions with one weight set (resolution exit), its 20-epoch baselines and one cascade. |
| `results/shared_loops/` | Weight-shared loops. |
| `results/depth_exits/` | Depth exits, width loop, ViT-Ti/16 at 176 and 192 px, and two-model cascades. |
| `results/early/` | Two early sweeps of a looped model: `loop_sweep` and `loop_depth_experts`. |
| `results/onnx/` | Metadata of 19 ONNX exports, 6 ONNX files and their check files. |
| `results/checkpoints/` | The ViT-B/16 teacher (Git LFS) and four trained checkpoints. See `results/checkpoints/README.md`. |
| `results/int8/` | INT8 Q/DQ metadata and validation and test results. |

Files in `src/`:

| File | Content |
|---|---|
| `model_multires.py` | Main model: one timm network at several input resolutions (`--mode timm-mr`). |
| `train.py` | One training script for all models. `--mode` selects the model family. |
| `evaluate.py` | Validation and test accuracy, exit thresholds chosen on validation, MACs per threshold. |
| `model_merge_and_timm.py` | Token merging and single timm models (`--mode merge`, `--mode timm-single`). |
| `model_resolution_loop.py` | ViT-Ti/16 at two or three resolutions (`--mode mrloop`). |
| `model_shared_loops.py` | Weight-shared loops (`--mode recloop`, `--mode blockloop`). |
| `model_moe_loop.py`, `model_depth_exit.py`, `model_two_pass.py` | Other model families that were tested: shared expert feed-forward blocks, depth exits, a two-pass model with token selection. |
| `macs.py` | MAC formulas for every model family. |
| `export_onnx.py`, `bench_latency.py` | Fixed-shape ONNX export and batch-1 latency in PyTorch. |
| `cascade.py` | Cascade of two separately trained models from saved logits. |
| `leaderboard_multires.py`, `leaderboard_single_models.py`, `leaderboard_shared_loops.py` | Each rebuilds the `leaderboard.csv` of its results folder. |

Run names. A run name is model, variant and seed, for example `fastvit_t8_multires_seed0`. In block-loop names the four numbers are first blocks, middle blocks, times the middle blocks are applied, and last blocks. An ONNX file name is run name, mode and resolution, for example `fastvit_t8_multires_seed0_timm-mr_r160.onnx`.

## Setup and tests

The tests were run with Python 3.10. They use a CPU and random weights. They need no dataset and no download.

```bash
pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=-1
cd src
for t in tests/test_*.py; do python -B "$t"; done
cd ../jetson
python -m unittest discover -s tests -v
```

Each file in `src/tests` prints `0 failed`. The run takes about 7 minutes on a CPU and writes about 2.3 GB to `src/tests/_*`, which git ignores.

The jetson tests run 62 tests. Four of them do not pass because 13 ONNX files are not included: `test_single_model_exports_static_and_named`, `test_real_export_jsons_load`, `test_stems_have_onnx_and_json` and `test_models_and_stems`. Four more tests are skipped when the dataset, onnxruntime or an ONNX file is missing.

## Data and teacher checkpoint

The dataset is not in this repository. The teacher checkpoint and four trained checkpoints are in `results/checkpoints/`.

**Dataset.** The images and the split come from the public `timm/resisc45` dataset on the Hugging Face Hub. The data folder holds the images and three list files:

```
<data folder>/lists/train.txt
<data folder>/lists/val.txt
<data folder>/lists/test.txt
<data folder>/test/airplane/airplane_001.jpg
```

Each list has one line per image: the path relative to the data folder, a tab, and the class number. Example line:

```
test/airplane/airplane_001.jpg	0
```

The test list is included as `jetson/lists/test.txt`. Its SHA-256 is `f2a572c56733164e2ec2f6c6137b97c717694e9239212dbaa506f81c8b4395d7`, as recorded in `jetson/lists/lists.json`. The training and validation lists are not included, and no script that builds the lists is included.

The scripts read the data folder from `--data-root`. Without this option they use the environment variable `LPCV_DATA`, and then `data/resisc45` relative to the working folder.

**Teacher.** The teacher is a timm `vit_base_patch16_224` with 45 classes, fine-tuned on the training split. Its test accuracy is 96.71% (6,093 of 6,300). The file is `results/checkpoints/teacher_vit_b16.pt`. It is stored with Git LFS: run `git lfs install` once before `git clone`, or `git lfs pull` in an existing clone. `train.py` loads a state dict or a file with the state dict under the key `model`. The script that fine-tuned the teacher is not included, so training cannot be repeated from this repository alone.

**Start checkpoints.** The ViT runs need start checkpoints (`--init`): a ViT-S/16 and a ViT-Ti/16 that were fine-tuned on the training split without distillation. These checkpoints and the script that made them are not included. `docs/RUNS.md` names the start checkpoint of each run. The main model starts from timm pretrained weights (`--timm-pretrained`) and does not need them.

## Train and evaluate the main model

```bash
DATA=/path/to/resisc45            # data folder, see above
TEACHER=../results/checkpoints/teacher_vit_b16.pt   # fine-tuned ViT-B/16 (Git LFS)
OUT=/path/to/output
cd src
```

Step 1. Train and evaluate the plain FastViT-T8 at 224 px. Its validation top-1 is the target of the threshold rule.

```bash
python train.py --mode timm-single --arch fastvit_t8 --timm-pretrained --lr 2e-4 --epochs 10 \
    --seed 0 --teacher $TEACHER --data-root $DATA --out $OUT/fastvit_t8_r224_lr2e4_seed0
python evaluate.py --ckpt $OUT/fastvit_t8_r224_lr2e4_seed0/best.pt --data-root $DATA \
    --out $OUT/fastvit_t8_r224_lr2e4_seed0/eval --tag fastvit_t8_r224_lr2e4_seed0
```

The recorded validation top-1 of this model is 96.2222 for seed 0, 96.1429 for seed 1 and 96.3333 for seed 2.

Step 2. Train the main model.

```bash
python train.py --mode timm-mr --arch fastvit_t8 --timm-pretrained --lr 2e-4 --epochs 10 \
    --mr-res 160 192 --mr-self-kd --seed 0 --teacher $TEACHER --data-root $DATA \
    --out $OUT/fastvit_t8_multires_seed0
```

Step 3. Evaluate it. `--val-match` is the validation top-1 from step 1, with four decimals.

```bash
python evaluate.py --ckpt $OUT/fastvit_t8_multires_seed0/best.pt --data-root $DATA \
    --out $OUT/fastvit_t8_multires_seed0/eval --tag fastvit_t8_multires_seed0 --val-match 96.2222
```

The results are in `fastvit_t8_multires_seed0_chosen.csv` and `fastvit_t8_multires_seed0_eval.json` in the `--out` folder. The row with the note `val-match` and the loop `160/224` holds the threshold and the test accuracy. The recorded values for seed 0 are threshold 0.71 and test top-1 95.86. This command was not run again for this repository.

`--timm-pretrained` downloads the pretrained weights on first use.

Recipe: AdamW, batch 64, 1 warm-up epoch, cosine schedule, label smoothing 0.1, distillation from the ViT-B/16 teacher (temperature 2, weight 1). Input preprocessing for every model: (pixel/255 - 0.5)/0.5.

`src/README.md` has the commands for the other model families. `docs/RUNS.md` has the arguments of every recorded run.

## Export and board measurement

Export the main model at 160 and 224 px. Pass `--out-dir`, because the default writes into `results/onnx` next to the recorded files.

```bash
python export_onnx.py --ckpt $OUT/fastvit_t8_multires_seed0/best.pt --res 160 --out-dir $OUT/onnx
python export_onnx.py --ckpt $OUT/fastvit_t8_multires_seed0/best.pt --res 224 --out-dir $OUT/onnx
```

`results/onnx` holds the metadata of 19 exports and 6 ONNX files: the main model at 160, 192 and 224 px, the plain FastViT-T8 at 224 px, and the 40-epoch recurrent loop and block loop at full depth. The other 13 ONNX files of the board sessions, which include the ViT-B/16 baseline, are not included because of their size.

The board steps are in `jetson/README.md` and `jetson/CHECKLIST.md`.

## Result files

`results/README.md` describes the folders and the columns of the result tables.

The names in this file map to the labels in `results/board/board_efficiency.csv` as follows. The `run_id` in the CSV files starts with the prefix in the last column. The CSV labels of the two-resolution rows end with the threshold, for example `FastViT-T8 MR 160/224, threshold 0.71`.

| Name in this file | Label in the CSV | `run_id` prefix |
|---|---|---|
| ViT-B/16, 224 px (baseline) | ViT-B/16 (baseline) | `vit_base_teacher` |
| ViT-S/16, 224 px | ViT-S/224 | `vit_small_r224` |
| ViT-Ti/16, 224 px | ViT-Ti/224 | `vit_tiny_r224` |
| FastViT-T8, 224 px | FastViT-T8/224 | `fastvit_t8_r224` |
| Main model at 160 px only | FastViT-T8 MR 160 | `fastvit_t8_multires_r160` |
| Main model at 192 px only | FastViT-T8 MR 192 | `fastvit_t8_multires_r192` |
| Main model at 224 px only | FastViT-T8 MR 224 | `fastvit_t8_multires_r224` |
| Main model, 160 then 224 px | FastViT-T8 MR 160/224 | `fastvit_t8_multires_r160_r224` |
| ViT-Ti/16, 192 then 224 px | ViT-Ti loop 192/224 | `vit_tiny_160_176_192_224_r192_r224` |
| ViT-Ti/16, 176 then 224 px | ViT-Ti loop 176/224 | `vit_tiny_160_176_192_224_r176_r224` |
| Block loop 3,3,2,3 with exit, one pass | block loop 3,3,2,3 exit head, one pass | `vit_tiny_block_loop_3_3_2_3_exit_pass1` |
| Block loop 3,3,2,3 with exit, two passes | block loop 3,3,2,3 exit head, two passes | `vit_tiny_block_loop_3_3_2_3_exit_pass2` |

The tables in `results/summary/` and `results/board/` were built by scripts that are not included. Three `leaderboard.csv` files can be rebuilt with `src/leaderboard_multires.py`, `src/leaderboard_single_models.py` and `src/leaderboard_shared_loops.py`. The rebuilt files hold the same rows in another order, because the scripts sort the run folders by name.

## Licences and sources

- The FastViT code and pretrained weights come from Apple's ml-fastvit repository. They are under Apple's own licence: https://github.com/apple/ml-fastvit/blob/main/LICENSE
- The timm library is used for model definitions and pretrained weights: https://github.com/huggingface/pytorch-image-models
- The dataset is NWPU-RESISC45. It is not included.
- This repository has no licence file.

AI coding assistants were used to write and test this code.
