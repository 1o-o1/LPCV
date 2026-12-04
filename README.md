# Low-power scene classification on RESISC45

Course project for CS 6301 (low-power computer vision). The task is 45-class aerial scene classification on NWPU-RESISC45 for a Jetson Orin Nano.

Status date: 3 December 2026.

Two targets from the proposal:

- at least 95.5% test top-1 on the fixed 6,300-image test split
- at most 50 mJ net energy per inference on the Jetson Orin Nano

## 1. Results

"Compute" is multiply-accumulate operations relative to ViT-B/16 at 224 px (17,563,094,784). Every exit threshold was chosen on the validation split only. The standard error of one test accuracy is about 0.26 points (6,300 images).

### 1.1 Measured on the board

One Jetson Orin Nano, 15 W mode, TensorRT FP16 engines, batch 1. Net energy is idle-subtracted. Each row is the mean over 3 or 5 separate sessions, with the range over sessions in brackets. Accuracy is top-1 on the 6,300 test images, computed on the board, for seed 0. Source: `results/board/board_efficiency.csv` (per session: `results/board/board_sessions.csv`). Plot: `results/board/F6_board_energy_vs_accuracy.png`.

| Model | Energy (mJ per inference) | P50 (ms) | P99 (ms) | Board test top-1 (%) | Compute |
|---|---|---|---|---|---|
| ViT-B/16, 224 px (baseline) | 104.16 (104.03 to 104.26) | 5.81 | 6.01 | 96.73 | 1.0000 |
| ViT-S/16, 224 px | 26.36 (26.13 to 26.50) | 2.81 | 3.05 | not run on board | 0.2618 |
| ViT-Ti/16, 224 px, distilled | 10.88 (10.84 to 10.91) | 1.70 | 1.93 | 95.60 | 0.0714 |
| ViT-Ti/16, 192 then 224 px, threshold 0.39 | 8.98 (8.95 to 9.00) | 1.92 | 3.55 | 95.48 | 0.0516 |
| ViT-Ti/16, 176 then 224 px, threshold 0.58 | 7.71 (7.69 to 7.73) | 1.56 | 3.58 | 95.44 | 0.0453 |
| FastViT-T8, 224 px, distilled | 13.35 (13.27 to 13.43) | 2.05 | 2.16 | 95.97 | 0.0298 |
| Main model at 160 px only | 8.17 (8.15 to 8.21) | 1.52 | 1.79 | 94.84 | 0.0152 |
| Main model at 192 px only | 10.32 (10.29 to 10.35) | 1.72 | 1.86 | 95.68 | 0.0219 |
| Main model at 224 px only | 13.25 (13.12 to 13.37) | 2.04 | 2.23 | 95.95 | 0.0298 |
| **Main model, 160 then 224 px, threshold 0.71** | **9.85 (9.82 to 9.89)** | 1.58 | 3.90 | **95.83** | 0.0179 |
| Main model, 160 then 224 px, threshold 0.77 | 10.16 (10.12 to 10.18) | 1.60 | 4.12 | 95.86 | 0.0186 |
| Block loop 3-3-3 with exit, one pass | 8.58 (8.56 to 8.60) | 1.51 | 1.65 | 94.87 | 0.0539 |
| Block loop 3-3-3 with exit, two passes | 10.91 (10.83 to 11.00) | 1.72 | 1.88 | 94.41 | 0.0714 |

"Main model" is one FastViT-T8 weight set that runs at 160 px and, when the maximum softmax probability is below the threshold, again at 224 px.

Position against the two targets, for the configurations measured on the board:

- Every small model is below 50 mJ.
- The main model at threshold 0.71 has the lowest energy among the configurations that are at or above 95.5% on the board.
- The two ViT-Ti two-resolution configurations are below 95.5% on the board (6,015 and 6,013 correct of 6,300).
- Compute does not order the models by energy. FastViT-T8 at 224 px has 2.4 times less compute than ViT-Ti/16 at 224 px and uses more energy (13.35 against 10.88 mJ).

### 1.2 Accuracy over three seeds (training server, PyTorch)

Source: `results/summary/results_main.csv`, `results/summary/mr_chains.csv`, `results/summary/seed_noise_mr.csv`.

| Model | Val top-1 (%) | Test top-1 (%), mean (range) | Compute |
|---|---|---|---|
| ViT-Ti/16, 224 px, distilled | 96.29 | 95.67 (95.52 to 95.86) | 0.0714 |
| ViT-Ti/16, 192 then 224 px | 96.29 | 95.62 (95.51 to 95.71) | 0.0530 |
| FastViT-T8, 224 px, distilled | 96.23 | 95.77 (95.41 to 95.97) | 0.0298 |
| **Main model, 160 then 224 px** | 96.23 | **95.75 (95.60 to 95.86)** | **0.0186** |
| Main model, 160, 192, then 224 px | 96.28 | 95.74 (95.63 to 95.86) | 0.0196 |
| Main model at 224 px only | 96.45 | 95.84 (95.76 to 95.95) | 0.0298 |

Main model per seed (160 then 224 px): threshold 0.71, test 95.86 (seed 0). Threshold 0.63, test 95.60 (seed 1). Threshold 0.84, test 95.78 (seed 2).

Threshold rule: the cheapest threshold whose number of correct validation images is at least that of the plain FastViT-T8 at 224 px trained with the same seed. `src/evaluate.py --val-match` compares rounded percentages instead of counts, which gives 0.77, 0.63 and 0.87 for the three seeds. `results/summary/mr_chains.csv` lists both values.

### 1.3 Weight-shared loops (the method named in the proposal)

All rows are ViT-Ti/16 at 224 px with distillation, seed 0 unless stated, compute 0.0714 for the full depth. Source: `results/shared_loops/leaderboard.csv`.

| Model | Unique parameters | Val top-1 (%) | Test top-1 (%) |
|---|---|---|---|
| ViT-Ti/16 without sharing (reference) | 5,533,101 | 96.29 | 95.67 |
| One shared attention block and 4 shared feed-forward blocks over 10 middle steps | 2,418,093 | 92.57 | 91.52 |
| 10 separate attention blocks and 4 shared feed-forward blocks | 3,755,565 | 95.06 | 94.79 |
| Block loop: 2 first blocks, 4 middle blocks applied twice, 2 last blocks | 3,758,253 | 95.65 | 94.29 |
| Block loop: 3 first blocks, 3 middle blocks applied twice, 3 last blocks | 4,201,965 | 95.86 | 94.68 |
| Same 3-3-3 loop with an exit after the first pass: one pass (compute 0.0539) | 4,201,965 | 95.73 | 94.87 |
| Same 3-3-3 loop with an exit: two passes | 4,201,965 | 95.67 | 94.44 |
| Same 3-3-3 loop with an exit, seed 1: one pass / two passes | 4,201,965 | 95.71 / 95.92 | 94.70 / 94.48 |
| 3-3-3 block loop, 40 epochs | 4,201,965 | 96.17 | 95.06 |
| 10 separate attention blocks and 4 shared feed-forward blocks, 40 epochs | 3,755,565 | 95.86 | 95.14 |

No weight-shared loop reaches 95.5% test top-1. Training for 40 epochs instead of 20 added about 0.35 points.

## 2. Proposal, problem, and what we did

Each point gives what the proposal said, what we found, and what we did.

**1. Accuracy target: at least 95.5% test top-1 for every final seed.**
Found: the main model gives 95.86, 95.60 and 95.78 on the three seeds (server). On the board, seed 0 gives 95.83. Seed 1 is 0.10 points above the target, which is less than the test standard error.
Did: three seeds with the same recipe and the threshold rule in section 1.2.

**2. Energy target: at most 50 mJ net per inference, in three separate sessions.**
Found: the main model uses 9.85 mJ (9.82 to 9.89 over three sessions). The ViT-B/16 baseline uses 104.16 mJ in the same runtime.
Did: both were measured as TensorRT FP16 engines on one board, with the baseline repeated at the end of each session.

**3. Method: a recurrent ViT-B that reuses one shared transformer module, with a few depth-specific feed-forward blocks if they help.**
Found: we built the loops on ViT-Ti, not ViT-B. This is a deviation from the proposal. Sharing lowered test accuracy by 0.5 to 4.2 points (table 1.3), and no shared model reached the target. The proposal named this risk ("sharing may harm accuracy"). On the board, the 3-3-3 block loop uses 8.58 mJ for one pass and 10.91 mJ for two passes, at 94.87% and 94.41%.
Did: we kept the loop results as a measured stage. We moved the main method to one weight set that runs at two input resolutions. The weights are still reused across passes. The reuse is over input resolution and not over depth.

**4. Adaptive exits: easy images stop early. Fixed depth is the fallback.**
Found: in the weight-shared loop the second pass did not raise test accuracy. Across resolutions the exit works: 82% to 93% of test images stop at 160 px, depending on the seed. On the board, the exit lowers energy from 13.25 mJ (224 px only) to 9.85 mJ at 0.12 points lower accuracy.
Did: the exit is a threshold on the maximum softmax probability of the 160 px pass. Fixed 224 px inference with the same weights is the fallback.

**5. Distillation only if sharing reduces accuracy, with a comparison with and without it.**
Found: every model in tables 1.2 and 1.3 was trained with distillation from the fine-tuned ViT-B/16.
Did: the comparison without distillation has not been run.

**6. Deployment: PyTorch FP16 on the board for the baseline and the method, same protocol.**
Found: the proposal's baseline table was measured in PyTorch. The measurements in table 1.1 use TensorRT FP16 for the baseline and for every other model.
Did: `results/board/board_efficiency.csv` records, per engine, the number of layers that run in FP16 and in FP32.

**7. Control: a dense ViT-B trained to the same extent with identical exits.**
Not run.

**8. Statistics: three seeds, and energy in several sessions.**
Found: three seeds exist for ViT-Ti/16, FastViT-T8 and the main model. Energy was measured in 3 or 5 sessions per configuration. The board accuracy is for seed 0 only.

### Known problems

- Compute (MACs) is not energy. See table 1.1.
- The block loops have a gap of 0.9 to 1.4 points between validation and test accuracy. Plain models have 0.25 to 0.5. The cause is not known.
- The P99 latency of a two-pass configuration is the latency of an image that takes both passes (3.6 to 4.1 ms). It is about twice the P50.
- The ONNX metadata files of the three main-model exports record `passed: false` for a check on random inputs (maximum logit difference 6.9e-3 at tolerance 1e-3). The `*_check_val.txt` files record the check on 63 real validation images: same arg-max on 63 of 63, maximum difference below 1e-4.
- `src/evaluate.py --val-match` compares rounded percentages (section 1.2).

## 3. Repository layout

| Folder | Content |
|---|---|
| `src/` | Training, evaluation, models, compute counting, ONNX export, latency script, tests. See `src/README.md`. |
| `jetson/` | Board scripts (TensorRT engines, accuracy, latency, energy) and `CHECKLIST.md`. |
| `results/` | Result tables per experiment, `results/board/` with the board measurements, `results/summary/` with the tables over seeds, and `results/onnx/` with four exported models and the metadata of all exports. |
| `docs/RUNS.md` | Every training run with its exact command-line arguments. |

Main files in `src/`:

| File | Content |
|---|---|
| `train.py` | One training script for all models. `--mode` selects the model family. |
| `evaluate.py` | Accuracy on validation and test, exit thresholds chosen on validation, compute per threshold. |
| `model_multires.py` | Main model: one timm network at several input resolutions (`--mode timm-mr`). |
| `model_shared_loops.py` | Weight-shared loops (`--mode recloop`, `--mode blockloop`). |
| `model_merge_and_timm.py` | Token merging and single timm models (`--mode merge`, `--mode timm-single`). |
| `model_resolution_loop.py` | ViT-Ti at two resolutions (`--mode mrloop`). |
| `model_moe_loop.py`, `model_depth_exit.py`, `model_two_pass.py` | Earlier variants: shared expert feed-forward blocks, depth exits, a two-pass model. |
| `macs.py` | Compute (MAC) formulas for every model family. |
| `export_onnx.py`, `bench_latency.py` | Fixed-shape ONNX export and batch-1 GPU latency. |

## 4. Setup and tests

```bash
pip install -r requirements.txt
cd src
python tests/test_multires.py
python tests/test_shared_loops.py
```

The tests run on a CPU with random weights and need no dataset. Each prints `0 failed` on success. Some tests in `jetson/tests/` need the large ONNX files that are not in this repository and fail without them.

## 5. Train and evaluate the main model

`$DATA` is the RESISC45 folder (fixed timm/resisc45 splits: 18,900 train, 6,300 validation, 6,300 test). `$TEACHER` is the fine-tuned ViT-B/16 checkpoint. Neither is in this repository.

```bash
cd src
python train.py --mode timm-mr --arch fastvit_t8 --timm-pretrained --lr 2e-4 --epochs 10 \
    --mr-res 160 192 --mr-self-kd --seed 0 --teacher $TEACHER --data-root $DATA --out $OUT/multires_s0
python evaluate.py --ckpt $OUT/multires_s0/best.pt --data-root $DATA --out $OUT/multires_s0/eval \
    --tag multires_s0 --val-match 96.2222
python export_onnx.py --ckpt $OUT/multires_s0/best.pt --res 160
```

Recipe: AdamW, batch 64, 1 warm-up epoch, cosine schedule, label smoothing 0.1, distillation from the ViT-B/16 teacher (temperature 2, weight 1). Input preprocessing for every model: (pixel/255 - 0.5)/0.5.

## 6. Jetson

Follow `jetson/CHECKLIST.md`. `results/onnx/` holds the three main-model files (160, 192 and 224 px) and the plain FastViT-T8 at 224 px. Eleven larger ONNX files, including the ViT-B/16 baseline, are not in this repository because of their size.

## 7. Open items

- Board accuracy for seeds 1 and 2 of the main model.
- Comparison without distillation, and the dense ViT-B control with exits.
- No licence file has been added yet.

AI coding assistants were used to write and test this code.
