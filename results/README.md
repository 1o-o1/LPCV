# Result files

This folder holds the recorded results. Some tests read files in this folder.

## Terms

| Term | Meaning |
|---|---|
| run | One training run. The run name is model, variant and seed, for example `fastvit_t8_multires_seed0`. `docs/RUNS.md` lists the training arguments of each run. |
| val, test | The validation split and the test split. Each has 6,300 images. |
| top-1 | Accuracy in percent. |
| rel_macs | MACs for one image divided by the MACs of ViT-B/16 at 224 px (17,563,094,784). For a model with an exit it is the mean over the images of the split. |
| threshold | An image stops at a pass when its highest class probability is at least the threshold. Threshold 0.0 means that every image stops at the first pass. Threshold 1.01 means that no image stops early. |
| chain | The resolutions of the passes in order, for example `160/224` or `160->224`. |
| target | A validation top-1 that a threshold must reach. The chosen threshold is the one with the lowest validation MACs among the thresholds that reach the target. |

## Folders

| Folder | Content |
|---|---|
| `board/` | Measurements on the Jetson Orin Nano. |
| `summary/` | Tables over seeds. |
| `multires/` | Main model (`--mode timm-mr`) and FastViT-T8 trained at 160 and at 192 px. |
| `single_models/` | Single timm models (`--mode timm-single`) and token merging (`--mode merge`). |
| `resolution_loop/` | Resolution loop on ViT-Ti/16 (`--mode mrloop`), two 20-epoch ViT-Ti/16 runs and one cascade of them. |
| `shared_loops/` | Weight-shared loops (`--mode recloop`, `--mode blockloop`). |
| `depth_exits/` | Depth exits (`--mode depth`), width loop (`--mode wloop`), ViT-Ti/16 at 176 and 192 px, and cascades of two separate models. |
| `early/` | Two sweeps of a looped ViT-B/16. The code that trained these models is not in this repository. |
| `onnx/` | Metadata of 19 ONNX exports, 6 ONNX files and their check files. |
| `checkpoints/` | The ViT-B/16 teacher (Git LFS) and four trained checkpoints. See `checkpoints/README.md`. |
| `int8/` | INT8 Q/DQ metadata and validation and test results. See the section "Added on 2026-12-04". |

## Files in a run folder

A run folder has the name of the run. It holds up to four files:

| File | Content |
|---|---|
| `history.json` | Written by `src/train.py`. Steps per epoch, and per epoch the training loss, the validation top-1 and the time. |
| `<tag>_eval.json` | Written by `src/evaluate.py`. Training arguments, checkpoint epoch, MACs, validation and test accuracy per pass, and the chosen rows. |
| `<tag>_chosen.csv` | Written by `src/evaluate.py`. One row per target, and per chain for a model with an exit: threshold, validation and test top-1 and mean relative MACs. |
| `select_table.json` | Only in one `recloop` run folder. The result of the search of `--rec-init select`: the block that each shared group was copied from. |

The tag is the run name. Four kinds of folders differ:

- A `cascade_<a>_to_<b>` folder holds the evaluation of two separate models. Model `a` runs first. Model `b` runs when the result of `a` is below the threshold. `src/cascade.py` wrote these files from the saved logits of the two runs.
- `multires/fastvit_t8_multires_seed0` has two evaluation folders, `eval_a` and `eval_b`. They differ in the target of `--val-match`. Target a is the validation top-1 of the plain FastViT-T8 at 224 px with the same seed. Target b is the validation top-1 of ViT-Ti/16 at 224 px with the same seed. The tags end with `_a` and `_b`.
- `multires/fastvit_t8_r160_seed0` and `multires/fastvit_t8_r192_seed0` hold their evaluation files in a subfolder `eval`.
- A tag that ends with `_bnrecal` is an evaluation with `--bn-recal`. In that evaluation the BatchNorm statistics were estimated again for each resolution.

Four results folders hold a `params.json`. It gives the number of parameters of runs in that folder.

Except for the five files in `checkpoints/`, the checkpoints are not included. The logits and the per-threshold sweep files are not included.

## leaderboard.csv

The folders `multires/`, `single_models/`, `resolution_loop/`, `shared_loops/` and `depth_exits/` each have one `leaderboard.csv`. A run can have several rows: one for each pass alone and one for each chosen threshold. The note column says which.

| Column | Meaning |
|---|---|
| `run`, `seed` | Run name and seed. |
| `params` | Number of parameters. For a cascade it is the sum of both models. |
| `val_top1`, `test_top1` | Validation and test top-1 of the row. |
| `test_correct`, `test_total` | Correct test images and number of test images. |
| `rel_macs` | Relative MACs on the test split. |
| `threshold` | Exit threshold of the row. Empty for a single pass. |
| `exit_fraction`, `exit_fraction_before_224` | Share of the test images that stop before the last pass. |
| `exit_fractions` | Only in `shared_loops/`. Share of the test images that stop at each output. |
| `res_or_chain`, `bn_mode`, `target` | Only in `multires/`. Resolution or chain, `shared` or `recalibrated` BatchNorm statistics, and the validation target with its name (a or b). |
| `lr` | Peak learning rate. |
| `note` | What the row is, in the words of the evaluation script. |

Columns that only `shared_loops/leaderboard.csv` has:

| Column | Meaning |
|---|---|
| `E`, `A` | `recloop`: number of shared feed-forward parts and attention parts. |
| `init` | How the shared weights were started. |
| `feat_loss`, `step_norm`, `lora_rank` | Weight of the feature term, own LayerNorm per step, rank of the LoRA per step. |
| `epochs` | Training epochs. |
| `init_val_top1` | Validation top-1 before the first training step. |
| `expected_latency_ms` | Empty. The latency file that fills it is not included. |

The row of `vit_tiny_recurrent_loop_experts10_attn1_seed0` has no evaluation. Its folder holds only `history.json`.

`src/leaderboard_multires.py`, `src/leaderboard_single_models.py` and `src/leaderboard_shared_loops.py` rebuild the tables of their folders. The tables of `resolution_loop/` and `depth_exits/` were built by scripts that are not included.

## summary/

| File | Content |
|---|---|
| `results_main.csv` | One row per model: mean validation and test top-1 over the seeds, lowest and highest test top-1, and relative MACs. |
| `multires_chains.csv` | Chosen thresholds of the main model for each chain, seed, BatchNorm mode and target. |
| `resolution_loop_chains.csv` | Chosen thresholds of the resolution loop for each chain and seed. `resolution_loop/resolution_loop_chains.csv` is the same file. |
| `seed_noise_multires.csv`, `seed_noise_resolution_loop.csv` | Test top-1 per seed, with mean and standard deviation. |

Columns of `results_main.csv`:

| Column | Meaning |
|---|---|
| `model` | Model label. `ViT-Ti/224` is ViT-Ti/16 at 224 px. `merge r=7` is token merging with 7 tokens per block. `loop 192/224` is the resolution loop with a 192 px pass and a 224 px pass. `MR` is the main model. `exit head` is a block loop with an exit. `20ep` and `40 ep` give the training epochs when they are not 10. |
| `params` | Number of parameters. |
| `seeds`, `seed_ids` | Number of seeds and their numbers. |
| `val_top1_mean`, `test_top1_mean`, `test_min`, `test_max` | Mean validation top-1, mean test top-1, and the lowest and highest test top-1 over the seeds. |
| `rel_macs`, `rel_macs_min`, `rel_macs_max` | Mean, lowest and highest relative MACs over the seeds. |
| `params_form` | `reparameterised` when the parameters are counted after the training branches are merged. |

Columns of `multires_chains.csv`:

| Column | Meaning |
|---|---|
| `chain`, `run`, `seed` | Chain, run name and seed. |
| `bn_mode` | `shared`: one set of BatchNorm statistics for all resolutions. `recalibrated`: statistics estimated again for each resolution. |
| `target_name`, `val_target` | Target a or b, as described above, and its value with four decimals. |
| `threshold` | Threshold chosen with the target of four decimals. |
| `val_top1`, `test_top1`, `test_correct`, `rel_macs` | Results at this threshold. |
| `exit_fraction_before_224` | Share of the test images that stop before the 224 px pass. |
| `test_exit_counts_per_pass` | Number of test images that stop at each pass. |
| `threshold_as_evaluated` | Threshold in the recorded evaluation files. Those evaluations used a target with more than four decimals. |
| `same_as_evaluated` | `true` when both thresholds are equal. |

`resolution_loop_chains.csv` has the same columns without `bn_mode`, `target_name`, `test_correct` and the last two columns.

Columns of the two `seed_noise` files: `test_s0`, `test_s1` and `test_s2` are the test top-1 of seeds 0, 1 and 2. `mean` and `sd` are their mean and standard deviation. The `diff` columns are the test top-1 minus the test top-1 of the first row with the same seed.

## board/

| File | Content |
|---|---|
| `board_sessions.csv` | One row per run and session. |
| `board_efficiency.csv` | One row per configuration, over its sessions. |
| `board_energy_vs_accuracy.png`, `.pdf` | Plot of energy against test top-1. |

The columns of `board_sessions.csv` come from `efficiency_chain.csv`, which `jetson/README.md` describes. `session` is the number of the session. `label` is the name of the configuration. `timestamp_utc` is the time of the run.

Columns of `board_efficiency.csv`:

| Column | Meaning |
|---|---|
| `label`, `run_id` | Name of the configuration and name of the run on the board. |
| `mode`, `threshold`, `run_type` | `fixed` or `stream`, the exit threshold of a stream run, and `final` or `drift`. A drift run repeats the first run at the end of the session. |
| `sessions`, `n_sessions` | The sessions that hold this run and their number. |
| `energy_mj_mean`, `energy_mj_min`, `energy_mj_max` | Net energy per inference in mJ: mean, lowest and highest session. |
| `energy_spread_pct` | (highest minus lowest) divided by the mean, in percent. |
| `lat_p50_ms_mean`, `lat_p99_ms_mean`, `lat_p99_ms_max` | Latency in ms: mean P50, mean P99 and highest P99 over the sessions. |
| `idle_mw_mean` | Mean idle power in mW. |
| `board_test_correct`, `board_test_n`, `board_test_top1` | Correct test images, number of test images and top-1 on the board. Empty when the accuracy was not measured on the board. |
| `board_exit_counts` | Stream runs: test images that stop at the first pass and at the second pass. |
| `server_test_correct` | Correct test images in PyTorch on the training machine. |
| `rel_macs` | Relative MACs. For a stream run it uses the exit counts on the board. |
| `engine_mib` | Size of the engine file in MiB. Two values joined with `+` for two engines. |
| `layers_fp16`, `layers_fp32` | Number of engine layers with FP16 and FP32 output. |
| `baseline_energy_ratio` | Energy of the baseline divided by the energy of the row. |

## early/

The two folders hold sweeps of a looped ViT-B/16. The code that trained these models is not in this repository, and no `--mode` of `src/train.py` builds them. Each run folder holds the `summary.json` of its training run. The `source` column of each `leaderboard.csv` names the files that the numbers came from. These files are not included.

The run names and the `config` column use four letters:

| Letter | Meaning |
|---|---|
| P | Number of first blocks. They are not shared. |
| K | Number of blocks in the loop. |
| R | Highest number of passes through the loop. With R = 1 the model is not looped. |
| C | Number of last blocks. They are not shared. |

The model has one exit after each pass. Exit r runs P + K x r + C blocks. A cell such as `92.270 / 92.889 / 93.063` gives one value per exit.

Other words in the `config` column:

- `middle-init copy` and `copy-init`: the loop blocks start as copies of blocks of the fine-tuned ViT-B/16.
- `keep-ratio 0.5`: the loop keeps this share of the patch tokens.
- `kv-reuse`: passes after the first reuse the attention keys and values of the first pass.
- `depth_experts`: an option of that code. This repository does not describe it.

The `thr_`, `test_top1_`, `test_rel_macs_cascade_` and `target_` columns belong to a validation target of 95.5 or 95.81. 95.5 is the accuracy target of the project. The evaluation scripts also use 95.81 as a default target. This repository does not record how that value was chosen. `not reached` means that no threshold reached the target on the validation split.

The three `ref` rows of `loop_sweep/leaderboard.csv` are ViT-B/16, ViT-S/16 and ViT-Ti/16 without a loop, fine-tuned for 10 epochs. `dense` in these rows means without a loop.

## onnx/

| File | Content |
|---|---|
| `<run>_<mode>_r<resolution>.json` | Written by `src/export_onnx.py`. Some names end with more options. Content: mode, architecture, resolution, parameters, MACs, preprocessing, source run and the result of the check against PyTorch. |
| `<run>_<mode>_r<resolution>.onnx` | The ONNX file. Included for the main model at 160, 192 and 224 px, for the plain FastViT-T8 at 224 px, and for the 40-epoch recurrent loop and block loop at full depth. |
| `<name>.onnx_check_val.txt` | A second check of an included ONNX file on 63 validation images, with the SHA-256 of the file. |

The other 13 ONNX files of the board sessions are not included because of their size.

## Added on 2026-12-04

Board sessions of 2026-12-04, INT8 results and the data of the summary table. The run names follow the scheme of `docs/RUNS.md`. "New recipe" means training with the options `--warmup-epochs 2 --crop-scale-min 0.35 --rot90 --mixup-alpha 0.4 --cutmix-prob 0.5 --grad-clip 1.0 --ema 0.999` of `src/train.py`. The new-recipe resolution loop (`--mode mrloop --mr-res 176`) also used `--ce-weight 0.1 --kd-weight 0.9`, 20 epochs and learning rate 2e-4. The new-recipe runs are not listed in `docs/RUNS.md`, and their training results are not included.

### board/sessions_2026-12-04/

One folder per session group. A `session_<n>` folder is one session, written by the board scripts in `jetson/`. Its files are `efficiency_chain.csv`, `energy_windows.csv`, `power.log`, `steps.tsv`, `latency_raw/` and, for the session that measured accuracy, `eval/`. `jetson/README.md` describes these files. `host_state.log` records the load of the board before and after each session. In `efficiency_chain.csv` the columns `host` and `hostname` hold the word `board`.

| Folder | Sessions | Configurations |
|---|---|---|
| `shared_and_moe_loops/` | 3 | ViT-B/16 baseline, ViT-Ti/16 at 224 px, recurrent loops (E=4 with A=1 and A=10, A=10 with 40 epochs), block loops 3,3,2,3 (20 and 40 epochs) and 2,4,2,2 (with and without exit), MoE loop K=12 A=12 and the same with exits after 8, 10 and 12 steps. `engines/engines.csv` lists the engines. |
| `resolution_loop_176_224/` | 3 | ViT-Ti/16 resolution loop, seed 0: the 176 and 224 px engines alone and the 176 then 224 px chain at thresholds 0.58 and 0.86, with the baseline and ViT-Ti/16 at 224 px. |
| `resolution_loop_176_224_new_recipe/` | 1 | ViT-Ti/16 resolution loop with the new recipe, seeds 0, 1 and 2: the 176 and 224 px engines alone and the 176 then 224 px chain (thresholds 0.51, 0.30 and 0.30), with the baseline and ViT-Ti/16 at 224 px. Script: `jetson/run_session_new_recipe.sh`. |
| `int8/` | 1 | FP16 and Q/DQ INT8 engines of the baseline, ViT-Ti/16 at 224 px and the resolution loop at 176 and 224 px. `_int8_chosen` is the variant chosen on validation, `_int8_ablation` is a second variant. `engines/<stem>.precision.json` is the precision report of each INT8 engine. Script: `jetson/run_session_int8.sh`. |

The scripts of the first two groups are not included. They follow the protocol of `jetson/run_session.sh`. The console transcripts of the container sessions, the smoke runs and one archive of the first group are not included.

### int8/

Written by `src/quantize_qdq.py`. Only the JSON files are included. The Q/DQ ONNX files, the calibration lists (`.calib.txt`) and the per-image predictions (`.val.csv`) are not included.

| Folder | Content |
|---|---|
| `validation/` | One `<stem>_qdq_<preset>_<calibration>.json` per variant: settings, Q/DQ coverage by count and by MACs, activation scales and FP32 and INT8 top-1 and macro-F1 on the 6,300 validation images. `<stem>.fp32val_<hash>.json` holds the cached FP32 predictions. Presets: `lin` (linear layers) and `linattn` (linear layers and the attention matrix products). Calibration: `mm` (minmax) and `p9999` (percentile 99.99). |
| `test/` | The same for ViT-Ti/16 at 224 px, seeds 0, 1 and 2, on the 6,300 test images (`_TEST` in the name). |

### summary/

| File | Content |
|---|---|
| `table_data.csv` | One row per configuration of the summary table: parameters, tokens, server test top-1 per seed, board top-1, latency and energy. `run` marks a value that was not yet measured, `nb` a configuration that was not built on the board. |
| `make_table.py` | Builds `results_table.tex` from `table_data.csv`. |
| `make_energy_accuracy_plot.py` | Plots test top-1 against board energy from `table_data.csv`. |
