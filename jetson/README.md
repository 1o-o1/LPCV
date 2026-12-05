# Jetson scripts: energy, latency and accuracy on the board

## What this folder measures

The scripts build one TensorRT FP16 engine per ONNX file and measure three things on a Jetson Orin Nano:

- net energy per inference
- latency per inference (P50 and P99)
- top-1 accuracy on the test list

They ran on the board image used in the course, with TensorRT 10.11 and `LPCV_POWER_MODE=15W`. The results are in `results/board/` at the repository root.

What a run needs:

- The energy measurement uses two helper files that the course supplied on the board (`power_window.py` and `lab1_trt.py`). They are not public and not in this repository. `LAB1_HELPER_DIR` points to their folder. The default is `/course-data/lab1`.
- The ONNX files and their JSON files from `src/export_onnx.py`. `results/onnx` holds the metadata of 17 exports and 4 ONNX files: the main model at 160, 192 and 224 px and the plain FastViT-T8 at 224 px. The other 13 ONNX files, which include the ViT-B/16 baseline, are not included because of their size.
- The RESISC45 test images. The list `lists/test.txt` is included. The images are not.

An outside reader cannot repeat the energy numbers without these files. The scripts are published as a record of the protocol.

## Terms

| Term | Meaning |
|---|---|
| GR3D_FREQ | The GPU load in percent in the board telemetry. A run starts only when it reads 0%. |
| fixed mode | Every inference takes the same path. The input is one fixed random tensor. |
| stream mode | The inputs are preprocessed test images. An image exits after an engine when its highest class probability is at least the threshold. |
| chain | A list of engines that run in order. In the two-resolution exit chain the chain has two engines of the same model. |
| run_id | The name of one run in the result files: `<name>_fixed-d<k>_<run_type>` or `<name>_stream-t<threshold>_<run_type>`. |
| run_type | `final` for a normal run, `drift` for a repeat, `smoke` for a quick run. |
| smoke run | A run with `--quick`: short windows and few inferences. Its data are never final. |
| drift run | A repeat of the first run later in the session. It shows whether the board state changed. |

## Session scripts

`run_session.sh` and `run_session_extra.sh` run one measurement session. `CHECKLIST.md` lists the steps around them: files to copy, run order, expected output, failure signs and files to copy back.

```bash
./run_session.sh --quick          # short pass over every step, 90 images
./run_session.sh                  # the session
./run_session_extra.sh --quick
./run_session_extra.sh            # after run_session.sh, because it uses the baseline (teacher) engine from that script
```

Each run is a new `python3` process. Before each benchmark and accuracy run the script waits until 60 s have passed since the previous run. It then waits up to 120 s for GR3D_FREQ to read 0%. A stopped session continues with the same command. Finished runs, built engines and finished accuracy runs are skipped.

| Script | Step | Content |
|---|---|---|
| `run_session.sh` | 1 | Builds 12 engines (3 with `--quick`). |
| `run_session.sh` | 2 | Fixed mode: 11 single engines. |
| `run_session.sh` | 3 | Two-resolution exit chain on ViT-Ti/16: accuracy and stream run for 192 then 224 px at threshold 0.39, and for 176 then 224 px at threshold 0.58. |
| `run_session.sh` | 4 | Accuracy of ViT-Ti/16 and FastViT-T8 at 224 px on the full list. |
| `run_session.sh` | 5 | Drift run of the ViT-B/16 baseline. |
| `run_session_extra.sh` | 1 | Builds 5 engines: the main model at 160, 192 and 224 px, and the block loop with one and two passes. |
| `run_session_extra.sh` | 2 | Fixed mode: these 5 engines. |
| `run_session_extra.sh` | 3 | Main model, 160 then 224 px at threshold 0.77: accuracy and stream run. |
| `run_session_extra.sh` | 4 | Accuracy of 6 single engines: the baseline, the main model at 160, 192 and 224 px, and the block loop with one and two passes. |

`run_session.sh` uses 12 ONNX files, and 1 of them is included. `run_session_extra.sh` uses 5 ONNX files plus the baseline file, and 3 of them are included.

Environment variables of both scripts:

| Variable | Meaning |
|---|---|
| `DATA` | Folder that holds `test/<class>/<file>.jpg`. Default: `data/resisc45`. |
| `RESULTS_DIR` | Output folder of a full session. Default: `results_chain`. Use a second folder for a repeat session. |
| `SKIP_EVAL=1` | Skips the accuracy runs. A repeat session needs only latency and energy. |
| `LPCV_POWER_MODE` | Must be `15W`. A full session stops if it is not. |
| `LAB1_HELPER_DIR` | Folder of the two course helper files. Default: `/course-data/lab1`. |

No included script produces the row at threshold 0.71 in `results/board/`. That row was measured with a variant of `run_session_extra.sh` in which `TH_A` is 0.71. No included script combines the sessions into the tables in `results/board/`.

## Commands that the session scripts call

`DATA` is the image folder. `LOW` and `HIGH` are the file names of the two engines without the extension. For the main model they are `fastvit_t8_multires_seed0_timm-mr_r160` and `fastvit_t8_multires_seed0_timm-mr_r224`.

Build one engine:

```bash
python3 build_engines.py --onnx-dir onnx --out-dir engines --only $LOW
```

Fixed mode, one engine:

```bash
python3 nohost.py bench_chain.py --mode fixed --depth 1 --name fastvit_t8_multires_r160 \
    --engines engines/$LOW.engine --out-dir results_chain
```

Accuracy of the two-resolution exit chain on the full list:

```bash
python3 eval_resloop.py --name fastvit_t8_multires_r160_r224 --threshold 0.77 \
    --engines engines/$LOW.engine engines/$HIGH.engine \
    --list lists/test.txt --root $DATA --onnx-dir onnx --out results_chain/eval
```

Stream run of the two-resolution exit chain:

```bash
python3 nohost.py bench_resloop.py --name fastvit_t8_multires_r160_r224 --threshold 0.77 \
    --low engines/$LOW.engine --high engines/$HIGH.engine \
    --list lists/test.txt --root $DATA --onnx-dir onnx --out-dir results_chain
```

Notes:

- `bench_resloop.py` runs the low-resolution engine first. The 224 engine of the same model runs when the highest class probability is below the threshold.
- Each engine gets its own input tensor. The resolution, mean and std come from the JSON file next to the ONNX file.
- Run the fixed rows of both engines first, with the same `--out-dir`. The stream run reads their `energy_mj` to compute `expected_energy_mj`.
- `eval_resloop.py` with one engine and `--threshold 1` gives the accuracy of a single engine.
- `nohost.py` runs the benchmark script with the host name replaced by "n/a". The host name of the board then stays out of the result files.
- Add `--quick` to a benchmark call for a smoke run: 3 s idle, 1 s warm-up, 100 timed inferences and 5 s busy. The output goes to `smoke_results_chain/`.
- Add `--run-type drift` to repeat a run in the same session.

## Optional mode: a chain of segment engines

`bench_chain.py` and `eval_chain.py` also run a chain of more than two engines. Each engine is one segment of a model, and an image can exit after each segment. The first segment takes the tensor `images`. Every segment returns `logits` and `tokens`. The next segment takes `tokens` as its only input. The options `--carry` and `--logits` set these tensor names.

No ONNX file for this mode is included, and no script in this repository exports segments. The commands are, with `E="engines/segment1.engine engines/segment2.engine engines/segment3.engine engines/segment4.engine"`:

```bash
# Fixed depth k: every inference runs the engines 1 to k
python3 bench_chain.py --mode fixed --depth 2 --name loop --engines $E
# Stream mode, after the fixed runs of every depth with the same --out-dir
python3 bench_chain.py --mode stream --threshold 0.8 --name loop --engines $E \
    --list lists/test.txt --root $DATA --preprocess augreg
# Accuracy at the same threshold, every list entry once
python3 eval_chain.py --name loop --threshold 0.8 --engines $E \
    --list lists/test.txt --root $DATA --preprocess augreg
```

`--preprocess` must be the preset of the checkpoint: `augreg` (mean and std 0.5) or `imagenet`.

## Output files

`build_engines.py` writes to `--out-dir`:

| File | Content |
|---|---|
| `<stem>.engine` | The FP16 engine. |
| `<stem>.layers.csv` | One row per layer: `layer_index`, `name`, `type`, `is_reformat`, `output_precision`, `outputs_json`. |
| `engines.csv` | One row per engine: SHA-256 of the ONNX file and the engine, engine size, input and output tensors, number of layers, and the number of layers per output precision (`layers_fp16`, `layers_fp32`, `layers_int8`, `layers_other`, `layers_unknown`). |

`bench_chain.py` and `bench_resloop.py` write to `--out-dir` (default `results_chain/`):

| File | Content |
|---|---|
| `efficiency_chain.csv` | One row per run. The columns are in the next table. |
| `latency_raw/<run_id>.csv` | One row per timed inference. Fixed mode: `inference`, `latency_ms`, `exit_depth`. Stream mode: `inference`, `path`, `label`, `pred`, `exit_depth`, `latency_ms`. |
| `energy_windows.csv` | Two rows per run: the idle window and the busy window, with samples, duration and mean power. |
| `power.log` | Written by the course power window class for both windows. |

Columns of `efficiency_chain.csv`:

| Column | Meaning |
|---|---|
| `run_id` | Name of the run. A second run with the same `run_id` is refused with exit code 3. |
| `mode`, `depth`, `threshold` | `fixed` or `stream`, the depth of a fixed run, the threshold of a stream run. |
| `n_engines`, `engines`, `engine_sha256` | Number, file names and SHA-256 of the engines, joined with `+` in chain order. |
| `lat_*_ms` | Latency per inference over the timed loop. Fixed mode times 1,000 inferences of one input. Stream mode times each selected image once. |
| `idle_mw`, `inference_mw`, `net_mw` | Mean power in the idle window, mean power in the busy window, and their difference. |
| `T_s`, `N` | Length of the busy window and number of inferences in it. |
| `energy_mj` | `net_mw` x `T_s` / `N`, the net energy per inference. |
| `n_images` | Stream mode: number of images in the timed pass. |
| `exit_fractions` | Stream mode: share of the images that exit after each engine in the timed pass. Each image counts once. |
| `sustained_exit_fractions` | Stream mode: the same share over the busy loop. The busy loop cycles the images, so its last cycle is partial. |
| `lat_by_depth` | Stream mode: count, mean, P50 and P99 of the latency per exit depth. |
| `correct` | Stream mode: number of correct top-1 predictions in the timed pass. |
| `fixed_energies_mj` | Stream mode: energy of each path, from the fixed rows with the same engine files. A missing fixed row gives `null`. |
| `expected_energy_mj` | Stream mode: sum over the paths of exit fraction times path energy. It is empty when a needed fixed row is missing. |
| `power_mode`, `gr3d_before`, `idle_gr3d_nonzero` | Power mode, GR3D_FREQ before the idle window, and number of idle samples with GR3D_FREQ above 0%. |
| `temp_*_c` | CPU, GPU and junction temperature before and after the run. |
| `host`, `hostname` | "n/a" when the run goes through `nohost.py`. |
| `python`, `torch`, `tensorrt`, `cuda`, `gpu`, `device` | Software versions and device. |

The last console line of a stream run prints the measured and the expected energy next to each other.

`eval_resloop.py` writes to `--out` (default `results_chain/eval/`):

| File | Content |
|---|---|
| `<name>_t<threshold>.csv` | One row per image: `index`, `path`, `label`, `pred`, `exit_depth`, `max_softmax_first`, `max_softmax_final`. |
| `<name>_t<threshold>.json` | `n_images`, `correct`, `top1`, `exit_counts`, `exit_fractions`, `correct_by_depth`, and the SHA-256 of the list, the engines and the JSON files. |

Neither file is overwritten. `eval_chain.py` writes the same two files with one `max_softmax` column.

The session scripts also write `steps.tsv` in the output folder (one line per run) and one log file per session in `logs/`.

## Files

| File | Content |
|---|---|
| `CHECKLIST.md` | Steps of one board session. |
| `run_session.sh` | One measurement session: engine build, fixed-mode runs, two-resolution exit chain, accuracy, drift run. |
| `run_session_extra.sh` | Extra session for the main model and the block loop. Same protocol, output folders, resume and `--quick` behaviour. |
| `run_session_int8.sh` | Session with the FP16 engine and the Q/DQ INT8 engines of each model back to back, a drift run and the accuracy of every engine. Same protocol. |
| `run_session_vit_tiny_176_224.sh` | Session for ViT-Ti/16 trained at 176 and 224 px with extended distillation: 176 and 224 px engines per seed and the 176 then 224 px chain. Same protocol. |
| `run_session_looped_vit.sh` | Session for the looped ViT (block loop 3,3,2,3) with extended distillation, seed 0: the same weights as 176 and 224 px engines and the 176 then 224 px chain at threshold `LOOP_TH`. Same protocol. |
| `run_session_expert_depth.sh` | Session for the expert loops K=4 and K=6 and the depth-exit ViT-Ti/16 as a 6 then 12 block cascade. Same protocol. |
| `run_all_sessions_expert_depth_repair.sh` | Host side: after `run_all_sessions_expert_depth.sh`, reruns the depth-cascade runs that failed before `resloop.py` accepted two engines at the same resolution, in the same session folders. |
| `run_fill_accuracy.sh` | Board accuracy of engines that have energy rows but no board accuracy. |
| `run_all_sessions_int8.sh`, `run_all_sessions_vit_tiny_176_224.sh`, `run_all_sessions_looped_vit.sh`, `run_all_sessions_expert_depth.sh`, `run_all_sessions_mixed.sh` | Host side: start the container sessions of the scripts above one after another. |
| `session_state.py` | Helpers of the session scripts: builds `run_id` strings, tests whether a run is already measured, reads the last GR3D_FREQ value. No GPU work. |
| `nohost.py` | Runs `bench_chain.py` or `bench_resloop.py` with the host name replaced by "n/a". |
| `jcommon.py` | Statistics (P50 as median, nearest-rank P99), CSV output, GR3D_FREQ and temperature reads, image lists, preprocessing, exit fractions, expected energy. No TensorRT import. |
| `trt_chain.py` | `TrtEngine` (an engine with static inputs and outputs), `Chain` (engines in order) and `max_softmax` (the exit decision). TensorRT is imported only in `TrtEngine.__init__`. |
| `build_engines.py` | One engine per ONNX file (FP16, or INT8 and FP16 for a Q/DQ file), with size, hashes and per-layer precision. |
| `bench_chain.py` | Latency and energy of one engine or a chain, in fixed or stream mode. One run per process. |
| `eval_chain.py` | Top-1 and exit depth per image at one threshold, for a chain or one engine. |
| `resloop.py` | The two-resolution exit chain over two engines of one model (`ResLoop`), with preprocessing read from the export JSON. It also accepts two engines at the same resolution when the first one has fewer blocks (depth cascade). No TensorRT import. |
| `bench_resloop.py` | Stream benchmark of the two-resolution exit chain. It calls `bench_chain.main`, so protocol, CSV columns and refusal rules are those of `bench_chain.py` stream mode. |
| `eval_resloop.py` | Top-1 and exit counts of the two-resolution exit chain, or of one engine, on an image list at one threshold. |
| `make_lists.py` | Copies the RESISC45 test list for the board and writes a quick list with 2 images per class. The copy is compared with the SHA-256 in `split.json`. The SHA-256 of both output files is written to `lists.json`. `split.json` comes from the script that built the lists and is not included, so this script cannot be run from the repository alone. |
| `lists/` | `test.txt` (6,300 entries), `test_quick.txt` (90 entries) and `lists.json` (counts and SHA-256). |
| `server/export_board_onnx.sh` | Exports the FastViT-T8 and ViT-B/16 teacher ONNX files on the training machine and compares them with PyTorch on validation images. |
| `server/probe.sh` | Lists the runs, the teacher checkpoint, the list hashes and the package versions on the training machine. |
| `server/queue_seed_runs.sh` | Starts the seed runs of 2026-12-04 on the training machine (`reseed.py`, `train.py`), each followed by `evaluate.py` on the test split. Its log is `results/seed_runs_2026-12-04/queue_seed_runs.log`. |
| `server/looped_vit_exit_tests.py` | Exit tests of the looped ViT with extended distillation, seeds 0 to 2, without retraining: one or two passes at 176 and 224 px, and three cascades (depth exit, resolution exit, both) with the threshold that keeps the validation top-1 of the full model. |
| `server/looped_vit_resolution_exit.py` | The same model with the resolution exit only, at the threshold rule of the ViT-Ti/16 176 then 224 px chain (cheapest threshold with validation top-1 >= 96.5). |
| `server/eval_looped_vit_at_176.sh` | Evaluates the looped ViT with extended distillation, trained at 224 px, at 176 px input. |
| `server/int8_vit_base_test.sh` | INT8 Q/DQ simulation of ViT-B/16 on the test split: the teacher, and the baselines with seeds 0 and 1 after their ONNX export. |
| `tests/test_jetson_cpu.py` | CPU tests of the chain scripts with a fake engine. |
| `tests/test_session_cpu.py` | CPU tests of the two-resolution exit chain scripts and of the session script text, with a fake engine. |
| `tests/test_int8_cpu.py` | CPU tests of the Q/DQ path of `build_engines.py` and of `run_session_int8.sh`, with a fake TensorRT module. |
| `tests/test_session_independent.py` | Second test set for the session scripts. Some tests run the real ONNX files with onnxruntime and are skipped when the files or the data are missing. |

The scripts in `server/` are for the training machine. They need checkpoints that are not included. They were not run in the form that is in this repository: they were run with the working names of the runs and with paths of the training machine.

## Tests

The tests use a CPU and a fake engine. They need no TensorRT and no GPU.

```bash
export CUDA_VISIBLE_DEVICES=-1
cd jetson
python -m unittest discover -s tests -v
```

The run has 53 tests. Three of them do not pass because 13 ONNX files are not included:

- `test_single_model_exports_static_and_named` in `tests/test_session_independent.py`
- `test_real_export_jsons_load` in `tests/test_session_cpu.py`
- `test_stems_have_onnx_and_json` in `tests/test_session_cpu.py`

Four more tests are skipped when the dataset, onnxruntime or an ONNX file is missing.

## How the measurement differs from a single-engine benchmark

The course protocol measures one engine with one fixed input. These scripts keep that protocol and add the points below.

1. **Power measurement.** The power window class is imported unchanged from the helper folder. The scripts refuse any other copy. The engine runner of the course helper is not used, because it accepts only one 1x3x224x224 input and one 1x10 output.
2. **Engine wrapper.** `TrtEngine` accepts any number of static inputs and outputs of any data type. It runs on the current CUDA stream of PyTorch. Output buffers are allocated once and reused, so the next call of the same engine overwrites the returned tensors. A chain refuses the same engine object twice.
3. **Engine build.** `build_engines.py` uses an explicit-batch network, a 1 GiB workspace, detailed profiling and the FP16 flag. It checks that every input and output has a static shape. The per-layer precision is classified by the course helper `lab1_trt.py`. An ONNX file with Q/DQ layers (stem with `_qdq_`, or `--qdq`) is built with the INT8 and FP16 flags and gets a `<stem>.precision.json` report. All other engines are FP16.
4. **Fixed mode has no softmax.** Fixed mode never computes the exit decision. Its energy therefore excludes the host wait that stream mode pays at each exit check. This is one expected source of a difference between `energy_mj` and `expected_energy_mj`.
5. **Stream mode uses real images.** Stream mode times each selected image once. The default is 1,000 images, a seeded random sample of the list in list order. All selected images are preprocessed once and held on the GPU before the idle window (1,000 x 3 x 224 x 224 FP32, about 602 MB of the shared memory). The two-resolution loop also holds the low-resolution tensor of each image. The busy loop cycles through the images in order.
6. **Exit rule.** An image exits after engine k when its highest class probability is at least the threshold. The last engine always exits.
7. **Host waits.** In fixed mode the engines are queued on the CUDA stream with no host wait between them. In stream mode `trt_chain.max_softmax` copies one scalar to the host after each engine except the last. This copy waits until the engines so far have finished. The benchmark also calls `torch.cuda.synchronize()` before and after each timed inference.
8. **Output file.** The results go to `efficiency_chain.csv` with the columns listed above.
