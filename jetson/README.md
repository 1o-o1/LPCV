# Jetson scripts: multi-engine early-exit measurement

Run inside the course container on the measurement board (TensorRT 10.11, `LPCV_POWER_MODE=15W`). The first board session ran on 3 December 2026. This copy of the scripts is synchronised with the board version after the sessions end.

Notes for this repository:

- `tests/test_jetson_cpu.py` runs on a CPU with a fake engine and needs no model files.
- Three tests in `tests/test_tonight_cpu.py` and `tests/test_review_tonight.py` need all 12 ONNX files of the session. Only 4 are in `results/onnx/`, so these three tests fail here.
- The scripts in `server/` were written for the training server layout before the files in `src/` were renamed. They need the new module names (`train`, `model_two_pass`, `model_merge_and_timm`) before they run again.

| File | Content |
|---|---|
| `CHECKLIST.md` | Steps of one board session: files to copy, run order, expected output per step, failure signs, what to bring back. |
| `run_tonight.sh` | One measurement session on the board in priority order (engine build, fixed-depth runs, two-resolution loop, accuracy, drift). Each run is a fresh `python3` process. `--quick` is the smoke path. A stopped session resumes with the same command. |
| `run_tonight_extra.sh` | Extra measurements after `run_tonight.sh` for the multi-resolution `fastvit_t8` run `h8_R1_mr_s0` (160, 192 and 224 with one weight set). Same helpers, protocol, output folders, resume and `--quick` behaviour. |
| `tonight_state.py` | Small helpers called by the session scripts: `run_id` strings, whether a run is already measured, the last GR3D_FREQ reading. No GPU work. |
| `nohost.py` | Runs `bench_chain.py` or `bench_resloop.py` unchanged, with `socket.gethostname()` returning "n/a", so the board host name stays out of the result files. |
| `jcommon.py` | Statistics (P50, nearest-rank P99), CSV output, GR3D and temperature reads, file lists, preprocessing, exit fractions, expected energy. No TensorRT. |
| `trt_chain.py` | `TrtEngine` (any static inputs and outputs), `Chain` (engines 1..k), `max_softmax` (the exit decision). TensorRT is imported only in `TrtEngine.__init__`. |
| `build_engines.py` | One FP16 engine per ONNX file, plus I/O table, size, SHA-256 and per-layer precision. |
| `bench_chain.py` | Latency and energy, course protocol, `fixed` and `stream` modes. One run per process. |
| `eval_chain.py` | Top-1 and exit depth per image at one threshold, for a chain of engines or one engine. |
| `resloop.py` | Two-resolution exit loop with two independent engines of the same model (`ResLoop`), and the preprocessing read from the JSON file next to each ONNX file. No TensorRT import. |
| `bench_resloop.py` | Stream benchmark of the two-resolution loop. It calls `bench_chain.main`, so protocol, CSV schema and refusal rules are those of `bench_chain.py` stream mode. |
| `eval_resloop.py` | Top-1 and exit counts of the two-resolution loop (or of one engine) over a whole image list at one threshold. |
| `make_lists.py` | Board image lists from the RESISC45 split (no images copied): `lists/test.txt` and `lists/test_quick.txt` (2 images per class), checked by SHA-256. |
| `lists/` | `test.txt` (6300 entries), `test_quick.txt` (90 entries) and `lists.json` (counts and SHA-256). |
| `server/export_tonight.sh` | Training machine: exports the `fastvit_t8` and ViT-B teacher ONNX files and checks them against PyTorch on VAL images. |
| `server/probe.sh` | Training machine: lists the runs, the teacher checkpoint, the list hashes and the package versions. |
| `tests/test_jetson_cpu.py` | CPU tests of the chain scripts with a fake engine. |
| `tests/test_tonight_cpu.py` | CPU tests of the session scripts with a fake engine. |
| `tests/test_review_tonight.py` | Independent CPU checks of the session scripts. Some checks run the real ONNX files with onnxruntime and skip when the files or the data are absent. |

## Commands, in order

`H=/course-data/lab1` is where the unchanged course helpers are installed. `LAB1_HELPER_DIR` overrides it,
as in the Lab 1 `common.py`. `DATA` is the image root and `test.txt` the list (`relative/path<TAB>label`).
`--preprocess` must be the checkpoint's preset (`augreg` = mean/std 0.5, `imagenet`).

The segment ONNX files (`S1..S4.onnx`, `dense.onnx`) and the one-engine looped model (`looped_full.onnx`) used in the
examples below come from export scripts that are not in this repository. The ONNX files of the two-resolution loop and
of the single models come from `src/export_onnx.py` (see `CHECKLIST.md` and `run_tonight.sh`).

On the board, from this folder, on an idle board (GR3D_FREQ 0%):

```
python3 build_engines.py --onnx-dir ../exports --out-dir engines 2>&1 | tee build.log
```

Fixed depth, one fresh process per run, at least 60 s apart, each after a GR3D_FREQ 0% check. `E="engines/S1.engine engines/S2.engine engines/S3.engine engines/S4.engine"`:

```
python3 bench_chain.py --mode fixed --depth 1 --name loop --engines $E
python3 bench_chain.py --mode fixed --depth 2 --name loop --engines $E
python3 bench_chain.py --mode fixed --depth 3 --name loop --engines $E
python3 bench_chain.py --mode fixed --depth 4 --name loop --engines $E
```

Single-engine baselines (same protocol, a chain of one engine):

```
python3 bench_chain.py --mode fixed --depth 1 --name dense --engines engines/dense.engine
python3 bench_chain.py --mode fixed --depth 1 --name looped_full --engines engines/looped_full.engine
```

Stream mode, after the four fixed-depth runs of the same chain (it reads their `energy_mj` from the same
`efficiency_chain.csv`, so use the same `--out-dir`):

```
python3 bench_chain.py --mode stream --threshold 0.8 --name loop --engines $E --list test.txt --root DATA --preprocess augreg
```

Accuracy at the same threshold, every list entry once:

```
python3 eval_chain.py --name loop --threshold 0.8 --engines $E --list test.txt --root DATA --preprocess augreg
python3 eval_chain.py --name dense --threshold 1 --engines engines/dense.engine --list test.txt --root DATA --preprocess augreg
```

Add `--quick` to any `bench_chain.py` call for a smoke test (3 s idle, 1 s warm-up, 100 timed, 5 s busy;
`run_type` smoke, output in `smoke_results_chain/`, never final data). Add `--run-type drift` to repeat the
first run at the end of a session.

CPU tests (from this folder, GPU never touched):

```
set CUDA_VISIBLE_DEVICES= & python -m unittest discover -s tests -v
```

## Output files

`build_engines.py`, in `--out-dir`:

- `<stem>.engine`, `<stem>.layers.csv`: one row per layer: `layer_index`, `name`, `type`, `is_reformat`,
  `output_precision` (from the inspector JSON, classified by the course `lab1_trt._precision_from_formats`),
  `outputs_json`.
- `engines.csv`, one row per engine: `onnx_sha256`, `engine_bytes`, `engine_mib`, `engine_sha256`,
  `inputs_json` and `outputs_json` (`[name, shape, dtype]` each), `n_layers`, `n_reformat`, and the count of
  non-reformatting layers per output precision (`layers_fp16`, `layers_fp32`, `layers_int8`, `layers_other`,
  `layers_unknown`).

`bench_chain.py`, in `--out-dir` (default `results_chain/`):

- `efficiency_chain.csv`, one row per run. Columns as in the Lab 1 `efficiency.csv`, plus:
  - `run_id` = `<name>_fixed-d<k>_<run_type>` or `<name>_stream-t<threshold>_<run_type>`. A second run with
    the same `run_id` is refused (exit 3).
  - `mode`, `depth` (fixed), `threshold` (stream), `n_engines`, `engines`, `engine_sha256` (`+`-joined, chain order).
  - `lat_*_ms`: per-inference latency over the timed loop. Fixed: 1,000 inferences of one fixed input. Stream:
    one inference per selected image.
  - `idle_mw`, `inference_mw`, `T_s`, `N`, `net_mw`: idle and busy windows. `energy_mj` = `net_mw` x `T_s` / `N`,
    the energy per inference (fixed: E_k; stream: energy per image of the measured mix).
  - stream only: `n_images`; `exit_fractions` = p_1..p_n over the timed pass (each image once);
    `sustained_exit_fractions` over the busy loop (it cycles the images, so the last pass is partial);
    `lat_by_depth` = `{k: {n, mean, p50, p99}}`; `correct` = Top-1 count on the timed pass;
    `fixed_energies_mj` = E_1..E_n taken from the fixed rows with the same `name`, the same `engine_sha256`
    and `run_type` final (null when missing); `expected_energy_mj` = sum_k p_k E_k (empty when a depth with
    p_k > 0 has no E_k).
- `latency_raw/<run_id>.csv`: fixed `inference, latency_ms, exit_depth`; stream
  `inference, path, label, pred, exit_depth, latency_ms`.
- `energy_windows.csv` and `power.log`: as in Lab 1 (`PowerWindow.append_to`).

The last console line of a stream run prints the measured and expected energy side by side.

`eval_chain.py`, in `--out` (default `results_chain/eval/`): `<name>_t<threshold>.csv` (`index, path, label,
pred, exit_depth, max_softmax`) and `.json` (`n_images`, `correct`, `top1`, `exit_counts`, `exit_fractions`,
`correct_by_depth`, SHA-256 of list and engines). Never overwritten.

## Where the host waits for the GPU

`Chain.run` (fixed depth) queues engines 1..k on PyTorch's current stream with no host wait. `Chain.run_adaptive`
(stream mode, eval) calls `trt_chain.max_softmax` after each engine k < n. Its `float(...)` copies one scalar
to the host and blocks until engines 1..k have finished: one synchronisation per non-final engine. The bench adds
`torch.cuda.synchronize()` before and after each timed inference, as `bench.py`.

## Deviations from the Lab 1 procedure and the unchanged course helper

1. `power_window.py` is imported unchanged from `$LAB1_HELPER_DIR` (default `/course-data/lab1`); the script
   refuses any other copy. `lab1_trt.py` is not used to run engines because `lab1_trt.Engine` accepts only
   1x3x224x224 -> 1x10.
2. `TrtEngine` versus `lab1_trt.Engine`: any number of static inputs and outputs of any dtype; it runs on
   PyTorch's current stream instead of a private stream with events; output buffers are allocated once and
   reused (the returned tensors are overwritten by the next call of the same engine, and a chain refuses the
   same engine object twice).
3. `build_engines.py` uses the builder settings of `lab1_trt.py build --precision fp16` (explicit batch,
   1 GiB workspace, DETAILED profiling, FP16 flag). It replaces the fixed (1,3,224,224) -> (1,10) checks with
   "every input and output is static". It imports the private `lab1_trt._precision_from_formats` for the
   per-layer precision. FP16 only, no INT8.
4. Fixed-depth mode never computes the softmax, so E_k excludes the per-exit host synchronisation that stream
   mode pays. This is one expected source of a difference between `energy_mj` and `expected_energy_mj`.
5. Stream mode times each selected image once (default 1,000, a seeded random sample of the list, kept in list
   order) instead of 1,000 inferences on one fixed input. All selected images are preprocessed once and held on
   the GPU before the idle window (1,000 x 3 x 224 x 224 FP32, about 602 MB of the shared memory). The busy loop
   cycles through them in order.
6. Exit rule: exit after engine k < n when max softmax >= threshold (inclusive, the rule of
   `model.forward_early_exit`); engine n always exits.
7. Outputs go to `efficiency_chain.csv`, not `efficiency.csv`, with the extra columns above.
