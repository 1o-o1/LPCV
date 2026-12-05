# Jetson session checklist

This checklist describes one measurement session on the board. The published table uses 3 or 5 sessions per configuration.

`B` is the folder on the board that holds these scripts.

## 1. Copy to the board

| From (this repository) | To (board) | Size |
|---|---|---|
| `jetson/`: all `*.py`, `run_session.sh`, `run_session_extra.sh`, `lists/` | `B/` | < 1 MB |
| The `.onnx` and `.json` files of the 12 stems in `ALL_STEMS` of `run_session.sh` | `B/onnx/` | 614.1 MB |
| The `.onnx` and `.json` files of the 5 stems in `ALL_STEMS` of `run_session_extra.sh` | `B/onnx/` | 12.5 MB for each of the three included files |
| The RESISC45 test split: 6300 jpg files in 45 class folders | `B/data/resisc45/test/` | 81.3 MB |

`run_session_extra.sh` also uses the teacher stem, which is one of the 12 stems of `run_session.sh`.

`results/onnx/` in this repository holds the 17 `.json` files and 4 of the 17 `.onnx` files. The other 13 `.onnx` files and the test images are not included.

Do not copy `server/`, `tests/` or `*.onnx_check_val.txt`. The board does not need them.

Check on the board:

```bash
cd B
ls onnx/*.onnx | wc -l          # 12 for run_session.sh, 17 with the files of run_session_extra.sh
ls onnx/*.json | wc -l          # the same number
wc -l lists/test.txt            # 6300
wc -l lists/test_quick.txt      # 90
find data/resisc45/test -name '*.jpg' | wc -l    # 6300
sha256sum lists/test.txt        # f2a572c56733164e2ec2f6c6137b97c717694e9239212dbaa506f81c8b4395d7
sha256sum onnx/fastvit_t8_r224_lr2e4_seed0_timm-single_r224.onnx   # b78d7bb6b5a10fc4c616bc71c601ed434646231a0f4397453c7e251b7b520c21
sha256sum onnx/vit_base_teacher_dense_r224.onnx                    # 73244d601215876e4acb1f928b0b4f08a49ac249e47c9e802c36365630e289db
chmod +x run_session.sh run_session_extra.sh
echo $LPCV_POWER_MODE           # 15W
ls ${LAB1_HELPER_DIR:-/course-data/lab1}/power_window.py ${LAB1_HELPER_DIR:-/course-data/lab1}/lab1_trt.py
python3 -c "import tensorrt, torch, PIL, numpy; print(tensorrt.__version__, torch.cuda.is_available())"   # 10.11..., True
```

If the images are in another folder on the board, set `DATA`: `export DATA=<folder that contains test/>`.

## 2. Run order

```bash
cd B
./run_session.sh --quick          # Run the quick pass first.
./run_session.sh                  # The session.
./run_session_extra.sh --quick
./run_session_extra.sh            # After run_session.sh. It uses the baseline (teacher) engine from that script.
```

- The quick pass of `run_session.sh` builds 3 engines. The quick pass of `run_session_extra.sh` builds 5 engines. Both then run every step with short windows and the 90-image list.
- A session can be stopped with Ctrl-C at any time. The same command continues it.
- The output of a quick pass goes to `smoke_results_chain/`. It is never final data.
- The output of a session goes to `results_chain/`.
- The engines in `engines/` are shared. A session uses the engines that a quick pass built.

Two environment variables control a repeat session:

| Variable | Effect |
|---|---|
| `RESULTS_DIR` | Output folder of a full session in place of `results_chain`. Use a new folder for each repeat session. |
| `SKIP_EVAL=1` | Skips the accuracy runs. A repeat session needs only latency and energy. |

Example of a second session:

```bash
RESULTS_DIR=results_chain_2 SKIP_EVAL=1 ./run_session.sh
RESULTS_DIR=results_chain_2 SKIP_EVAL=1 ./run_session_extra.sh
```

No included script produces the row at threshold 0.71 in `results/board/`. That row was measured with a variant of `run_session_extra.sh` in which `TH_A` is 0.71. No included script combines the sessions into the tables in `results/board/`.

## 3. Expected output per step

Each run prints `=== OK <run_id>` or `=== FAILED <run_id> rc=<n>`. It also adds one line to `<out>/steps.tsv` with the columns `time`, `step`, `run`, `rc`, `seconds` and `note`.

`run_session.sh`:

| Step | Runs | Files written |
|---|---|---|
| 1 build | 12 engines | `engines/<stem>.engine`, `engines/<stem>.layers.csv`, one row each in `engines/engines.csv` |
| 2 fixed | 11 runs with the run_id `<name>_fixed-d1_final` (names below) | one row each in `results_chain/efficiency_chain.csv`, and `results_chain/latency_raw/<run_id>.csv` with 1000 rows |
| 3 loop | `eval_vit_tiny_160_176_192_224_r192_r224_t0.39`, `vit_tiny_160_176_192_224_r192_r224_stream-t0.39_final`, `eval_vit_tiny_160_176_192_224_r176_r224_t0.58`, `vit_tiny_160_176_192_224_r176_r224_stream-t0.58_final` | `results_chain/eval/<name>_t<threshold>.csv` and `.json` (6300 rows), and stream rows in `efficiency_chain.csv` |
| 4 accuracy | `eval_vit_tiny_r224_t1`, `eval_fastvit_t8_r224_t1` | `results_chain/eval/vit_tiny_r224_t1.csv` and `.json`, `results_chain/eval/fastvit_t8_r224_t1.csv` and `.json` (6300 rows) |
| 5 drift | `vit_base_teacher_fixed-d1_drift` | one row in `efficiency_chain.csv` |

Names of the 11 fixed runs of step 2:

- `vit_base_teacher`
- `vit_tiny_r224`
- `vit_tiny_160_176_192_224_r192`
- `vit_tiny_160_176_192_224_r224`
- `vit_tiny_r176`
- `fastvit_t8_r224`
- `vit_small_r224`
- `vit_tiny_160_176_192_224_r160`
- `vit_tiny_160_176_192_224_r176`
- `efficientformerv2_s1_r224`
- `vit_tiny_token_merge_7`

`run_session_extra.sh`:

| Step | Runs | Files written |
|---|---|---|
| 1 build | 5 engines | as above |
| 2 fixed | 5 runs with the run_id `<name>_fixed-d1_final`: `fastvit_t8_multires_r160`, `fastvit_t8_multires_r192`, `fastvit_t8_multires_r224`, `vit_tiny_block_loop_3_3_2_3_exit_pass1`, `vit_tiny_block_loop_3_3_2_3_exit_pass2` | one row each in `efficiency_chain.csv`, and `latency_raw/<run_id>.csv` with 1000 rows |
| 3 loop | `eval_fastvit_t8_multires_r160_r224_t0.77`, `fastvit_t8_multires_r160_r224_stream-t0.77_final` | `results_chain/eval/fastvit_t8_multires_r160_r224_t0.77.csv` and `.json` (6300 rows), and one stream row in `efficiency_chain.csv` |
| 4 accuracy | 6 runs `eval_<name>_t1` for `vit_base_teacher` and the 5 names of step 2 | `results_chain/eval/<name>_t1.csv` and `.json` (6300 rows) |

A stream row in `efficiency_chain.csv` also holds `exit_fractions`, `lat_by_depth`, `correct`, `fixed_energies_mj` and `expected_energy_mj`.

Console line of an accuracy run: `<name> threshold <t>: top-1 <correct>/6300 = <x>%  exit counts [<n1>, <n2>]`.
Console line of a stream run: `ENERGY measured stream <x> mJ | expected sum_k p_k E_k <y> mJ`.

Reference values from the training machine (PyTorch, same test list). The sources are `results/vit_tiny_resolution_exit/vit_tiny_resolution_exit_chains.csv`, `results/multires/leaderboard.csv` and the evaluation JSON files.

| Accuracy run | Exit counts (first pass / second pass) | Correct of 6300 (test top-1 in %) |
|---|---|---|
| `vit_tiny_160_176_192_224_r192_r224`, threshold 0.39 | 6208 / 92 | 6017 (95.5079) |
| `vit_tiny_160_176_192_224_r176_r224`, threshold 0.58 | 5993 / 307 | 6011 (95.4127) |
| `vit_tiny_r224` | 6300 | 6024 (95.6190) |
| `fastvit_t8_r224` | 6300 | 6046 (95.9683) |
| `fastvit_t8_multires_r160_r224`, threshold 0.77 | 5586 / 714 | 6040 (95.8730) |
| `vit_base_teacher` | 6300 | 6093 (96.7143) |
| `fastvit_t8_multires_r160` | 6300 | 5975 (94.8413) |
| `fastvit_t8_multires_r192` | 6300 | 6026 (95.6508) |
| `fastvit_t8_multires_r224` | 6300 | 6045 (95.9524) |
| `vit_tiny_block_loop_3_3_2_3_exit_pass1` | 6300 | 5977 (94.8730) |
| `vit_tiny_block_loop_3_3_2_3_exit_pass2` | 6300 | 5950 (94.4444) |

## 4. How to tell a failed step

| Sign | Meaning | Action |
|---|---|---|
| `rc=2` | CUDA is missing, or `LPCV_POWER_MODE` is not 15W, or the engine or JSON file is wrong. | Fix the environment. Run the script again. |
| `rc=3` | The run_id or the accuracy file exists already. | None. A continued session skips these runs. |
| `rc=4` | GR3D_FREQ is not 0% before the idle window. | Run the script again. |
| `skip: INTERRUPTED ...` | A run was stopped between its two output writes. | `mv results_chain/latency_raw/<run_id>.csv results_chain/interrupted_<run_id>.csv` (or the `.csv` of the accuracy run). Run the script again. |
| `skip: INCOMPLETE ...` | An engine file exists without its layers CSV. | `mv engines/<stem>.engine engines/<stem>.engine.bad`. Run the script again. |
| `FAILED build_<stem>` | The TensorRT build failed. | The session continues. Runs that need this engine print `skip: engine <stem> missing`. |
| `WARNING: <n> idle telemetry samples have GR3D_FREQ above 0%` | Printed by `bench_chain.py`. | Note the run_id. |

The last line of a session is `FAILED lines this file: <n>`. It counts all sessions in that `steps.tsv`.

## 5. Copy the results back

```bash
cd B
tar czf jetson_results.tgz results_chain smoke_results_chain logs engines/engines.csv engines/*.layers.csv
```

Add the folders of the repeat sessions to the command. Copy `jetson_results.tgz` off the board. Leave the `.engine` files on the board.
