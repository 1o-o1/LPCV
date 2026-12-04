# Jetson session checklist

`B` = the folder on the board that holds these scripts (any path inside the course container).

## 1. Copy to the board

| From (laptop) | To (board) | Size |
|---|---|---|
| `jetson/` (all `*.py`, `run_tonight.sh`, `lists\`) | `B/` | < 1 MB |
| `results/onnx/*.onnx` and `*.json` (12 of each; this repository holds only 1 of these 12 ONNX files, see the top-level README) | `B/onnx/` | 614.1 MB |
| `data/resisc45/test/` (RESISC45 test split, not in this repository; 6300 jpg, 45 class folders) | `B/data/resisc45/test/` | 81.3 MB |

Do not copy `server\`, `tests\` or `*.onnx_check_val.txt` (not needed on the board).

Check on the board:

```
cd B
ls onnx/*.onnx | wc -l          # 12
ls onnx/*.json | wc -l          # 12
wc -l lists/test.txt            # 6300
wc -l lists/test_quick.txt      # 90
find data/resisc45/test -name '*.jpg' | wc -l    # 6300
sha256sum lists/test.txt        # f2a572c56733164e2ec2f6c6137b97c717694e9239212dbaa506f81c8b4395d7
sha256sum onnx/ts_fastvit_lr2e4_timm-single_r224.onnx   # b78d7bb6b5a10fc4c616bc71c601ed434646231a0f4397453c7e251b7b520c21
sha256sum onnx/teacher_b16_dense_r224.onnx              # 73244d601215876e4acb1f928b0b4f08a49ac249e47c9e802c36365630e289db
chmod +x run_tonight.sh
echo $LPCV_POWER_MODE           # 15W
ls ${LAB1_HELPER_DIR:-/course-data/lab1}/power_window.py ${LAB1_HELPER_DIR:-/course-data/lab1}/lab1_trt.py
python3 -c "import tensorrt, torch, PIL, numpy; print(tensorrt.__version__, torch.cuda.is_available())"   # 10.11..., True
```

If the images are elsewhere on the board: `export DATA=<folder that contains test/>`.

## 2. Order

```
cd B
./run_tonight.sh --quick        # FIRST. Builds 3 engines, then every step with short windows and 90 images.
./run_tonight.sh                # the session. Stop with Ctrl-C at any time; the same command resumes.
```

Smoke output goes to `smoke_results_chain/` (never final data). Session output goes to `results_chain/`.
Engines in `engines/` are shared: the 3 smoke engines are reused by the session.

## 3. Expected output per step

Each run prints `=== OK <run_id>` or `=== FAILED <run_id> rc=<n>`, and appends one line to
`<out>/steps.tsv` (`time step run rc seconds note`).

| Step | Runs | Files written (session) |
|---|---|---|
| 1 build | 12 engines | `engines/<stem>.engine`, `engines/<stem>.layers.csv`, one row each in `engines/engines.csv` |
| 2 fixed | 11 run_ids `<name>_fixed-d1_final`: teacher_b16, ti224, m3_r192, m3_r224, ti176, fastvit_t8, s224, m3_r160, m3_r176, effv2_s1, merge_r7 | one row each in `results_chain/efficiency_chain.csv`; `results_chain/latency_raw/<run_id>.csv` (1000 rows) |
| 3 loop | `eval_rl192_224_t0.39`, `rl192_224_stream-t0.39_final`, `eval_rl176_224_t0.58`, `rl176_224_stream-t0.58_final` | `results_chain/eval/rl192_224_t0.39.{csv,json}` (6300 rows), stream rows in `efficiency_chain.csv` with `exit_fractions`, `lat_by_depth`, `correct`, `fixed_energies_mj`, `expected_energy_mj` |
| 4 accuracy | `eval_ti224_t1`, `eval_fastvit_t8_t1` | `results_chain/eval/ti224_t1.{csv,json}`, `results_chain/eval/fastvit_t8_t1.{csv,json}` (6300 rows) |
| 5 drift | `teacher_b16_fixed-d1_drift` | one row in `efficiency_chain.csv` |

Console line per eval: `<name> threshold <t>: top-1 <correct>/6300 = <x>%  exit counts [<n1>, <n2>]`.
Console line per stream run: `ENERGY measured stream <x> mJ | expected sum_k p_k E_k <y> mJ`.

Off-board references (server PyTorch, same test list, from `results/resolution_loop/loop_chains.csv` and the eval JSONs):

| Eval | Exit counts (path 1 / path 2) | Test top-1 |
|---|---|---|
| rl192_224 t0.39 | 6208 / 92 | 95.5079 % |
| rl176_224 t0.58 | 5993 / 307 | 95.4127 % |
| ti224 t1 | 6300 | 6024 / 6300 |
| fastvit_t8 t1 | 6300 | 6046 / 6300 |

## 4. How to tell a failed step

| Sign | Meaning | Action |
|---|---|---|
| `rc=2` | CUDA missing, or `LPCV_POWER_MODE` not 15W, or wrong engine/JSON | fix the environment, run `./run_tonight.sh` again |
| `rc=3` | run_id or eval file already exists | none (resume skips these) |
| `rc=4` | GR3D_FREQ not 0% before the idle window | run `./run_tonight.sh` again |
| `skip: INTERRUPTED ...` | a run was stopped between its two output writes | `mv results_chain/latency_raw/<run_id>.csv results_chain/interrupted_<run_id>.csv` (or the eval `.csv`), run again |
| `skip: INCOMPLETE ...` | engine file without its layers CSV | `mv engines/<stem>.engine engines/<stem>.engine.bad`, run again |
| `FAILED build_<stem>` | TensorRT build failed | the session continues; runs that need that engine print `skip: engine <stem> missing` |
| `WARNING: <n> idle telemetry samples have GR3D_FREQ above 0%` | printed by bench_chain.py | note the run_id |

End of session: `FAILED lines this file: <n>` (counts all sessions in that `steps.tsv`).

## 5. Bring back

```
cd B
tar czf jetson_results.tgz results_chain smoke_results_chain logs engines/engines.csv engines/*.layers.csv
```

Copy `jetson_results.tgz` to `jetson/board_results/`. Do not bring the
`.engine` files.
