# Trained checkpoints: 3-3-3 block loop

ViT-Ti/16 width, 224 px input, seed 0. The model runs 3 first blocks, then 3 middle blocks twice with the same
weights, then 3 last blocks. It has 4,201,965 parameters. All three were trained with distillation from the
ViT-B/16 teacher.

| File | Run | Epochs trained | Epoch saved | Validation top-1 (%) | Test top-1 (%) |
|---|---|---|---|---|---|
| `h7_B2_3323.pt` | `h7_B2_3323` | 20 | 19 | 95.86 | 94.68 |
| `h7_B2_3323_e40.pt` | `h7_B2_3323_e40` | 40 | 34 | 96.17 | 95.06 |
| `h7_X2_3323_exit.pt` | `h7_X2_3323_exit` (exit head after pass 1) | 20 | 14 | 95.73 after one pass, 95.67 after two | 94.87 after one pass, 94.44 after two |

Epochs count from 0. Each file is the epoch with the best validation accuracy of its run. The numbers come from
`results/shared_loops/<run>/<run>_eval.json`. The training command of each run is in `docs/RUNS.md`.

Each file is a `torch.save` dictionary with the keys `model` (state dict), `mode`, `args` (the training
options), `epoch`, `step` and `val`. The paths inside `args` are the ones of the training machine and are not
needed for evaluation or export.

## Use

From `src/`:

```
python evaluate.py --ckpt ../results/checkpoints/h7_B2_3323_e40.pt --data-root $DATA --out $OUT/eval --tag h7_B2_3323_e40
python export_onnx.py --ckpt ../results/checkpoints/h7_B2_3323_e40.pt --out-dir $OUT/onnx
python export_onnx.py --ckpt ../results/checkpoints/h7_X2_3323_exit.pt --depth 1 --out-dir $OUT/onnx
```

`--depth` is the number of passes over the middle blocks (1 or 2, default 2).

The matching ONNX exports are in `results/onnx/` (`h7_B2_3323*`, `h7_X2_3323_exit*`).

Training any model in this repository also needs the fine-tuned ViT-B/16 teacher checkpoint. It is not in this
repository.

## SHA-256

```
97be32dd16e711de858fb4125316df786dc41cde264a6dfae995768aba78a02b  h7_B2_3323.pt
284f46a06d77935e011c7435e1763be48be816ad1a7e7f30ceb4f5f462925819  h7_B2_3323_e40.pt
9a94a9c5a28b7803df6801eb9fa4254358fba50d93e29373ace2da6ffc44bdee  h7_X2_3323_exit.pt
```
