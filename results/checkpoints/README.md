# Trained checkpoints: the three best loop-over-depth models

The three loop-over-depth models with the highest test top-1, one checkpoint each. All have ViT-Ti/16 width,
224 px input and seed 0, and all were trained with distillation from the ViT-B/16 teacher. Each file is the
epoch with the best validation accuracy of its run.

| File | Model | Parameters | Epochs trained | Epoch saved | Validation top-1 (%) | Test top-1 (%) |
|---|---|---|---|---|---|---|
| `h6_moe_k12a12.pt` | Expert-MLP loop: 12 expert MLPs, 12 attention blocks (no weight is shared) | 5,535,585 | 10 | 10 | 96.19 | 95.49 |
| `h7_W3_e4a10_e40.pt` | Recurrent loop: 4 shared MLPs, 10 attention blocks, 12 steps | 3,755,565 | 40 | 40 | 95.86 | 95.14 |
| `h7_B2_3323_e40.pt` | Block loop 3-3-3: 3 first blocks, 3 middle blocks run twice, 3 last blocks | 4,201,965 | 40 | 34 | 96.17 | 95.06 |

Plain ViT-Ti/16 at 224 px reaches 95.67% test top-1 (mean of three seeds), so none of the three is better
than the model without a loop. The file name is the run name. The numbers are in
`results/summary/results_main.csv`, and the training command of each run is in `docs/RUNS.md`.

Each file is a `torch.save` dictionary with the keys `model` (state dict), `mode`, `args` (the training
options), `epoch`, `step` and `val`. The paths inside `args` are the ones of the training machine and are not
needed for evaluation or export.

## Use

From `src/`:

```
python evaluate.py --ckpt ../results/checkpoints/h7_B2_3323_e40.pt --data-root $DATA --out $OUT/eval --tag h7_B2_3323_e40
python export_onnx.py --ckpt ../results/checkpoints/h7_B2_3323_e40.pt --out-dir $OUT/onnx
```

The matching ONNX exports (full depth, 224 px) are in `results/onnx/`: `h6_moe_k12a12_*`, `h7_W3_e4a10_e40_*`
and `h7_B2_3323_e40_*`.

Training any model in this repository also needs the fine-tuned ViT-B/16 teacher checkpoint. It is not in this
repository.

## SHA-256

```
11a84825862fb6b51f84c3dcc3560f00c9205bdec8f352b96b287e40a23ddd5f  h6_moe_k12a12.pt
b2dbd2e9c55ad4beffe249d8e13cc91e562b16db6c6fba3bcce4331ac55d7f6c  h7_W3_e4a10_e40.pt
284f46a06d77935e011c7435e1763be48be816ad1a7e7f30ceb4f5f462925819  h7_B2_3323_e40.pt
```
