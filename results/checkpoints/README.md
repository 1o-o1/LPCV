# Trained checkpoints

Seed 0 in every file. Each file is the epoch with the best validation accuracy of its run. All students were
trained with distillation from the teacher in this folder. Test set: 6,300 images.

## Teacher

| File | Model | Parameters | Validation top-1 (%) | Test top-1 (%) |
|---|---|---|---|---|
| `teacher_vit_b16.pt` | ViT-B/16 at 224 px, fine-tuned on RESISC45 | 85,833,261 | 97.13 | 96.71 |

This file is 343 MB and is stored with Git LFS. Run `git lfs install` once before `git clone`, or run
`git lfs pull` inside an existing clone. Without Git LFS the file is a small text pointer.
Pass it to `train.py` as `--teacher results/checkpoints/teacher_vit_b16.pt`.

## Loops over input resolution (one weight set, several input sizes)

| File | Model | Parameters | Test top-1 (%), 224 px only | Test top-1 (%), with early exit |
|---|---|---|---|---|
| `fastvit_t8_multires_seed0.pt` | FastViT-T8 trained at 160, 192 and 224 px (main model) | 3,261,645 | 95.95 | 95.86 (160 then 224 px, threshold 0.71) |
| `vit_tiny_resolution_loop_160_176_192_224_seed0.pt` | ViT-Ti/16 trained at 160, 176, 192 and 224 px | 5,533,101 | 95.62 | 95.51 (192 then 224 px, threshold 0.39) |

## Loops over depth (ViT-Ti/16 width, 224 px)

| File | Model | Parameters | Epochs trained | Epoch saved | Validation top-1 (%) | Test top-1 (%) |
|---|---|---|---|---|---|---|
| `vit_tiny_recurrent_loop_experts4_attn10_e40_seed0.pt` | Recurrent loop: 4 shared MLPs, 10 attention blocks, 12 steps | 3,755,565 | 40 | 40 | 95.86 | 95.14 |
| `vit_tiny_block_loop_3_3_2_3_e40_seed0.pt` | Block loop 3,3,2,3: 3 first blocks, 3 middle blocks run twice, 3 last blocks | 4,201,965 | 40 | 34 | 96.17 | 95.06 |

Plain ViT-Ti/16 at 224 px reaches 95.67% test top-1 (mean of three seeds). No loop over depth is better than
that model. The run with 12 expert MLPs for 12 blocks (95.49%) is not listed here: it shares no weight, so it
is a control and not a loop.

The file name is the run name. The numbers of all seeds are in `results/summary/results_main.csv` and
`results/summary/multires_chains.csv`, and the training command of each run is in `docs/RUNS.md`.

## File format

Each student file is a `torch.save` dictionary with the keys `model` (state dict), `mode`, `args` (the training
options), `epoch`, `step` and `val`. The paths inside `args` are the ones of the training machine and are not
needed for evaluation or export. The teacher file has the keys `model`, `model_name`, `epoch`, `steps`,
`preprocess`, `class_to_idx`, `args`, `lists`, `val` and `best`. Its weights are the ones used for all
training runs. The absolute paths in its `args` and `lists` fields were replaced by relative ones.

## Use

From `src/`:

```
python evaluate.py --ckpt ../results/checkpoints/vit_tiny_block_loop_3_3_2_3_e40_seed0.pt --data-root $DATA --out $OUT/eval --tag vit_tiny_block_loop_3_3_2_3_e40_seed0
python export_onnx.py --ckpt ../results/checkpoints/vit_tiny_block_loop_3_3_2_3_e40_seed0.pt --out-dir $OUT/onnx
python export_onnx.py --ckpt ../results/checkpoints/fastvit_t8_multires_seed0.pt --res 160 --out-dir $OUT/onnx
```

ONNX exports are in `results/onnx/`: the three resolutions of `fastvit_t8_multires_seed0` and one full-depth file for each
loop over depth.

## SHA-256

```
2c2e52a35f2ee57e39e8c822275e0640dbbc10d83f3acab1eb3bb2f484dd925a  teacher_vit_b16.pt
bf0098d91f353647d6d5e0cb446b397af1c01946cf77b7d77c6baf42d272664a  fastvit_t8_multires_seed0.pt
f68b0a974fca3ece5f908e73d8c68c3e5ce3c7adf5e3a9dd0fdcc5fe4f2081f7  vit_tiny_resolution_loop_160_176_192_224_seed0.pt
b2dbd2e9c55ad4beffe249d8e13cc91e562b16db6c6fba3bcce4331ac55d7f6c  vit_tiny_recurrent_loop_experts4_attn10_e40_seed0.pt
284f46a06d77935e011c7435e1763be48be816ad1a7e7f30ceb4f5f462925819  vit_tiny_block_loop_3_3_2_3_e40_seed0.pt
```
