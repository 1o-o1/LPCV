# List the runs, the teacher checkpoint, the list hashes and the package versions on the training machine.
# Usage: bash probe.sh
# The script changes to src/ of this repository. All paths are relative to that folder. The checkpoints under
# runs/ and teacher/ are not in this repository.
set -u
cd "$(dirname "$0")/../../src" || exit 1
echo "== fastvit runs"; ls -d runs/fastvit_t8* 2>&1
ls -la runs/fastvit_t8_r224_lr2e4_seed0 2>&1 | awk '{print $5,$9}'
echo "== teacher"; ls -la teacher/ 2>&1 | awk '{print $5,$9}'
echo "== ../results/onnx"; ls ../results/onnx 2>&1
echo "== test list"; sha256sum data/resisc45/lists/test.txt data/resisc45/lists/val.txt 2>&1 | awk '{print $1}'
head -2 data/resisc45/lists/test.txt
echo "== py"; python -c "import torch,timm,onnx,onnxruntime;print(torch.__version__,timm.__version__,onnx.__version__,onnxruntime.__version__)" 2>&1 | tail -1
echo "== chosen"; cat runs/fastvit_t8_r224_lr2e4_seed0/*chosen* 2>/dev/null | head; ls eval 2>/dev/null | grep -i fastvit
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>&1 | head -2
nproc; uptime | sed 's/.*load/load/'