set -u
cd ~/lpcv/resloop2 || exit 1
echo "== fastvit runs"; ls -d runs/ts_fastvit* 2>&1
ls -la runs/ts_fastvit_lr2e4 2>&1 | awk '{print $5,$9}'
echo "== teacher"; ls -la ~/lpcv/teacher/ 2>&1 | awk '{print $5,$9}'
echo "== onnx_h5"; ls onnx_h5 2>&1
echo "== test list"; sha256sum ~/lpcv/data/resisc45/lists/test.txt ~/lpcv/data/resisc45/lists/val.txt 2>&1 | awk '{print $1}'
head -2 ~/lpcv/data/resisc45/lists/test.txt
echo "== py"; ~/lpcv/.venv/bin/python -c "import torch,timm,onnx,onnxruntime;print(torch.__version__,timm.__version__,onnx.__version__,onnxruntime.__version__)" 2>&1 | tail -1
echo "== chosen"; cat runs/ts_fastvit_lr2e4/*chosen* 2>/dev/null | head; ls eval 2>/dev/null | grep -i fastvit
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>&1 | head -2
nproc; uptime | sed 's/.*load/load/'