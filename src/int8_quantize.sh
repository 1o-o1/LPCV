# Four INT8 Q/DQ variants of one exported ONNX file with quantize_qdq.py: presets linear and linear+attn,
# calibration minmax and percentile 99.99. Calibration on 512 training images, comparison on the validation
# list (VAL_N=0: all 6,300 images).
# Usage, from src/: bash int8_quantize.sh <stem> [threads]
# Environment: SRC folder with <stem>.onnx and <stem>.json (default ../results/onnx), OD output folder
# (default onnx_int8), DATA data folder (default $LPCV_DATA, else data/resisc45), PY python command.
set -u
cd "$(dirname "$0")" || exit 1
PY=${PY:-python}
SRC=${SRC:-../results/onnx}
OD=${OD:-onnx_int8}
DATA=${DATA:-${LPCV_DATA:-data/resisc45}}
stem=$1; TH=${2:-8}
mkdir -p $OD $OD/logs
for preset in linear linear+attn; do
  for method in minmax percentile; do
    tag=$(echo "${stem}_${preset}_${method}" | tr '+' 'a')
    t0=$(date +%s)
    "$PY" -B quantize_qdq.py --onnx "$SRC/$stem.onnx" --data-root $DATA --preset "$preset" \
      --calib-method "$method" --percentile 99.99 --n-calib 512 --calib-seed 0 --val-n ${VAL_N:-0} \
      --provider cpu --threads $TH --out-dir $OD > "$OD/logs/int8_$tag.out" 2>&1
    echo "rc=$? $(( $(date +%s)-t0 ))s  $stem $preset $method"
    grep -E '^RESULT|^ERROR|Error' "$OD/logs/int8_$tag.out" | cut -c1-400
  done
done
echo "DONE $stem"
