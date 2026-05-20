#!/usr/bin/env bash
set -euo pipefail

ONNX=${1:-models/yolov8n_320_b1_op12.onnx}
ENGINE=${2:-models/yolov8n_320_b1_fp16.engine}

TRTEXEC=/usr/src/tensorrt/bin/trtexec
if [ ! -x "$TRTEXEC" ]; then
  TRTEXEC=$(command -v trtexec)
fi

"$TRTEXEC" \
  --onnx="$ONNX" \
  --saveEngine="$ENGINE" \
  --fp16 \
  --workspace=1024 \
  --verbose
