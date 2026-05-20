#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
import importlib.util
import sys

print("python:", sys.version)

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda

print("cv2:", cv2.__version__)
print("numpy:", np.__version__)
print("tensorrt:", trt.__version__)

cuda.init()
print("cuda devices:", cuda.Device.count())

bad = []
for name in ("torch", "torchvision", "ultralytics", "onnxruntime"):
    if importlib.util.find_spec(name) is not None:
        bad.append(name)

if bad:
    print("forbidden packages visible:", ", ".join(bad))
    sys.exit(2)

print("runtime check passed")
PY
