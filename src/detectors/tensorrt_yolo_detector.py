"""Jetson TensorRT detector backend for exported YOLOv8 engines."""

import numpy as np

from .yolo_postprocess import preprocess_yolov8, postprocess_yolov8


class HostDeviceMem:
    def __init__(self, host, device):
        self.host = host
        self.device = device


class TensorRTYoloDetector:
    def __init__(self, engine_path, imgsz=320, conf_threshold=0.35, iou_threshold=0.45):
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401

        self.trt = trt
        self.cuda = cuda
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.stream = cuda.Stream()

        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("Failed to load TensorRT engine: {}".format(engine_path))

        self.context = self.engine.create_execution_context()
        self.bindings = []
        self.inputs = []
        self.outputs = []
        self.input_shape = None
        self.output_shape = None

        self._allocate_bindings()

    def _allocate_bindings(self):
        trt = self.trt
        cuda = self.cuda

        for binding_idx in range(self.engine.num_bindings):
            if self.engine.binding_is_input(binding_idx):
                shape = tuple(self.engine.get_binding_shape(binding_idx))
                if any(dim < 0 for dim in shape):
                    shape = (1, 3, self.imgsz, self.imgsz)
                    self.context.set_binding_shape(binding_idx, shape)

        for binding_idx in range(self.engine.num_bindings):
            shape = tuple(self.context.get_binding_shape(binding_idx))
            if any(dim < 0 for dim in shape):
                shape = tuple(self.engine.get_binding_shape(binding_idx))
            if any(dim < 0 for dim in shape):
                raise RuntimeError("Dynamic binding shape is unresolved: {}".format(shape))

            dtype = trt.nptype(self.engine.get_binding_dtype(binding_idx))
            size = int(trt.volume(shape))
            if getattr(self.engine, "has_implicit_batch_dimension", False):
                size *= int(self.engine.max_batch_size)

            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(device_mem))
            mem = HostDeviceMem(host_mem, device_mem)

            if self.engine.binding_is_input(binding_idx):
                self.inputs.append(mem)
                self.input_shape = shape
            else:
                self.outputs.append(mem)
                if self.output_shape is None:
                    self.output_shape = shape

        if not self.inputs:
            raise RuntimeError("TensorRT engine has no input bindings")
        if not self.outputs:
            raise RuntimeError("TensorRT engine has no output bindings")

    def detect(self, frame_bgr):
        input_dtype = self.inputs[0].host.dtype
        if input_dtype not in (np.float16, np.float32):
            input_dtype = np.float32

        model_input, ratio, pad = preprocess_yolov8(frame_bgr, self.imgsz, dtype=input_dtype)
        np.copyto(self.inputs[0].host, model_input.ravel())

        self.cuda.memcpy_htod_async(self.inputs[0].device, self.inputs[0].host, self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        for output in self.outputs:
            self.cuda.memcpy_dtoh_async(output.host, output.device, self.stream)
        self.stream.synchronize()

        output = np.array(self.outputs[0].host, copy=True)
        output = output.reshape(self.output_shape)
        return postprocess_yolov8(
            output,
            frame_bgr.shape[:2],
            ratio,
            pad,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
        )

