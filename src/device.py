"""Runtime device selection for PC/Ultralytics inference."""

import os
from pathlib import Path


class InferenceDevice:
    """Device values for both PyTorch and Ultralytics APIs."""

    def __init__(self, torch_device, ultralytics_device, half, name):
        self.torch_device = torch_device
        self.ultralytics_device = ultralytics_device
        self.half = half
        self.name = name


def configure_ultralytics_dir() -> Path:
    """Keep Ultralytics settings/cache in this project instead of user AppData."""
    base = Path(__file__).resolve().parents[1]
    config_dir = base / "data" / "ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    return config_dir


def _cuda_device(index: int, torch) -> InferenceDevice:
    count = torch.cuda.device_count()
    if index < 0 or index >= count:
        raise RuntimeError(
            f"CUDA device {index} requested, but only {count} CUDA device(s) are visible."
        )
    return InferenceDevice(
        torch_device=f"cuda:{index}",
        ultralytics_device=index,
        half=True,
        name=torch.cuda.get_device_name(index),
    )


def select_inference_device(preferred="auto"):
    """Choose the inference device.

    preferred accepts: auto, cpu, cuda, gpu, cuda:N, or a numeric GPU index.
    Explicit CUDA requests fail loudly if CUDA is unavailable.
    """
    import torch

    requested = (preferred or "auto").strip().lower()
    cuda_available = torch.cuda.is_available()

    if requested in {"auto", ""}:
        if cuda_available:
            return _cuda_device(0, torch)
        return InferenceDevice("cpu", "cpu", False, "cpu")

    if requested == "cpu":
        return InferenceDevice("cpu", "cpu", False, "cpu")

    if requested in {"cuda", "gpu"}:
        if not cuda_available:
            raise RuntimeError(
                "CUDA was requested, but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build in the active environment."
            )
        return _cuda_device(0, torch)

    if requested.startswith("cuda:"):
        if not cuda_available:
            raise RuntimeError(
                "CUDA was requested, but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build in the active environment."
            )
        try:
            index = int(requested.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Invalid CUDA device value: {preferred!r}") from exc
        return _cuda_device(index, torch)

    if requested.isdigit():
        if not cuda_available:
            raise RuntimeError(
                "A GPU index was requested, but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build in the active environment."
            )
        return _cuda_device(int(requested), torch)

    raise ValueError(
        f"Unknown device {preferred!r}. Use auto, cpu, cuda, cuda:0, or 0."
    )
