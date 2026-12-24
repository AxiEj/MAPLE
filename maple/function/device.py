"""Device names shared by the input reader and calculator cache."""

from __future__ import annotations

import re


def canonical_device_name(device: object, *, gpuid: int | None = None) -> str:
    """Expand MAPLE aliases without selecting or initializing a GPU."""
    name = str(device).strip().lower()
    if gpuid is not None and (type(gpuid) is not int or gpuid < 0):
        raise ValueError("GPU ID (gpuid) must be a non-negative integer.")
    if not name.startswith(("gpu", "cuda")):
        if gpuid is not None:
            raise ValueError("gpuid requires a CUDA device.")
        return "cpu" if name == "cpu:0" else name

    match = re.fullmatch(r"(?:cuda|gpu)(?::?([0-9]+))?", name)
    if not match:
        raise ValueError(f"Invalid device {name!r}; expected gpuN or cuda:N.")
    index = int(match.group(1)) if match.group(1) is not None else (gpuid or 0)
    if gpuid is not None and gpuid != index:
        raise ValueError(f"Conflicting CUDA device {name!r} and gpuid={gpuid}.")
    return f"cuda:{index}"


def checked_cuda_name(name: str) -> str:
    """Check the integer before torch.device can truncate an oversized ordinal."""
    import torch

    match = re.fullmatch(r"cuda(?::([0-9]+))?", name)
    if not match:
        raise ValueError(f"Invalid device {name!r}; expected cuda or cuda:N.")
    index = int(match.group(1) or 0)
    if not torch.cuda.is_available():
        raise ValueError(f"CUDA device {name!r} requested, but CUDA is not available.")
    count = torch.cuda.device_count()
    if index >= count:
        raise ValueError(f"CUDA device index {index} is unavailable; PyTorch reports {count} device(s).")
    return f"cuda:{index}"
