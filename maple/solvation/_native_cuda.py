"""Device-local loading and launch guards for MAPLE's native solvation kernels."""

from __future__ import annotations

import ctypes
import functools
import hashlib
from itertools import chain
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Callable, ParamSpec, TypeVar

import torch

_CACHE_DIR = Path(
    os.environ.get(
        "MAPLE_SOLVATION_CUDA_CACHE",
        Path.home() / ".cache" / "maple_solvation_cuda",
    )
)
_P = ParamSpec("_P")
_R = TypeVar("_R")


def load_cuda_library(
    source: Path, disable_flag: str, device: torch.device | str | int | None
) -> ctypes.CDLL | None:
    """Cache each library by source and device, with architecture-specific files."""
    if not torch.cuda.is_initialized() and not torch.cuda.is_available():
        return None
    if isinstance(device, int):
        index = device
    else:
        target = torch.device(device or "cuda")
        if target.type != "cuda":
            return None
        index = target.index if target.index is not None else torch.cuda.current_device()
    return _load_for_device(source, disable_flag, index)


def _find_nvcc() -> str | None:
    env_nvcc = os.environ.get("MAPLE_NVCC")
    if env_nvcc and Path(env_nvcc).is_file():
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for candidate in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13.0/bin/nvcc",
        "/usr/local/cuda-12.9/bin/nvcc",
        "/usr/local/cuda-12.8/bin/nvcc",
        "/usr/local/cuda-12.6/bin/nvcc",
        "/usr/local/cuda-12.4/bin/nvcc",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


@functools.lru_cache(maxsize=16)
def _load_for_device(source: Path, disable_flag: str, device_index: int) -> ctypes.CDLL | None:
    if os.environ.get(disable_flag, "0") == "1":
        return None
    if not source.is_file():
        return None
    nvcc = _find_nvcc()
    if nvcc is None:
        return None
    major, minor = torch.cuda.get_device_capability(device_index)
    arch = f"sm_{major}{minor}"
    stem = source.stem.removesuffix("_kernels")
    src_bytes = source.read_bytes()
    digest = hashlib.sha256(src_bytes).hexdigest()[:16]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    so_path = _CACHE_DIR / f"{stem}_{digest}_{arch}.so"
    if not so_path.is_file():
        tmp_so = _CACHE_DIR / f"{stem}_{digest}_{arch}.{os.getpid()}.{threading.get_ident()}.tmp.so"
        cmd = [
            nvcc,
            "-O3",
            f"-arch={arch}",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(source),
            "-o",
            str(tmp_so),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            try:
                tmp_so.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(
                f"Failed to compile {source.name} with {nvcc}:\n{proc.stderr}"
            )
        os.replace(tmp_so, so_path)
    return ctypes.CDLL(str(so_path))


def on_tensor_device(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Keep CUDA's current device consistent with the raw pointers and stream."""
    @functools.wraps(function)
    def guarded(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        tensors = (
            arg for arg in chain(args, kwargs.values()) if isinstance(arg, torch.Tensor)
        )
        first = next(tensors, None)
        if first is None or not first.is_cuda:
            raise ValueError(f"{function.__name__} requires a CUDA tensor.")
        device, dtype = first.device, first.dtype
        if dtype not in (torch.float32, torch.float64):
            raise TypeError(f"{function.__name__} requires float32 or float64.")
        for tensor in tensors:
            if tensor.device != device:
                raise ValueError(f"{function.__name__} requires all tensors on {device}.")
            # The kernels also take integer indices and boolean masks.
            if tensor.is_floating_point() and tensor.dtype != dtype:
                raise TypeError(f"{function.__name__} requires one floating-point dtype.")
        with torch.cuda.device(device):
            return function(*args, **kwargs)

    return guarded
