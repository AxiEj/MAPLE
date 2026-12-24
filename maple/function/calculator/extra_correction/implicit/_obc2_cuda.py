"""Optional FP64 OBC-II CUDA backend. Torch owns the device, stream and buffers.

Only discovery/compilation can decline automatic selection. A launch, domain,
budget or synchronization failure is never retried using a different backend.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import warnings
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from pathlib import Path

import numpy as np

from .common import KJ_PER_MOL_PER_HARTREE
from .torch_dense_budget import DenseTorchBudget

# The CPU wins on small molecules. Do not extrapolate the CUDA launch envelope
# to arbitrarily large pair graphs. The regular work and byte gates still apply.
_AUTO_MIN_ATOMS = 128
_MAX_ATOMS = 1024
_FLAGS = (
    "-O3",
    "-std=c++17",
    "--shared",
    "--fmad=false",
    "--prec-div=true",
    "--prec-sqrt=true",
    "-Xcompiler=-fPIC,-ffp-contract=off",
)
_BUILD_LOCK = threading.Lock()
_HEADER = 11  # E, polar, ACE, three branch margins, five domain failure flags


class _Mode(IntEnum):
    ENERGY = 0
    FORCE = 1
    HVP = 2
    HESSIAN = 3


@dataclass(frozen=True)
class CudaBuild:
    lib: ct.CDLL
    arch: str
    compiler: str
    source_sha256: str
    binary_sha256: str


def _bind(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    ptr, i, d, size = ct.c_void_p, ct.c_int, ct.c_double, ct.c_size_t
    lib.obc2_workspace_bytes.argtypes = [i, i]
    lib.obc2_workspace_bytes.restype = size
    lib.obc2_run.argtypes = [
        i,
        i,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        d,
        d,
        i,
        d,
        d,
        d,
        ptr,
        size,
        ptr,
        size,
        ptr,
    ]
    lib.obc2_run.restype = i
    lib.obc2_run_batch.argtypes = [i, i, i, *lib.obc2_run.argtypes[2:]]
    lib.obc2_run_batch.restype = i
    lib.obc2_error.argtypes = [i]
    lib.obc2_error.restype = ct.c_char_p
    return lib


@lru_cache(maxsize=16)
def _build(compiler: str, version: int, arch: str, cache: Path) -> CudaBuild:
    directory = Path(__file__).parent
    inputs = {
        name: (directory / name).read_bytes()
        for name in ("_obc2_cuda.cu", "_obc2_pair.h")
    }
    flags = (*_FLAGS, f"-arch={arch}")
    nvcc = subprocess.run(
        [compiler, "--version"], capture_output=True, text=True, timeout=10, check=True
    ).stdout.strip()
    source = hashlib.sha256()
    for data in inputs.values():
        source.update(data)
    digest = hashlib.sha256(
        repr((compiler, version, nvcc, flags, source.hexdigest())).encode()
    )
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = cache / f"obc2_cuda_{digest.hexdigest()[:24]}_{arch}.so"
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            for name, data in inputs.items():
                (Path(tmp) / name).write_bytes(data)
            target = Path(tmp) / "obc2_cuda.so"
            result = subprocess.run(
                [compiler, *flags, "_obc2_cuda.cu", "-o", str(target)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if result.returncode:
                raise OSError(f"nvcc compilation failed: {result.stderr[-1200:]}")
            os.replace(target, path)
    return CudaBuild(
        _bind(path),
        arch,
        nvcc,
        source.hexdigest(),
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _load(device) -> CudaBuild:
    import torch

    compiler = shutil.which("nvcc")
    if not compiler:
        raise FileNotFoundError("nvcc not on PATH")
    compiler = str(Path(compiler).resolve())
    major, minor = torch.cuda.get_device_capability(device)
    cache = Path(os.environ.get("MAPLE_CACHE_DIR", Path.home() / ".cache" / "maple"))
    with _BUILD_LOCK:
        return _build(
            compiler, os.stat(compiler).st_mtime_ns, f"sm_{major}{minor}", cache
        )


def select_cuda(device, dtype, n: int) -> tuple[CudaBuild, bool] | None:
    """The default stays unchanged until the operator opts in on tested hardware."""
    if device.type != "cuda":
        return None
    import torch

    mode = os.environ.get("MAPLE_OBC2_CUDA", "off").strip().lower()
    if mode not in {"auto", "off", "require"}:
        raise ValueError("MAPLE_OBC2_CUDA must be auto, off, or require.")
    disabled = os.environ.get("MAPLE_OBC2_DISABLE_NATIVE", "").strip().lower()
    if disabled in {"1", "true", "yes", "on"}:
        if mode == "require":
            raise ValueError(
                "MAPLE_OBC2_DISABLE_NATIVE conflicts with MAPLE_OBC2_CUDA=require."
            )
        return None
    if mode == "off" or (mode == "auto" and n < _AUTO_MIN_ATOMS):
        return None
    if dtype != torch.float64 or not 1 <= n <= _MAX_ATOMS:
        if mode == "require":
            raise ValueError(
                f"Native CUDA OBC-II requires float64 and 1..{_MAX_ATOMS} atoms."
            )
        return None
    try:
        return _load(device), mode == "require"
    except (OSError, subprocess.SubprocessError) as exc:
        reason = f"Native CUDA OBC-II unavailable: {exc}"
        if mode == "require":
            raise RuntimeError(reason) from exc
        warnings.warn(
            f"{reason}; retaining the CPU/Torch selection.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


class CudaOBC2:
    """Fixed parameters on one CUDA device; no mutable workspace across calls."""

    def __init__(
        self,
        selection: tuple[CudaBuild, bool],
        q,
        offset,
        scaled,
        c_self,
        c_pair,
        ace,
        margin,
        budget: DenseTorchBudget,
    ):
        import torch

        build, self.required = selection
        self.lib = build.lib
        self.identity = {
            "arch": build.arch,
            "nvcc": build.compiler,
            "flags": _FLAGS,
            "source_sha256": build.source_sha256,
            "binary_sha256": build.binary_sha256,
        }
        self.n = q.numel()
        self.device = q.device
        self.budget = budget
        self.parameters = (q, offset, scaled)
        if self.device.type != "cuda" or any(
            t.device != self.device
            or t.dtype != torch.float64
            or t.shape != (self.n,)
            or not t.is_contiguous()
            for t in self.parameters
        ):
            raise ValueError(
                "Native CUDA OBC-II requires aligned FP64 parameter vectors."
            )
        self.constants = (
            c_self,
            c_pair,
            int(ace),
            KJ_PER_MOL_PER_HARTREE,
            margin,
            margin,
        )

    def _run(
        self, mode: _Mode, positions: np.ndarray, direction: np.ndarray | None = None
    ):
        import torch

        n = self.n
        dim = 3 * n
        batch = positions.ndim == 3
        members = positions.shape[0] if batch else 1
        if batch and (
            mode not in (_Mode.ENERGY, _Mode.FORCE) or direction is not None
            or not 1 <= members <= 65535
        ):
            raise ValueError("Invalid native CUDA OBC-II batch size or mode.")
        if positions.shape != ((members, n, 3) if batch else (n, 3)) or (
            mode == _Mode.HVP and (direction is None or direction.shape != (dim,))
        ):
            raise ValueError(
                "Invalid native CUDA OBC-II coordinate or direction shape."
            )
        work = self.lib.obc2_workspace_bytes(n, mode)
        if not work:
            raise RuntimeError("Invalid native CUDA OBC-II workspace size.")
        count = _HEADER + (0, dim, 2 * dim, dim * dim)[mode]
        # Native admission guards pair work and dense output separately. Also
        # check this kernel's exact scratch size BEFORE allocating it on device.
        if batch:
            capacity = self.budget.pair_graph_members(
                n, derivative_order=int(mode), native_workspace_bytes=work
            )
            if members > capacity:
                raise RuntimeError("OBC-II CUDA batch exceeds the admitted resident chunk size.")
            work *= members
        if work > self.budget.max_pair_graph_bytes:
            raise RuntimeError(
                f"OBC-II CUDA pair-graph memory budget exceeded: {work} bytes."
            )
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            xyz = torch.from_numpy(
                np.ascontiguousarray(positions, dtype=np.float64)
            ).to(self.device, non_blocking=True)
            v = (
                None
                if direction is None
                else torch.from_numpy(
                    np.ascontiguousarray(direction, dtype=np.float64)
                ).to(self.device, non_blocking=True)
            )
            scratch = torch.empty(work, dtype=torch.uint8, device=self.device)
            out = torch.empty((members, count), dtype=torch.float64, device=self.device)
            submit = self.lib.obc2_run_batch if batch else self.lib.obc2_run
            status = submit(
                n,
                mode,
                *((members,) if batch else ()),
                xyz.data_ptr(),
                None if v is None else v.data_ptr(),
                *(t.data_ptr() for t in self.parameters),
                *self.constants,
                scratch.data_ptr(),
                work,
                out.data_ptr(),
                members * count,
                stream.cuda_stream,
            )
            if status:
                detail = self.lib.obc2_error(status).decode(errors="replace")
                label = "CUDA batch" if batch else "CUDA"
                raise RuntimeError(f"OBC-II {label} launch failed: {detail}")
            # The single blocking copy also surfaces asynchronous device errors.
            data = out.cpu().numpy()
        if batch:
            return data, data[:, 6:11].astype(np.uint8), data[:, 3:6]
        row = data[0]
        return row, row[6:11].astype(np.uint8), row[3:6]

    def batch_width(self, need_forces: bool) -> int:
        mode = _Mode.FORCE if need_forces else _Mode.ENERGY
        work = self.lib.obc2_workspace_bytes(self.n, mode)
        if not work:
            raise RuntimeError("Invalid native CUDA OBC-II workspace size.")
        return min(
            65535,
            self.budget.pair_graph_members(
                self.n, derivative_order=int(mode), native_workspace_bytes=work
            ),
        )

    def evaluate_batch(self, positions, need_forces):
        """One bounded member-major launch sequence, including a one-member tail."""
        if positions.ndim != 3:
            raise ValueError("CUDA OBC-II batches require positions shaped (B, N, 3).")
        mode = _Mode.FORCE if need_forces else _Mode.ENERGY
        z, failed, margins = self._run(mode, positions)
        forces = z[:, _HEADER:].reshape(len(z), self.n, 3) if need_forces else None
        return z[:, 0], z[:, 1], z[:, 2], forces, failed, margins

    def evaluate(self, positions, need_forces):
        mode = _Mode.FORCE if need_forces else _Mode.ENERGY
        z, failed, margins = self._run(mode, positions)
        forces = z[_HEADER:].reshape(1, self.n, 3) if need_forces else None
        return z[:1], z[1:2], z[2:3], forces, failed[None, :], margins[None, :]

    def hessian(self, positions):
        z, failed, margins = self._run(_Mode.HESSIAN, positions)
        return z[_HEADER:].reshape(3 * self.n, 3 * self.n), failed, margins

    def directional(self, positions, direction):
        z, failed, margins = self._run(_Mode.HVP, positions, direction)
        split = _HEADER + 3 * self.n
        return (
            float(z[0]),
            z[_HEADER:split].reshape(self.n, 3),
            z[split:],
            failed,
            margins,
        )
