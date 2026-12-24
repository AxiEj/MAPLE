"""Pure C-ABI native CUDA C++ backend for Smooth Lebedev SASA and Smooth SMD/SM8 Tensions.

Compiles ``smooth_sasa_cuda_kernels.cu`` once per source SHA-256 and GPU SM
architecture into ``~/.cache/maple_solvation_cuda/`` using ``nvcc`` (zero
PyTorch C++ ABI dependency, zero ``ninja`` dependency), and invokes the
compiled kernels directly on PyTorch's active CUDA stream via ``ctypes``.

Automatically falls back to Triton / chunked PyTorch whenever CUDA or ``nvcc``
is unavailable, or during second-order ``create_graph=True`` differentiation.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Callable

import torch

from .._native_cuda import load_cuda_library, on_tensor_device
from .smooth_sasa_triton import _smooth_sasa_chunked_torch

_CU_PATH = Path(__file__).with_name("smooth_sasa_cuda_kernels.cu")


def _load_cuda_lib(device: torch.device | str | int | None = None) -> ctypes.CDLL | None:
    return load_cuda_library(_CU_PATH, "MAPLE_DISABLE_CUDA_SASA", device)


def cuda_smooth_sasa_available(device: torch.device | str | int | None = None) -> bool:
    # Missing prerequisites return None; a broken build is not unavailability.
    return (_load_cuda_lib() if device is None else _load_cuda_lib(device)) is not None


def _ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(t.data_ptr()))


def _stream_ptr(device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))


@on_tensor_device
def cuda_sasa_neighbour_table(
    positions: torch.Tensor,
    radii: torch.Tensor,
    width: float,
    *,
    check_finite: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build exact SASA neighbour table on CUDA (~0.02 ms, int64-safe, optional fused finite check)."""
    lib = _load_cuda_lib()
    assert lib is not None
    pos_3d = (positions.unsqueeze(0) if positions.ndim == 2 else positions).contiguous()
    radii_c = radii.contiguous()
    B, N, _ = pos_3d.shape
    device = pos_3d.device
    raw_idx = torch.empty((N, N), dtype=torch.int64, device=device)
    raw_val = torch.empty((N, N), dtype=torch.uint8, device=device)
    d_meta = torch.empty(2, dtype=torch.int32, device=device)
    h_meta = (ctypes.c_int32 * 2)()
    fn = (
        lib.sasa_build_nbr_f64
        if pos_3d.dtype is torch.float64
        else lib.sasa_build_nbr_f32
    )
    err = fn(
        _ptr(pos_3d),
        _ptr(radii_c),
        _ptr(raw_idx),
        _ptr(raw_val),
        _ptr(d_meta),
        h_meta,
        ctypes.c_int(B),
        ctypes.c_int(N),
        ctypes.c_double(width),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"sasa_build_nbr CUDA error code {err}")
    if check_finite and int(h_meta[1]) != 0:
        raise ValueError("positions must be finite.")
    k_max = int(h_meta[0])
    if k_max == 0:
        return (
            torch.zeros((N, 0), dtype=torch.long, device=device),
            torch.zeros((N, 0), dtype=torch.bool, device=device),
            0,
        )
    idx_out = torch.empty((N, k_max), dtype=torch.int64, device=device)
    val_u8 = torch.empty((N, k_max), dtype=torch.uint8, device=device)
    err = lib.sasa_compact_nbr(
        _ptr(raw_idx),
        _ptr(raw_val),
        _ptr(idx_out),
        _ptr(val_u8),
        ctypes.c_int(N),
        ctypes.c_int(k_max),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"sasa_compact_nbr CUDA error code {err}")
    return idx_out, val_u8.to(torch.bool), k_max


@on_tensor_device
def _run_sasa_bwd_cuda(
    positions: torch.Tensor,
    grad_areas: torch.Tensor,
    radii_c: torch.Tensor,
    dirs_c: torch.Tensor,
    weights_c: torch.Tensor,
    idx_c: torch.Tensor,
    val_u8: torch.Tensor,
    width: float,
    unbatched: bool,
) -> torch.Tensor:
    lib = _load_cuda_lib()
    assert lib is not None
    pos_3d = (positions.detach().unsqueeze(0) if unbatched else positions.detach()).contiguous()
    grad_areas_2d = (
        grad_areas.detach().unsqueeze(0) if unbatched else grad_areas.detach()
    ).contiguous()
    B, N, _ = pos_3d.shape
    P = int(dirs_c.shape[0])
    K = int(idx_c.shape[1])
    dtype = pos_3d.dtype
    device = pos_3d.device
    tiny_val = float(torch.finfo(dtype).tiny)

    grad_pos_f64 = torch.empty((B, N, 3), dtype=torch.float64, device=device)
    fn = (
        lib.smooth_sasa_bwd_f64
        if dtype is torch.float64
        else lib.smooth_sasa_bwd_f32
    )
    err = fn(
        _ptr(pos_3d),
        _ptr(radii_c),
        _ptr(dirs_c),
        _ptr(weights_c),
        _ptr(idx_c),
        _ptr(val_u8),
        _ptr(grad_areas_2d),
        _ptr(grad_pos_f64),
        ctypes.c_int(B),
        ctypes.c_int(N),
        ctypes.c_int(P),
        ctypes.c_int(K),
        ctypes.c_double(width),
        ctypes.c_double(tiny_val),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"smooth_sasa_bwd CUDA error code {err}")
    grad_pos = grad_pos_f64.to(dtype=dtype)
    return grad_pos[0] if unbatched else grad_pos


class _CudaSmoothSASABackwardFunction(torch.autograd.Function):
    """Differentiable native CUDA C++ Smooth-SASA backward for exact O(B*N)-VRAM HVP."""

    @staticmethod
    @on_tensor_device
    def forward(
        ctx,
        positions: torch.Tensor,
        grad_areas: torch.Tensor,
        radii_c: torch.Tensor,
        dirs_c: torch.Tensor,
        weights_c: torch.Tensor,
        idx_c: torch.Tensor,
        val_u8: torch.Tensor,
        index_long: torch.Tensor,
        valid_bool: torch.Tensor,
        width: float,
        unbatched: bool,
    ) -> torch.Tensor:
        grad_pos = _run_sasa_bwd_cuda(
            positions, grad_areas, radii_c, dirs_c, weights_c, idx_c, val_u8, width, unbatched
        )
        ctx.save_for_backward(
            positions, grad_areas, radii_c, dirs_c, weights_c, idx_c, val_u8, index_long, valid_bool
        )
        ctx.width = width
        ctx.unbatched = unbatched
        return grad_pos

    @staticmethod
    @on_tensor_device
    def backward(ctx, v_pos: torch.Tensor):
        (
            positions,
            grad_areas,
            radii_c,
            dirs_c,
            weights_c,
            idx_c,
            val_u8,
            index_long,
            valid_bool,
        ) = ctx.saved_tensors
        width = ctx.width
        unbatched = ctx.unbatched

        if torch.is_grad_enabled():
            # 3rd-order fallback via chunked PyTorch
            chunk_p = 256
            p_total = int(dirs_c.shape[0])
            grad_pos_diff = torch.zeros_like(positions)
            for start in range(0, p_total, chunk_p):
                end = min(start + chunk_p, p_total)
                areas_chunk = _smooth_sasa_chunked_torch(
                    positions,
                    radii_c,
                    dirs_c[start:end],
                    weights_c[start:end],
                    index_long,
                    valid_bool,
                    width,
                    chunk_p=end - start,
                )
                g_chunk = torch.autograd.grad(
                    areas_chunk,
                    positions,
                    grad_outputs=grad_areas,
                    create_graph=True,
                    allow_unused=True,
                )[0]
                if g_chunk is not None:
                    grad_pos_diff = grad_pos_diff + g_chunk
            gp, gga = torch.autograd.grad(
                grad_pos_diff,
                (positions, grad_areas),
                grad_outputs=v_pos,
                create_graph=True,
                allow_unused=True,
            )
            return gp, gga, None, None, None, None, None, None, None, None, None

        lib = _load_cuda_lib()
        assert lib is not None
        pos_3d = (positions.detach().unsqueeze(0) if unbatched else positions.detach()).contiguous()
        v_3d = (v_pos.detach().unsqueeze(0) if unbatched else v_pos.detach()).contiguous()
        ga_2d = (grad_areas.detach().unsqueeze(0) if unbatched else grad_areas.detach()).contiguous()
        B, N, _ = pos_3d.shape
        P = int(dirs_c.shape[0])
        K = int(idx_c.shape[1])
        dtype = pos_3d.dtype
        device = pos_3d.device
        tiny_val = float(torch.finfo(dtype).tiny)

        hvp_pos_f64 = torch.empty((B, N, 3), dtype=torch.float64, device=device)
        dot_areas_f64 = torch.empty((B, N), dtype=torch.float64, device=device)
        fn = (
            lib.smooth_sasa_hvp_jvp_f64
            if dtype is torch.float64
            else lib.smooth_sasa_hvp_jvp_f32
        )
        err = fn(
            _ptr(pos_3d),
            _ptr(v_3d),
            _ptr(radii_c),
            _ptr(dirs_c),
            _ptr(weights_c),
            _ptr(idx_c),
            _ptr(val_u8),
            _ptr(ga_2d),
            _ptr(hvp_pos_f64),
            _ptr(dot_areas_f64),
            ctypes.c_int(B),
            ctypes.c_int(N),
            ctypes.c_int(P),
            ctypes.c_int(K),
            ctypes.c_double(width),
            ctypes.c_double(tiny_val),
            _stream_ptr(device),
        )
        if err != 0:
            raise RuntimeError(f"smooth_sasa_hvp_jvp CUDA error code {err}")

        hvp_pos = hvp_pos_f64.to(dtype=dtype)
        dot_areas = dot_areas_f64.to(dtype=dtype)
        if unbatched:
            hvp_pos = hvp_pos[0]
            dot_areas = dot_areas[0]
        return hvp_pos, dot_areas, None, None, None, None, None, None, None, None, None


class _CudaSmoothSASAFunction(torch.autograd.Function):
    @staticmethod
    @on_tensor_device
    def forward(
        ctx,
        positions: torch.Tensor,
        radii: torch.Tensor,
        directions: torch.Tensor,
        weights: torch.Tensor,
        index: torch.Tensor,
        valid: torch.Tensor,
        width: float,
    ) -> torch.Tensor:
        lib = _load_cuda_lib()
        assert lib is not None
        unbatched = positions.ndim == 2
        pos_3d = (positions.unsqueeze(0) if unbatched else positions).contiguous()
        radii_c = radii.contiguous()
        dirs_c = directions.contiguous()
        weights_c = weights.contiguous()
        idx_c = index.contiguous()
        val_u8 = valid.to(torch.uint8).contiguous()

        B, N, _ = pos_3d.shape
        P = int(dirs_c.shape[0])
        K = int(idx_c.shape[1])
        dtype = pos_3d.dtype
        device = pos_3d.device
        tiny_val = float(torch.finfo(dtype).tiny)

        areas_f64 = torch.empty((B, N), dtype=torch.float64, device=device)
        fn = (
            lib.smooth_sasa_fwd_f64
            if dtype is torch.float64
            else lib.smooth_sasa_fwd_f32
        )
        err = fn(
            _ptr(pos_3d),
            _ptr(radii_c),
            _ptr(dirs_c),
            _ptr(weights_c),
            _ptr(idx_c),
            _ptr(val_u8),
            _ptr(areas_f64),
            ctypes.c_int(B),
            ctypes.c_int(N),
            ctypes.c_int(P),
            ctypes.c_int(K),
            ctypes.c_double(width),
            ctypes.c_double(tiny_val),
            _stream_ptr(device),
        )
        if err != 0:
            raise RuntimeError(f"smooth_sasa_fwd CUDA error code {err}")

        areas_2d = areas_f64.to(dtype=dtype)
        areas = areas_2d[0] if unbatched else areas_2d

        ctx.save_for_backward(
            positions, radii_c, dirs_c, weights_c, idx_c, val_u8, index, valid
        )
        ctx.width = float(width)
        ctx.unbatched = unbatched
        return areas

    @staticmethod
    @on_tensor_device
    def backward(ctx, grad_areas: torch.Tensor):
        (
            positions,
            radii_c,
            dirs_c,
            weights_c,
            idx_c,
            val_u8,
            index_long,
            valid_bool,
        ) = ctx.saved_tensors
        width = ctx.width
        unbatched = ctx.unbatched

        if torch.is_grad_enabled():
            # Native CUDA C++ analytical 2nd-order HVP/JVP (zero autograd graph, O(B*N) VRAM!)
            grad_pos = _CudaSmoothSASABackwardFunction.apply(
                positions,
                grad_areas,
                radii_c,
                dirs_c,
                weights_c,
                idx_c,
                val_u8,
                index_long,
                valid_bool,
                width,
                unbatched,
            )
            return grad_pos, None, None, None, None, None, None

        grad_pos = _run_sasa_bwd_cuda(
            positions, grad_areas, radii_c, dirs_c, weights_c, idx_c, val_u8, width, unbatched
        )
        return grad_pos, None, None, None, None, None, None


def smooth_sasa_areas_cuda(
    positions: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    index: torch.Tensor,
    valid: torch.Tensor,
    width: float,
) -> torch.Tensor:
    """Compute smooth SASA areas on CUDA via native CUDA C++ kernels."""
    return _CudaSmoothSASAFunction.apply(
        positions, radii, directions, weights, index, valid, float(width)
    )


class _CudaSmoothTensionsFunction(torch.autograd.Function):
    @staticmethod
    @on_tensor_device
    def forward(
        ctx,
        positions: torch.Tensor,
        tables: Any,
        torch_fallback_fn: Callable[[torch.Tensor, Any], torch.Tensor],
    ) -> torch.Tensor:
        lib = _load_cuda_lib()
        assert lib is not None
        unbatched = positions.ndim == 2
        pos_3d = (positions.unsqueeze(0) if unbatched else positions).contiguous()
        B, N, _ = pos_3d.shape
        dtype = pos_3d.dtype
        device = pos_3d.device

        base = tables.base.contiguous()
        h_coeff = tables.hydrogen_coefficient.contiguous()
        cot_ref = tables.cot_reference.contiguous()
        cot_w = tables.cot_width.contiguous()
        env_ref = tables.environment_reference.contiguous()
        o_coeff = tables.oxygen_coefficient.contiguous()
        s_coeff = tables.sulfur_coefficient.contiguous()
        elem = tables.elem_type_u8.contiguous()

        env_total = torch.empty((B, N), dtype=dtype, device=device)
        oxy_total = torch.empty((B, N), dtype=dtype, device=device)
        tension_out = torch.empty((B, N), dtype=dtype, device=device)
        cn_out = torch.empty((B, N), dtype=dtype, device=device)
        rtkk_out = torch.empty((B, N), dtype=dtype, device=device)

        sig = tables.sigma
        c_cc1 = tables.constants["cc1"]
        c_cc2 = tables.constants["cc2"]
        c_tri = tables.constants["triple"]
        env_w = float(tables.constants["environment_width"])

        fn = (
            lib.smooth_tensions_fwd_f64
            if dtype is torch.float64
            else lib.smooth_tensions_fwd_f32
        )
        err = fn(
            _ptr(pos_3d),
            _ptr(base),
            _ptr(h_coeff),
            _ptr(cot_ref),
            _ptr(cot_w),
            _ptr(env_ref),
            _ptr(o_coeff),
            _ptr(s_coeff),
            _ptr(elem),
            _ptr(env_total),
            _ptr(oxy_total),
            _ptr(tension_out),
            _ptr(cn_out),
            _ptr(rtkk_out),
            ctypes.c_int(B),
            ctypes.c_int(N),
            ctypes.c_double(sig[101]),
            ctypes.c_double(sig[102]),
            ctypes.c_double(sig[105]),
            ctypes.c_double(sig[110]),
            ctypes.c_double(sig[111]),
            ctypes.c_double(sig[116]),
            ctypes.c_double(c_cc1[0]),
            ctypes.c_double(c_cc1[1]),
            ctypes.c_double(c_cc2[0]),
            ctypes.c_double(c_cc2[1]),
            ctypes.c_double(c_tri[0]),
            ctypes.c_double(c_tri[1]),
            ctypes.c_double(env_w),
            _stream_ptr(device),
        )
        if err != 0:
            raise RuntimeError(f"smooth_tensions_fwd CUDA error code {err}")

        ctx.save_for_backward(positions, env_total, oxy_total, cn_out, rtkk_out)
        ctx.tables = tables
        ctx.torch_fallback_fn = torch_fallback_fn
        ctx.unbatched = unbatched
        return tension_out[0] if unbatched else tension_out

    @staticmethod
    @on_tensor_device
    def backward(ctx, grad_tension: torch.Tensor):
        positions, env_total, oxy_total, cn_saved, rtkk_saved = ctx.saved_tensors
        tables = ctx.tables
        unbatched = ctx.unbatched

        if torch.is_grad_enabled():
            # Second-order differentiation (create_graph=True): differentiable PyTorch.
            tensions = ctx.torch_fallback_fn(positions, tables)
            grad_pos = torch.autograd.grad(
                tensions,
                positions,
                grad_outputs=grad_tension,
                create_graph=True,
                allow_unused=True,
            )[0]
            return grad_pos, None, None

        lib = _load_cuda_lib()
        assert lib is not None
        pos_3d = (positions.unsqueeze(0) if unbatched else positions).contiguous()
        gt_2d = (
            grad_tension.unsqueeze(0) if unbatched else grad_tension
        ).contiguous()
        B, N, _ = pos_3d.shape
        dtype = pos_3d.dtype
        device = pos_3d.device

        h_coeff = tables.hydrogen_coefficient.contiguous()
        cot_ref = tables.cot_reference.contiguous()
        cot_w = tables.cot_width.contiguous()
        env_ref = tables.environment_reference.contiguous()
        o_coeff = tables.oxygen_coefficient.contiguous()
        s_coeff = tables.sulfur_coefficient.contiguous()
        elem = tables.elem_type_u8.contiguous()

        grad_pos_f64 = torch.empty((B, N, 3), dtype=torch.float64, device=device)
        adj_total_f64 = torch.empty((B, N), dtype=torch.float64, device=device)
        adj_oxy_f64 = torch.empty((B, N), dtype=torch.float64, device=device)

        sig = tables.sigma
        c_cc1 = tables.constants["cc1"]
        c_cc2 = tables.constants["cc2"]
        c_tri = tables.constants["triple"]
        env_w = float(tables.constants["environment_width"])

        fn = (
            lib.smooth_tensions_bwd_f64
            if dtype is torch.float64
            else lib.smooth_tensions_bwd_f32
        )
        err = fn(
            _ptr(pos_3d),
            _ptr(h_coeff),
            _ptr(cot_ref),
            _ptr(cot_w),
            _ptr(env_ref),
            _ptr(o_coeff),
            _ptr(s_coeff),
            _ptr(elem),
            _ptr(env_total),
            _ptr(oxy_total),
            _ptr(cn_saved),
            _ptr(rtkk_saved),
            _ptr(gt_2d),
            _ptr(grad_pos_f64),
            _ptr(adj_total_f64),
            _ptr(adj_oxy_f64),
            ctypes.c_int(B),
            ctypes.c_int(N),
            ctypes.c_double(sig[101]),
            ctypes.c_double(sig[102]),
            ctypes.c_double(sig[105]),
            ctypes.c_double(sig[110]),
            ctypes.c_double(sig[111]),
            ctypes.c_double(sig[116]),
            ctypes.c_double(c_cc1[0]),
            ctypes.c_double(c_cc1[1]),
            ctypes.c_double(c_cc2[0]),
            ctypes.c_double(c_cc2[1]),
            ctypes.c_double(c_tri[0]),
            ctypes.c_double(c_tri[1]),
            ctypes.c_double(env_w),
            _stream_ptr(device),
        )
        if err != 0:
            raise RuntimeError(f"smooth_tensions_bwd CUDA error code {err}")

        grad_pos = grad_pos_f64.to(dtype=dtype)
        if unbatched:
            grad_pos = grad_pos[0]
        return grad_pos, None, None


def smooth_atomic_tensions_cuda(
    positions: torch.Tensor,
    tables: Any,
    torch_fallback_fn: Callable[[torch.Tensor, Any], torch.Tensor],
) -> torch.Tensor:
    """Compute SMD/SM8 smooth atomic surface tensions on CUDA via native CUDA C++ kernels."""
    return _CudaSmoothTensionsFunction.apply(positions, tables, torch_fallback_fn)


__all__ = [
    "cuda_sasa_neighbour_table",
    "cuda_smooth_sasa_available",
    "smooth_atomic_tensions_cuda",
    "smooth_sasa_areas_cuda",
]
