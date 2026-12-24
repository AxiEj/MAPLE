"""Pure C-ABI native CUDA C++ backend for matrix-free ddPCM (lmax=5).

Compiles ``ddpcm_cuda_kernels.cu`` once per source SHA-256 and GPU SM
architecture into ``~/.cache/maple_solvation_cuda/`` using ``nvcc`` (zero
PyTorch C++ ABI dependency, zero ``ninja`` dependency), and invokes the
compiled kernels directly on PyTorch's active CUDA stream via ``ctypes``.

Automatically falls back to Triton/PyTorch whenever CUDA or ``nvcc`` is
unavailable, or for non-lmax=5 / ``P > 590`` configurations.
"""

from __future__ import annotations

import ctypes
import functools
import threading
from pathlib import Path
from typing import Any

import torch

from .._native_cuda import load_cuda_library, on_tensor_device

_CU_PATH = Path(__file__).with_name("ddpcm_cuda_kernels.cu")
_MAX_SUPPORTED_P = 590


def _load_cuda_lib(device: torch.device | str | int | None = None) -> ctypes.CDLL | None:
    return load_cuda_library(_CU_PATH, "MAPLE_DISABLE_CUDA_DDPCM", device)


def cuda_ddpcm_available(device: torch.device | str | int | None = None) -> bool:
    # Missing prerequisites return None; a broken build is not unavailability.
    return (_load_cuda_lib() if device is None else _load_cuda_lib(device)) is not None


def _ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(t.data_ptr()))


def _stream_ptr(device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))


@on_tensor_device
def cuda_build_overlap_tables(
    centres: torch.Tensor,
    radii: torch.Tensor,
    eta: float,
    safety_bohr: float = 1.0e-4,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor, int]:
    """Build exact forward & reverse overlap tables in one native CUDA kernel (~0.03 ms)."""
    lib = _load_cuda_lib()
    assert lib is not None
    B, N, _ = centres.shape
    device = centres.device
    dtype = centres.dtype
    if N <= 1:
        empty_i = torch.zeros((N, 0), dtype=torch.long, device=device)
        empty_v = torch.zeros((N, 0), dtype=torch.bool, device=device)
        return empty_i, empty_v, 0, empty_i, empty_v, 0

    centres_c = centres.contiguous()
    radii_c = radii.contiguous()
    raw_nbr_idx = torch.empty((N, N), dtype=torch.int64, device=device)
    raw_nbr_val = torch.empty((N, N), dtype=torch.uint8, device=device)
    raw_rev_idx = torch.empty((N, N), dtype=torch.int64, device=device)
    raw_rev_val = torch.empty((N, N), dtype=torch.uint8, device=device)
    d_meta = torch.empty(3, dtype=torch.int32, device=device)
    h_meta = (ctypes.c_int32 * 3)()

    fn = (
        lib.ddpcm_build_overlap_tables_f64
        if dtype is torch.float64
        else lib.ddpcm_build_overlap_tables_f32
    )
    err = fn(
        _ptr(centres_c),
        _ptr(radii_c),
        _ptr(raw_nbr_idx),
        _ptr(raw_nbr_val),
        _ptr(raw_rev_idx),
        _ptr(raw_rev_val),
        _ptr(d_meta),
        h_meta,
        ctypes.c_int(B),
        ctypes.c_int(N),
        ctypes.c_double(eta),
        ctypes.c_double(safety_bohr),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"ddpcm_build_overlap_tables CUDA error code {err}")
    k_fwd = int(h_meta[0])
    k_rev = int(h_meta[1])
    coincident = int(h_meta[2])
    if coincident:
        raise RuntimeError("two distinct ddPCM sphere centres coincide.")

    if k_fwd == 0:
        nbr_idx = torch.zeros((N, 0), dtype=torch.long, device=device)
        nbr_val_u8 = torch.zeros((N, 0), dtype=torch.uint8, device=device)
    else:
        nbr_idx = torch.empty((N, k_fwd), dtype=torch.int64, device=device)
        nbr_val_u8 = torch.empty((N, k_fwd), dtype=torch.uint8, device=device)
        err = lib.ddpcm_compact_table(
            _ptr(raw_nbr_idx),
            _ptr(raw_nbr_val),
            _ptr(nbr_idx),
            _ptr(nbr_val_u8),
            ctypes.c_int(N),
            ctypes.c_int(k_fwd),
            _stream_ptr(device),
        )
        if err != 0:
            raise RuntimeError(f"ddpcm_compact_table CUDA error code {err}")

    if k_rev == 0:
        rev_idx = torch.zeros((N, 0), dtype=torch.long, device=device)
        rev_val_u8 = torch.zeros((N, 0), dtype=torch.uint8, device=device)
    else:
        rev_idx = torch.empty((N, k_rev), dtype=torch.int64, device=device)
        rev_val_u8 = torch.empty((N, k_rev), dtype=torch.uint8, device=device)
        err = lib.ddpcm_compact_table(
            _ptr(raw_rev_idx),
            _ptr(raw_rev_val),
            _ptr(rev_idx),
            _ptr(rev_val_u8),
            ctypes.c_int(N),
            ctypes.c_int(k_rev),
            _stream_ptr(device),
        )
        if err != 0:
            raise RuntimeError(f"ddpcm_compact_table CUDA error code {err}")

    return nbr_idx, nbr_val_u8.to(torch.bool), k_fwd, rev_idx, rev_val_u8.to(torch.bool), k_rev


class _CudaScratchPool(threading.local):
    """One reusable workspace per thread, device and dtype, on its allocating stream."""

    def __init__(self) -> None:
        self._bufs: dict[tuple[torch.device, torch.dtype], tuple[int, dict[str, torch.Tensor]]] = {}

    def get(
        self, B: int, N: int, P: int, dtype: torch.dtype, device: torch.device
    ) -> dict[str, torch.Tensor]:
        restart = 40
        key = (device, dtype)
        D = N * 36
        need_v = (restart + 1) * B * D
        need_vec = B * D
        need_ugrid = B * N * P
        need_h = B * restart
        need_col = B * (restart + 1)
        need_aux = B * (restart * restart + 4 * restart + 2)
        need_res = max(2 * B, 16)
        need_greg = B * N * 3 * 36
        need_girr = B * N * 3 * 49
        need_act = B * N * 512
        need_bn = B * N
        # ctypes releases the GIL and kernels may outlive the call. Never
        # reuse scratch from another stream; retain only the most recent one.
        stream = torch.cuda.current_stream(device).cuda_stream
        previous = self._bufs.get(key)
        entry = previous[1] if previous is not None and previous[0] == stream else None
        if (
            entry is None
            or entry["V"].numel() < need_v
            or entry["ugrid"].numel() < need_ugrid
            or entry["h1"].numel() < need_h
            or entry["gmres_aux"].numel() < need_aux
            or entry["res_buf"].numel() < need_res
            or entry["gcoeff_irr"].numel() < need_girr
            or entry["act_pk"].numel() < need_act
            or entry["act_off"].numel() < need_bn
        ):
            entry = {
                "V": torch.empty(need_v, dtype=dtype, device=device),
                "z": torch.empty(need_vec, dtype=dtype, device=device),
                "w": torch.empty(need_vec, dtype=dtype, device=device),
                "rhs": torch.empty(need_vec, dtype=dtype, device=device),
                "ugrid": torch.empty(need_ugrid, dtype=dtype, device=device),
                "mu_grid_w": torch.empty(need_ugrid, dtype=dtype, device=device),
                "u_weight": torch.empty(need_ugrid, dtype=dtype, device=device),
                "a_weight": torch.empty(need_ugrid, dtype=dtype, device=device),
                "lam_grid": torch.empty(need_ugrid, dtype=dtype, device=device),
                "x_scaled": torch.empty(need_vec, dtype=dtype, device=device),
                "gcoeff_reg": torch.empty(need_greg, dtype=dtype, device=device),
                "gcoeff_irr": torch.empty(need_girr, dtype=dtype, device=device),
                "act_pk": torch.empty(need_act, dtype=torch.int32, device=device),
                "act_chi": torch.empty(need_act, dtype=dtype, device=device),
                "act_off": torch.empty(need_bn, dtype=torch.int32, device=device),
                "act_cnt": torch.empty(need_bn, dtype=torch.int32, device=device),
                "act_meta": torch.empty(4, dtype=torch.int32, device=device),
                "h1": torch.empty(need_h, dtype=torch.float64, device=device),
                "h2": torch.empty(need_h, dtype=torch.float64, device=device),
                "col": torch.empty(need_col, dtype=torch.float64, device=device),
                "ysol": torch.empty(need_h, dtype=torch.float64, device=device),
                "gmres_aux": torch.empty(need_aux, dtype=torch.float64, device=device),
                "res_buf": torch.empty(need_res, dtype=torch.float64, device=device),
                "topo": torch.empty(8, dtype=torch.int32, device=device),
            }
            self._bufs[key] = (stream, entry)
        return entry


_SCRATCH = _CudaScratchPool()


@on_tensor_device
def cuda_primal_solve(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    design: torch.Tensor,
    single_scale: torch.Tensor,
    double_scale: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor,
    nbr_idx: torch.Tensor,
    nbr_valid: torch.Tensor,
    *,
    eta: float,
    dielectric: float,
    solve_tol: float,
    topo_margin: float,
    check_topo: bool,
    v0_init: torch.Tensor | None = None,
    x_init: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run full native CUDA C++ primal setup + R_eps + L solve (lmax=5, P<=590)."""
    lib = _load_cuda_lib()
    assert lib is not None
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    K = int(nbr_idx.shape[1])
    assert P <= _MAX_SUPPORTED_P
    dtype = centres.dtype
    device = centres.device

    centres = centres.contiguous()
    radii = radii.contiguous()
    directions = directions.contiguous()
    weights = weights.contiguous()
    design = design.contiguous()
    single_scale = single_scale.contiguous()
    double_scale = double_scale.contiguous()
    charges = charges.contiguous()
    dipoles = dipoles.contiguous()
    nbr_idx_c = nbr_idx.contiguous()
    nbr_val_u8 = nbr_valid.to(torch.uint8).contiguous()
    v0_init_c = None if v0_init is None else v0_init.contiguous()
    x_init_c = None if x_init is None else x_init.contiguous()
    v0_init_ptr = ctypes.c_void_p(0) if v0_init_c is None else _ptr(v0_init_c)
    x_init_ptr = ctypes.c_void_p(0) if x_init_c is None else _ptr(x_init_c)

    ui = torch.empty((B, N, P), dtype=dtype, device=device)
    inv_norm = torch.empty((B, N, P), dtype=dtype, device=device)
    exp_idx = torch.empty((B, N, P), dtype=torch.int32, device=device)
    n_exp = torch.empty((B, N), dtype=torch.int32, device=device)
    flat_xyz = torch.empty((B, N * P, 3), dtype=dtype, device=device)
    flat_atom = torch.empty((B, N * P), dtype=torch.int32, device=device)
    flat_p = torch.empty((B, N * P), dtype=torch.int32, device=device)
    flat_off = torch.empty((B, N), dtype=torch.int32, device=device)
    flat_cnt = torch.empty((B,), dtype=torch.int32, device=device)
    d_diag = torch.empty((B, N, 36, 36), dtype=dtype, device=device)
    lu_f = torch.empty((B, N, 36, 36), dtype=dtype, device=device)
    lu_p = torch.empty((B, N, 36), dtype=torch.int32, device=device)
    phi = torch.empty((B, N, P), dtype=dtype, device=device)
    b_rhs = torch.empty((B, N, 36), dtype=dtype, device=device)
    v0 = torch.empty((B, N, 36), dtype=dtype, device=device)
    y_sol = torch.empty((B, N, 36), dtype=dtype, device=device)
    x_sol = torch.empty((B, N, 36), dtype=dtype, device=device)
    f_tot = torch.empty((B, N, P), dtype=dtype, device=device)

    sc = _SCRATCH.get(B, N, P, dtype, device)
    h_topo = (ctypes.c_int32 * 6)()
    h_reps_res = (ctypes.c_double * B)()
    h_l_res = (ctypes.c_double * B)()

    fn = (
        lib.ddpcm_primal_solve_f64
        if dtype is torch.float64
        else lib.ddpcm_primal_solve_f32
    )
    err = fn(
        _ptr(centres), _ptr(radii), _ptr(directions), _ptr(weights),
        _ptr(design), _ptr(single_scale), _ptr(double_scale),
        _ptr(charges), _ptr(dipoles), _ptr(nbr_idx_c), _ptr(nbr_val_u8),
        v0_init_ptr, x_init_ptr,
        _ptr(ui), _ptr(inv_norm), _ptr(exp_idx), _ptr(n_exp),
        _ptr(flat_xyz), _ptr(flat_atom), _ptr(flat_p), _ptr(flat_off), _ptr(flat_cnt),
        _ptr(d_diag), _ptr(lu_f), _ptr(lu_p),
        _ptr(phi), _ptr(b_rhs), _ptr(v0), _ptr(y_sol), _ptr(x_sol), _ptr(f_tot),
        _ptr(sc["V"]), _ptr(sc["z"]), _ptr(sc["w"]), _ptr(sc["rhs"]), _ptr(sc["ugrid"]),
        _ptr(sc["act_pk"]), _ptr(sc["act_chi"]), _ptr(sc["act_off"]), _ptr(sc["act_cnt"]), _ptr(sc["act_meta"]),
        _ptr(sc["h1"]), _ptr(sc["h2"]), _ptr(sc["col"]), _ptr(sc["ysol"]),
        _ptr(sc["gmres_aux"]), _ptr(sc["res_buf"]),
        _ptr(sc["topo"]), h_topo, h_reps_res, h_l_res,
        ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(P), ctypes.c_int(K),
        ctypes.c_int(int(sc["act_pk"].numel())),
        ctypes.c_double(eta), ctypes.c_double(dielectric),
        ctypes.c_double(solve_tol), ctypes.c_double(topo_margin),
        ctypes.c_int(1 if check_topo else 0),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"ddpcm_primal_solve CUDA error code {err}")

    return {
        "ui": ui,
        "inv_norm": inv_norm,
        "exp_idx": exp_idx,
        "n_exp": n_exp,
        "flat_xyz": flat_xyz,
        "flat_atom": flat_atom,
        "flat_p": flat_p,
        "flat_off": flat_off,
        "flat_cnt": flat_cnt,
        "d_diag": d_diag,
        "lu_f": lu_f,
        "lu_p": lu_p,
        "phi": phi,
        "b": b_rhs,
        "v0": v0,
        "y": y_sol,
        "x": x_sol,
        "f_tot": f_tot,
        "topo_flags": tuple(int(h_topo[k]) for k in range(6)),
        "reps_residuals": torch.tensor(
            [float(h_reps_res[b]) for b in range(B)], dtype=dtype, device=device
        ),
        "l_residuals": torch.tensor(
            [float(h_l_res[b]) for b in range(B)], dtype=dtype, device=device
        ),
    }


@on_tensor_device
def cuda_adjoint_solve(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    design: torch.Tensor,
    single_scale: torch.Tensor,
    double_scale: torch.Tensor,
    rev_idx: torch.Tensor,
    rev_valid: torch.Tensor,
    ui: torch.Tensor,
    inv_norm: torch.Tensor,
    exp_idx: torch.Tensor,
    n_exp: torch.Tensor,
    flat_xyz: torch.Tensor,
    flat_atom: torch.Tensor,
    flat_off: torch.Tensor,
    flat_cnt: torch.Tensor,
    d_diag: torch.Tensor,
    lu_f: torch.Tensor,
    lu_p: torch.Tensor,
    rhs_mu: torch.Tensor,
    *,
    eta: float,
    dielectric: float,
    solve_tol: float,
    mu_init: torch.Tensor | None = None,
    lam_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Run native CUDA C++ adjoint solves ``L^T mu = rhs_mu``, ``R_eps^T lam = mu``, ``alpha = mu - c lam``."""
    lib = _load_cuda_lib()
    assert lib is not None
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    Kr = int(rev_idx.shape[1])
    dtype = centres.dtype
    device = centres.device

    centres_c = centres.contiguous()
    radii_c = radii.contiguous()
    dirs_c = directions.contiguous()
    weights_c = weights.contiguous()
    design_c = design.contiguous()
    single_c = single_scale.contiguous()
    double_c = double_scale.contiguous()
    rhs_mu_c = rhs_mu.contiguous()
    rev_idx_c = rev_idx.contiguous()
    rev_val_u8 = rev_valid.to(torch.uint8).contiguous()
    mu_init_c = None if mu_init is None else mu_init.contiguous()
    lam_init_c = None if lam_init is None else lam_init.contiguous()
    mu_init_ptr = ctypes.c_void_p(0) if mu_init_c is None else _ptr(mu_init_c)
    lam_init_ptr = ctypes.c_void_p(0) if lam_init_c is None else _ptr(lam_init_c)

    mu = torch.empty((B, N, 36), dtype=dtype, device=device)
    lam = torch.empty((B, N, 36), dtype=dtype, device=device)
    alpha = torch.empty((B, N, 36), dtype=dtype, device=device)

    sc = _SCRATCH.get(B, N, P, dtype, device)
    h_mu_res = (ctypes.c_double * B)()
    h_lam_res = (ctypes.c_double * B)()

    fn = (
        lib.ddpcm_adjoint_solve_f64
        if dtype is torch.float64
        else lib.ddpcm_adjoint_solve_f32
    )
    err = fn(
        _ptr(centres_c), _ptr(radii_c), _ptr(dirs_c), _ptr(weights_c),
        _ptr(design_c), _ptr(single_c), _ptr(double_c),
        _ptr(rev_idx_c), _ptr(rev_val_u8),
        _ptr(ui), _ptr(inv_norm), _ptr(exp_idx), _ptr(n_exp),
        _ptr(flat_xyz), _ptr(flat_atom), _ptr(flat_off), _ptr(flat_cnt),
        _ptr(d_diag), _ptr(lu_f), _ptr(lu_p),
        _ptr(rhs_mu_c), mu_init_ptr, lam_init_ptr,
        _ptr(mu), _ptr(lam), _ptr(alpha),
        _ptr(sc["V"]), _ptr(sc["z"]), _ptr(sc["w"]), _ptr(sc["ugrid"]),
        _ptr(sc["act_pk"]), _ptr(sc["act_chi"]), _ptr(sc["act_off"]), _ptr(sc["act_cnt"]), _ptr(sc["act_meta"]),
        _ptr(sc["h1"]), _ptr(sc["h2"]), _ptr(sc["col"]), _ptr(sc["ysol"]),
        _ptr(sc["gmres_aux"]), _ptr(sc["res_buf"]), _ptr(sc["topo"]),
        h_mu_res, h_lam_res,
        ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(P), ctypes.c_int(Kr),
        ctypes.c_int(int(sc["act_pk"].numel())),
        ctypes.c_double(eta), ctypes.c_double(dielectric), ctypes.c_double(solve_tol),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"ddpcm_adjoint_solve CUDA error code {err}")
    max_res = max(
        max(float(h_mu_res[b]) for b in range(B)),
        max(float(h_lam_res[b]) for b in range(B)),
    )
    return mu, lam, alpha, max_res


@on_tensor_device
def cuda_first_order_grads_fused(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    design: torch.Tensor,
    single_scale: torch.Tensor,
    double_scale: torch.Tensor,
    dreg: torch.Tensor,
    dirr: torch.Tensor,
    nbr_idx: torch.Tensor,
    nbr_valid: torch.Tensor,
    exp_idx: torch.Tensor,
    n_exp: torch.Tensor,
    flat_xyz: torch.Tensor,
    flat_atom: torch.Tensor,
    flat_p: torch.Tensor,
    flat_cnt: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor,
    ui: torch.Tensor,
    phi: torch.Tensor,
    f_tot: torch.Tensor,
    x_in: torch.Tensor,
    v0_in: torch.Tensor,
    mu_in: torch.Tensor,
    lam_in: torch.Tensor,
    alpha_in: torch.Tensor,
    *,
    eta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact 1st-order gradients ``(gc, gq, gd)`` with fused GPU grad-prep (zero Python/ATen overhead)."""
    lib = _load_cuda_lib()
    assert lib is not None
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    K = int(nbr_idx.shape[1])
    dtype = centres.dtype
    device = centres.device

    centres_c = centres.contiguous()
    radii_c = radii.contiguous()
    dirs_c = directions.contiguous()
    weights_c = weights.contiguous()
    design_c = design.contiguous()
    single_c = single_scale.contiguous()
    double_c = double_scale.contiguous()
    dreg_c = dreg.contiguous()
    dirr_c = dirr.contiguous()
    nbr_idx_c = nbr_idx.contiguous()
    nbr_val_u8 = nbr_valid.to(torch.uint8).contiguous()
    exp_idx_c = exp_idx.contiguous()
    n_exp_c = n_exp.contiguous()
    flat_xyz_c = flat_xyz.contiguous()
    flat_atom_c = flat_atom.contiguous()
    flat_p_c = flat_p.contiguous()
    flat_cnt_c = flat_cnt.contiguous()
    charges_c = charges.contiguous()
    dipoles_c = dipoles.contiguous()
    ui_c = ui.contiguous()
    phi_c = phi.contiguous()
    f_tot_c = f_tot.contiguous()
    x_c = x_in.contiguous()
    v0_c = v0_in.contiguous()
    mu_c = mu_in.contiguous()
    lam_c = lam_in.contiguous()
    alpha_c = alpha_in.contiguous()

    sc = _SCRATCH.get(B, N, P, dtype, device)
    gc_f64 = torch.empty((B, N, 3), dtype=torch.float64, device=device)
    gq_f64 = torch.empty((B, N), dtype=torch.float64, device=device)
    gd_f64 = torch.empty((B, N, 3), dtype=torch.float64, device=device)

    fn = (
        lib.ddpcm_first_order_grads_fused_f64
        if dtype is torch.float64
        else lib.ddpcm_first_order_grads_fused_f32
    )
    err = fn(
        _ptr(centres_c), _ptr(radii_c), _ptr(dirs_c), _ptr(weights_c),
        _ptr(design_c), _ptr(single_c), _ptr(double_c),
        _ptr(dreg_c), _ptr(dirr_c),
        _ptr(nbr_idx_c), _ptr(nbr_val_u8),
        _ptr(exp_idx_c), _ptr(n_exp_c),
        _ptr(flat_xyz_c), _ptr(flat_atom_c), _ptr(flat_p_c), _ptr(flat_cnt_c),
        _ptr(charges_c), _ptr(dipoles_c),
        _ptr(ui_c), _ptr(phi_c), _ptr(f_tot_c),
        _ptr(x_c), _ptr(v0_c), _ptr(mu_c), _ptr(lam_c), _ptr(alpha_c),
        _ptr(sc["mu_grid_w"]), _ptr(sc["u_weight"]), _ptr(sc["a_weight"]), _ptr(sc["lam_grid"]),
        _ptr(sc["x_scaled"]), _ptr(sc["gcoeff_reg"]), _ptr(sc["gcoeff_irr"]),
        _ptr(gc_f64), _ptr(gq_f64), _ptr(gd_f64),
        ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(P), ctypes.c_int(K),
        ctypes.c_double(eta),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"ddpcm_first_order_grads_fused CUDA error code {err}")
    return gc_f64.to(dtype), gq_f64.to(dtype), gd_f64.to(dtype)


@on_tensor_device
def cuda_point_source_bwd(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor,
    weight: torch.Tensor,
    flat_xyz: torch.Tensor,
    flat_atom: torch.Tensor,
    flat_p: torch.Tensor,
    flat_cnt: torch.Tensor,
    exp_idx: torch.Tensor,
    n_exp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Point-source VJP for FP32 weights supported on the exposed grid."""
    lib = _load_cuda_lib()
    assert lib is not None
    B, N, _ = centres.shape
    P = int(weight.shape[-1])
    dtype, device = centres.dtype, centres.device
    if dtype is not torch.float32:
        raise TypeError("Native point-source tangent VJP requires float32 inputs.")
    gc = torch.empty((B, N, 3), dtype=torch.float64, device=device)
    gq = torch.empty((B, N), dtype=torch.float64, device=device)
    gd = torch.empty((B, N, 3), dtype=torch.float64, device=device)
    # Retain any contiguous copies until both gathers have been enqueued.
    args = tuple(
        t.contiguous()
        for t in (
            centres, radii, directions, charges, dipoles, weight, exp_idx, n_exp,
            flat_xyz, flat_atom, flat_p, flat_cnt,
        )
    )
    err = lib.ddpcm_point_source_bwd_f32(
        *map(_ptr, args),
        _ptr(gc), _ptr(gq), _ptr(gd), ctypes.c_int(B), ctypes.c_int(N),
        ctypes.c_int(P), _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"ddpcm_point_source_bwd CUDA error code {err}")
    return gc.to(dtype), gq.to(dtype), gd.to(dtype)


def _share_overlap_table(
    centres: torch.Tensor, points: int, neighbours: int, capacity: int,
) -> bool:
    """Only identical copies may read one point table for an entire L or Lᵀ solve."""
    B, N, _ = centres.shape
    if (
        centres.dtype is not torch.float32 or points != 194 or B < 2 or B * N < 1024
        or N > 65536 or not 0 < N * points * neighbours <= capacity
    ):
        return False
    bits = centres.view(torch.int32)
    return torch.equal(bits, bits[:1].expand_as(bits))


@on_tensor_device
def cuda_linear_solve(
    op_kind: int,
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    design: torch.Tensor,
    single_scale: torch.Tensor,
    double_scale: torch.Tensor,
    idx_tbl: torch.Tensor,
    val_tbl: torch.Tensor,
    ui: torch.Tensor,
    inv_norm: torch.Tensor,
    exp_idx: torch.Tensor,
    n_exp: torch.Tensor,
    flat_xyz: torch.Tensor,
    flat_atom: torch.Tensor,
    flat_off: torch.Tensor,
    flat_cnt: torch.Tensor,
    d_diag: torch.Tensor,
    lu_f: torch.Tensor,
    lu_p: torch.Tensor,
    rhs: torch.Tensor,
    *,
    eta: float,
    dielectric: float,
    tol: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve one batched linear system (0=R_eps, 1=R_eps^T, 2=L, 3=L^T) via native C++ GMRES."""
    lib = _load_cuda_lib()
    assert lib is not None
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    K = int(idx_tbl.shape[1])
    dtype = centres.dtype
    device = centres.device

    centres_c = centres.contiguous()
    radii_c = radii.contiguous()
    dirs_c = directions.contiguous()
    weights_c = weights.contiguous()
    design_c = design.contiguous()
    single_c = single_scale.contiguous()
    double_c = double_scale.contiguous()
    idx_c = idx_tbl.contiguous()
    val_u8 = val_tbl.to(torch.uint8).contiguous()
    ui_c = ui.contiguous()
    inv_norm_c = inv_norm.contiguous()
    exp_idx_c = exp_idx.contiguous()
    n_exp_c = n_exp.contiguous()
    flat_xyz_c = flat_xyz.contiguous()
    flat_atom_c = flat_atom.contiguous()
    flat_off_c = flat_off.contiguous()
    flat_cnt_c = flat_cnt.contiguous()
    d_diag_c = d_diag.contiguous()
    lu_f_c = lu_f.contiguous()
    lu_p_c = lu_p.contiguous()
    rhs_c = rhs.contiguous()

    x_out = torch.empty((B, N, 36), dtype=dtype, device=device)
    sc = _SCRATCH.get(B, N, P, dtype, device)
    h_res = (ctypes.c_double * B)()

    # Hessian copies can share geometry, never source values or Krylov vectors.
    # Radii and directions are common; compact nodes are in canonical order.
    # Compare the actual FP32 coordinate bits, not a distance or a batch label.
    shared_geometry = False
    # The paired transpose keeps two 36-term accumulators per thread.
    # For small batches the reduced parallelism costs more than recomputing.
    enough_work = (op_kind == 0 and B * N >= 384) or (op_kind == 1 and B * N >= 1024)
    if enough_work and dtype is torch.float32 and P == 194 and B % 2 == 0:
        bits = centres_c.view(torch.int32)
        shared_geometry = torch.equal(bits[::2], bits[1::2])
    elif op_kind in (2, 3):
        shared_geometry = _share_overlap_table(centres_c, P, K, sc["act_pk"].numel())

    fn = (
        lib.ddpcm_linear_solve_f64
        if dtype is torch.float64
        else lib.ddpcm_linear_solve_f32
    )
    err = fn(
        ctypes.c_int(op_kind),
        _ptr(centres_c),
        _ptr(radii_c),
        _ptr(dirs_c),
        _ptr(weights_c),
        _ptr(design_c),
        _ptr(single_c),
        _ptr(double_c),
        _ptr(idx_c),
        _ptr(val_u8),
        _ptr(ui_c),
        _ptr(inv_norm_c),
        _ptr(exp_idx_c),
        _ptr(n_exp_c),
        _ptr(flat_xyz_c),
        _ptr(flat_atom_c),
        _ptr(flat_off_c),
        _ptr(flat_cnt_c),
        _ptr(d_diag_c),
        _ptr(lu_f_c),
        _ptr(lu_p_c),
        _ptr(rhs_c),
        _ptr(x_out),
        _ptr(sc["V"]),
        _ptr(sc["z"]),
        _ptr(sc["w"]),
        _ptr(sc["ugrid"]),
        _ptr(sc["act_pk"]),
        _ptr(sc["act_chi"]),
        _ptr(sc["act_off"]),
        _ptr(sc["act_cnt"]),
        _ptr(sc["act_meta"]),
        _ptr(sc["h1"]),
        _ptr(sc["h2"]),
        _ptr(sc["col"]),
        _ptr(sc["ysol"]),
        _ptr(sc["gmres_aux"]),
        _ptr(sc["res_buf"]),
        _ptr(sc["topo"]),
        h_res,
        ctypes.c_int(B),
        ctypes.c_int(N),
        ctypes.c_int(P),
        ctypes.c_int(K),
        ctypes.c_int(int(sc["act_pk"].numel())),
        ctypes.c_double(eta),
        ctypes.c_double(dielectric),
        ctypes.c_double(tol),
        ctypes.c_int(shared_geometry),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"ddpcm_linear_solve CUDA error code {err}")
    res = torch.tensor([float(h_res[b]) for b in range(B)], dtype=dtype, device=device)
    return x_out, res


@functools.lru_cache(maxsize=16)
def get_regular_hessian_matrix(
    lmax: int, dtype_name: str, device_name: str
) -> torch.Tensor:
    """Return ``H_reg (6, Q, Q_low)`` for 2nd derivatives of regular solid harmonics."""
    from .ddpcm_triton import get_regular_gradient_matrix

    g_reg = get_regular_gradient_matrix(lmax, dtype_name, device_name)  # (3, Q, Q)
    q_low = (max(lmax - 2, 0) + 1) ** 2
    sym_pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    h_list = [(g_reg[b] @ g_reg[a])[:, :q_low] for (a, b) in sym_pairs]
    return torch.stack(h_list, dim=0).contiguous()


@on_tensor_device
def cuda_dt_offdiag_jvp(
    centres: torch.Tensor,
    dot_c: torch.Tensor,
    radii: torch.Tensor,
    double_scale: torch.Tensor,
    dirr: torch.Tensor,
    lam_grid: torch.Tensor,
    flat_xyz: torch.Tensor,
    flat_atom: torch.Tensor,
    flat_p: torch.Tensor,
    flat_cnt: torch.Tensor,
) -> torch.Tensor:
    """Compute ``double_scale * (dot D_off^T) lam`` at 100% occupancy on flat exposed nodes."""
    lib = _load_cuda_lib()
    assert lib is not None
    B, N, _ = centres.shape
    P = int(lam_grid.shape[2])
    dtype = centres.dtype
    device = centres.device

    centres_c = centres.contiguous()
    dot_c_c = dot_c.contiguous()
    radii_c = radii.contiguous()
    double_c = double_scale.contiguous()
    dirr_c = dirr.contiguous()
    lam_grid_c = lam_grid.contiguous()
    flat_xyz_c = flat_xyz.contiguous()
    flat_atom_c = flat_atom.contiguous()
    flat_p_c = flat_p.contiguous()
    flat_cnt_c = flat_cnt.contiguous()

    out_f64 = torch.empty((B, N, 36), dtype=torch.float64, device=device)
    fn = (
        lib.ddpcm_dt_offdiag_jvp_f64
        if dtype is torch.float64
        else lib.ddpcm_dt_offdiag_jvp_f32
    )
    err = fn(
        _ptr(centres_c),
        _ptr(dot_c_c),
        _ptr(radii_c),
        _ptr(double_c),
        _ptr(dirr_c),
        _ptr(lam_grid_c),
        _ptr(flat_xyz_c),
        _ptr(flat_atom_c),
        _ptr(flat_p_c),
        _ptr(flat_cnt_c),
        _ptr(out_f64),
        ctypes.c_int(B),
        ctypes.c_int(N),
        ctypes.c_int(P),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"ddpcm_dt_offdiag_jvp CUDA error code {err}")
    return out_f64.to(dtype)


@on_tensor_device
def cuda_overlap_tangents_jvp(
    centres: torch.Tensor,
    dot_c: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    design: torch.Tensor,
    single_scale: torch.Tensor,
    dreg: torch.Tensor,
    nbr_idx: torch.Tensor,
    nbr_valid: torch.Tensor,
    x_scaled: torch.Tensor,
    gcoeff_reg: torch.Tensor,
    mu_grid_w: torch.Tensor,
    *,
    eta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact ``(dot_u, dot_Lx, dot_LTmu)`` in ONE native CUDA C++ kernel (~0.4 ms)."""
    lib = _load_cuda_lib()
    assert lib is not None
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    K = int(nbr_idx.shape[1])
    dtype = centres.dtype
    device = centres.device
    if K == 0:
        return (
            torch.zeros((B, N, P), dtype=dtype, device=device),
            torch.zeros((B, N, 36), dtype=dtype, device=device),
            torch.zeros((B, N, 36), dtype=dtype, device=device),
        )

    centres_c = centres.contiguous()
    dot_c_c = dot_c.contiguous()
    radii_c = radii.contiguous()
    dirs_c = directions.contiguous()
    weights_c = weights.contiguous()
    design_c = design.contiguous()
    single_c = single_scale.contiguous()
    dreg_c = dreg.contiguous()
    nbr_idx_c = nbr_idx.contiguous()
    nbr_val_u8 = nbr_valid.to(torch.uint8).contiguous()
    xs_c = x_scaled.contiguous()
    greg_c = gcoeff_reg.contiguous()
    mu_gw_c = mu_grid_w.contiguous()

    dot_u = torch.empty((B, N, P), dtype=dtype, device=device)
    dot_lx = torch.empty((B, N, 36), dtype=dtype, device=device)
    dot_ltmu_f64 = torch.empty((B, N, 36), dtype=torch.float64, device=device)

    fn = (
        lib.ddpcm_overlap_tangents_jvp_f64
        if dtype is torch.float64
        else lib.ddpcm_overlap_tangents_jvp_f32
    )
    err = fn(
        _ptr(centres_c),
        _ptr(dot_c_c),
        _ptr(radii_c),
        _ptr(dirs_c),
        _ptr(weights_c),
        _ptr(design_c),
        _ptr(single_c),
        _ptr(dreg_c),
        _ptr(nbr_idx_c),
        _ptr(nbr_val_u8),
        _ptr(xs_c),
        _ptr(greg_c),
        _ptr(mu_gw_c),
        _ptr(dot_u),
        _ptr(dot_lx),
        _ptr(dot_ltmu_f64),
        ctypes.c_int(B),
        ctypes.c_int(N),
        ctypes.c_int(P),
        ctypes.c_int(K),
        ctypes.c_double(eta),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"ddpcm_overlap_tangents_jvp CUDA error code {err}")
    return dot_u, dot_lx, dot_ltmu_f64.to(dtype)


@on_tensor_device
def cuda_overlap_hvp(
    centres: torch.Tensor,
    dot_c: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    nbr_idx: torch.Tensor,
    nbr_valid: torch.Tensor,
    mu_grid_w: torch.Tensor,
    dmu_grid_w: torch.Tensor,
    u_weight_fix: torch.Tensor,
    u_weight_tan: torch.Tensor,
    x_scaled: torch.Tensor,
    dx_scaled: torch.Tensor,
    gcoeff_reg: torch.Tensor,
    dgcoeff_reg: torch.Tensor,
    hcoeff_reg: torch.Tensor,
    *,
    eta: float,
) -> torch.Tensor:
    """Compute exact short-range overlap 2nd-order HVP + tangent response in native CUDA C++."""
    lib = _load_cuda_lib()
    assert lib is not None
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    K = int(nbr_idx.shape[1])
    dtype = centres.dtype
    device = centres.device
    if K == 0:
        return torch.zeros((B, N, 3), dtype=dtype, device=device)

    centres_c = centres.contiguous()
    dot_c_c = dot_c.contiguous()
    radii_c = radii.contiguous()
    dirs_c = directions.contiguous()
    nbr_idx_c = nbr_idx.contiguous()
    nbr_val_u8 = nbr_valid.to(torch.uint8).contiguous()
    mu_gw_c = mu_grid_w.contiguous()
    dmu_gw_c = dmu_grid_w.contiguous()
    uf_c = u_weight_fix.contiguous()
    ut_c = u_weight_tan.contiguous()
    xs_c = x_scaled.contiguous()
    dxs_c = dx_scaled.contiguous()
    greg_c = gcoeff_reg.contiguous()
    dgreg_c = dgcoeff_reg.contiguous()
    hreg_c = hcoeff_reg.contiguous()
    zero_grid = torch.zeros((B, N, P), dtype=dtype, device=device)

    hvp_c_f64 = torch.empty((B, N, 3), dtype=torch.float64, device=device)
    fn = (
        lib.ddpcm_overlap_hvp_f64
        if dtype is torch.float64
        else lib.ddpcm_overlap_hvp_f32
    )
    err = fn(
        _ptr(centres_c),
        _ptr(dot_c_c),
        _ptr(radii_c),
        _ptr(dirs_c),
        _ptr(nbr_idx_c),
        _ptr(nbr_val_u8),
        _ptr(mu_gw_c),
        _ptr(dmu_gw_c),
        _ptr(uf_c),
        _ptr(ut_c),
        _ptr(xs_c),
        _ptr(dxs_c),
        _ptr(greg_c),
        _ptr(dgreg_c),
        _ptr(hreg_c),
        _ptr(zero_grid),
        _ptr(hvp_c_f64),
        ctypes.c_int(B),
        ctypes.c_int(N),
        ctypes.c_int(P),
        ctypes.c_int(K),
        ctypes.c_double(eta),
        _stream_ptr(device),
    )
    if err != 0:
        raise RuntimeError(f"ddpcm_overlap_hvp CUDA error code {err}")
    return hvp_c_f64.to(dtype)
