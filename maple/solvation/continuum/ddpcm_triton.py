"""Fused Triton kernels for matrix-free ddPCM operators and exact derivatives.

Implements the exact ddX 0.8.0 equations used by ``TorchDDPCM`` without
materializing ``(B, N, P, N, 3)`` displacement arrays or ``(B, 36N, 36N)``
dense operator matrices:

1. Point-source surface potential ``Phi(r, s)`` and its exact adjoint VJP
   w.r.t. coordinates ``r`` and source multipoles ``s``.
2. Off-diagonal double-layer action ``(D v)_{bip}`` at exposed Lebedev nodes
   and its exact transpose ``(D^T lam)_{bj}``.
3. Exact off-diagonal coordinate gradient ``grad_r [lam^T D(r) v0]`` via the
   exact real solid-harmonic shift tables (``lmax + 1``).
4. Exact off-diagonal directional second derivative (HVP) via the exact
   symmetric Hessian shift tables (``lmax + 2``).

Irregular solid harmonics are evaluated via Kelvin inversion:

    I_{lm}(v) = |v|^{-(2l+1)} R_{lm}(v) = |v|^{-1} R_{lm}(v / |v|^2),

which eliminates ``pow`` calls, avoids large-distance overflow in float32, and
keeps every intermediate inside GPU registers.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch

from .solid_harmonic_response import _derivative_tables

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - optional GPU accelerator
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

_BLOCK_P = 64
D_GRAD_PAIR_TILE = 128
_INV_SQRT_4PI = 1.0 / math.sqrt(4.0 * math.pi)


def triton_ddpcm_available() -> bool:
    return _TRITON_AVAILABLE and torch.cuda.is_available()


def _hvp_launch(
    centres: torch.Tensor, points: int, native_cuda: bool, tile: int
) -> tuple[int, dict[str, int]]:
    """Keep the original schedule for FP64, fallback kernels and small grids."""
    # One program per sphere can starve the GPU on small single-molecule
    # calls. In the FP32 lmax=5 native path, use one warp per tile once
    # there are at least 64 independent spheres across the batch.
    spheres = centres.shape[0] * centres.shape[1]
    if native_cuda and centres.dtype is torch.float32 and points == 194 and spheres >= 64:
        return tile, {"num_warps": 1}
    return _BLOCK_P, {}


@functools.lru_cache(maxsize=16)
def _harmonic_recurrence_tables_np(lmax: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return packed recurrence tables for ``m = 0..lmax, ell = m..lmax``."""
    sectoral = np.zeros(lmax + 1, dtype=np.float64)
    subdiag = np.zeros(lmax + 1, dtype=np.float64)
    stride = lmax + 1
    vert_a = np.zeros((stride, stride), dtype=np.float64)
    vert_b = np.zeros((stride, stride), dtype=np.float64)
    for m in range(lmax + 1):
        sectoral[m] = (
            1.0 / math.sqrt(4.0 * math.pi)
            if m == 0
            else (math.sqrt(3.0) if m == 1 else math.sqrt((2 * m + 1) / (2.0 * m)))
        )
        subdiag[m] = math.sqrt(2 * m + 3)
        for ell in range(m + 2, lmax + 1):
            denom = (ell - m) * (ell + m)
            vert_a[m, ell] = math.sqrt((2 * ell + 1) * (2 * ell - 1) / denom)
            vert_b[m, ell] = math.sqrt(
                (2 * ell + 1)
                * (ell - m - 1)
                * (ell + m - 1)
                / ((2 * ell - 3) * denom)
            )
    return sectoral, subdiag, vert_a.reshape(-1), vert_b.reshape(-1)


@functools.lru_cache(maxsize=32)
def get_recurrence_tables(
    lmax: int, dtype_name: str, device_name: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = getattr(torch, dtype_name.removeprefix("torch."))
    device = torch.device(device_name)
    s, sub, va, vb = _harmonic_recurrence_tables_np(lmax)
    return (
        torch.tensor(s, dtype=dtype, device=device),
        torch.tensor(sub, dtype=dtype, device=device),
        torch.tensor(va, dtype=dtype, device=device),
        torch.tensor(vb, dtype=dtype, device=device),
    )


@functools.lru_cache(maxsize=32)
def get_regular_gradient_matrix(
    lmax: int, dtype_name: str, device_name: str
) -> torch.Tensor:
    """Return dense shift matrix ``G_reg (3, Q, Q)`` for regular solid harmonics.

    ``d/dv_a (R_Q(v) . c) = R_Q(v) . (c @ G_reg[a])``.
    Note that regular derivatives lower degree ``ell -> ell - 1``, so the output
    columns for ``ell == lmax`` are identically zero.
    """
    dtype = getattr(torch, dtype_name.removeprefix("torch."))
    device = torch.device(device_name)
    tables = _derivative_tables(lmax, "regular")
    q = (lmax + 1) ** 2
    g_dense = np.zeros((3, q, q), dtype=np.float64)
    for a in range(3):
        rows = tables.gradient[a]
        for row_idx in range(q):
            for col_idx, val in zip(rows.indices[row_idx], rows.coefficients[row_idx]):
                if val != 0.0:
                    g_dense[a, row_idx, int(col_idx)] += float(val)
    return torch.tensor(g_dense, dtype=dtype, device=device)


@functools.lru_cache(maxsize=32)
def get_irregular_derivative_matrices(
    lmax: int, dtype_name: str, device_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return dense shift matrices ``G_T (3, Q, Q1)`` and ``H_T (6, Q, Q2)``.

    - ``G_T[a]`` maps a coefficient vector ``c`` of length ``Q=(lmax+1)^2`` to
      length ``Q1=(lmax+2)^2`` so ``d/dv_a (I_Q(v) . c) = I_Q1(v) . (c @ G_T[a])``.
    - ``H_T[s]`` (for symmetric pairs ``(0,0),(0,1),(0,2),(1,1),(1,2),(2,2)``)
      maps ``c`` to length ``Q2=(lmax+3)^2`` so
      ``d^2/(dv_a dv_b) (I_Q(v) . c) = I_Q2(v) . (c @ H_T[s])``.
    """
    dtype = getattr(torch, dtype_name.removeprefix("torch."))
    device = torch.device(device_name)
    tables = _derivative_tables(lmax, "irregular")
    q = (lmax + 1) ** 2
    q1 = (lmax + 2) ** 2
    q2 = (lmax + 3) ** 2
    g_dense = np.zeros((3, q, q1), dtype=np.float64)
    for a in range(3):
        rows = tables.gradient[a]
        for row_idx in range(q):
            for col_idx, val in zip(rows.indices[row_idx], rows.coefficients[row_idx]):
                if val != 0.0:
                    g_dense[a, row_idx, int(col_idx)] += float(val)
    sym_pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    h_dense = np.zeros((6, q, q2), dtype=np.float64)
    for s_idx, (a, b) in enumerate(sym_pairs):
        rows = tables.hessian[a][b]
        for row_idx in range(q):
            for col_idx, val in zip(rows.indices[row_idx], rows.coefficients[row_idx]):
                if val != 0.0:
                    h_dense[s_idx, row_idx, int(col_idx)] += float(val)
    return (
        torch.tensor(g_dense, dtype=dtype, device=device),
        torch.tensor(h_dense, dtype=dtype, device=device),
    )


if _TRITON_AVAILABLE:

    @triton.jit
    def _point_source_phi_kernel(
        centres_ptr,
        radii_ptr,
        dirs_ptr,
        charges_ptr,
        dipoles_ptr,
        phi_out_ptr,
        B,
        N,
        P,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Compute Phi_{bip} = sum_j (q_j / r + (delta . p_j) / r^3) in registers."""
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        base_i = (b * N + i) * 3
        cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
        ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
        ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        px = cix + Ri * ux
        py = ciy + Ri * uy
        pz = ciz + Ri * uz

        phi = tl.zeros((BLOCK_P,), dtype=acc_dtype)
        for j in range(N):
            base_j = (b * N + j) * 3
            cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
            cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
            cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
            qj = tl.load(charges_ptr + b * N + j).to(acc_dtype)
            djx = tl.load(dipoles_ptr + base_j + 0).to(acc_dtype)
            djy = tl.load(dipoles_ptr + base_j + 1).to(acc_dtype)
            djz = tl.load(dipoles_ptr + base_j + 2).to(acc_dtype)

            dx = px - cjx
            dy = py - cjy
            dz = pz - cjz
            r2 = dx * dx + dy * dy + dz * dz
            inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
            inv_r3 = inv_r * inv_r * inv_r
            dot = dx * djx + dy * djy + dz * djz
            phi += qj * inv_r + dot * inv_r3

        tl.store(phi_out_ptr + pid_bn * P + p_offs, phi, mask=p_mask)

    @triton.jit
    def _point_source_bwd_kernel(
        centres_ptr,
        radii_ptr,
        dirs_ptr,
        charges_ptr,
        dipoles_ptr,
        weight_phi_ptr,
        grad_centres_f64_ptr,
        grad_charges_f64_ptr,
        grad_dipoles_f64_ptr,
        B,
        N,
        P,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Exact VJP of sum_{b,i,p} weight_phi_{bip} * Phi_{bip} w.r.t. (centres, q, p)."""
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        a = tl.load(weight_phi_ptr + pid_bn * P + p_offs, mask=p_mask, other=0.0).to(acc_dtype)
        # Skip tiles with zero weight (fully buried spheres).
        if tl.sum((a != 0.0).to(tl.int32), axis=0) == 0:
            return

        base_i = (b * N + i) * 3
        cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
        ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
        ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        px = cix + Ri * ux
        py = ciy + Ri * uy
        pz = ciz + Ri * uz

        gi_x = tl.full((), 0.0, dtype=tl.float64)
        gi_y = tl.full((), 0.0, dtype=tl.float64)
        gi_z = tl.full((), 0.0, dtype=tl.float64)

        for j in range(N):
            base_j = (b * N + j) * 3
            cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
            cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
            cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
            qj = tl.load(charges_ptr + b * N + j).to(acc_dtype)
            djx = tl.load(dipoles_ptr + base_j + 0).to(acc_dtype)
            djy = tl.load(dipoles_ptr + base_j + 1).to(acc_dtype)
            djz = tl.load(dipoles_ptr + base_j + 2).to(acc_dtype)

            dx = px - cjx
            dy = py - cjy
            dz = pz - cjz
            r2 = dx * dx + dy * dy + dz * dz
            inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
            inv_r2 = inv_r * inv_r
            inv_r3 = inv_r * inv_r2
            inv_r5 = inv_r3 * inv_r2

            # Source gradients: dPhi/dq_j = 1/r, dPhi/dp_j = delta / r^3
            gq = tl.sum((a * inv_r).to(tl.float64), axis=0)
            a_r3 = a * inv_r3
            gdx = tl.sum((a_r3 * dx).to(tl.float64), axis=0)
            gdy = tl.sum((a_r3 * dy).to(tl.float64), axis=0)
            gdz = tl.sum((a_r3 * dz).to(tl.float64), axis=0)

            tl.atomic_add(grad_charges_f64_ptr + b * N + j, gq)
            tl.atomic_add(grad_dipoles_f64_ptr + base_j + 0, gdx)
            tl.atomic_add(grad_dipoles_f64_ptr + base_j + 1, gdy)
            tl.atomic_add(grad_dipoles_f64_ptr + base_j + 2, gdz)

            # Coordinate gradient only for j != i (for j == i, delta = R_i u_p is constant).
            if j != i:
                dot = dx * djx + dy * djy + dz * djz
                # dPhi/d(delta) = -q_j * delta / r^3 + p_j / r^3 - 3 * (delta.p_j) * delta / r^5
                coeff = -qj * inv_r3 - 3.0 * dot * inv_r5
                fx = a * (coeff * dx + djx * inv_r3)
                fy = a * (coeff * dy + djy * inv_r3)
                fz = a * (coeff * dz + djz * inv_r3)
                gx = tl.sum(fx.to(tl.float64), axis=0)
                gy = tl.sum(fy.to(tl.float64), axis=0)
                gz = tl.sum(fz.to(tl.float64), axis=0)
                gi_x += gx
                gi_y += gy
                gi_z += gz
                tl.atomic_add(grad_centres_f64_ptr + base_j + 0, -gx)
                tl.atomic_add(grad_centres_f64_ptr + base_j + 1, -gy)
                tl.atomic_add(grad_centres_f64_ptr + base_j + 2, -gz)

        tl.atomic_add(grad_centres_f64_ptr + base_i + 0, gi_x)
        tl.atomic_add(grad_centres_f64_ptr + base_i + 1, gi_y)
        tl.atomic_add(grad_centres_f64_ptr + base_i + 2, gi_z)

    @triton.jit
    def _d_offdiag_matvec_kernel(
        centres_ptr,
        radii_ptr,
        dirs_ptr,
        ui_ptr,
        v_scaled_ptr,
        sectoral_ptr,
        subdiag_ptr,
        va_ptr,
        vb_ptr,
        out_field_ptr,
        B,
        N,
        P,
        LMAX: tl.constexpr,
        Q: tl.constexpr,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Evaluate F_{bip} = sum_{j != i} I_Q((x_{bip} - c_{bj})/R_j) . v_scaled_{bj}."""
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        ui = tl.load(ui_ptr + pid_bn * P + p_offs, mask=p_mask, other=0.0).to(acc_dtype)
        if tl.sum((ui > 0.0).to(tl.int32), axis=0) == 0:
            tl.store(
                out_field_ptr + pid_bn * P + p_offs,
                tl.zeros((BLOCK_P,), dtype=acc_dtype),
                mask=p_mask,
            )
            return

        base_i = (b * N + i) * 3
        cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
        ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
        ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        px = cix + Ri * ux
        py = ciy + Ri * uy
        pz = ciz + Ri * uz

        c00_const = tl.load(sectoral_ptr + 0).to(acc_dtype)
        stride = LMAX + 1
        acc = tl.zeros((BLOCK_P,), dtype=acc_dtype)

        for j in range(N):
            if j != i:
                base_j = (b * N + j) * 3
                cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
                cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
                cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
                inv_Rj = 1.0 / tl.load(radii_ptr + j).to(acc_dtype)

                vx = (px - cjx) * inv_Rj
                vy = (py - cjy) * inv_Rj
                vz = (pz - cjz) * inv_Rj
                r2 = vx * vx + vy * vy + vz * vz
                inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
                inv_r2 = inv_r * inv_r

                # Kelvin-inverted vector: R_lm(tx, ty, tz) * inv_r == I_lm(vx, vy, vz)
                tx = vx * inv_r2
                ty = vy * inv_r2
                tz = vz * inv_r2
                v_base = (b * N + j) * Q

                # m = 0 (c_00 = inv_sqrt_4pi * inv_r; note ell=0 v_scaled is 0 for D)
                c_mm = c00_const * inv_r
                s_mm = tl.zeros((BLOCK_P,), dtype=acc_dtype)
                # Load and accumulate m = 0 for ell = 0..LMAX
                acc += c_mm * tl.load(v_scaled_ptr + v_base + 0).to(acc_dtype)
                c_prev2 = c_mm
                sub0 = tl.load(subdiag_ptr + 0).to(acc_dtype)
                c_prev1 = (sub0 * tz) * c_mm
                acc += c_prev1 * tl.load(v_scaled_ptr + v_base + 2).to(acc_dtype)
                for ell in tl.static_range(2, LMAX + 1):
                    a_c = tl.load(va_ptr + ell).to(acc_dtype)
                    b_c = tl.load(vb_ptr + ell).to(acc_dtype)
                    c_cur = (a_c * tz) * c_prev1 - (b_c * inv_r2) * c_prev2
                    acc += c_cur * tl.load(
                        v_scaled_ptr + v_base + (ell * ell + ell)
                    ).to(acc_dtype)
                    c_prev2 = c_prev1
                    c_prev1 = c_cur

                # m = 1..LMAX
                for m in tl.static_range(1, LMAX + 1):
                    sec = tl.load(sectoral_ptr + m).to(acc_dtype)
                    if m == 1:
                        c_next = sec * tx * c_mm
                        s_next = sec * ty * c_mm
                    else:
                        c_next = sec * (tx * c_mm - ty * s_mm)
                        s_next = sec * (tx * s_mm + ty * c_mm)
                    c_mm = c_next
                    s_mm = s_next

                    idx_pos = m * m + 2 * m
                    idx_neg = m * m
                    acc += c_mm * tl.load(v_scaled_ptr + v_base + idx_pos).to(acc_dtype)
                    acc += s_mm * tl.load(v_scaled_ptr + v_base + idx_neg).to(acc_dtype)

                    if m < LMAX:
                        sub_m = tl.load(subdiag_ptr + m).to(acc_dtype)
                        c_p2 = c_mm
                        s_p2 = s_mm
                        c_p1 = (sub_m * tz) * c_mm
                        s_p1 = (sub_m * tz) * s_mm
                        ell1 = m + 1
                        acc += c_p1 * tl.load(
                            v_scaled_ptr + v_base + (ell1 * ell1 + ell1 + m)
                        ).to(acc_dtype)
                        acc += s_p1 * tl.load(
                            v_scaled_ptr + v_base + (ell1 * ell1 + ell1 - m)
                        ).to(acc_dtype)

                        for ell in tl.static_range(m + 2, LMAX + 1):
                            a_c = tl.load(va_ptr + m * stride + ell).to(acc_dtype)
                            b_c = tl.load(vb_ptr + m * stride + ell).to(acc_dtype)
                            az = a_c * tz
                            br = b_c * inv_r2
                            c_cur = az * c_p1 - br * c_p2
                            s_cur = az * s_p1 - br * s_p2
                            acc += c_cur * tl.load(
                                v_scaled_ptr + v_base + (ell * ell + ell + m)
                            ).to(acc_dtype)
                            acc += s_cur * tl.load(
                                v_scaled_ptr + v_base + (ell * ell + ell - m)
                            ).to(acc_dtype)
                            c_p2 = c_p1
                            c_p1 = c_cur
                            s_p2 = s_p1
                            s_p1 = s_cur

        tl.store(
            out_field_ptr + pid_bn * P + p_offs,
            tl.where(ui > 0.0, acc, 0.0),
            mask=p_mask,
        )

    @triton.jit
    def _dt_offdiag_matvec_l5_kernel(
        centres_ptr,
        radii_ptr,
        dirs_ptr,
        lam_grid_ptr,
        sectoral_ptr,
        subdiag_ptr,
        va_ptr,
        vb_ptr,
        out_f64_ptr,
        B,
        N,
        P,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Register-accumulated off-diagonal D^T kernel for lmax=5 (Q=36).

        Holds all 35 active harmonic accumulators (ell=1..5) in scalar registers
        across the entire ``for i in range(N)`` loop, eliminating 35xN global
        read-modify-writes and delivering ~30x speedup over memory accumulation.
        """
        pid_bj = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bj // N
        j = pid_bj - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32
        n_p_blocks = (P + BLOCK_P - 1) // BLOCK_P

        base_j = (b * N + j) * 3
        cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
        cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
        cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
        inv_Rj = 1.0 / tl.load(radii_ptr + j).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        # Preload all recurrence constants once into scalar registers.
        c00_c = tl.load(sectoral_ptr + 0).to(acc_dtype)
        sec1 = tl.load(sectoral_ptr + 1).to(acc_dtype)
        sec2 = tl.load(sectoral_ptr + 2).to(acc_dtype)
        sec3 = tl.load(sectoral_ptr + 3).to(acc_dtype)
        sec4 = tl.load(sectoral_ptr + 4).to(acc_dtype)
        sec5 = tl.load(sectoral_ptr + 5).to(acc_dtype)
        sub0 = tl.load(subdiag_ptr + 0).to(acc_dtype)
        sub1 = tl.load(subdiag_ptr + 1).to(acc_dtype)
        sub2 = tl.load(subdiag_ptr + 2).to(acc_dtype)
        sub3 = tl.load(subdiag_ptr + 3).to(acc_dtype)
        sub4 = tl.load(subdiag_ptr + 4).to(acc_dtype)

        a02 = tl.load(va_ptr + 2).to(acc_dtype); b02 = tl.load(vb_ptr + 2).to(acc_dtype)
        a03 = tl.load(va_ptr + 3).to(acc_dtype); b03 = tl.load(vb_ptr + 3).to(acc_dtype)
        a04 = tl.load(va_ptr + 4).to(acc_dtype); b04 = tl.load(vb_ptr + 4).to(acc_dtype)
        a05 = tl.load(va_ptr + 5).to(acc_dtype); b05 = tl.load(vb_ptr + 5).to(acc_dtype)
        a13 = tl.load(va_ptr + 6 + 3).to(acc_dtype); b13 = tl.load(vb_ptr + 6 + 3).to(acc_dtype)
        a14 = tl.load(va_ptr + 6 + 4).to(acc_dtype); b14 = tl.load(vb_ptr + 6 + 4).to(acc_dtype)
        a15 = tl.load(va_ptr + 6 + 5).to(acc_dtype); b15 = tl.load(vb_ptr + 6 + 5).to(acc_dtype)
        a24 = tl.load(va_ptr + 12 + 4).to(acc_dtype); b24 = tl.load(vb_ptr + 12 + 4).to(acc_dtype)
        a25 = tl.load(va_ptr + 12 + 5).to(acc_dtype); b25 = tl.load(vb_ptr + 12 + 5).to(acc_dtype)
        a35 = tl.load(va_ptr + 18 + 5).to(acc_dtype); b35 = tl.load(vb_ptr + 18 + 5).to(acc_dtype)

        # 35 per-thread vector accumulators (1 register per thread each; zero tl.sum
        # inside the N-loop, reducing shared-memory barriers by Nx and running 100%
        # in native acc_dtype FMA before one final reduction at the end).
        zvec = tl.zeros((BLOCK_P,), dtype=acc_dtype)
        q1 = zvec; q2 = zvec; q3 = zvec
        q4 = zvec; q5 = zvec; q6 = zvec; q7 = zvec; q8 = zvec
        q9 = zvec; q10 = zvec; q11 = zvec; q12 = zvec; q13 = zvec; q14 = zvec; q15 = zvec
        q16 = zvec; q17 = zvec; q18 = zvec; q19 = zvec; q20 = zvec; q21 = zvec; q22 = zvec; q23 = zvec; q24 = zvec
        q25 = zvec; q26 = zvec; q27 = zvec; q28 = zvec; q29 = zvec; q30 = zvec; q31 = zvec; q32 = zvec; q33 = zvec; q34 = zvec; q35 = zvec

        for i in range(N):
            if i != j:
                lam_g = tl.load(
                    lam_grid_ptr + (b * N + i) * P + p_offs, mask=p_mask, other=0.0
                ).to(acc_dtype)
                if tl.sum((lam_g != 0.0).to(tl.int32), axis=0) > 0:
                    base_i = (b * N + i) * 3
                    cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
                    ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
                    ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
                    Ri = tl.load(radii_ptr + i).to(acc_dtype)

                    vx = (cix + Ri * ux - cjx) * inv_Rj
                    vy = (ciy + Ri * uy - cjy) * inv_Rj
                    vz = (ciz + Ri * uz - cjz) * inv_Rj
                    r2 = vx * vx + vy * vy + vz * vz
                    inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
                    inv_r2 = inv_r * inv_r
                    tx = vx * inv_r2
                    ty = vy * inv_r2
                    tz = vz * inv_r2

                    # m = 0 (indices 2, 6, 12, 20, 30)
                    c00 = c00_c * inv_r
                    c10 = (sub0 * tz) * c00
                    q2 += lam_g * c10
                    c20 = (a02 * tz) * c10 - (b02 * inv_r2) * c00
                    q6 += lam_g * c20
                    c30 = (a03 * tz) * c20 - (b03 * inv_r2) * c10
                    q12 += lam_g * c30
                    c40 = (a04 * tz) * c30 - (b04 * inv_r2) * c20
                    q20 += lam_g * c40
                    c50 = (a05 * tz) * c40 - (b05 * inv_r2) * c30
                    q30 += lam_g * c50

                    # m = 1 (s: 1, 5, 11, 19, 29; c: 3, 7, 13, 21, 31)
                    c11 = sec1 * tx * c00
                    s11 = sec1 * ty * c00
                    q3 += lam_g * c11
                    q1 += lam_g * s11
                    c21 = (sub1 * tz) * c11; s21 = (sub1 * tz) * s11
                    q7 += lam_g * c21
                    q5 += lam_g * s21
                    c31 = (a13 * tz) * c21 - (b13 * inv_r2) * c11
                    s31 = (a13 * tz) * s21 - (b13 * inv_r2) * s11
                    q13 += lam_g * c31
                    q11 += lam_g * s31
                    c41 = (a14 * tz) * c31 - (b14 * inv_r2) * c21
                    s41 = (a14 * tz) * s31 - (b14 * inv_r2) * s21
                    q21 += lam_g * c41
                    q19 += lam_g * s41
                    c51 = (a15 * tz) * c41 - (b15 * inv_r2) * c31
                    s51 = (a15 * tz) * s41 - (b15 * inv_r2) * s31
                    q31 += lam_g * c51
                    q29 += lam_g * s51

                    # m = 2 (s: 4, 10, 18, 28; c: 8, 14, 22, 32)
                    c22 = sec2 * (tx * c11 - ty * s11)
                    s22 = sec2 * (tx * s11 + ty * c11)
                    q8 += lam_g * c22
                    q4 += lam_g * s22
                    c32 = (sub2 * tz) * c22; s32 = (sub2 * tz) * s22
                    q14 += lam_g * c32
                    q10 += lam_g * s32
                    c42 = (a24 * tz) * c32 - (b24 * inv_r2) * c22
                    s42 = (a24 * tz) * s32 - (b24 * inv_r2) * s22
                    q22 += lam_g * c42
                    q18 += lam_g * s42
                    c52 = (a25 * tz) * c42 - (b25 * inv_r2) * c32
                    s52 = (a25 * tz) * s42 - (b25 * inv_r2) * s32
                    q32 += lam_g * c52
                    q28 += lam_g * s52

                    # m = 3 (s: 9, 17, 27; c: 15, 23, 33)
                    c33 = sec3 * (tx * c22 - ty * s22)
                    s33 = sec3 * (tx * s22 + ty * c22)
                    q15 += lam_g * c33
                    q9 += lam_g * s33
                    c43 = (sub3 * tz) * c33; s43 = (sub3 * tz) * s33
                    q23 += lam_g * c43
                    q17 += lam_g * s43
                    c53 = (a35 * tz) * c43 - (b35 * inv_r2) * c33
                    s53 = (a35 * tz) * s43 - (b35 * inv_r2) * s33
                    q33 += lam_g * c53
                    q27 += lam_g * s53

                    # m = 4 (s: 16, 26; c: 24, 34)
                    c44 = sec4 * (tx * c33 - ty * s33)
                    s44 = sec4 * (tx * s33 + ty * c33)
                    q24 += lam_g * c44
                    q16 += lam_g * s44
                    c54 = (sub4 * tz) * c44; s54 = (sub4 * tz) * s44
                    q34 += lam_g * c54
                    q26 += lam_g * s54

                    # m = 5 (s: 25; c: 35)
                    c55 = sec5 * (tx * c44 - ty * s44)
                    s55 = sec5 * (tx * s44 + ty * c44)
                    q35 += lam_g * c55
                    q25 += lam_g * s55

        out_base = (pid_bj * n_p_blocks + pid_p) * 36
        tl.store(out_f64_ptr + out_base + 0, tl.full((), 0.0, dtype=tl.float64))
        tl.store(out_f64_ptr + out_base + 1, tl.sum(q1.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 2, tl.sum(q2.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 3, tl.sum(q3.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 4, tl.sum(q4.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 5, tl.sum(q5.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 6, tl.sum(q6.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 7, tl.sum(q7.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 8, tl.sum(q8.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 9, tl.sum(q9.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 10, tl.sum(q10.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 11, tl.sum(q11.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 12, tl.sum(q12.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 13, tl.sum(q13.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 14, tl.sum(q14.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 15, tl.sum(q15.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 16, tl.sum(q16.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 17, tl.sum(q17.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 18, tl.sum(q18.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 19, tl.sum(q19.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 20, tl.sum(q20.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 21, tl.sum(q21.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 22, tl.sum(q22.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 23, tl.sum(q23.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 24, tl.sum(q24.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 25, tl.sum(q25.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 26, tl.sum(q26.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 27, tl.sum(q27.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 28, tl.sum(q28.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 29, tl.sum(q29.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 30, tl.sum(q30.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 31, tl.sum(q31.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 32, tl.sum(q32.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 33, tl.sum(q33.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 34, tl.sum(q34.to(tl.float64), axis=0))
        tl.store(out_f64_ptr + out_base + 35, tl.sum(q35.to(tl.float64), axis=0))

    @triton.jit
    def _dt_offdiag_matvec_kernel(
        centres_ptr,
        radii_ptr,
        dirs_ptr,
        lam_grid_ptr,
        sectoral_ptr,
        subdiag_ptr,
        va_ptr,
        vb_ptr,
        out_f64_ptr,
        B,
        N,
        P,
        LMAX: tl.constexpr,
        Q: tl.constexpr,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Evaluate out_{bj, q} += sum_{i != j, p} lam_grid_{bip} * I_q((x_{bip}-c_{bj})/R_j).

        Parallelized over target atoms (b, j) and source spheres i in blocks of P.
        Zero atomics when iterating i inside a (b, j) program? Launching over
        (B*N_j, N_i) or (B*N_j) with inner loop over i and P gives ZERO atomics!
        Here we launch (B * N, cdiv(P, BLOCK_P)) over (b, j, p_block) and loop
        over i != j, then reduce over the tiny n_p_blocks (4 blocks for P=194!)
        with ZERO atomic_adds!
        """
        pid_bj = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bj // N
        j = pid_bj - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32
        n_p_blocks = (P + BLOCK_P - 1) // BLOCK_P

        base_j = (b * N + j) * 3
        cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
        cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
        cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
        inv_Rj = 1.0 / tl.load(radii_ptr + j).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        c00_const = tl.load(sectoral_ptr + 0).to(acc_dtype)
        stride = LMAX + 1
        out_base = (pid_bj * n_p_blocks + pid_p) * Q

        # Initialize output slice to zero (one small contiguous slice of Q=36).
        for q_idx in tl.static_range(0, Q):
            tl.store(out_f64_ptr + out_base + q_idx, tl.full((), 0.0, dtype=tl.float64))

        for i in range(N):
            if i != j:
                lam_g = tl.load(
                    lam_grid_ptr + (b * N + i) * P + p_offs, mask=p_mask, other=0.0
                ).to(acc_dtype)
                if tl.sum((lam_g != 0.0).to(tl.int32), axis=0) > 0:
                    base_i = (b * N + i) * 3
                    cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
                    ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
                    ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
                    Ri = tl.load(radii_ptr + i).to(acc_dtype)

                    vx = (cix + Ri * ux - cjx) * inv_Rj
                    vy = (ciy + Ri * uy - cjy) * inv_Rj
                    vz = (ciz + Ri * uz - cjz) * inv_Rj
                    r2 = vx * vx + vy * vy + vz * vz
                    inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
                    inv_r2 = inv_r * inv_r

                    tx = vx * inv_r2
                    ty = vy * inv_r2
                    tz = vz * inv_r2

                    # m = 0 (skip ell=0 since double_scale[0] == 0)
                    c_mm = c00_const * inv_r
                    s_mm = tl.zeros((BLOCK_P,), dtype=acc_dtype)
                    c_prev2 = c_mm
                    sub0 = tl.load(subdiag_ptr + 0).to(acc_dtype)
                    c_prev1 = (sub0 * tz) * c_mm
                    val = tl.load(out_f64_ptr + out_base + 2) + tl.sum(
                        (lam_g * c_prev1).to(tl.float64), axis=0
                    )
                    tl.store(out_f64_ptr + out_base + 2, val)

                    for ell in tl.static_range(2, LMAX + 1):
                        a_c = tl.load(va_ptr + ell).to(acc_dtype)
                        b_c = tl.load(vb_ptr + ell).to(acc_dtype)
                        c_cur = (a_c * tz) * c_prev1 - (b_c * inv_r2) * c_prev2
                        idx0 = ell * ell + ell
                        val = tl.load(out_f64_ptr + out_base + idx0) + tl.sum(
                            (lam_g * c_cur).to(tl.float64), axis=0
                        )
                        tl.store(out_f64_ptr + out_base + idx0, val)
                        c_prev2 = c_prev1
                        c_prev1 = c_cur

                    # m = 1..LMAX
                    for m in tl.static_range(1, LMAX + 1):
                        sec = tl.load(sectoral_ptr + m).to(acc_dtype)
                        if m == 1:
                            c_next = sec * tx * c_mm
                            s_next = sec * ty * c_mm
                        else:
                            c_next = sec * (tx * c_mm - ty * s_mm)
                            s_next = sec * (tx * s_mm + ty * c_mm)
                        c_mm = c_next
                        s_mm = s_next

                        idx_pos = m * m + 2 * m
                        idx_neg = m * m
                        tl.store(
                            out_f64_ptr + out_base + idx_pos,
                            tl.load(out_f64_ptr + out_base + idx_pos)
                            + tl.sum((lam_g * c_mm).to(tl.float64), axis=0),
                        )
                        tl.store(
                            out_f64_ptr + out_base + idx_neg,
                            tl.load(out_f64_ptr + out_base + idx_neg)
                            + tl.sum((lam_g * s_mm).to(tl.float64), axis=0),
                        )

                        if m < LMAX:
                            sub_m = tl.load(subdiag_ptr + m).to(acc_dtype)
                            c_p2 = c_mm
                            s_p2 = s_mm
                            c_p1 = (sub_m * tz) * c_mm
                            s_p1 = (sub_m * tz) * s_mm
                            ell1 = m + 1
                            idx1p = ell1 * ell1 + ell1 + m
                            idx1n = ell1 * ell1 + ell1 - m
                            tl.store(
                                out_f64_ptr + out_base + idx1p,
                                tl.load(out_f64_ptr + out_base + idx1p)
                                + tl.sum((lam_g * c_p1).to(tl.float64), axis=0),
                            )
                            tl.store(
                                out_f64_ptr + out_base + idx1n,
                                tl.load(out_f64_ptr + out_base + idx1n)
                                + tl.sum((lam_g * s_p1).to(tl.float64), axis=0),
                            )

                            for ell in tl.static_range(m + 2, LMAX + 1):
                                a_c = tl.load(va_ptr + m * stride + ell).to(acc_dtype)
                                b_c = tl.load(vb_ptr + m * stride + ell).to(acc_dtype)
                                az = a_c * tz
                                br = b_c * inv_r2
                                c_cur = az * c_p1 - br * c_p2
                                s_cur = az * s_p1 - br * s_p2
                                idxp = ell * ell + ell + m
                                idxn = ell * ell + ell - m
                                tl.store(
                                    out_f64_ptr + out_base + idxp,
                                    tl.load(out_f64_ptr + out_base + idxp)
                                    + tl.sum((lam_g * c_cur).to(tl.float64), axis=0),
                                )
                                tl.store(
                                    out_f64_ptr + out_base + idxn,
                                    tl.load(out_f64_ptr + out_base + idxn)
                                    + tl.sum((lam_g * s_cur).to(tl.float64), axis=0),
                                )
                                c_p2 = c_p1
                                c_p1 = c_cur
                                s_p2 = s_p1
                                s_p1 = s_cur

    @triton.jit
    def _d_offdiag_grad_kernel(
        centres_ptr,
        radii_ptr,
        dirs_ptr,
        lam_grid_ptr,
        gcoeff_ptr,
        sectoral_ptr,
        subdiag_ptr,
        va_ptr,
        vb_ptr,
        grad_centres_f64_ptr,
        B,
        N,
        P,
        LMAX1: tl.constexpr,
        Q1: tl.constexpr,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
        exp_idx_ptr=None,
        n_exp_ptr=None,
    ):
        """Exact off-diagonal d/dc [sum_{b,i,p} lam_grid_{bip} * sum_{j!=i} I((x_{bip}-c_{bj})/R_j) . v0_hat_{bj}].

        ``gcoeff`` has shape ``(B, N, 3, Q1)`` where ``gcoeff[b, j, a] = G_a^T v0_hat[b, j]``
        (with ``LMAX1 = lmax + 1``, ``Q1 = (lmax + 2)^2``).
        """
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        acc_dtype = tl.float64 if USE_FP64 else tl.float32
        base_i = (b * N + i) * 3
        if exp_idx_ptr is not None:
            # The compact list is in increasing p order. Both contractions
            # use these nodes, but their nonzero weights need not coincide.
            count = tl.load(n_exp_ptr + pid_bn)
            if pid_p * BLOCK_P >= count:
                return
            p_mask = p_offs < count
            p_offs = tl.load(exp_idx_ptr + pid_bn * P + p_offs, mask=p_mask, other=0)
            rhs = tl.arange(0, 2)
            grad_i = base_i + rhs * B * N * 3
            lam_g = tl.load(
                lam_grid_ptr + (rhs[:, None] * B * N + pid_bn) * P + p_offs[None, :],
                mask=p_mask[None, :], other=0.0,
            ).to(acc_dtype)
            active = tl.sum((lam_g != 0.0).to(tl.int32), axis=1) != 0
            if tl.sum(active.to(tl.int32), axis=0) == 0:
                return
        else:
            p_mask = p_offs < P
            grad_i = base_i
            active = None
            lam_g = tl.load(
                lam_grid_ptr + pid_bn * P + p_offs, mask=p_mask, other=0.0
            ).to(acc_dtype)
            if tl.sum((lam_g != 0.0).to(tl.int32), axis=0) == 0:
                return

        cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
        ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
        ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        px = cix + Ri * ux
        py = ciy + Ri * uy
        pz = ciz + Ri * uz

        c00_const = tl.load(sectoral_ptr + 0).to(acc_dtype)
        stride = LMAX1 + 1

        gi_x = tl.full(grad_i.shape, 0.0, dtype=tl.float64)
        gi_y = tl.full(grad_i.shape, 0.0, dtype=tl.float64)
        gi_z = tl.full(grad_i.shape, 0.0, dtype=tl.float64)

        for j in range(N):
            if j != i:
                base_j = (b * N + j) * 3
                cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
                cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
                cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
                inv_Rj = 1.0 / tl.load(radii_ptr + j).to(acc_dtype)

                vx = (px - cjx) * inv_Rj
                vy = (py - cjy) * inv_Rj
                vz = (pz - cjz) * inv_Rj
                r2 = vx * vx + vy * vy + vz * vz
                inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
                inv_r2 = inv_r * inv_r

                tx = vx * inv_r2
                ty = vy * inv_r2
                tz = vz * inv_r2

                # The leading axis, if present, selects independent gcoeff
                # and output buffers. The Kelvin recurrence stays 1-D.
                if exp_idx_ptr is not None:
                    grad_j = base_j + rhs * B * N * 3
                    gb_x = grad_j[:, None] * Q1
                else:
                    grad_j = base_j
                    gb_x = grad_j * Q1
                gb_y = gb_x + Q1
                gb_z = gb_y + Q1
                ax = tl.zeros(lam_g.shape, dtype=acc_dtype)
                ay = tl.zeros(lam_g.shape, dtype=acc_dtype)
                az_acc = tl.zeros(lam_g.shape, dtype=acc_dtype)

                # m = 0 (note irregular gradient of l>=1 only populates l'>=2; l'=0,1 are 0,
                # but including l'=1 keeps it exact for any gcoeff)
                c_mm = c00_const * inv_r
                s_mm = tl.zeros((BLOCK_P,), dtype=acc_dtype)
                c_prev2 = c_mm
                sub0 = tl.load(subdiag_ptr + 0).to(acc_dtype)
                c_prev1 = (sub0 * tz) * c_mm
                ax += c_prev1 * tl.load(gcoeff_ptr + gb_x + 2).to(acc_dtype)
                ay += c_prev1 * tl.load(gcoeff_ptr + gb_y + 2).to(acc_dtype)
                az_acc += c_prev1 * tl.load(gcoeff_ptr + gb_z + 2).to(acc_dtype)
                for ell in tl.static_range(2, LMAX1 + 1):
                    a_c = tl.load(va_ptr + ell).to(acc_dtype)
                    b_c = tl.load(vb_ptr + ell).to(acc_dtype)
                    c_cur = (a_c * tz) * c_prev1 - (b_c * inv_r2) * c_prev2
                    idx0 = ell * ell + ell
                    ax += c_cur * tl.load(gcoeff_ptr + gb_x + idx0).to(acc_dtype)
                    ay += c_cur * tl.load(gcoeff_ptr + gb_y + idx0).to(acc_dtype)
                    az_acc += c_cur * tl.load(gcoeff_ptr + gb_z + idx0).to(acc_dtype)
                    c_prev2 = c_prev1
                    c_prev1 = c_cur

                for m in tl.static_range(1, LMAX1 + 1):
                    sec = tl.load(sectoral_ptr + m).to(acc_dtype)
                    if m == 1:
                        c_next = sec * tx * c_mm
                        s_next = sec * ty * c_mm
                    else:
                        c_next = sec * (tx * c_mm - ty * s_mm)
                        s_next = sec * (tx * s_mm + ty * c_mm)
                    c_mm = c_next
                    s_mm = s_next

                    idxp = m * m + 2 * m
                    idxn = m * m
                    ax += c_mm * tl.load(gcoeff_ptr + gb_x + idxp).to(acc_dtype) + s_mm * tl.load(gcoeff_ptr + gb_x + idxn).to(acc_dtype)
                    ay += c_mm * tl.load(gcoeff_ptr + gb_y + idxp).to(acc_dtype) + s_mm * tl.load(gcoeff_ptr + gb_y + idxn).to(acc_dtype)
                    az_acc += c_mm * tl.load(gcoeff_ptr + gb_z + idxp).to(acc_dtype) + s_mm * tl.load(gcoeff_ptr + gb_z + idxn).to(acc_dtype)

                    if m < LMAX1:
                        sub_m = tl.load(subdiag_ptr + m).to(acc_dtype)
                        c_p2 = c_mm
                        s_p2 = s_mm
                        c_p1 = (sub_m * tz) * c_mm
                        s_p1 = (sub_m * tz) * s_mm
                        ell1 = m + 1
                        i1p = ell1 * ell1 + ell1 + m
                        i1n = ell1 * ell1 + ell1 - m
                        ax += c_p1 * tl.load(gcoeff_ptr + gb_x + i1p).to(acc_dtype) + s_p1 * tl.load(gcoeff_ptr + gb_x + i1n).to(acc_dtype)
                        ay += c_p1 * tl.load(gcoeff_ptr + gb_y + i1p).to(acc_dtype) + s_p1 * tl.load(gcoeff_ptr + gb_y + i1n).to(acc_dtype)
                        az_acc += c_p1 * tl.load(gcoeff_ptr + gb_z + i1p).to(acc_dtype) + s_p1 * tl.load(gcoeff_ptr + gb_z + i1n).to(acc_dtype)

                        for ell in tl.static_range(m + 2, LMAX1 + 1):
                            a_c = tl.load(va_ptr + m * stride + ell).to(acc_dtype)
                            b_c = tl.load(vb_ptr + m * stride + ell).to(acc_dtype)
                            az_s = a_c * tz
                            br_s = b_c * inv_r2
                            c_cur = az_s * c_p1 - br_s * c_p2
                            s_cur = az_s * s_p1 - br_s * s_p2
                            ip = ell * ell + ell + m
                            in_ = ell * ell + ell - m
                            ax += c_cur * tl.load(gcoeff_ptr + gb_x + ip).to(acc_dtype) + s_cur * tl.load(gcoeff_ptr + gb_x + in_).to(acc_dtype)
                            ay += c_cur * tl.load(gcoeff_ptr + gb_y + ip).to(acc_dtype) + s_cur * tl.load(gcoeff_ptr + gb_y + in_).to(acc_dtype)
                            az_acc += c_cur * tl.load(gcoeff_ptr + gb_z + ip).to(acc_dtype) + s_cur * tl.load(gcoeff_ptr + gb_z + in_).to(acc_dtype)
                            c_p2 = c_p1
                            c_p1 = c_cur
                            s_p2 = s_p1
                            s_p1 = s_cur

                scale_j = lam_g * inv_Rj
                gx = tl.sum((scale_j * ax).to(tl.float64), axis=-1)
                gy = tl.sum((scale_j * ay).to(tl.float64), axis=-1)
                gz = tl.sum((scale_j * az_acc).to(tl.float64), axis=-1)
                gi_x += gx
                gi_y += gy
                gi_z += gz
                tl.atomic_add(grad_centres_f64_ptr + grad_j + 0, -gx, mask=active)
                tl.atomic_add(grad_centres_f64_ptr + grad_j + 1, -gy, mask=active)
                tl.atomic_add(grad_centres_f64_ptr + grad_j + 2, -gz, mask=active)

        tl.atomic_add(grad_centres_f64_ptr + grad_i + 0, gi_x, mask=active)
        tl.atomic_add(grad_centres_f64_ptr + grad_i + 1, gi_y, mask=active)
        tl.atomic_add(grad_centres_f64_ptr + grad_i + 2, gi_z, mask=active)

    @triton.jit
    def _d_offdiag_jvp_kernel(
        centres_ptr,
        dot_centres_ptr,
        radii_ptr,
        dirs_ptr,
        ui_ptr,
        gcoeff_ptr,
        sectoral_ptr,
        subdiag_ptr,
        va_ptr,
        vb_ptr,
        out_dfield_ptr,
        B,
        N,
        P,
        LMAX1: tl.constexpr,
        Q1: tl.constexpr,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Evaluate directional derivative dF_{bip} = sum_{j!=i} [(dot_c_i - dot_c_j)/R_j . grad_v(I . v_hat_j)]."""
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        ui = tl.load(ui_ptr + pid_bn * P + p_offs, mask=p_mask, other=0.0).to(acc_dtype)
        if tl.sum((ui > 0.0).to(tl.int32), axis=0) == 0:
            tl.store(
                out_dfield_ptr + pid_bn * P + p_offs,
                tl.zeros((BLOCK_P,), dtype=acc_dtype),
                mask=p_mask,
            )
            return

        base_i = (b * N + i) * 3
        cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
        ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
        ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
        dcix = tl.load(dot_centres_ptr + base_i + 0).to(acc_dtype)
        dciy = tl.load(dot_centres_ptr + base_i + 1).to(acc_dtype)
        dciz = tl.load(dot_centres_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        px = cix + Ri * ux
        py = ciy + Ri * uy
        pz = ciz + Ri * uz

        c00_const = tl.load(sectoral_ptr + 0).to(acc_dtype)
        stride = LMAX1 + 1
        acc = tl.zeros((BLOCK_P,), dtype=acc_dtype)

        for j in range(N):
            if j != i:
                base_j = (b * N + j) * 3
                cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
                cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
                cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
                inv_Rj = 1.0 / tl.load(radii_ptr + j).to(acc_dtype)
                dvx = (dcix - tl.load(dot_centres_ptr + base_j + 0).to(acc_dtype)) * inv_Rj
                dvy = (dciy - tl.load(dot_centres_ptr + base_j + 1).to(acc_dtype)) * inv_Rj
                dvz = (dciz - tl.load(dot_centres_ptr + base_j + 2).to(acc_dtype)) * inv_Rj
                if (dvx != 0.0) | (dvy != 0.0) | (dvz != 0.0):
                    vx = (px - cjx) * inv_Rj
                    vy = (py - cjy) * inv_Rj
                    vz = (pz - cjz) * inv_Rj
                    r2 = vx * vx + vy * vy + vz * vz
                    inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
                    inv_r2 = inv_r * inv_r
                    tx = vx * inv_r2
                    ty = vy * inv_r2
                    tz = vz * inv_r2

                    gb_x = ((b * N + j) * 3 + 0) * Q1
                    gb_y = ((b * N + j) * 3 + 1) * Q1
                    gb_z = ((b * N + j) * 3 + 2) * Q1

                    c_mm = c00_const * inv_r
                    s_mm = tl.zeros((BLOCK_P,), dtype=acc_dtype)
                    c_prev2 = c_mm
                    sub0 = tl.load(subdiag_ptr + 0).to(acc_dtype)
                    c_prev1 = (sub0 * tz) * c_mm
                    w_q = (
                        dvx * tl.load(gcoeff_ptr + gb_x + 2).to(acc_dtype)
                        + dvy * tl.load(gcoeff_ptr + gb_y + 2).to(acc_dtype)
                        + dvz * tl.load(gcoeff_ptr + gb_z + 2).to(acc_dtype)
                    )
                    acc += c_prev1 * w_q
                    for ell in tl.static_range(2, LMAX1 + 1):
                        a_c = tl.load(va_ptr + ell).to(acc_dtype)
                        b_c = tl.load(vb_ptr + ell).to(acc_dtype)
                        c_cur = (a_c * tz) * c_prev1 - (b_c * inv_r2) * c_prev2
                        idx0 = ell * ell + ell
                        w_q = (
                            dvx * tl.load(gcoeff_ptr + gb_x + idx0).to(acc_dtype)
                            + dvy * tl.load(gcoeff_ptr + gb_y + idx0).to(acc_dtype)
                            + dvz * tl.load(gcoeff_ptr + gb_z + idx0).to(acc_dtype)
                        )
                        acc += c_cur * w_q
                        c_prev2 = c_prev1
                        c_prev1 = c_cur

                    for m in tl.static_range(1, LMAX1 + 1):
                        sec = tl.load(sectoral_ptr + m).to(acc_dtype)
                        if m == 1:
                            c_next = sec * tx * c_mm
                            s_next = sec * ty * c_mm
                        else:
                            c_next = sec * (tx * c_mm - ty * s_mm)
                            s_next = sec * (tx * s_mm + ty * c_mm)
                        c_mm = c_next
                        s_mm = s_next

                        idxp = m * m + 2 * m
                        idxn = m * m
                        wp = (
                            dvx * tl.load(gcoeff_ptr + gb_x + idxp).to(acc_dtype)
                            + dvy * tl.load(gcoeff_ptr + gb_y + idxp).to(acc_dtype)
                            + dvz * tl.load(gcoeff_ptr + gb_z + idxp).to(acc_dtype)
                        )
                        wn = (
                            dvx * tl.load(gcoeff_ptr + gb_x + idxn).to(acc_dtype)
                            + dvy * tl.load(gcoeff_ptr + gb_y + idxn).to(acc_dtype)
                            + dvz * tl.load(gcoeff_ptr + gb_z + idxn).to(acc_dtype)
                        )
                        acc += c_mm * wp + s_mm * wn

                        if m < LMAX1:
                            sub_m = tl.load(subdiag_ptr + m).to(acc_dtype)
                            c_p2 = c_mm
                            s_p2 = s_mm
                            c_p1 = (sub_m * tz) * c_mm
                            s_p1 = (sub_m * tz) * s_mm
                            ell1 = m + 1
                            i1p = ell1 * ell1 + ell1 + m
                            i1n = ell1 * ell1 + ell1 - m
                            wp = (
                                dvx * tl.load(gcoeff_ptr + gb_x + i1p).to(acc_dtype)
                                + dvy * tl.load(gcoeff_ptr + gb_y + i1p).to(acc_dtype)
                                + dvz * tl.load(gcoeff_ptr + gb_z + i1p).to(acc_dtype)
                            )
                            wn = (
                                dvx * tl.load(gcoeff_ptr + gb_x + i1n).to(acc_dtype)
                                + dvy * tl.load(gcoeff_ptr + gb_y + i1n).to(acc_dtype)
                                + dvz * tl.load(gcoeff_ptr + gb_z + i1n).to(acc_dtype)
                            )
                            acc += c_p1 * wp + s_p1 * wn

                            for ell in tl.static_range(m + 2, LMAX1 + 1):
                                a_c = tl.load(va_ptr + m * stride + ell).to(acc_dtype)
                                b_c = tl.load(vb_ptr + m * stride + ell).to(acc_dtype)
                                az_s = a_c * tz
                                br_s = b_c * inv_r2
                                c_cur = az_s * c_p1 - br_s * c_p2
                                s_cur = az_s * s_p1 - br_s * s_p2
                                ip = ell * ell + ell + m
                                in_ = ell * ell + ell - m
                                wp = (
                                    dvx * tl.load(gcoeff_ptr + gb_x + ip).to(acc_dtype)
                                    + dvy * tl.load(gcoeff_ptr + gb_y + ip).to(acc_dtype)
                                    + dvz * tl.load(gcoeff_ptr + gb_z + ip).to(acc_dtype)
                                )
                                wn = (
                                    dvx * tl.load(gcoeff_ptr + gb_x + in_).to(acc_dtype)
                                    + dvy * tl.load(gcoeff_ptr + gb_y + in_).to(acc_dtype)
                                    + dvz * tl.load(gcoeff_ptr + gb_z + in_).to(acc_dtype)
                                )
                                acc += c_cur * wp + s_cur * wn
                                c_p2 = c_p1
                                c_p1 = c_cur
                                s_p2 = s_p1
                                s_p1 = s_cur

        tl.store(
            out_dfield_ptr + pid_bn * P + p_offs,
            tl.where(ui > 0.0, acc, 0.0),
            mask=p_mask,
        )

    @triton.jit
    def _d_offdiag_hvp_kernel(
        centres_ptr,
        dot_centres_ptr,
        radii_ptr,
        dirs_ptr,
        lam_grid_ptr,
        hcoeff_ptr,
        sectoral_ptr,
        subdiag_ptr,
        va_ptr,
        vb_ptr,
        hvp_centres_f64_ptr,
        B,
        N,
        P,
        LMAX2: tl.constexpr,
        Q2: tl.constexpr,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Exact off-diagonal 2nd partial d/dc [(dot_c . d/dc) (sum lam_grid * I . v0_hat)].

        ``hcoeff`` has shape ``(B, N, 6, Q2)`` for symmetric pairs
        ``(xx, xy, xz, yy, yz, zz)`` with ``LMAX2 = lmax + 2``, ``Q2 = (lmax + 3)^2``.
        """
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        lam_g = tl.load(lam_grid_ptr + pid_bn * P + p_offs, mask=p_mask, other=0.0).to(
            acc_dtype
        )
        if tl.sum((lam_g != 0.0).to(tl.int32), axis=0) == 0:
            return

        base_i = (b * N + i) * 3
        cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
        ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
        ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
        dcix = tl.load(dot_centres_ptr + base_i + 0).to(acc_dtype)
        dciy = tl.load(dot_centres_ptr + base_i + 1).to(acc_dtype)
        dciz = tl.load(dot_centres_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        px = cix + Ri * ux
        py = ciy + Ri * uy
        pz = ciz + Ri * uz

        c00_const = tl.load(sectoral_ptr + 0).to(acc_dtype)
        stride = LMAX2 + 1

        hi_x = tl.full((), 0.0, dtype=tl.float64)
        hi_y = tl.full((), 0.0, dtype=tl.float64)
        hi_z = tl.full((), 0.0, dtype=tl.float64)

        for j in range(N):
            if j != i:
                base_j = (b * N + j) * 3
                cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
                cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
                cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
                inv_Rj = 1.0 / tl.load(radii_ptr + j).to(acc_dtype)
                dcx = dcix - tl.load(dot_centres_ptr + base_j + 0).to(acc_dtype)
                dcy = dciy - tl.load(dot_centres_ptr + base_j + 1).to(acc_dtype)
                dcz = dciz - tl.load(dot_centres_ptr + base_j + 2).to(acc_dtype)
                if (dcx != 0.0) | (dcy != 0.0) | (dcz != 0.0):
                    vx = (px - cjx) * inv_Rj
                    vy = (py - cjy) * inv_Rj
                    vz = (pz - cjz) * inv_Rj
                    r2 = vx * vx + vy * vy + vz * vz
                    inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
                    inv_r2 = inv_r * inv_r
                    tx = vx * inv_r2
                    ty = vy * inv_r2
                    tz = vz * inv_r2

                    hb = (b * N + j) * 6 * Q2
                    h0 = hb + 0 * Q2  # xx
                    h1 = hb + 1 * Q2  # xy
                    h2 = hb + 2 * Q2  # xz
                    h3 = hb + 3 * Q2  # yy
                    h4 = hb + 4 * Q2  # yz
                    h5 = hb + 5 * Q2  # zz

                    # Accumulate directional H . dc_ij directly in 3 components!
                    ax = tl.zeros((BLOCK_P,), dtype=acc_dtype)
                    ay = tl.zeros((BLOCK_P,), dtype=acc_dtype)
                    az_acc = tl.zeros((BLOCK_P,), dtype=acc_dtype)

                    c_mm = c00_const * inv_r
                    s_mm = tl.zeros((BLOCK_P,), dtype=acc_dtype)
                    c_prev2 = c_mm
                    sub0 = tl.load(subdiag_ptr + 0).to(acc_dtype)
                    c_prev1 = (sub0 * tz) * c_mm
                    for ell in tl.static_range(2, LMAX2 + 1):
                        a_c = tl.load(va_ptr + ell).to(acc_dtype)
                        b_c = tl.load(vb_ptr + ell).to(acc_dtype)
                        c_cur = (a_c * tz) * c_prev1 - (b_c * inv_r2) * c_prev2
                        idx0 = ell * ell + ell
                        c0 = tl.load(hcoeff_ptr + h0 + idx0).to(acc_dtype)
                        c1 = tl.load(hcoeff_ptr + h1 + idx0).to(acc_dtype)
                        c2 = tl.load(hcoeff_ptr + h2 + idx0).to(acc_dtype)
                        c3 = tl.load(hcoeff_ptr + h3 + idx0).to(acc_dtype)
                        c4 = tl.load(hcoeff_ptr + h4 + idx0).to(acc_dtype)
                        c5 = tl.load(hcoeff_ptr + h5 + idx0).to(acc_dtype)
                        ax += c_cur * (c0 * dcx + c1 * dcy + c2 * dcz)
                        ay += c_cur * (c1 * dcx + c3 * dcy + c4 * dcz)
                        az_acc += c_cur * (c2 * dcx + c4 * dcy + c5 * dcz)
                        c_prev2 = c_prev1
                        c_prev1 = c_cur

                    for m in tl.static_range(1, LMAX2 + 1):
                        sec = tl.load(sectoral_ptr + m).to(acc_dtype)
                        if m == 1:
                            c_next = sec * tx * c_mm
                            s_next = sec * ty * c_mm
                        else:
                            c_next = sec * (tx * c_mm - ty * s_mm)
                            s_next = sec * (tx * s_mm + ty * c_mm)
                        c_mm = c_next
                        s_mm = s_next

                        if m >= 2:
                            idxp = m * m + 2 * m
                            idxn = m * m
                            c0 = tl.load(hcoeff_ptr + h0 + idxp).to(acc_dtype)
                            c1 = tl.load(hcoeff_ptr + h1 + idxp).to(acc_dtype)
                            c2 = tl.load(hcoeff_ptr + h2 + idxp).to(acc_dtype)
                            c3 = tl.load(hcoeff_ptr + h3 + idxp).to(acc_dtype)
                            c4 = tl.load(hcoeff_ptr + h4 + idxp).to(acc_dtype)
                            c5 = tl.load(hcoeff_ptr + h5 + idxp).to(acc_dtype)
                            ax += c_mm * (c0 * dcx + c1 * dcy + c2 * dcz)
                            ay += c_mm * (c1 * dcx + c3 * dcy + c4 * dcz)
                            az_acc += c_mm * (c2 * dcx + c4 * dcy + c5 * dcz)
                            c0 = tl.load(hcoeff_ptr + h0 + idxn).to(acc_dtype)
                            c1 = tl.load(hcoeff_ptr + h1 + idxn).to(acc_dtype)
                            c2 = tl.load(hcoeff_ptr + h2 + idxn).to(acc_dtype)
                            c3 = tl.load(hcoeff_ptr + h3 + idxn).to(acc_dtype)
                            c4 = tl.load(hcoeff_ptr + h4 + idxn).to(acc_dtype)
                            c5 = tl.load(hcoeff_ptr + h5 + idxn).to(acc_dtype)
                            ax += s_mm * (c0 * dcx + c1 * dcy + c2 * dcz)
                            ay += s_mm * (c1 * dcx + c3 * dcy + c4 * dcz)
                            az_acc += s_mm * (c2 * dcx + c4 * dcy + c5 * dcz)

                        if m < LMAX2:
                            sub_m = tl.load(subdiag_ptr + m).to(acc_dtype)
                            c_p2 = c_mm
                            s_p2 = s_mm
                            c_p1 = (sub_m * tz) * c_mm
                            s_p1 = (sub_m * tz) * s_mm
                            ell1 = m + 1
                            i1p = ell1 * ell1 + ell1 + m
                            i1n = ell1 * ell1 + ell1 - m
                            c0 = tl.load(hcoeff_ptr + h0 + i1p).to(acc_dtype)
                            c1 = tl.load(hcoeff_ptr + h1 + i1p).to(acc_dtype)
                            c2 = tl.load(hcoeff_ptr + h2 + i1p).to(acc_dtype)
                            c3 = tl.load(hcoeff_ptr + h3 + i1p).to(acc_dtype)
                            c4 = tl.load(hcoeff_ptr + h4 + i1p).to(acc_dtype)
                            c5 = tl.load(hcoeff_ptr + h5 + i1p).to(acc_dtype)
                            ax += c_p1 * (c0 * dcx + c1 * dcy + c2 * dcz)
                            ay += c_p1 * (c1 * dcx + c3 * dcy + c4 * dcz)
                            az_acc += c_p1 * (c2 * dcx + c4 * dcy + c5 * dcz)
                            c0 = tl.load(hcoeff_ptr + h0 + i1n).to(acc_dtype)
                            c1 = tl.load(hcoeff_ptr + h1 + i1n).to(acc_dtype)
                            c2 = tl.load(hcoeff_ptr + h2 + i1n).to(acc_dtype)
                            c3 = tl.load(hcoeff_ptr + h3 + i1n).to(acc_dtype)
                            c4 = tl.load(hcoeff_ptr + h4 + i1n).to(acc_dtype)
                            c5 = tl.load(hcoeff_ptr + h5 + i1n).to(acc_dtype)
                            ax += s_p1 * (c0 * dcx + c1 * dcy + c2 * dcz)
                            ay += s_p1 * (c1 * dcx + c3 * dcy + c4 * dcz)
                            az_acc += s_p1 * (c2 * dcx + c4 * dcy + c5 * dcz)

                            for ell in tl.static_range(m + 2, LMAX2 + 1):
                                a_c = tl.load(va_ptr + m * stride + ell).to(acc_dtype)
                                b_c = tl.load(vb_ptr + m * stride + ell).to(acc_dtype)
                                az_s = a_c * tz
                                br_s = b_c * inv_r2
                                c_cur = az_s * c_p1 - br_s * c_p2
                                s_cur = az_s * s_p1 - br_s * s_p2
                                ip = ell * ell + ell + m
                                in_ = ell * ell + ell - m
                                c0 = tl.load(hcoeff_ptr + h0 + ip).to(acc_dtype)
                                c1 = tl.load(hcoeff_ptr + h1 + ip).to(acc_dtype)
                                c2 = tl.load(hcoeff_ptr + h2 + ip).to(acc_dtype)
                                c3 = tl.load(hcoeff_ptr + h3 + ip).to(acc_dtype)
                                c4 = tl.load(hcoeff_ptr + h4 + ip).to(acc_dtype)
                                c5 = tl.load(hcoeff_ptr + h5 + ip).to(acc_dtype)
                                ax += c_cur * (c0 * dcx + c1 * dcy + c2 * dcz)
                                ay += c_cur * (c1 * dcx + c3 * dcy + c4 * dcz)
                                az_acc += c_cur * (c2 * dcx + c4 * dcy + c5 * dcz)
                                c0 = tl.load(hcoeff_ptr + h0 + in_).to(acc_dtype)
                                c1 = tl.load(hcoeff_ptr + h1 + in_).to(acc_dtype)
                                c2 = tl.load(hcoeff_ptr + h2 + in_).to(acc_dtype)
                                c3 = tl.load(hcoeff_ptr + h3 + in_).to(acc_dtype)
                                c4 = tl.load(hcoeff_ptr + h4 + in_).to(acc_dtype)
                                c5 = tl.load(hcoeff_ptr + h5 + in_).to(acc_dtype)
                                ax += s_cur * (c0 * dcx + c1 * dcy + c2 * dcz)
                                ay += s_cur * (c1 * dcx + c3 * dcy + c4 * dcz)
                                az_acc += s_cur * (c2 * dcx + c4 * dcy + c5 * dcz)
                                c_p2 = c_p1
                                c_p1 = c_cur
                                s_p2 = s_p1
                                s_p1 = s_cur

                    scale_j = lam_g * (inv_Rj * inv_Rj)
                    hx = tl.sum((scale_j * ax).to(tl.float64), axis=0)
                    hy = tl.sum((scale_j * ay).to(tl.float64), axis=0)
                    hz = tl.sum((scale_j * az_acc).to(tl.float64), axis=0)
                    hi_x += hx
                    hi_y += hy
                    hi_z += hz
                    tl.atomic_add(hvp_centres_f64_ptr + base_j + 0, -hx)
                    tl.atomic_add(hvp_centres_f64_ptr + base_j + 1, -hy)
                    tl.atomic_add(hvp_centres_f64_ptr + base_j + 2, -hz)

        tl.atomic_add(hvp_centres_f64_ptr + base_i + 0, hi_x)
        tl.atomic_add(hvp_centres_f64_ptr + base_i + 1, hi_y)
        tl.atomic_add(hvp_centres_f64_ptr + base_i + 2, hi_z)

    @triton.jit
    def _point_source_jvp_kernel(
        centres_ptr,
        dot_centres_ptr,
        radii_ptr,
        dirs_ptr,
        charges_ptr,
        dot_charges_ptr,
        dipoles_ptr,
        dot_dipoles_ptr,
        dphi_out_ptr,
        B,
        N,
        P,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Directional derivative dot_Phi_{bip} along (dot_c, dot_q, dot_p)."""
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        base_i = (b * N + i) * 3
        cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
        ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
        ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
        dcix = tl.load(dot_centres_ptr + base_i + 0).to(acc_dtype)
        dciy = tl.load(dot_centres_ptr + base_i + 1).to(acc_dtype)
        dciz = tl.load(dot_centres_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        px = cix + Ri * ux
        py = ciy + Ri * uy
        pz = ciz + Ri * uz

        dphi = tl.zeros((BLOCK_P,), dtype=acc_dtype)
        for j in range(N):
            base_j = (b * N + j) * 3
            cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
            cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
            cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
            qj = tl.load(charges_ptr + b * N + j).to(acc_dtype)
            dqj = tl.load(dot_charges_ptr + b * N + j).to(acc_dtype)
            djx = tl.load(dipoles_ptr + base_j + 0).to(acc_dtype)
            djy = tl.load(dipoles_ptr + base_j + 1).to(acc_dtype)
            djz = tl.load(dipoles_ptr + base_j + 2).to(acc_dtype)
            ddjx = tl.load(dot_dipoles_ptr + base_j + 0).to(acc_dtype)
            ddjy = tl.load(dot_dipoles_ptr + base_j + 1).to(acc_dtype)
            ddjz = tl.load(dot_dipoles_ptr + base_j + 2).to(acc_dtype)

            dx = px - cjx
            dy = py - cjy
            dz = pz - cjz
            r2 = dx * dx + dy * dy + dz * dz
            inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
            inv_r2 = inv_r * inv_r
            inv_r3 = inv_r * inv_r2
            inv_r5 = inv_r3 * inv_r2

            # Source tangent part: dqj/r + (delta . dot_pj)/r^3
            dphi += dqj * inv_r + (dx * ddjx + dy * ddjy + dz * ddjz) * inv_r3
            # Coordinate tangent part (j != i)
            if j != i:
                dcx = dcix - tl.load(dot_centres_ptr + base_j + 0).to(acc_dtype)
                dcy = dciy - tl.load(dot_centres_ptr + base_j + 1).to(acc_dtype)
                dcz = dciz - tl.load(dot_centres_ptr + base_j + 2).to(acc_dtype)
                dot_dp = dx * djx + dy * djy + dz * djz
                dot_ddc = dx * dcx + dy * dcy + dz * dcz
                dot_pdc = djx * dcx + djy * dcy + djz * dcz
                dphi += (-qj * dot_ddc + dot_pdc) * inv_r3 - 3.0 * dot_dp * dot_ddc * inv_r5

        tl.store(dphi_out_ptr + pid_bn * P + p_offs, dphi, mask=p_mask)

    @triton.jit
    def _point_source_hvp_kernel(
        centres_ptr,
        dot_centres_ptr,
        radii_ptr,
        dirs_ptr,
        charges_ptr,
        dot_charges_ptr,
        dipoles_ptr,
        dot_dipoles_ptr,
        weight_phi_ptr,
        hvp_centres_f64_ptr,
        hvp_charges_f64_ptr,
        hvp_dipoles_f64_ptr,
        B,
        N,
        P,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Exact 2nd partial of sum a_{bip} Phi_{bip} along (dot_c, dot_q, dot_p)."""
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        a = tl.load(weight_phi_ptr + pid_bn * P + p_offs, mask=p_mask, other=0.0).to(
            acc_dtype
        )
        if tl.sum((a != 0.0).to(tl.int32), axis=0) == 0:
            return

        base_i = (b * N + i) * 3
        cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
        ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
        ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
        dcix = tl.load(dot_centres_ptr + base_i + 0).to(acc_dtype)
        dciy = tl.load(dot_centres_ptr + base_i + 1).to(acc_dtype)
        dciz = tl.load(dot_centres_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        px = cix + Ri * ux
        py = ciy + Ri * uy
        pz = ciz + Ri * uz

        hi_x = tl.full((), 0.0, dtype=tl.float64)
        hi_y = tl.full((), 0.0, dtype=tl.float64)
        hi_z = tl.full((), 0.0, dtype=tl.float64)

        # Every term below is linear in the pair displacement tangent or
        # the source tangent at j. A coordinate basis vector leaves most
        # pairs exactly inactive. Keep mixed charge/dipole terms even for
        # stationary pairs; this is an exact zero test, not a distance cutoff.
        for j in range(N):
            base_j = (b * N + j) * 3
            dcx = dcix - tl.load(dot_centres_ptr + base_j + 0).to(acc_dtype)
            dcy = dciy - tl.load(dot_centres_ptr + base_j + 1).to(acc_dtype)
            dcz = dciz - tl.load(dot_centres_ptr + base_j + 2).to(acc_dtype)
            dqj = tl.load(dot_charges_ptr + b * N + j).to(acc_dtype)
            ddjx = tl.load(dot_dipoles_ptr + base_j + 0).to(acc_dtype)
            ddjy = tl.load(dot_dipoles_ptr + base_j + 1).to(acc_dtype)
            ddjz = tl.load(dot_dipoles_ptr + base_j + 2).to(acc_dtype)
            active = j != i
            if BLOCK_P == 32:  # sparse, one grid point per warp lane
                active = active & (
                    (dcx != 0.0) | (dcy != 0.0) | (dcz != 0.0)
                    | (dqj != 0.0) | (ddjx != 0.0) | (ddjy != 0.0) | (ddjz != 0.0)
                )
            if active:
                cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
                cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
                cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
                qj = tl.load(charges_ptr + b * N + j).to(acc_dtype)
                djx = tl.load(dipoles_ptr + base_j + 0).to(acc_dtype)
                djy = tl.load(dipoles_ptr + base_j + 1).to(acc_dtype)
                djz = tl.load(dipoles_ptr + base_j + 2).to(acc_dtype)
                dx = px - cjx
                dy = py - cjy
                dz = pz - cjz
                r2 = dx * dx + dy * dy + dz * dz
                inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
                inv_r2 = inv_r * inv_r
                inv_r3 = inv_r * inv_r2
                inv_r5 = inv_r3 * inv_r2
                inv_r7 = inv_r5 * inv_r2

                dot_dp = dx * djx + dy * djy + dz * djz
                dot_ddc = dx * dcx + dy * dcy + dz * dcz
                dot_pdc = djx * dcx + djy * dcy + djz * dcz
                dot_ddp = dx * ddjx + dy * ddjy + dz * ddjz

                # Mixed d/dq_j (dot_c . d/dc Phi) = -(delta . dc) / r^3
                hq = tl.sum((a * (-dot_ddc * inv_r3)).to(tl.float64), axis=0)
                # Mixed d/dp_j (dot_c . d/dc Phi) = dc / r^3 - 3 (delta . dc) delta / r^5
                hdx = tl.sum((a * (dcx * inv_r3 - 3.0 * dot_ddc * dx * inv_r5)).to(tl.float64), axis=0)
                hdy = tl.sum((a * (dcy * inv_r3 - 3.0 * dot_ddc * dy * inv_r5)).to(tl.float64), axis=0)
                hdz = tl.sum((a * (dcz * inv_r3 - 3.0 * dot_ddc * dz * inv_r5)).to(tl.float64), axis=0)
                tl.atomic_add(hvp_charges_f64_ptr + b * N + j, hq)
                tl.atomic_add(hvp_dipoles_f64_ptr + base_j + 0, hdx)
                tl.atomic_add(hvp_dipoles_f64_ptr + base_j + 1, hdy)
                tl.atomic_add(hvp_dipoles_f64_ptr + base_j + 2, hdz)

                # Coordinate-coordinate H_phi . dc + mixed d/dc (dot_q, dot_p):
                # H_phi . dc = q_j (3 (delta.dc) delta / r^5 - dc / r^3)
                #   - 3 ( (delta.dc) p_j + (p_j.dc) delta + (delta.p_j) dc ) / r^5
                #   + 15 (delta.p_j) (delta.dc) delta / r^7
                # Mixed (dot_q, dot_p): -dq_j delta / r^3 + dp_j / r^3 - 3 (delta.dp_j) delta / r^5
                c_delta = (
                    (3.0 * qj * dot_ddc - 3.0 * dot_pdc - 3.0 * dot_ddp) * inv_r5
                    + 15.0 * dot_dp * dot_ddc * inv_r7
                    - dqj * inv_r3
                )
                c_dc = -qj * inv_r3 - 3.0 * dot_dp * inv_r5
                c_p = -3.0 * dot_ddc * inv_r5
                fx = a * (c_delta * dx + c_dc * dcx + c_p * djx + ddjx * inv_r3)
                fy = a * (c_delta * dy + c_dc * dcy + c_p * djy + ddjy * inv_r3)
                fz = a * (c_delta * dz + c_dc * dcz + c_p * djz + ddjz * inv_r3)
                hx = tl.sum(fx.to(tl.float64), axis=0)
                hy = tl.sum(fy.to(tl.float64), axis=0)
                hz = tl.sum(fz.to(tl.float64), axis=0)
                hi_x += hx
                hi_y += hy
                hi_z += hz
                tl.atomic_add(hvp_centres_f64_ptr + base_j + 0, -hx)
                tl.atomic_add(hvp_centres_f64_ptr + base_j + 1, -hy)
                tl.atomic_add(hvp_centres_f64_ptr + base_j + 2, -hz)

        tl.atomic_add(hvp_centres_f64_ptr + base_i + 0, hi_x)
        tl.atomic_add(hvp_centres_f64_ptr + base_i + 1, hi_y)
        tl.atomic_add(hvp_centres_f64_ptr + base_i + 2, hi_z)

    @triton.jit
    def _dt_offdiag_jvp_kernel(
        centres_ptr,
        dot_centres_ptr,
        radii_ptr,
        dirs_ptr,
        lam_grid_ptr,
        sectoral_ptr,
        subdiag_ptr,
        va_ptr,
        vb_ptr,
        out_f64_ptr,
        B,
        N,
        P,
        LMAX1: tl.constexpr,
        Q1: tl.constexpr,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Evaluate out_{bj, p_blk, a, k} = sum_{i!=j, p} lam_grid_{bip} * ((dc_i - dc_j)_a / R_j) * I_k(v)."""
        pid_bj = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bj // N
        j = pid_bj - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32
        n_p_blocks = (P + BLOCK_P - 1) // BLOCK_P

        base_j = (b * N + j) * 3
        cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
        cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
        cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
        dcjx = tl.load(dot_centres_ptr + base_j + 0).to(acc_dtype)
        dcjy = tl.load(dot_centres_ptr + base_j + 1).to(acc_dtype)
        dcjz = tl.load(dot_centres_ptr + base_j + 2).to(acc_dtype)
        inv_Rj = 1.0 / tl.load(radii_ptr + j).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        c00_const = tl.load(sectoral_ptr + 0).to(acc_dtype)
        stride = LMAX1 + 1
        out_base = (pid_bj * n_p_blocks + pid_p) * (3 * Q1)
        ox = out_base + 0 * Q1
        oy = out_base + 1 * Q1
        oz = out_base + 2 * Q1

        for q_idx in tl.static_range(0, Q1):
            tl.store(out_f64_ptr + ox + q_idx, tl.full((), 0.0, dtype=tl.float64))
            tl.store(out_f64_ptr + oy + q_idx, tl.full((), 0.0, dtype=tl.float64))
            tl.store(out_f64_ptr + oz + q_idx, tl.full((), 0.0, dtype=tl.float64))

        for i in range(N):
            if i != j:
                lam_g = tl.load(
                    lam_grid_ptr + (b * N + i) * P + p_offs, mask=p_mask, other=0.0
                ).to(acc_dtype)
                if tl.sum((lam_g != 0.0).to(tl.int32), axis=0) > 0:
                    base_i = (b * N + i) * 3
                    dvx = (tl.load(dot_centres_ptr + base_i + 0).to(acc_dtype) - dcjx) * inv_Rj
                    dvy = (tl.load(dot_centres_ptr + base_i + 1).to(acc_dtype) - dcjy) * inv_Rj
                    dvz = (tl.load(dot_centres_ptr + base_i + 2).to(acc_dtype) - dcjz) * inv_Rj
                    if (dvx != 0.0) | (dvy != 0.0) | (dvz != 0.0):
                        cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
                        ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
                        ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
                        Ri = tl.load(radii_ptr + i).to(acc_dtype)

                        vx = (cix + Ri * ux - cjx) * inv_Rj
                        vy = (ciy + Ri * uy - cjy) * inv_Rj
                        vz = (ciz + Ri * uz - cjz) * inv_Rj
                        r2 = vx * vx + vy * vy + vz * vz
                        inv_r = tl.where(p_mask, tl.rsqrt(tl.where(p_mask, r2, 1.0)), 0.0)
                        inv_r2 = inv_r * inv_r
                        tx = vx * inv_r2
                        ty = vy * inv_r2
                        tz = vz * inv_r2

                        wx = lam_g * dvx
                        wy = lam_g * dvy
                        wz = lam_g * dvz

                        c_mm = c00_const * inv_r
                        s_mm = tl.zeros((BLOCK_P,), dtype=acc_dtype)
                        c_prev2 = c_mm
                        sub0 = tl.load(subdiag_ptr + 0).to(acc_dtype)
                        c_prev1 = (sub0 * tz) * c_mm
                        for ell in tl.static_range(2, LMAX1 + 1):
                            a_c = tl.load(va_ptr + ell).to(acc_dtype)
                            b_c = tl.load(vb_ptr + ell).to(acc_dtype)
                            c_cur = (a_c * tz) * c_prev1 - (b_c * inv_r2) * c_prev2
                            idx0 = ell * ell + ell
                            tl.store(out_f64_ptr + ox + idx0, tl.load(out_f64_ptr + ox + idx0) + tl.sum((wx * c_cur).to(tl.float64), axis=0))
                            tl.store(out_f64_ptr + oy + idx0, tl.load(out_f64_ptr + oy + idx0) + tl.sum((wy * c_cur).to(tl.float64), axis=0))
                            tl.store(out_f64_ptr + oz + idx0, tl.load(out_f64_ptr + oz + idx0) + tl.sum((wz * c_cur).to(tl.float64), axis=0))
                            c_prev2 = c_prev1
                            c_prev1 = c_cur

                        for m in tl.static_range(1, LMAX1 + 1):
                            sec = tl.load(sectoral_ptr + m).to(acc_dtype)
                            if m == 1:
                                c_next = sec * tx * c_mm
                                s_next = sec * ty * c_mm
                            else:
                                c_next = sec * (tx * c_mm - ty * s_mm)
                                s_next = sec * (tx * s_mm + ty * c_mm)
                            c_mm = c_next
                            s_mm = s_next

                            idxp = m * m + 2 * m
                            idxn = m * m
                            if m >= 2:
                                tl.store(out_f64_ptr + ox + idxp, tl.load(out_f64_ptr + ox + idxp) + tl.sum((wx * c_mm).to(tl.float64), axis=0))
                                tl.store(out_f64_ptr + oy + idxp, tl.load(out_f64_ptr + oy + idxp) + tl.sum((wy * c_mm).to(tl.float64), axis=0))
                                tl.store(out_f64_ptr + oz + idxp, tl.load(out_f64_ptr + oz + idxp) + tl.sum((wz * c_mm).to(tl.float64), axis=0))
                                tl.store(out_f64_ptr + ox + idxn, tl.load(out_f64_ptr + ox + idxn) + tl.sum((wx * s_mm).to(tl.float64), axis=0))
                                tl.store(out_f64_ptr + oy + idxn, tl.load(out_f64_ptr + oy + idxn) + tl.sum((wy * s_mm).to(tl.float64), axis=0))
                                tl.store(out_f64_ptr + oz + idxn, tl.load(out_f64_ptr + oz + idxn) + tl.sum((wz * s_mm).to(tl.float64), axis=0))

                            if m < LMAX1:
                                sub_m = tl.load(subdiag_ptr + m).to(acc_dtype)
                                c_p2 = c_mm
                                s_p2 = s_mm
                                c_p1 = (sub_m * tz) * c_mm
                                s_p1 = (sub_m * tz) * s_mm
                                ell1 = m + 1
                                i1p = ell1 * ell1 + ell1 + m
                                i1n = ell1 * ell1 + ell1 - m
                                tl.store(out_f64_ptr + ox + i1p, tl.load(out_f64_ptr + ox + i1p) + tl.sum((wx * c_p1).to(tl.float64), axis=0))
                                tl.store(out_f64_ptr + oy + i1p, tl.load(out_f64_ptr + oy + i1p) + tl.sum((wy * c_p1).to(tl.float64), axis=0))
                                tl.store(out_f64_ptr + oz + i1p, tl.load(out_f64_ptr + oz + i1p) + tl.sum((wz * c_p1).to(tl.float64), axis=0))
                                tl.store(out_f64_ptr + ox + i1n, tl.load(out_f64_ptr + ox + i1n) + tl.sum((wx * s_p1).to(tl.float64), axis=0))
                                tl.store(out_f64_ptr + oy + i1n, tl.load(out_f64_ptr + oy + i1n) + tl.sum((wy * s_p1).to(tl.float64), axis=0))
                                tl.store(out_f64_ptr + oz + i1n, tl.load(out_f64_ptr + oz + i1n) + tl.sum((wz * s_p1).to(tl.float64), axis=0))

                                for ell in tl.static_range(m + 2, LMAX1 + 1):
                                    a_c = tl.load(va_ptr + m * stride + ell).to(acc_dtype)
                                    b_c = tl.load(vb_ptr + m * stride + ell).to(acc_dtype)
                                    az_s = a_c * tz
                                    br_s = b_c * inv_r2
                                    c_cur = az_s * c_p1 - br_s * c_p2
                                    s_cur = az_s * s_p1 - br_s * s_p2
                                    ip = ell * ell + ell + m
                                    in_ = ell * ell + ell - m
                                    tl.store(out_f64_ptr + ox + ip, tl.load(out_f64_ptr + ox + ip) + tl.sum((wx * c_cur).to(tl.float64), axis=0))
                                    tl.store(out_f64_ptr + oy + ip, tl.load(out_f64_ptr + oy + ip) + tl.sum((wy * c_cur).to(tl.float64), axis=0))
                                    tl.store(out_f64_ptr + oz + ip, tl.load(out_f64_ptr + oz + ip) + tl.sum((wz * c_cur).to(tl.float64), axis=0))
                                    tl.store(out_f64_ptr + ox + in_, tl.load(out_f64_ptr + ox + in_) + tl.sum((wx * s_cur).to(tl.float64), axis=0))
                                    tl.store(out_f64_ptr + oy + in_, tl.load(out_f64_ptr + oy + in_) + tl.sum((wy * s_cur).to(tl.float64), axis=0))
                                    tl.store(out_f64_ptr + oz + in_, tl.load(out_f64_ptr + oz + in_) + tl.sum((wz * s_cur).to(tl.float64), axis=0))
                                    c_p2 = c_p1
                                    c_p1 = c_cur
                                    s_p2 = s_p1
                                    s_p1 = s_cur

    @triton.jit
    def _regular_solid_harmonics_l5_kernel(
        vec_ptr,
        sectoral_ptr,
        subdiag_ptr,
        va_ptr,
        vb_ptr,
        out_ptr,
        M,
        BLOCK_M: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Fused Triton evaluation of orthonormal regular solid harmonics R_lm (lmax=5, Q=36)."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = offs < M
        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        x = tl.load(vec_ptr + offs * 3 + 0, mask=mask, other=0.0).to(acc_dtype)
        y = tl.load(vec_ptr + offs * 3 + 1, mask=mask, other=0.0).to(acc_dtype)
        z = tl.load(vec_ptr + offs * 3 + 2, mask=mask, other=0.0).to(acc_dtype)
        r2 = x * x + y * y + z * z

        c00_c = tl.load(sectoral_ptr + 0).to(acc_dtype)
        sec1 = tl.load(sectoral_ptr + 1).to(acc_dtype)
        sec2 = tl.load(sectoral_ptr + 2).to(acc_dtype)
        sec3 = tl.load(sectoral_ptr + 3).to(acc_dtype)
        sec4 = tl.load(sectoral_ptr + 4).to(acc_dtype)
        sec5 = tl.load(sectoral_ptr + 5).to(acc_dtype)
        sub0 = tl.load(subdiag_ptr + 0).to(acc_dtype)
        sub1 = tl.load(subdiag_ptr + 1).to(acc_dtype)
        sub2 = tl.load(subdiag_ptr + 2).to(acc_dtype)
        sub3 = tl.load(subdiag_ptr + 3).to(acc_dtype)
        sub4 = tl.load(subdiag_ptr + 4).to(acc_dtype)

        a02 = tl.load(va_ptr + 2).to(acc_dtype); b02 = tl.load(vb_ptr + 2).to(acc_dtype)
        a03 = tl.load(va_ptr + 3).to(acc_dtype); b03 = tl.load(vb_ptr + 3).to(acc_dtype)
        a04 = tl.load(va_ptr + 4).to(acc_dtype); b04 = tl.load(vb_ptr + 4).to(acc_dtype)
        a05 = tl.load(va_ptr + 5).to(acc_dtype); b05 = tl.load(vb_ptr + 5).to(acc_dtype)
        a13 = tl.load(va_ptr + 6 + 3).to(acc_dtype); b13 = tl.load(vb_ptr + 6 + 3).to(acc_dtype)
        a14 = tl.load(va_ptr + 6 + 4).to(acc_dtype); b14 = tl.load(vb_ptr + 6 + 4).to(acc_dtype)
        a15 = tl.load(va_ptr + 6 + 5).to(acc_dtype); b15 = tl.load(vb_ptr + 6 + 5).to(acc_dtype)
        a24 = tl.load(va_ptr + 12 + 4).to(acc_dtype); b24 = tl.load(vb_ptr + 12 + 4).to(acc_dtype)
        a25 = tl.load(va_ptr + 12 + 5).to(acc_dtype); b25 = tl.load(vb_ptr + 12 + 5).to(acc_dtype)
        a35 = tl.load(va_ptr + 18 + 5).to(acc_dtype); b35 = tl.load(vb_ptr + 18 + 5).to(acc_dtype)

        base = offs * 36
        # m = 0
        c00 = tl.full((BLOCK_M,), 0.0, dtype=acc_dtype) + c00_c
        tl.store(out_ptr + base + 0, c00, mask=mask)
        c10 = (sub0 * z) * c00
        tl.store(out_ptr + base + 2, c10, mask=mask)
        c20 = (a02 * z) * c10 - (b02 * r2) * c00
        tl.store(out_ptr + base + 6, c20, mask=mask)
        c30 = (a03 * z) * c20 - (b03 * r2) * c10
        tl.store(out_ptr + base + 12, c30, mask=mask)
        c40 = (a04 * z) * c30 - (b04 * r2) * c20
        tl.store(out_ptr + base + 20, c40, mask=mask)
        c50 = (a05 * z) * c40 - (b05 * r2) * c30
        tl.store(out_ptr + base + 30, c50, mask=mask)

        # m = 1
        c11 = (sec1 * c00_c) * x
        s11 = (sec1 * c00_c) * y
        tl.store(out_ptr + base + 3, c11, mask=mask)
        tl.store(out_ptr + base + 1, s11, mask=mask)
        c21 = (sub1 * z) * c11; s21 = (sub1 * z) * s11
        tl.store(out_ptr + base + 7, c21, mask=mask)
        tl.store(out_ptr + base + 5, s21, mask=mask)
        c31 = (a13 * z) * c21 - (b13 * r2) * c11; s31 = (a13 * z) * s21 - (b13 * r2) * s11
        tl.store(out_ptr + base + 13, c31, mask=mask)
        tl.store(out_ptr + base + 11, s31, mask=mask)
        c41 = (a14 * z) * c31 - (b14 * r2) * c21; s41 = (a14 * z) * s31 - (b14 * r2) * s21
        tl.store(out_ptr + base + 21, c41, mask=mask)
        tl.store(out_ptr + base + 19, s41, mask=mask)
        c51 = (a15 * z) * c41 - (b15 * r2) * c31; s51 = (a15 * z) * s41 - (b15 * r2) * s31
        tl.store(out_ptr + base + 31, c51, mask=mask)
        tl.store(out_ptr + base + 29, s51, mask=mask)

        # m = 2
        c22 = sec2 * (x * c11 - y * s11); s22 = sec2 * (x * s11 + y * c11)
        tl.store(out_ptr + base + 8, c22, mask=mask)
        tl.store(out_ptr + base + 4, s22, mask=mask)
        c32 = (sub2 * z) * c22; s32 = (sub2 * z) * s22
        tl.store(out_ptr + base + 14, c32, mask=mask)
        tl.store(out_ptr + base + 10, s32, mask=mask)
        c42 = (a24 * z) * c32 - (b24 * r2) * c22; s42 = (a24 * z) * s32 - (b24 * r2) * s22
        tl.store(out_ptr + base + 22, c42, mask=mask)
        tl.store(out_ptr + base + 18, s42, mask=mask)
        c52 = (a25 * z) * c42 - (b25 * r2) * c32; s52 = (a25 * z) * s42 - (b25 * r2) * s32
        tl.store(out_ptr + base + 32, c52, mask=mask)
        tl.store(out_ptr + base + 28, s52, mask=mask)

        # m = 3
        c33 = sec3 * (x * c22 - y * s22); s33 = sec3 * (x * s22 + y * c22)
        tl.store(out_ptr + base + 15, c33, mask=mask)
        tl.store(out_ptr + base + 9, s33, mask=mask)
        c43 = (sub3 * z) * c33; s43 = (sub3 * z) * s33
        tl.store(out_ptr + base + 23, c43, mask=mask)
        tl.store(out_ptr + base + 17, s43, mask=mask)
        c53 = (a35 * z) * c43 - (b35 * r2) * c33; s53 = (a35 * z) * s43 - (b35 * r2) * s33
        tl.store(out_ptr + base + 33, c53, mask=mask)
        tl.store(out_ptr + base + 27, s53, mask=mask)

        # m = 4
        c44 = sec4 * (x * c33 - y * s33); s44 = sec4 * (x * s33 + y * c33)
        tl.store(out_ptr + base + 24, c44, mask=mask)
        tl.store(out_ptr + base + 16, s44, mask=mask)
        c54 = (sub4 * z) * c44; s54 = (sub4 * z) * s44
        tl.store(out_ptr + base + 34, c54, mask=mask)
        tl.store(out_ptr + base + 26, s54, mask=mask)

        # m = 5
        c55 = sec5 * (x * c44 - y * s44); s55 = sec5 * (x * s44 + y * c44)
        tl.store(out_ptr + base + 35, c55, mask=mask)
        tl.store(out_ptr + base + 25, s55, mask=mask)

    @triton.jit
    def _overlap_grad_l5_kernel(
        centres_ptr,
        radii_ptr,
        dirs_ptr,
        idx_ptr,
        valid_ptr,
        mu_grid_w_ptr,
        u_weight_ptr,
        x_scaled_ptr,
        gcoeff_reg_ptr,
        sectoral_ptr,
        subdiag_ptr,
        va_ptr,
        vb_ptr,
        grad_centres_f64_ptr,
        B,
        N,
        P,
        K,
        eta_val: tl.float64,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Fused exact short-range gradient of ``S_ov = sum [ u_weight * u + (mu_grid_w / g) * sum_k chi_k (R_5 . x_scaled_j) ]``."""
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        base_i = (b * N + i) * 3
        cix = tl.load(centres_ptr + base_i + 0).to(acc_dtype)
        ciy = tl.load(centres_ptr + base_i + 1).to(acc_dtype)
        ciz = tl.load(centres_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)

        px = cix + Ri * ux
        py = ciy + Ri * uy
        pz = ciz + Ri * uz

        mu_w = tl.load(mu_grid_w_ptr + pid_bn * P + p_offs, mask=p_mask, other=0.0).to(acc_dtype)
        u_w = tl.load(u_weight_ptr + pid_bn * P + p_offs, mask=p_mask, other=0.0).to(acc_dtype)

        eta = eta_val.to(acc_dtype)
        inv_eta = 1.0 / eta
        zero = tl.full((), 0.0, dtype=acc_dtype)
        one = tl.full((), 1.0, dtype=acc_dtype)
        half = tl.full((), 0.5, dtype=acc_dtype)

        c00_c = tl.load(sectoral_ptr + 0).to(acc_dtype)
        sec1 = tl.load(sectoral_ptr + 1).to(acc_dtype)
        sec2 = tl.load(sectoral_ptr + 2).to(acc_dtype)
        sec3 = tl.load(sectoral_ptr + 3).to(acc_dtype)
        sec4 = tl.load(sectoral_ptr + 4).to(acc_dtype)
        sec5 = tl.load(sectoral_ptr + 5).to(acc_dtype)
        sub0 = tl.load(subdiag_ptr + 0).to(acc_dtype)
        sub1 = tl.load(subdiag_ptr + 1).to(acc_dtype)
        sub2 = tl.load(subdiag_ptr + 2).to(acc_dtype)
        sub3 = tl.load(subdiag_ptr + 3).to(acc_dtype)
        sub4 = tl.load(subdiag_ptr + 4).to(acc_dtype)
        a02 = tl.load(va_ptr + 2).to(acc_dtype); b02 = tl.load(vb_ptr + 2).to(acc_dtype)
        a03 = tl.load(va_ptr + 3).to(acc_dtype); b03 = tl.load(vb_ptr + 3).to(acc_dtype)
        a04 = tl.load(va_ptr + 4).to(acc_dtype); b04 = tl.load(vb_ptr + 4).to(acc_dtype)
        a05 = tl.load(va_ptr + 5).to(acc_dtype); b05 = tl.load(vb_ptr + 5).to(acc_dtype)
        a13 = tl.load(va_ptr + 6 + 3).to(acc_dtype); b13 = tl.load(vb_ptr + 6 + 3).to(acc_dtype)
        a14 = tl.load(va_ptr + 6 + 4).to(acc_dtype); b14 = tl.load(vb_ptr + 6 + 4).to(acc_dtype)
        a15 = tl.load(va_ptr + 6 + 5).to(acc_dtype); b15 = tl.load(vb_ptr + 6 + 5).to(acc_dtype)
        a24 = tl.load(va_ptr + 12 + 4).to(acc_dtype); b24 = tl.load(vb_ptr + 12 + 4).to(acc_dtype)
        a25 = tl.load(va_ptr + 12 + 5).to(acc_dtype); b25 = tl.load(vb_ptr + 12 + 5).to(acc_dtype)
        a35 = tl.load(va_ptr + 18 + 5).to(acc_dtype); b35 = tl.load(vb_ptr + 18 + 5).to(acc_dtype)

        # Pass 1: accumulate fi, plateau_one_count, interior_count, and num = sum_k chi_k (R_5 . x_scaled_j)
        fi = tl.zeros((BLOCK_P,), dtype=acc_dtype)
        num = tl.zeros((BLOCK_P,), dtype=acc_dtype)
        one_count = tl.zeros((BLOCK_P,), dtype=tl.int32)
        int_count = tl.zeros((BLOCK_P,), dtype=tl.int32)

        idx_row = i * K
        for k in range(K):
            is_valid = tl.load(valid_ptr + idx_row + k)
            if is_valid != 0:
                j = tl.load(idx_ptr + idx_row + k)
                base_j = (b * N + j) * 3
                cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
                cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
                cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
                inv_Rj = 1.0 / tl.load(radii_ptr + j).to(acc_dtype)

                vx = (px - cjx) * inv_Rj
                vy = (py - cjy) * inv_Rj
                vz = (pz - cjz) * inv_Rj
                r2 = vx * vx + vy * vy + vz * vz
                ratio = tl.sqrt(r2)
                q_c = (ratio - one) * inv_eta
                p_one = p_mask & (q_c <= -half)
                p_zero = (~p_mask) | (q_c >= half)
                interior = p_mask & (~p_one) & (~p_zero)

                if tl.sum((p_one | interior).to(tl.int32), axis=0) > 0:
                    if USE_FP64:
                        z_arg = tl.where(interior, half - q_c, tl.where(p_one, one, zero))
                        chi_k = tl.where(
                            p_one,
                            one,
                            tl.where(
                                interior,
                                z_arg * z_arg * z_arg * (z_arg * (6.0 * z_arg - 15.0) + 10.0),
                                zero,
                            ),
                        )
                    else:
                        raw_z = half - q_c
                        raw_comp = half + q_c
                        z_arg = tl.where(interior, raw_z, tl.where(p_one, one, zero))
                        c_arg = tl.where(interior, raw_comp, tl.where(p_one, zero, one))
                        direct = z_arg * z_arg * z_arg * (z_arg * (6.0 * z_arg - 15.0) + 10.0)
                        comp = c_arg * c_arg * c_arg * (c_arg * (6.0 * c_arg - 15.0) + 10.0)
                        int_chi = tl.where(z_arg <= half, direct, one - comp)
                        chi_k = tl.where(p_one, one, tl.where(interior, int_chi, zero))

                    fi += chi_k
                    one_count += tl.where(p_one, 1, 0)
                    int_count += tl.where(interior, 1, 0)

                    # Evaluate P_k = R_5(v) . x_scaled_j
                    xb = (b * N + j) * 36
                    c00 = c00_c
                    pk = c00 * tl.load(x_scaled_ptr + xb + 0).to(acc_dtype)
                    c10 = (sub0 * vz) * c00
                    pk += c10 * tl.load(x_scaled_ptr + xb + 2).to(acc_dtype)
                    c20 = (a02 * vz) * c10 - (b02 * r2) * c00
                    pk += c20 * tl.load(x_scaled_ptr + xb + 6).to(acc_dtype)
                    c30 = (a03 * vz) * c20 - (b03 * r2) * c10
                    pk += c30 * tl.load(x_scaled_ptr + xb + 12).to(acc_dtype)
                    c40 = (a04 * vz) * c30 - (b04 * r2) * c20
                    pk += c40 * tl.load(x_scaled_ptr + xb + 20).to(acc_dtype)
                    c50 = (a05 * vz) * c40 - (b05 * r2) * c30
                    pk += c50 * tl.load(x_scaled_ptr + xb + 30).to(acc_dtype)

                    c11 = (sec1 * c00_c) * vx; s11 = (sec1 * c00_c) * vy
                    pk += c11 * tl.load(x_scaled_ptr + xb + 3).to(acc_dtype) + s11 * tl.load(x_scaled_ptr + xb + 1).to(acc_dtype)
                    c21 = (sub1 * vz) * c11; s21 = (sub1 * vz) * s11
                    pk += c21 * tl.load(x_scaled_ptr + xb + 7).to(acc_dtype) + s21 * tl.load(x_scaled_ptr + xb + 5).to(acc_dtype)
                    c31 = (a13 * vz) * c21 - (b13 * r2) * c11; s31 = (a13 * vz) * s21 - (b13 * r2) * s11
                    pk += c31 * tl.load(x_scaled_ptr + xb + 13).to(acc_dtype) + s31 * tl.load(x_scaled_ptr + xb + 11).to(acc_dtype)
                    c41 = (a14 * vz) * c31 - (b14 * r2) * c21; s41 = (a14 * vz) * s31 - (b14 * r2) * s21
                    pk += c41 * tl.load(x_scaled_ptr + xb + 21).to(acc_dtype) + s41 * tl.load(x_scaled_ptr + xb + 19).to(acc_dtype)
                    c51 = (a15 * vz) * c41 - (b15 * r2) * c31; s51 = (a15 * vz) * s41 - (b15 * r2) * s31
                    pk += c51 * tl.load(x_scaled_ptr + xb + 31).to(acc_dtype) + s51 * tl.load(x_scaled_ptr + xb + 29).to(acc_dtype)

                    c22 = sec2 * (vx * c11 - vy * s11); s22 = sec2 * (vx * s11 + vy * c11)
                    pk += c22 * tl.load(x_scaled_ptr + xb + 8).to(acc_dtype) + s22 * tl.load(x_scaled_ptr + xb + 4).to(acc_dtype)
                    c32 = (sub2 * vz) * c22; s32 = (sub2 * vz) * s22
                    pk += c32 * tl.load(x_scaled_ptr + xb + 14).to(acc_dtype) + s32 * tl.load(x_scaled_ptr + xb + 10).to(acc_dtype)
                    c42 = (a24 * vz) * c32 - (b24 * r2) * c22; s42 = (a24 * vz) * s32 - (b24 * r2) * s22
                    pk += c42 * tl.load(x_scaled_ptr + xb + 22).to(acc_dtype) + s42 * tl.load(x_scaled_ptr + xb + 18).to(acc_dtype)
                    c52 = (a25 * vz) * c42 - (b25 * r2) * c32; s52 = (a25 * vz) * s42 - (b25 * r2) * s32
                    pk += c52 * tl.load(x_scaled_ptr + xb + 32).to(acc_dtype) + s52 * tl.load(x_scaled_ptr + xb + 28).to(acc_dtype)

                    c33 = sec3 * (vx * c22 - vy * s22); s33 = sec3 * (vx * s22 + vy * c22)
                    pk += c33 * tl.load(x_scaled_ptr + xb + 15).to(acc_dtype) + s33 * tl.load(x_scaled_ptr + xb + 9).to(acc_dtype)
                    c43 = (sub3 * vz) * c33; s43 = (sub3 * vz) * s33
                    pk += c43 * tl.load(x_scaled_ptr + xb + 23).to(acc_dtype) + s43 * tl.load(x_scaled_ptr + xb + 17).to(acc_dtype)
                    c53 = (a35 * vz) * c43 - (b35 * r2) * c33; s53 = (a35 * vz) * s43 - (b35 * r2) * s33
                    pk += c53 * tl.load(x_scaled_ptr + xb + 33).to(acc_dtype) + s53 * tl.load(x_scaled_ptr + xb + 27).to(acc_dtype)

                    c44 = sec4 * (vx * c33 - vy * s33); s44 = sec4 * (vx * s33 + vy * c33)
                    pk += c44 * tl.load(x_scaled_ptr + xb + 24).to(acc_dtype) + s44 * tl.load(x_scaled_ptr + xb + 16).to(acc_dtype)
                    c54 = (sub4 * vz) * c44; s54 = (sub4 * vz) * s44
                    pk += c54 * tl.load(x_scaled_ptr + xb + 34).to(acc_dtype) + s54 * tl.load(x_scaled_ptr + xb + 26).to(acc_dtype)

                    c55 = sec5 * (vx * c44 - vy * s44); s55 = sec5 * (vx * s44 + vy * c44)
                    pk += c55 * tl.load(x_scaled_ptr + xb + 35).to(acc_dtype) + s55 * tl.load(x_scaled_ptr + xb + 25).to(acc_dtype)

                    num += chi_k * pk

        # Determine exact normalizer g and branches (matching fp32_partition_upper_branch / clamp)
        if USE_FP64:
            upper_g = fi >= one
            g = tl.where(upper_g, fi, one)
            # In PyTorch clamp(1 - fi, min=0): subgradient w.r.t. fi is -1 when 1 - fi >= 0 (fi <= 1)
            active_u = fi <= one
        else:
            upper_g = (
                (one_count >= 2)
                | ((one_count == 1) & (int_count > 0))
                | ((int_count > 1) & (fi >= one))
            )
            g = tl.where(upper_g, fi, one)
            single_int = (one_count == 0) & (int_count == 1)
            active_u = single_int | ((one_count == 0) & (int_count > 1) & (fi <= one))

        inv_g = one / g
        mu_over_g = mu_w * inv_g
        # Common dfi weight shared by every interior neighbor k:
        #   from u_w * u: -u_w if active_u else 0
        #   from mu_w * num / g: -mu_w * num / g^2 if upper_g else 0
        dfi_coeff = tl.where(active_u, -u_w, zero) + tl.where(
            upper_g, -(mu_over_g * num * inv_g), zero
        )

        # Pass 2: accumulate exact coordinate gradients for each overlapping neighbor k
        gi_x = tl.full((), 0.0, dtype=tl.float64)
        gi_y = tl.full((), 0.0, dtype=tl.float64)
        gi_z = tl.full((), 0.0, dtype=tl.float64)

        for k in range(K):
            is_valid = tl.load(valid_ptr + idx_row + k)
            if is_valid != 0:
                j = tl.load(idx_ptr + idx_row + k)
                base_j = (b * N + j) * 3
                cjx = tl.load(centres_ptr + base_j + 0).to(acc_dtype)
                cjy = tl.load(centres_ptr + base_j + 1).to(acc_dtype)
                cjz = tl.load(centres_ptr + base_j + 2).to(acc_dtype)
                inv_Rj = 1.0 / tl.load(radii_ptr + j).to(acc_dtype)

                vx = (px - cjx) * inv_Rj
                vy = (py - cjy) * inv_Rj
                vz = (pz - cjz) * inv_Rj
                r2 = vx * vx + vy * vy + vz * vz
                ratio = tl.sqrt(r2)
                q_c = (ratio - one) * inv_eta
                p_one = p_mask & (q_c <= -half)
                p_zero = (~p_mask) | (q_c >= half)
                interior = p_mask & (~p_one) & (~p_zero)

                if tl.sum((p_one | interior).to(tl.int32), axis=0) > 0:
                    if USE_FP64:
                        z_arg = tl.where(interior, half - q_c, tl.where(p_one, one, zero))
                        chi_k = tl.where(
                            p_one,
                            one,
                            tl.where(
                                interior,
                                z_arg * z_arg * z_arg * (z_arg * (6.0 * z_arg - 15.0) + 10.0),
                                zero,
                            ),
                        )
                    else:
                        raw_z = half - q_c
                        raw_comp = half + q_c
                        z_arg = tl.where(interior, raw_z, tl.where(p_one, one, zero))
                        c_arg = tl.where(interior, raw_comp, tl.where(p_one, zero, one))
                        direct = z_arg * z_arg * z_arg * (z_arg * (6.0 * z_arg - 15.0) + 10.0)
                        comp = c_arg * c_arg * c_arg * (c_arg * (6.0 * c_arg - 15.0) + 10.0)
                        int_chi = tl.where(z_arg <= half, direct, one - comp)
                        chi_k = tl.where(p_one, one, tl.where(interior, int_chi, zero))

                    # Evaluate P_k (l<=5) and grad_v P_k (l<=4) in ONE pass!
                    xb = (b * N + j) * 36
                    gbx = ((b * N + j) * 3 + 0) * 36
                    gby = ((b * N + j) * 3 + 1) * 36
                    gbz = ((b * N + j) * 3 + 2) * 36

                    c00 = c00_c
                    pk = c00 * tl.load(x_scaled_ptr + xb + 0).to(acc_dtype)
                    gx_p = c00 * tl.load(gcoeff_reg_ptr + gbx + 0).to(acc_dtype)
                    gy_p = c00 * tl.load(gcoeff_reg_ptr + gby + 0).to(acc_dtype)
                    gz_p = c00 * tl.load(gcoeff_reg_ptr + gbz + 0).to(acc_dtype)

                    c10 = (sub0 * vz) * c00
                    pk += c10 * tl.load(x_scaled_ptr + xb + 2).to(acc_dtype)
                    gx_p += c10 * tl.load(gcoeff_reg_ptr + gbx + 2).to(acc_dtype)
                    gy_p += c10 * tl.load(gcoeff_reg_ptr + gby + 2).to(acc_dtype)
                    gz_p += c10 * tl.load(gcoeff_reg_ptr + gbz + 2).to(acc_dtype)

                    c20 = (a02 * vz) * c10 - (b02 * r2) * c00
                    pk += c20 * tl.load(x_scaled_ptr + xb + 6).to(acc_dtype)
                    gx_p += c20 * tl.load(gcoeff_reg_ptr + gbx + 6).to(acc_dtype)
                    gy_p += c20 * tl.load(gcoeff_reg_ptr + gby + 6).to(acc_dtype)
                    gz_p += c20 * tl.load(gcoeff_reg_ptr + gbz + 6).to(acc_dtype)

                    c30 = (a03 * vz) * c20 - (b03 * r2) * c10
                    pk += c30 * tl.load(x_scaled_ptr + xb + 12).to(acc_dtype)
                    gx_p += c30 * tl.load(gcoeff_reg_ptr + gbx + 12).to(acc_dtype)
                    gy_p += c30 * tl.load(gcoeff_reg_ptr + gby + 12).to(acc_dtype)
                    gz_p += c30 * tl.load(gcoeff_reg_ptr + gbz + 12).to(acc_dtype)

                    c40 = (a04 * vz) * c30 - (b04 * r2) * c20
                    pk += c40 * tl.load(x_scaled_ptr + xb + 20).to(acc_dtype)
                    gx_p += c40 * tl.load(gcoeff_reg_ptr + gbx + 20).to(acc_dtype)
                    gy_p += c40 * tl.load(gcoeff_reg_ptr + gby + 20).to(acc_dtype)
                    gz_p += c40 * tl.load(gcoeff_reg_ptr + gbz + 20).to(acc_dtype)

                    c50 = (a05 * vz) * c40 - (b05 * r2) * c30
                    pk += c50 * tl.load(x_scaled_ptr + xb + 30).to(acc_dtype)

                    # m = 1
                    c11 = (sec1 * c00_c) * vx; s11 = (sec1 * c00_c) * vy
                    pk += c11 * tl.load(x_scaled_ptr + xb + 3).to(acc_dtype) + s11 * tl.load(x_scaled_ptr + xb + 1).to(acc_dtype)
                    gx_p += c11 * tl.load(gcoeff_reg_ptr + gbx + 3).to(acc_dtype) + s11 * tl.load(gcoeff_reg_ptr + gbx + 1).to(acc_dtype)
                    gy_p += c11 * tl.load(gcoeff_reg_ptr + gby + 3).to(acc_dtype) + s11 * tl.load(gcoeff_reg_ptr + gby + 1).to(acc_dtype)
                    gz_p += c11 * tl.load(gcoeff_reg_ptr + gbz + 3).to(acc_dtype) + s11 * tl.load(gcoeff_reg_ptr + gbz + 1).to(acc_dtype)

                    c21 = (sub1 * vz) * c11; s21 = (sub1 * vz) * s11
                    pk += c21 * tl.load(x_scaled_ptr + xb + 7).to(acc_dtype) + s21 * tl.load(x_scaled_ptr + xb + 5).to(acc_dtype)
                    gx_p += c21 * tl.load(gcoeff_reg_ptr + gbx + 7).to(acc_dtype) + s21 * tl.load(gcoeff_reg_ptr + gbx + 5).to(acc_dtype)
                    gy_p += c21 * tl.load(gcoeff_reg_ptr + gby + 7).to(acc_dtype) + s21 * tl.load(gcoeff_reg_ptr + gby + 5).to(acc_dtype)
                    gz_p += c21 * tl.load(gcoeff_reg_ptr + gbz + 7).to(acc_dtype) + s21 * tl.load(gcoeff_reg_ptr + gbz + 5).to(acc_dtype)

                    c31 = (a13 * vz) * c21 - (b13 * r2) * c11; s31 = (a13 * vz) * s21 - (b13 * r2) * s11
                    pk += c31 * tl.load(x_scaled_ptr + xb + 13).to(acc_dtype) + s31 * tl.load(x_scaled_ptr + xb + 11).to(acc_dtype)
                    gx_p += c31 * tl.load(gcoeff_reg_ptr + gbx + 13).to(acc_dtype) + s31 * tl.load(gcoeff_reg_ptr + gbx + 11).to(acc_dtype)
                    gy_p += c31 * tl.load(gcoeff_reg_ptr + gby + 13).to(acc_dtype) + s31 * tl.load(gcoeff_reg_ptr + gby + 11).to(acc_dtype)
                    gz_p += c31 * tl.load(gcoeff_reg_ptr + gbz + 13).to(acc_dtype) + s31 * tl.load(gcoeff_reg_ptr + gbz + 11).to(acc_dtype)

                    c41 = (a14 * vz) * c31 - (b14 * r2) * c21; s41 = (a14 * vz) * s31 - (b14 * r2) * s21
                    pk += c41 * tl.load(x_scaled_ptr + xb + 21).to(acc_dtype) + s41 * tl.load(x_scaled_ptr + xb + 19).to(acc_dtype)
                    gx_p += c41 * tl.load(gcoeff_reg_ptr + gbx + 21).to(acc_dtype) + s41 * tl.load(gcoeff_reg_ptr + gbx + 19).to(acc_dtype)
                    gy_p += c41 * tl.load(gcoeff_reg_ptr + gby + 21).to(acc_dtype) + s41 * tl.load(gcoeff_reg_ptr + gby + 19).to(acc_dtype)
                    gz_p += c41 * tl.load(gcoeff_reg_ptr + gbz + 21).to(acc_dtype) + s41 * tl.load(gcoeff_reg_ptr + gbz + 19).to(acc_dtype)

                    c51 = (a15 * vz) * c41 - (b15 * r2) * c31; s51 = (a15 * vz) * s41 - (b15 * r2) * s31
                    pk += c51 * tl.load(x_scaled_ptr + xb + 31).to(acc_dtype) + s51 * tl.load(x_scaled_ptr + xb + 29).to(acc_dtype)

                    # m = 2
                    c22 = sec2 * (vx * c11 - vy * s11); s22 = sec2 * (vx * s11 + vy * c11)
                    pk += c22 * tl.load(x_scaled_ptr + xb + 8).to(acc_dtype) + s22 * tl.load(x_scaled_ptr + xb + 4).to(acc_dtype)
                    gx_p += c22 * tl.load(gcoeff_reg_ptr + gbx + 8).to(acc_dtype) + s22 * tl.load(gcoeff_reg_ptr + gbx + 4).to(acc_dtype)
                    gy_p += c22 * tl.load(gcoeff_reg_ptr + gby + 8).to(acc_dtype) + s22 * tl.load(gcoeff_reg_ptr + gby + 4).to(acc_dtype)
                    gz_p += c22 * tl.load(gcoeff_reg_ptr + gbz + 8).to(acc_dtype) + s22 * tl.load(gcoeff_reg_ptr + gbz + 4).to(acc_dtype)

                    c32 = (sub2 * vz) * c22; s32 = (sub2 * vz) * s22
                    pk += c32 * tl.load(x_scaled_ptr + xb + 14).to(acc_dtype) + s32 * tl.load(x_scaled_ptr + xb + 10).to(acc_dtype)
                    gx_p += c32 * tl.load(gcoeff_reg_ptr + gbx + 14).to(acc_dtype) + s32 * tl.load(gcoeff_reg_ptr + gbx + 10).to(acc_dtype)
                    gy_p += c32 * tl.load(gcoeff_reg_ptr + gby + 14).to(acc_dtype) + s32 * tl.load(gcoeff_reg_ptr + gby + 10).to(acc_dtype)
                    gz_p += c32 * tl.load(gcoeff_reg_ptr + gbz + 14).to(acc_dtype) + s32 * tl.load(gcoeff_reg_ptr + gbz + 10).to(acc_dtype)

                    c42 = (a24 * vz) * c32 - (b24 * r2) * c22; s42 = (a24 * vz) * s32 - (b24 * r2) * s22
                    pk += c42 * tl.load(x_scaled_ptr + xb + 22).to(acc_dtype) + s42 * tl.load(x_scaled_ptr + xb + 18).to(acc_dtype)
                    gx_p += c42 * tl.load(gcoeff_reg_ptr + gbx + 22).to(acc_dtype) + s42 * tl.load(gcoeff_reg_ptr + gbx + 18).to(acc_dtype)
                    gy_p += c42 * tl.load(gcoeff_reg_ptr + gby + 22).to(acc_dtype) + s42 * tl.load(gcoeff_reg_ptr + gby + 18).to(acc_dtype)
                    gz_p += c42 * tl.load(gcoeff_reg_ptr + gbz + 22).to(acc_dtype) + s42 * tl.load(gcoeff_reg_ptr + gbz + 18).to(acc_dtype)

                    c52 = (a25 * vz) * c42 - (b25 * r2) * c32; s52 = (a25 * vz) * s42 - (b25 * r2) * s32
                    pk += c52 * tl.load(x_scaled_ptr + xb + 32).to(acc_dtype) + s52 * tl.load(x_scaled_ptr + xb + 28).to(acc_dtype)

                    # m = 3
                    c33 = sec3 * (vx * c22 - vy * s22); s33 = sec3 * (vx * s22 + vy * c22)
                    pk += c33 * tl.load(x_scaled_ptr + xb + 15).to(acc_dtype) + s33 * tl.load(x_scaled_ptr + xb + 9).to(acc_dtype)
                    gx_p += c33 * tl.load(gcoeff_reg_ptr + gbx + 15).to(acc_dtype) + s33 * tl.load(gcoeff_reg_ptr + gbx + 9).to(acc_dtype)
                    gy_p += c33 * tl.load(gcoeff_reg_ptr + gby + 15).to(acc_dtype) + s33 * tl.load(gcoeff_reg_ptr + gby + 9).to(acc_dtype)
                    gz_p += c33 * tl.load(gcoeff_reg_ptr + gbz + 15).to(acc_dtype) + s33 * tl.load(gcoeff_reg_ptr + gbz + 9).to(acc_dtype)

                    c43 = (sub3 * vz) * c33; s43 = (sub3 * vz) * s33
                    pk += c43 * tl.load(x_scaled_ptr + xb + 23).to(acc_dtype) + s43 * tl.load(x_scaled_ptr + xb + 17).to(acc_dtype)
                    gx_p += c43 * tl.load(gcoeff_reg_ptr + gbx + 23).to(acc_dtype) + s43 * tl.load(gcoeff_reg_ptr + gbx + 17).to(acc_dtype)
                    gy_p += c43 * tl.load(gcoeff_reg_ptr + gby + 23).to(acc_dtype) + s43 * tl.load(gcoeff_reg_ptr + gby + 17).to(acc_dtype)
                    gz_p += c43 * tl.load(gcoeff_reg_ptr + gbz + 23).to(acc_dtype) + s43 * tl.load(gcoeff_reg_ptr + gbz + 17).to(acc_dtype)

                    c53 = (a35 * vz) * c43 - (b35 * r2) * c33; s53 = (a35 * vz) * s43 - (b35 * r2) * s33
                    pk += c53 * tl.load(x_scaled_ptr + xb + 33).to(acc_dtype) + s53 * tl.load(x_scaled_ptr + xb + 27).to(acc_dtype)

                    # m = 4
                    c44 = sec4 * (vx * c33 - vy * s33); s44 = sec4 * (vx * s33 + vy * c33)
                    pk += c44 * tl.load(x_scaled_ptr + xb + 24).to(acc_dtype) + s44 * tl.load(x_scaled_ptr + xb + 16).to(acc_dtype)
                    gx_p += c44 * tl.load(gcoeff_reg_ptr + gbx + 24).to(acc_dtype) + s44 * tl.load(gcoeff_reg_ptr + gbx + 16).to(acc_dtype)
                    gy_p += c44 * tl.load(gcoeff_reg_ptr + gby + 24).to(acc_dtype) + s44 * tl.load(gcoeff_reg_ptr + gby + 16).to(acc_dtype)
                    gz_p += c44 * tl.load(gcoeff_reg_ptr + gbz + 24).to(acc_dtype) + s44 * tl.load(gcoeff_reg_ptr + gbz + 16).to(acc_dtype)

                    c54 = (sub4 * vz) * c44; s54 = (sub4 * vz) * s44
                    pk += c54 * tl.load(x_scaled_ptr + xb + 34).to(acc_dtype) + s54 * tl.load(x_scaled_ptr + xb + 26).to(acc_dtype)

                    # m = 5
                    c55 = sec5 * (vx * c44 - vy * s44); s55 = sec5 * (vx * s44 + vy * c44)
                    pk += c55 * tl.load(x_scaled_ptr + xb + 35).to(acc_dtype) + s55 * tl.load(x_scaled_ptr + xb + 25).to(acc_dtype)

                    # dchi_k / d(v) = (-30 z^2 (1-z)^2 / eta) * (v / ratio) for interior points
                    om = one - z_arg
                    dchi_dratio = tl.where(
                        interior, -30.0 * z_arg * z_arg * om * om * inv_eta, zero
                    )
                    dchi_coeff = (dfi_coeff + mu_over_g * pk) * dchi_dratio / tl.where(
                        interior, ratio, one
                    )
                    # Total dS_ov / d(c_i) contribution from pair (i, j) = (dS/dv) * inv_Rj
                    w_reg = mu_over_g * chi_k
                    fx = (dchi_coeff * vx + w_reg * gx_p) * inv_Rj
                    fy = (dchi_coeff * vy + w_reg * gy_p) * inv_Rj
                    fz = (dchi_coeff * vz + w_reg * gz_p) * inv_Rj

                    gx = tl.sum(fx.to(tl.float64), axis=0)
                    gy = tl.sum(fy.to(tl.float64), axis=0)
                    gz = tl.sum(fz.to(tl.float64), axis=0)
                    gi_x += gx
                    gi_y += gy
                    gi_z += gz
                    tl.atomic_add(grad_centres_f64_ptr + base_j + 0, -gx)
                    tl.atomic_add(grad_centres_f64_ptr + base_j + 1, -gy)
                    tl.atomic_add(grad_centres_f64_ptr + base_j + 2, -gz)

        if (gi_x != 0.0) | (gi_y != 0.0) | (gi_z != 0.0):
            tl.atomic_add(grad_centres_f64_ptr + base_i + 0, gi_x)
            tl.atomic_add(grad_centres_f64_ptr + base_i + 1, gi_y)
            tl.atomic_add(grad_centres_f64_ptr + base_i + 2, gi_z)


def triton_point_source_phi(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor,
) -> torch.Tensor:
    """Return surface potential ``Phi (B, N, P)`` using fused Triton kernel."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    phi = torch.empty((B, N, P), dtype=centres.dtype, device=centres.device)
    grid = (B * N, (P + _BLOCK_P - 1) // _BLOCK_P)
    _point_source_phi_kernel[grid](
        centres.contiguous(),
        radii.contiguous(),
        directions.contiguous(),
        charges.contiguous(),
        dipoles.contiguous(),
        phi,
        B,
        N,
        P,
        BLOCK_P=_BLOCK_P,
        USE_FP64=(centres.dtype is torch.float64),
    )
    return phi


def triton_point_source_bwd(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor,
    weight_phi: torch.Tensor,
    *,
    _native_cuda_hvp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact ``(grad_centres, grad_charges, grad_dipoles)`` of ``sum(weight_phi * Phi)``."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    gc = torch.zeros((B, N, 3), dtype=torch.float64, device=centres.device)
    gq = torch.zeros((B, N), dtype=torch.float64, device=centres.device)
    gd = torch.zeros((B, N, 3), dtype=torch.float64, device=centres.device)
    # One masked 256-point tile reduces the whole 194-node grid in FP64.
    block_p, launch_options = _hvp_launch(centres, P, _native_cuda_hvp, 256)
    grid = (B * N, (P + block_p - 1) // block_p)
    _point_source_bwd_kernel[grid](
        centres.contiguous(),
        radii.contiguous(),
        directions.contiguous(),
        charges.contiguous(),
        dipoles.contiguous(),
        weight_phi.contiguous(),
        gc,
        gq,
        gd,
        B,
        N,
        P,
        BLOCK_P=block_p,
        USE_FP64=(centres.dtype is torch.float64),
        **launch_options,
    )
    return gc.to(centres.dtype), gq.to(centres.dtype), gd.to(centres.dtype)


def triton_d_offdiag_matvec(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    ui: torch.Tensor,
    v_scaled: torch.Tensor,
    lmax: int,
    *,
    _native_cuda_hvp: bool = False,
) -> torch.Tensor:
    """Return off-diagonal double-layer surface field ``(B, N, P)``."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    Q = (lmax + 1) ** 2
    sec, sub, va, vb = get_recurrence_tables(
        lmax, str(centres.dtype), str(centres.device)
    )
    out = torch.empty((B, N, P), dtype=centres.dtype, device=centres.device)
    block_p, launch_options = _hvp_launch(centres, P, _native_cuda_hvp, _BLOCK_P)
    grid = (B * N, (P + block_p - 1) // block_p)
    _d_offdiag_matvec_kernel[grid](
        centres.contiguous(),
        radii.contiguous(),
        directions.contiguous(),
        ui.contiguous(),
        v_scaled.contiguous(),
        sec,
        sub,
        va,
        vb,
        out,
        B,
        N,
        P,
        LMAX=lmax,
        Q=Q,
        BLOCK_P=block_p,
        USE_FP64=(centres.dtype is torch.float64),
        **launch_options,
    )
    return out


def triton_dt_offdiag_matvec(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    lam_grid: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    """Return unscaled off-diagonal transpose ``sum_{i!=j,p} lam_grid_{bip} I_{Q}`` of shape ``(B, N, Q)``."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    Q = (lmax + 1) ** 2
    n_p_blocks = (P + _BLOCK_P - 1) // _BLOCK_P
    sec, sub, va, vb = get_recurrence_tables(
        lmax, str(centres.dtype), str(centres.device)
    )
    partial = torch.empty((B, N, n_p_blocks, Q), dtype=torch.float64, device=centres.device)
    grid = (B * N, n_p_blocks)
    if lmax == 5:
        _dt_offdiag_matvec_l5_kernel[grid](
            centres.contiguous(),
            radii.contiguous(),
            directions.contiguous(),
            lam_grid.contiguous(),
            sec,
            sub,
            va,
            vb,
            partial,
            B,
            N,
            P,
            BLOCK_P=_BLOCK_P,
            USE_FP64=(centres.dtype is torch.float64),
        )
    else:
        _dt_offdiag_matvec_kernel[grid](
            centres.contiguous(),
            radii.contiguous(),
            directions.contiguous(),
            lam_grid.contiguous(),
            sec,
            sub,
            va,
            vb,
            partial,
            B,
            N,
            P,
            LMAX=lmax,
            Q=Q,
            BLOCK_P=_BLOCK_P,
            USE_FP64=(centres.dtype is torch.float64),
        )
    return partial.sum(dim=2).to(centres.dtype)


def triton_d_offdiag_grad(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    lam_grid: torch.Tensor,
    v0_scaled: torch.Tensor,
    lmax: int,
    *,
    _native_cuda_hvp: bool = False,
) -> torch.Tensor:
    """Return exact ``grad_centres (B, N, 3)`` of ``sum lam_grid * (D_offdiag v0)``."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    lmax1 = lmax + 1
    q1 = (lmax1 + 1) ** 2
    g_t, _ = get_irregular_derivative_matrices(
        lmax, str(centres.dtype), str(centres.device)
    )
    # gcoeff[b, j, a, k] = sum_q v0_scaled[b, j, q] * g_t[a, q, k]
    gcoeff = torch.einsum("bnq,aqk->bnak", v0_scaled, g_t).contiguous()
    sec, sub, va, vb = get_recurrence_tables(
        lmax1, str(centres.dtype), str(centres.device)
    )
    gc = torch.zeros((B, N, 3), dtype=torch.float64, device=centres.device)
    block_p, launch_options = _hvp_launch(centres, P, _native_cuda_hvp, 256)
    grid = (B * N, (P + block_p - 1) // block_p)
    _d_offdiag_grad_kernel[grid](
        centres.contiguous(),
        radii.contiguous(),
        directions.contiguous(),
        lam_grid.contiguous(),
        gcoeff,
        sec,
        sub,
        va,
        vb,
        gc,
        B,
        N,
        P,
        LMAX1=lmax1,
        Q1=q1,
        BLOCK_P=block_p,
        USE_FP64=(centres.dtype is torch.float64),
        **launch_options,
    )
    return gc.to(centres.dtype)


def triton_d_offdiag_grad_pair(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    lam_grid_tan: torch.Tensor,
    v0_scaled: torch.Tensor,
    lam_grid: torch.Tensor,
    dv0_scaled: torch.Tensor,
    lmax: int,
    exp_idx: torch.Tensor,
    n_exp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute both D response terms with independent FP64 reductions.

    The caller must certify that both weights vanish outside exp_idx. Each
    coefficient vector is contracted in the same order as the scalar kernel.
    """
    B, N, _ = centres.shape
    P = directions.shape[0]
    dtype, device = centres.dtype, centres.device
    g_t, _ = get_irregular_derivative_matrices(lmax, str(dtype), str(device))
    # Match the original coefficient contractions, including their batch shape.
    gcoeff = torch.stack(
        (
            torch.einsum("bnq,aqk->bnak", v0_scaled, g_t),
            torch.einsum("bnq,aqk->bnak", dv0_scaled, g_t),
        )
    )
    weights = torch.stack((lam_grid_tan, lam_grid))
    gc = torch.zeros((2, B, N, 3), dtype=torch.float64, device=device)
    tables = get_recurrence_tables(lmax + 1, str(dtype), str(device))
    # The HVP caller keeps each sphere in one tile to avoid splitting FP64 sums.
    block_p, launch_options = _hvp_launch(centres, P, True, D_GRAD_PAIR_TILE)
    grid = (B * N, (P + block_p - 1) // block_p)
    _d_offdiag_grad_kernel[grid](
        centres.contiguous(), radii.contiguous(), directions.contiguous(),
        weights, gcoeff, *tables, gc, B, N, P,
        LMAX1=lmax + 1, Q1=(lmax + 2) ** 2, BLOCK_P=block_p,
        USE_FP64=dtype is torch.float64,
        exp_idx_ptr=exp_idx.contiguous(), n_exp_ptr=n_exp.contiguous(),
        **launch_options,
    )
    converted = gc.to(dtype)
    return converted[0], converted[1]


def triton_d_offdiag_jvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    ui: torch.Tensor,
    v_scaled: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    """Return directional derivative of off-diagonal D field ``(B, N, P)``."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    lmax1 = lmax + 1
    q1 = (lmax1 + 1) ** 2
    g_t, _ = get_irregular_derivative_matrices(
        lmax, str(centres.dtype), str(centres.device)
    )
    gcoeff = torch.einsum("bnq,aqk->bnak", v_scaled, g_t).contiguous()
    sec, sub, va, vb = get_recurrence_tables(
        lmax1, str(centres.dtype), str(centres.device)
    )
    out = torch.empty((B, N, P), dtype=centres.dtype, device=centres.device)
    grid = (B * N, (P + _BLOCK_P - 1) // _BLOCK_P)
    _d_offdiag_jvp_kernel[grid](
        centres.contiguous(),
        dot_centres.contiguous(),
        radii.contiguous(),
        directions.contiguous(),
        ui.contiguous(),
        gcoeff,
        sec,
        sub,
        va,
        vb,
        out,
        B,
        N,
        P,
        LMAX1=lmax1,
        Q1=q1,
        BLOCK_P=_BLOCK_P,
        USE_FP64=(centres.dtype is torch.float64),
    )
    return out


def triton_d_offdiag_hvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    lam_grid: torch.Tensor,
    v0_scaled: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    """Return exact off-diagonal 2nd partial HVP ``(B, N, 3)`` w.r.t. ``centres``."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    lmax2 = lmax + 2
    q2 = (lmax2 + 1) ** 2
    _, h_t = get_irregular_derivative_matrices(
        lmax, str(centres.dtype), str(centres.device)
    )
    hcoeff = torch.einsum("bnq,sqk->bnsk", v0_scaled, h_t).contiguous()
    sec, sub, va, vb = get_recurrence_tables(
        lmax2, str(centres.dtype), str(centres.device)
    )
    hc = torch.zeros((B, N, 3), dtype=torch.float64, device=centres.device)
    grid = (B * N, (P + _BLOCK_P - 1) // _BLOCK_P)
    _d_offdiag_hvp_kernel[grid](
        centres.contiguous(),
        dot_centres.contiguous(),
        radii.contiguous(),
        directions.contiguous(),
        lam_grid.contiguous(),
        hcoeff,
        sec,
        sub,
        va,
        vb,
        hc,
        B,
        N,
        P,
        LMAX2=lmax2,
        Q2=q2,
        BLOCK_P=_BLOCK_P,
        USE_FP64=(centres.dtype is torch.float64),
    )
    return hc.to(centres.dtype)


def triton_point_source_jvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    charges: torch.Tensor,
    dot_charges: torch.Tensor,
    dipoles: torch.Tensor,
    dot_dipoles: torch.Tensor,
) -> torch.Tensor:
    """Return directional derivative ``dot_Phi (B, N, P)``."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    out = torch.empty((B, N, P), dtype=centres.dtype, device=centres.device)
    grid = (B * N, (P + _BLOCK_P - 1) // _BLOCK_P)
    _point_source_jvp_kernel[grid](
        centres.contiguous(),
        dot_centres.contiguous(),
        radii.contiguous(),
        directions.contiguous(),
        charges.contiguous(),
        dot_charges.contiguous(),
        dipoles.contiguous(),
        dot_dipoles.contiguous(),
        out,
        B,
        N,
        P,
        BLOCK_P=_BLOCK_P,
        USE_FP64=(centres.dtype is torch.float64),
    )
    return out


def triton_point_source_hvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    charges: torch.Tensor,
    dot_charges: torch.Tensor,
    dipoles: torch.Tensor,
    dot_dipoles: torch.Tensor,
    weight_phi: torch.Tensor,
    *,
    _native_cuda_hvp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact 2nd partial ``(hvp_centres, hvp_charges, hvp_dipoles)``."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    hc = torch.zeros((B, N, 3), dtype=torch.float64, device=centres.device)
    hq = torch.zeros((B, N), dtype=torch.float64, device=centres.device)
    hd = torch.zeros((B, N, 3), dtype=torch.float64, device=centres.device)
    # For sparse tangents keep one grid point per lane.
    block_p, launch_options = _hvp_launch(centres, P, _native_cuda_hvp, 32)
    grid = (B * N, (P + block_p - 1) // block_p)
    _point_source_hvp_kernel[grid](
        centres.contiguous(),
        dot_centres.contiguous(),
        radii.contiguous(),
        directions.contiguous(),
        charges.contiguous(),
        dot_charges.contiguous(),
        dipoles.contiguous(),
        dot_dipoles.contiguous(),
        weight_phi.contiguous(),
        hc,
        hq,
        hd,
        B,
        N,
        P,
        BLOCK_P=block_p,
        USE_FP64=(centres.dtype is torch.float64),
        **launch_options,
    )
    return hc.to(centres.dtype), hq.to(centres.dtype), hd.to(centres.dtype)


def triton_dt_offdiag_jvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    lam_grid: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    """Return unscaled off-diagonal directional derivative ``(dD^T lam) (B, N, Q)``."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    lmax1 = lmax + 1
    q1 = (lmax1 + 1) ** 2
    n_p_blocks = (P + _BLOCK_P - 1) // _BLOCK_P
    sec, sub, va, vb = get_recurrence_tables(
        lmax1, str(centres.dtype), str(centres.device)
    )
    partial = torch.empty(
        (B, N, n_p_blocks, 3, q1), dtype=torch.float64, device=centres.device
    )
    grid = (B * N, n_p_blocks)
    _dt_offdiag_jvp_kernel[grid](
        centres.contiguous(),
        dot_centres.contiguous(),
        radii.contiguous(),
        directions.contiguous(),
        lam_grid.contiguous(),
        sec,
        sub,
        va,
        vb,
        partial,
        B,
        N,
        P,
        LMAX1=lmax1,
        Q1=q1,
        BLOCK_P=_BLOCK_P,
        USE_FP64=(centres.dtype is torch.float64),
    )
    accum = partial.sum(dim=2).to(centres.dtype)  # (B, N, 3, Q1)
    g_t, _ = get_irregular_derivative_matrices(
        lmax, str(centres.dtype), str(centres.device)
    )
    # g_t has shape (3, Q, Q1): (dI_q/dv_a) = sum_k g_t[a, q, k] I_k
    return torch.einsum("bnak,aqk->bnq", accum, g_t)


def triton_regular_solid_harmonics_l5(vectors: torch.Tensor) -> torch.Tensor:
    """Evaluate regular solid harmonics ``(..., 3) -> (..., 36)`` for ``lmax=5`` in one Triton launch."""
    lead_shape = vectors.shape[:-1]
    flat = vectors.reshape(-1, 3).contiguous()
    M = int(flat.shape[0])
    out = torch.empty((M, 36), dtype=flat.dtype, device=flat.device)
    if M == 0:
        return out.reshape(*lead_shape, 36)
    sec, sub, va, vb = get_recurrence_tables(5, str(flat.dtype), str(flat.device))
    block_m = 256
    grid = ((M + block_m - 1) // block_m,)
    _regular_solid_harmonics_l5_kernel[grid](
        flat,
        sec,
        sub,
        va,
        vb,
        out,
        M,
        BLOCK_M=block_m,
        USE_FP64=(flat.dtype is torch.float64),
    )
    return out.reshape(*lead_shape, 36)


def triton_overlap_grad_l5(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    index: torch.Tensor,
    valid: torch.Tensor,
    mu_grid_w: torch.Tensor,
    u_weight: torch.Tensor,
    x_scaled: torch.Tensor,
    eta: float,
) -> torch.Tensor:
    """Return exact short-range overlapping gradient ``grad_centres (B, N, 3)`` for ``lmax=5``."""
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    K = int(index.shape[1])
    if K == 0:
        return torch.zeros_like(centres)
    g_reg = get_regular_gradient_matrix(5, str(centres.dtype), str(centres.device))
    # gcoeff_reg[b, j, a, k] = sum_q x_scaled[b, j, q] * g_reg[a, q, k]
    gcoeff_reg = torch.einsum("bnq,aqk->bnak", x_scaled, g_reg).contiguous()
    sec, sub, va, vb = get_recurrence_tables(5, str(centres.dtype), str(centres.device))
    gc = torch.zeros((B, N, 3), dtype=torch.float64, device=centres.device)
    grid = (B * N, (P + _BLOCK_P - 1) // _BLOCK_P)
    _overlap_grad_l5_kernel[grid](
        centres.contiguous(),
        radii.contiguous(),
        directions.contiguous(),
        index.to(torch.int32).contiguous(),
        valid.to(torch.int8).contiguous(),
        mu_grid_w.contiguous(),
        u_weight.contiguous(),
        x_scaled.contiguous(),
        gcoeff_reg,
        sec,
        sub,
        va,
        vb,
        gc,
        B,
        N,
        P,
        K,
        float(eta),
        BLOCK_P=_BLOCK_P,
        USE_FP64=(centres.dtype is torch.float64),
    )
    return gc.to(centres.dtype)


__all__ = [
    "get_irregular_derivative_matrices",
    "get_recurrence_tables",
    "get_regular_gradient_matrix",
    "triton_d_offdiag_grad",
    "triton_d_offdiag_grad_pair",
    "triton_d_offdiag_hvp",
    "triton_d_offdiag_jvp",
    "triton_d_offdiag_matvec",
    "triton_ddpcm_available",
    "triton_dt_offdiag_jvp",
    "triton_dt_offdiag_matvec",
    "triton_overlap_grad_l5",
    "triton_point_source_bwd",
    "triton_point_source_hvp",
    "triton_point_source_jvp",
    "triton_point_source_phi",
    "triton_regular_solid_harmonics_l5",
]
