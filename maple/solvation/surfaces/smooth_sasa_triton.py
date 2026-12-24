"""Fused Triton kernels for smooth Lebedev solvent-accessible surface areas.

Computes the exact same mathematical expression as ``smooth_sasa.py``:

    A_{bi} = R_i^2 * sum_{p=0}^{P-1} w_p * prod_{k in N(i)} h(t_{bipk}),
    t_{bipk} = (|r_{bi} + R_i u_p - r_{b, j(i,k)}| - R_{j(i,k)}) / w + 1/2,

where ``h(t) = t^3 (6 t^2 - 15 t + 10)`` on ``(0, 1)``, ``0`` for ``t <= 0``,
and ``1`` for ``t >= 1``.

Instead of materializing the ``([B,] N, P, K, 3)`` displacement tensor (~900 MiB
at B=4, N=68, P=2702), all neighbor distances, quintic switches, exposure
products, and exact analytical leave-one-out gradients are accumulated in GPU
registers.  Backward accumulates coordinate gradients in FP64 global buffers
before casting back to the input dtype, avoiding atomic-order FP32 drift while
allocating only O(B * N) device memory.

Second-order derivatives (``create_graph=True``) are handled transparently via
chunked differentiable PyTorch recomputation over the Lebedev grid.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - optional GPU accelerator
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

_BLOCK_P = 128


def triton_smooth_sasa_available() -> bool:
    return _TRITON_AVAILABLE and torch.cuda.is_available()


if _TRITON_AVAILABLE:

    @triton.jit
    def _smooth_sasa_fwd_kernel(
        pos_ptr,
        radii_ptr,
        dirs_ptr,
        weights_ptr,
        idx_ptr,
        valid_ptr,
        partial_out_ptr,
        B,
        N,
        P,
        K,
        inv_width: tl.float64,
        tiny_val: tl.float64,
        n_p_blocks,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P

        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        # Load atom i position and radius.
        base_i = (b * N + i) * 3
        rix = tl.load(pos_ptr + base_i + 0).to(acc_dtype)
        riy = tl.load(pos_ptr + base_i + 1).to(acc_dtype)
        riz = tl.load(pos_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        # Load Lebedev unit directions and weights for this BLOCK_P tile.
        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)
        wp = tl.load(weights_ptr + p_offs, mask=p_mask, other=0.0).to(acc_dtype)

        # Grid points x_{bip} = r_{bi} + R_i u_p.
        px = rix + Ri * ux
        py = riy + Ri * uy
        pz = riz + Ri * uz

        exposure = tl.where(p_mask, tl.full((BLOCK_P,), 1.0, dtype=acc_dtype), 0.0)
        inv_w = inv_width.to(acc_dtype)
        tiny = tiny_val.to(acc_dtype)
        half = tl.full((), 0.5, dtype=acc_dtype)
        zero = tl.full((), 0.0, dtype=acc_dtype)
        one = tl.full((), 1.0, dtype=acc_dtype)

        # Loop over padded neighbours k = 0..K-1.
        idx_row = i * K
        for k in range(K):
            is_valid = tl.load(valid_ptr + idx_row + k)
            if is_valid != 0:
                j = tl.load(idx_ptr + idx_row + k)
                base_j = (b * N + j) * 3
                rjx = tl.load(pos_ptr + base_j + 0).to(acc_dtype)
                rjy = tl.load(pos_ptr + base_j + 1).to(acc_dtype)
                rjz = tl.load(pos_ptr + base_j + 2).to(acc_dtype)
                Rj = tl.load(radii_ptr + j).to(acc_dtype)

                dx = px - rjx
                dy = py - rjy
                dz = pz - rjz
                dist2 = dx * dx + dy * dy + dz * dz
                dist = tl.sqrt(tl.maximum(dist2, tiny))
                t = (dist - Rj) * inv_w + half
                tc = tl.minimum(tl.maximum(t, zero), one)
                tc2 = tc * tc
                h = tc2 * tc * (tc * (6.0 * tc - 15.0) + 10.0)
                exposure = exposure * h

        partial_sum = tl.sum(exposure * wp, axis=0)
        tl.store(partial_out_ptr + pid_bn * n_p_blocks + pid_p, partial_sum)

    @triton.jit
    def _smooth_sasa_bwd_kernel(
        pos_ptr,
        radii_ptr,
        dirs_ptr,
        weights_ptr,
        idx_ptr,
        valid_ptr,
        grad_areas_ptr,
        grad_pos_f64_ptr,
        B,
        N,
        P,
        K,
        inv_width: tl.float64,
        tiny_val: tl.float64,
        BLOCK_P: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        pid_bn = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = pid_bn // N
        i = pid_bn - b * N

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < P

        acc_dtype = tl.float64 if USE_FP64 else tl.float32

        grad_area = tl.load(grad_areas_ptr + pid_bn).to(acc_dtype)
        if grad_area == 0.0:
            return

        base_i = (b * N + i) * 3
        rix = tl.load(pos_ptr + base_i + 0).to(acc_dtype)
        riy = tl.load(pos_ptr + base_i + 1).to(acc_dtype)
        riz = tl.load(pos_ptr + base_i + 2).to(acc_dtype)
        Ri = tl.load(radii_ptr + i).to(acc_dtype)

        ux = tl.load(dirs_ptr + p_offs * 3 + 0, mask=p_mask, other=0.0).to(acc_dtype)
        uy = tl.load(dirs_ptr + p_offs * 3 + 1, mask=p_mask, other=0.0).to(acc_dtype)
        uz = tl.load(dirs_ptr + p_offs * 3 + 2, mask=p_mask, other=0.0).to(acc_dtype)
        wp = tl.load(weights_ptr + p_offs, mask=p_mask, other=0.0).to(acc_dtype)

        px = rix + Ri * ux
        py = riy + Ri * uy
        pz = riz + Ri * uz

        inv_w = inv_width.to(acc_dtype)
        tiny = tiny_val.to(acc_dtype)
        half = tl.full((), 0.5, dtype=acc_dtype)
        zero = tl.full((), 0.0, dtype=acc_dtype)
        one = tl.full((), 1.0, dtype=acc_dtype)

        # Pass 1: accumulate nonzero product & zero count/index per grid point.
        prod_nz = tl.full((BLOCK_P,), 1.0, dtype=acc_dtype)
        zero_count = tl.zeros((BLOCK_P,), dtype=tl.int32)
        zero_idx = tl.full((BLOCK_P,), -1, dtype=tl.int32)

        idx_row = i * K
        for k in range(K):
            is_valid = tl.load(valid_ptr + idx_row + k)
            if is_valid != 0:
                j = tl.load(idx_ptr + idx_row + k)
                base_j = (b * N + j) * 3
                rjx = tl.load(pos_ptr + base_j + 0).to(acc_dtype)
                rjy = tl.load(pos_ptr + base_j + 1).to(acc_dtype)
                rjz = tl.load(pos_ptr + base_j + 2).to(acc_dtype)
                Rj = tl.load(radii_ptr + j).to(acc_dtype)

                dx = px - rjx
                dy = py - rjy
                dz = pz - rjz
                dist2 = dx * dx + dy * dy + dz * dz
                dist = tl.sqrt(tl.maximum(dist2, tiny))
                t = (dist - Rj) * inv_w + half
                tc = tl.minimum(tl.maximum(t, zero), one)
                tc2 = tc * tc
                h = tc2 * tc * (tc * (6.0 * tc - 15.0) + 10.0)

                is_zero = h == zero
                zero_count = zero_count + tl.where(is_zero, 1, 0)
                zero_idx = tl.where(is_zero, k, zero_idx)
                prod_nz = tl.where(is_zero, prod_nz, prod_nz * h)

        # If every point in this tile has >= 2 zeros, all gradients vanish.
        can_have_grad = p_mask & (zero_count <= 1)
        if tl.sum(can_have_grad.to(tl.int32), axis=0) == 0:
            return

        prefactor = (grad_area * Ri * Ri) * wp * inv_w

        # Pass 2: compute exact leave-one-out gradient contributions per neighbor.
        gi_x = tl.full((), 0.0, dtype=tl.float64)
        gi_y = tl.full((), 0.0, dtype=tl.float64)
        gi_z = tl.full((), 0.0, dtype=tl.float64)

        for k in range(K):
            is_valid = tl.load(valid_ptr + idx_row + k)
            if is_valid != 0:
                j = tl.load(idx_ptr + idx_row + k)
                base_j = (b * N + j) * 3
                rjx = tl.load(pos_ptr + base_j + 0).to(acc_dtype)
                rjy = tl.load(pos_ptr + base_j + 1).to(acc_dtype)
                rjz = tl.load(pos_ptr + base_j + 2).to(acc_dtype)
                Rj = tl.load(radii_ptr + j).to(acc_dtype)

                dx = px - rjx
                dy = py - rjy
                dz = pz - rjz
                dist2 = dx * dx + dy * dy + dz * dz
                dist = tl.sqrt(tl.maximum(dist2, tiny))
                t = (dist - Rj) * inv_w + half

                # Derivative dh/dt is nonzero strictly inside 0 < t < 1.
                active = can_have_grad & (t > zero) & (t < one)
                if tl.sum(active.to(tl.int32), axis=0) > 0:
                    tc = tl.minimum(tl.maximum(t, zero), one)
                    tc2 = tc * tc
                    h = tc2 * tc * (tc * (6.0 * tc - 15.0) + 10.0)
                    om = one - tc
                    dh_dt = 30.0 * tc2 * om * om

                    # Exact leave-one-out product without 0/0.
                    safe_h = tl.where(h > zero, h, one)
                    loo = tl.where(
                        zero_count == 0,
                        prod_nz / safe_h,
                        tl.where((zero_count == 1) & (zero_idx == k), prod_nz, zero),
                    )
                    # Note: if dist2 <= tiny, clamp gradient is 0 (measure-zero hit).
                    scale = tl.where(
                        active & (dist2 > tiny),
                        prefactor * loo * dh_dt / dist,
                        zero,
                    )
                    gx = tl.sum((scale * dx).to(tl.float64), axis=0)
                    gy = tl.sum((scale * dy).to(tl.float64), axis=0)
                    gz = tl.sum((scale * dz).to(tl.float64), axis=0)

                    gi_x += gx
                    gi_y += gy
                    gi_z += gz

                    tl.atomic_add(grad_pos_f64_ptr + base_j + 0, -gx)
                    tl.atomic_add(grad_pos_f64_ptr + base_j + 1, -gy)
                    tl.atomic_add(grad_pos_f64_ptr + base_j + 2, -gz)

        if (gi_x != 0.0) | (gi_y != 0.0) | (gi_z != 0.0):
            tl.atomic_add(grad_pos_f64_ptr + base_i + 0, gi_x)
            tl.atomic_add(grad_pos_f64_ptr + base_i + 1, gi_y)
            tl.atomic_add(grad_pos_f64_ptr + base_i + 2, gi_z)


def _smooth_sasa_chunked_torch(
    positions: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    index: torch.Tensor,
    valid: torch.Tensor,
    width: float,
    *,
    chunk_p: int = 256,
) -> torch.Tensor:
    """Memory-bounded differentiable PyTorch SASA over Lebedev point chunks.

    Used on CPU and for second-order differentiation (``create_graph=True``),
    keeping peak memory proportional to ``chunk_p`` instead of full ``P=2702``.
    """
    dtype = positions.dtype
    tiny = torch.finfo(dtype).tiny
    p_total = int(directions.shape[0])
    n_neighbors = int(index.shape[1])
    if n_neighbors == 0:
        total_w = weights.sum()
        base = (radii * radii * total_w).expand(*positions.shape[:-1])
        # Keep coordinate graph connection (exact zero gradient) if needed.
        return base + 0.0 * positions.sum(dim=-1)

    neighbour_positions = positions[..., index, :]  # ([B,] N, K, 3)
    neighbour_radii = radii[index]  # (N, K)
    inv_width = 1.0 / width
    area_sum = positions.new_zeros(positions.shape[:-1])
    for start in range(0, p_total, chunk_p):
        end = min(start + chunk_p, p_total)
        dir_c = directions[start:end]  # (Pc, 3)
        w_c = weights[start:end]  # (Pc,)
        points = (
            positions[..., :, None, :] + radii[:, None, None] * dir_c[None, :, :]
        )
        delta = points[..., :, :, None, :] - neighbour_positions[..., :, None, :, :]
        squared = torch.sum(delta * delta, dim=-1)
        distance = torch.sqrt(torch.clamp(squared, min=tiny))
        t = (distance - neighbour_radii[:, None, :]) * inv_width + 0.5
        clamped = t.clamp(0.0, 1.0)
        step = clamped * clamped * clamped * (clamped * (6.0 * clamped - 15.0) + 10.0)
        step = torch.where(valid[:, None, :], step, torch.ones_like(step))
        exposure = torch.prod(step, dim=-1)
        area_sum = area_sum + torch.sum(exposure * w_c[None, :], dim=-1)
    return radii * radii * area_sum


class _TritonSmoothSASAFunction(torch.autograd.Function):
    """Differentiable Triton Smooth-SASA with exact analytical 1st-order & chunked 2nd-order."""

    @staticmethod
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
        unbatched = positions.ndim == 2
        pos_3d = positions.unsqueeze(0) if unbatched else positions
        pos_c = pos_3d.contiguous()
        radii_c = radii.contiguous()
        dirs_c = directions.contiguous()
        weights_c = weights.contiguous()
        idx_c = index.to(torch.int32).contiguous()
        valid_c = valid.to(torch.int8).contiguous()

        B, N, _ = pos_c.shape
        P = int(dirs_c.shape[0])
        K = int(idx_c.shape[1])
        use_fp64 = pos_c.dtype is torch.float64
        tiny_val = float(torch.finfo(pos_c.dtype).tiny)
        inv_width = 1.0 / float(width)

        n_p_blocks = (P + _BLOCK_P - 1) // _BLOCK_P
        partial = torch.empty(
            (B * N, n_p_blocks), dtype=pos_c.dtype, device=pos_c.device
        )
        grid = (B * N, n_p_blocks)
        _smooth_sasa_fwd_kernel[grid](
            pos_c,
            radii_c,
            dirs_c,
            weights_c,
            idx_c,
            valid_c,
            partial,
            B,
            N,
            P,
            K,
            inv_width,
            tiny_val,
            n_p_blocks,
            BLOCK_P=_BLOCK_P,
            USE_FP64=use_fp64,
        )
        areas_2d = partial.sum(dim=-1).reshape(B, N) * (radii_c * radii_c)[None, :]
        areas = areas_2d[0] if unbatched else areas_2d

        ctx.save_for_backward(
            positions, radii_c, dirs_c, weights_c, idx_c, valid_c, index, valid
        )
        ctx.width = float(width)
        ctx.unbatched = unbatched
        return areas

    @staticmethod
    def backward(ctx, grad_areas: torch.Tensor):
        (
            positions,
            radii_c,
            dirs_c,
            weights_c,
            idx_c,
            valid_c,
            index_long,
            valid_bool,
        ) = ctx.saved_tensors
        width = ctx.width
        unbatched = ctx.unbatched

        if torch.is_grad_enabled():
            # Second-order differentiation (create_graph=True): compute the
            # first derivative differentiably over bounded Lebedev point chunks.
            chunk_p = 256
            p_total = int(dirs_c.shape[0])
            grad_pos = torch.zeros_like(positions)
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
                    grad_pos = grad_pos + g_chunk
            return grad_pos, None, None, None, None, None, None

        # Fast first-order analytical Triton backward (FP64 accumulation).
        pos_3d = (positions.unsqueeze(0) if unbatched else positions).contiguous()
        grad_areas_2d = (
            grad_areas.unsqueeze(0) if unbatched else grad_areas
        ).contiguous()
        B, N, _ = pos_3d.shape
        P = int(dirs_c.shape[0])
        K = int(idx_c.shape[1])
        use_fp64 = pos_3d.dtype is torch.float64
        tiny_val = float(torch.finfo(pos_3d.dtype).tiny)
        inv_width = 1.0 / width
        n_p_blocks = (P + _BLOCK_P - 1) // _BLOCK_P

        grad_pos_f64 = torch.zeros(
            (B, N, 3), dtype=torch.float64, device=pos_3d.device
        )
        if K > 0:
            grid = (B * N, n_p_blocks)
            _smooth_sasa_bwd_kernel[grid](
                pos_3d,
                radii_c,
                dirs_c,
                weights_c,
                idx_c,
                valid_c,
                grad_areas_2d,
                grad_pos_f64,
                B,
                N,
                P,
                K,
                inv_width,
                tiny_val,
                BLOCK_P=_BLOCK_P,
                USE_FP64=use_fp64,
            )
        grad_pos = grad_pos_f64.to(dtype=pos_3d.dtype)
        if unbatched:
            grad_pos = grad_pos[0]
        return grad_pos, None, None, None, None, None, None


def smooth_sasa_areas_triton(
    positions: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    index: torch.Tensor,
    valid: torch.Tensor,
    width: float,
) -> torch.Tensor:
    """Compute smooth SASA areas on CUDA via fused Triton forward/backward kernels."""
    return _TritonSmoothSASAFunction.apply(
        positions, radii, directions, weights, index, valid, float(width)
    )


__all__ = [
    "_smooth_sasa_chunked_torch",
    "smooth_sasa_areas_triton",
    "triton_smooth_sasa_available",
]
