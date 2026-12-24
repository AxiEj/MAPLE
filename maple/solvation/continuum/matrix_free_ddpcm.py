"""Matrix-free adjoint ddPCM solver with O(B*N*P) memory and exact 1st/2nd derivatives.

Solves the exact same ddX 0.8.0 equations as ``TorchDDPCM``:

    R_eps y = R_inf b,      R_inf = 2 pi I - D,   R_eps = 2 pi (eps+1)/(eps-1) I - D
    L x     = y,
    E       = 1/2 * HARTREE_TO_EV * psi^T x,

without assembling ``(B, 36N, 36N)`` dense matrices or ``(B, N, P, N, 3)``
displacement tensors:

- Short-range cavity partition (``chi, f, u, g``) and sparse off-diagonal
  single-layer blocks ``L_ij`` use only exact overlapping sphere pairs
  ``|c_i - c_j| < R_i + (1 + eta/2) R_j + 1e-4`` (O(N) pairs).
- Long-range point-source potentials ``Phi`` and double-layer actions ``D v`` /
  ``D^T lam`` run matrix-free in fused Triton kernels on CUDA (and chunked
  PyTorch on CPU).
- Linear systems use batched block-Jacobi preconditioned GMRES certified by the
  exact unpreconditioned relative residual ``||Ax - b||_2 / max(||b||_2, 1)``.
- First-order gradients use the exact Lagrangian adjoint (2 extra matrix-free
  solves, zero autograd tape through the linear solves):
      L^T mu = 1/2 c psi,   R_eps^T lam = mu,   alpha = R_inf^T lam,   v0 = y - b
      dJ = 1/2 c (dpsi)^T x - mu^T (dL) x + lam^T (dD) v0 + alpha^T (db).
- Second-order derivatives (``create_graph=True`` for HVP / analytic Hessian)
  use the exact tangent-adjoint linear system (4 matrix-free solves + exact
  contracted 2nd partials), keeping peak VRAM O(B * N * P) even for large
  molecules where dense HVP/Hessian would OOM.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable
import warnings

from ase.units import Bohr
import torch

from maple.solvation.api.units import HARTREE_TO_EV
from maple.solvation.numerical_precision import validate_ddpcm_controls

from .ddpcm_cuda import (
    cuda_adjoint_solve,
    cuda_build_overlap_tables,
    cuda_ddpcm_available,
    cuda_dt_offdiag_jvp,
    cuda_first_order_grads_fused,
    cuda_linear_solve,
    cuda_overlap_hvp,
    cuda_overlap_tangents_jvp,
    cuda_point_source_bwd,
    cuda_primal_solve,
    get_regular_hessian_matrix,
)
from .ddpcm_triton import (
    D_GRAD_PAIR_TILE,
    get_irregular_derivative_matrices,
    get_regular_gradient_matrix,
    triton_d_offdiag_grad,
    triton_d_offdiag_grad_pair,
    triton_d_offdiag_hvp,
    triton_d_offdiag_jvp,
    triton_d_offdiag_matvec,
    triton_ddpcm_available,
    triton_dt_offdiag_jvp,
    triton_dt_offdiag_matvec,
    triton_overlap_grad_l5,
    triton_point_source_bwd,
    triton_point_source_hvp,
    triton_point_source_jvp,
    triton_point_source_phi,
    triton_regular_solid_harmonics_l5,
)
from .fp32_partition import (
    fp32_partition_normalizer,
    stable_fp32_partition,
)
from .real_harmonics import (
    irregular_solid_harmonics,
    regular_solid_harmonics,
)

_OVERLAP_SAFETY_BOHR = 1.0e-4


@dataclass(slots=True)
class _OverlapTable:
    """Exact padded overlapping-pair table shared across a batch of B geometries."""

    index: torch.Tensor  # (N, K) long
    valid: torch.Tensor  # (N, K) bool
    k_max: int


class DDPCMWarmStartCache:
    """Per-member trajectory predictor-corrector cache for matrix-free ddPCM Krylov solves.

    Stores the last 2 primal ``(v0, x)`` and unit-scaled adjoint ``(mu, lam)`` solutions
    on GPU (< 1 MiB even at N=200, B=4).  Every linear solve still certifies the exact
    unpreconditioned relative residual ``solve_tol`` and automatically falls back per batch
    member to a zero initial guess on GPU whenever ``||r_0|| >= ||rhs||``.
    """

    def __init__(self) -> None:
        self._p_centres_1: torch.Tensor | None = None
        self._p_centres_2: torch.Tensor | None = None
        self._v0_1: torch.Tensor | None = None
        self._v0_2: torch.Tensor | None = None
        self._x_1: torch.Tensor | None = None
        self._x_2: torch.Tensor | None = None

        self._a_centres_1: torch.Tensor | None = None
        self._a_centres_2: torch.Tensor | None = None
        self._mu_1: torch.Tensor | None = None
        self._mu_2: torch.Tensor | None = None
        self._lam_1: torch.Tensor | None = None
        self._lam_2: torch.Tensor | None = None

    @staticmethod
    def _predict_pair(
        centres: torch.Tensor,
        c1: torch.Tensor | None,
        c2: torch.Tensor | None,
        u1: torch.Tensor | None,
        u2: torch.Tensor | None,
        v1: torch.Tensor | None,
        v2: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if (
            c1 is None
            or u1 is None
            or v1 is None
            or c1.shape != centres.shape
            or c1.dtype != centres.dtype
            or c1.device != centres.device
        ):
            return None, None
        # Per-member displacement in bohr (0.5 A ~= 0.95 bohr, 0.25 A ~= 0.47 bohr)
        disp = (centres - c1).abs().amax(dim=(-2, -1))  # (B,)
        close_mask = (disp < 0.95)[:, None, None]
        if c2 is not None and u2 is not None and v2 is not None and c2.shape == centres.shape:
            prev_disp = (c1 - c2).abs().amax(dim=(-2, -1))
            # Linear extrapolation along smooth trajectory steps (strictly per-member!)
            smooth_mask = ((disp < 0.47) & (prev_disp < 0.47) & (disp > 0.0))[:, None, None]
            u_extrap = 2.0 * u1 - u2
            v_extrap = 2.0 * v1 - v2
            u_pred = torch.where(smooth_mask, u_extrap, u1)
            v_pred = torch.where(smooth_mask, v_extrap, v1)
        else:
            u_pred = u1
            v_pred = v1
        return (
            torch.where(close_mask, u_pred, torch.zeros_like(u_pred)),
            torch.where(close_mask, v_pred, torch.zeros_like(v_pred)),
        )

    def predict_primal(
        self, centres: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return self._predict_pair(
            centres,
            self._p_centres_1,
            self._p_centres_2,
            self._v0_1,
            self._v0_2,
            self._x_1,
            self._x_2,
        )

    def update_primal(
        self, centres: torch.Tensor, v0: torch.Tensor, x: torch.Tensor
    ) -> None:
        if (
            self._p_centres_1 is not None
            and self._p_centres_1.shape == centres.shape
            and self._p_centres_1.dtype == centres.dtype
            and self._p_centres_1.device == centres.device
        ):
            self._p_centres_2 = self._p_centres_1
            self._v0_2 = self._v0_1
            self._x_2 = self._x_1
        else:
            self._p_centres_2 = None
            self._v0_2 = None
            self._x_2 = None
        self._p_centres_1 = centres.detach().clone()
        self._v0_1 = v0.detach().clone()
        self._x_1 = x.detach().clone()

    def predict_adjoint(
        self, centres: torch.Tensor, scale_b: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        mu_u, lam_u = self._predict_pair(
            centres,
            self._a_centres_1,
            self._a_centres_2,
            self._mu_1,
            self._mu_2,
            self._lam_1,
            self._lam_2,
        )
        if mu_u is None or lam_u is None:
            return None, None
        sc = scale_b[:, None, None]
        return mu_u * sc, lam_u * sc

    def update_adjoint(
        self,
        centres: torch.Tensor,
        scale_b: torch.Tensor,
        mu: torch.Tensor,
        lam: torch.Tensor,
    ) -> None:
        sc = scale_b[:, None, None]
        nonzero = sc != 0.0
        safe_sc = torch.where(nonzero, sc, torch.ones_like(sc))
        mu_u = torch.where(nonzero, mu.detach() / safe_sc, torch.zeros_like(mu))
        lam_u = torch.where(nonzero, lam.detach() / safe_sc, torch.zeros_like(lam))
        if (
            self._a_centres_1 is not None
            and self._a_centres_1.shape == centres.shape
            and self._a_centres_1.dtype == centres.dtype
            and self._a_centres_1.device == centres.device
        ):
            self._a_centres_2 = self._a_centres_1
            self._mu_2 = self._mu_1
            self._lam_2 = self._lam_1
        else:
            self._a_centres_2 = None
            self._mu_2 = None
            self._lam_2 = None
        self._a_centres_1 = centres.detach().clone()
        self._mu_1 = mu_u
        self._lam_1 = lam_u


def _build_overlap_table(
    centres_detached: torch.Tensor, radii: torch.Tensor, eta: float
) -> _OverlapTable:
    """Return exact union overlapping neighbour table for ``centres (B, N, 3)``."""
    with torch.no_grad():
        n = int(centres_detached.shape[1])
        dist = torch.cdist(centres_detached, centres_detached)  # (B, N, N)
        cutoff = radii[:, None] + (1.0 + 0.5 * eta) * radii[None, :] + _OVERLAP_SAFETY_BOHR
        eye = torch.eye(n, dtype=torch.bool, device=centres_detached.device)
        nonself = ~eye[None, :, :]
        coincident = (dist <= 1.0e-13) & nonself
        mask = (dist < cutoff[None, :, :]) & nonself
        mask_union = mask.any(dim=0)  # (N, N)
        counts = mask_union.sum(dim=1)
        if n > 1:
            meta = torch.stack((counts.max(), coincident.any().to(counts.dtype))).cpu().tolist()
            k_max = int(meta[0])
            if meta[1]:
                raise RuntimeError("two distinct ddPCM sphere centres coincide.")
        else:
            k_max = 0
        if k_max == 0:
            empty_i = torch.zeros((n, 0), dtype=torch.long, device=centres_detached.device)
            empty_v = torch.zeros((n, 0), dtype=torch.bool, device=centres_detached.device)
            return _OverlapTable(empty_i, empty_v, 0)
        # Use int64 (int8 overflows at n >= 128!).
        order = torch.argsort(
            (~mask_union).to(torch.long) * n
            + torch.arange(n, device=centres_detached.device),
            dim=1,
            stable=True,
        )[:, :k_max]
        valid = torch.gather(mask_union, 1, order)
        index = torch.where(valid, order, torch.zeros_like(order))
        return _OverlapTable(index, valid, k_max)


def _switch_fp64(distance_ratio: torch.Tensor, eta: float) -> torch.Tensor:
    shifted = distance_ratio - 0.5 * eta
    a = 1.0 - shifted
    z = a / eta
    poly = z * z * z * (z * (6.0 * z - 15.0) + 10.0)
    return torch.where(
        a <= 0.0,
        torch.zeros_like(a),
        torch.where(a >= eta, torch.ones_like(a), poly),
    )


def _overlap_partition(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    table: _OverlapTable,
    eta: float,
    *,
    check_coincident: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact ``(ov_delta, ov_ratios, ov_owner, chi, fi, ui, normalizer)`` on overlapping pairs.

    ``centres`` has shape ``(B, N, 3)``.  Because excluded pairs have
    ``distance / R_j >= 1 + eta/2 + 1e-4 / R_j``, ``chi == 0`` outside ``table``
    identically in value and all derivatives.
    """
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    K = table.k_max
    if K == 0:
        empty_d = centres.new_zeros((B, N, P, 0, 3))
        empty_r = centres.new_ones((B, N, P, 0))
        empty_m = torch.ones((N, 1, 0), dtype=torch.bool, device=centres.device)
        chi = centres.new_zeros((B, N, P, 0))
        fi = centres.new_zeros((B, N, P))
        ui = centres.new_ones((B, N, P))
        norm = centres.new_ones((B, N, P))
        return empty_d, empty_r, empty_m, chi, fi, ui, norm

    nodes = centres[:, :, None, :] + radii[None, :, None, None] * directions[None, None, :, :]
    nbr_centres = centres[:, table.index, :]  # (B, N, K, 3)
    nbr_radii = radii[table.index]  # (N, K)
    ov_delta = nodes[:, :, :, None, :] - nbr_centres[:, :, None, :, :]  # (B, N, P, K, 3)
    ov_dist = torch.linalg.vector_norm(ov_delta, dim=-1)  # (B, N, P, K)
    ov_owner = (~table.valid)[:, None, :]  # (N, 1, K) - invalid padding treated like self

    # A node on sphere i coinciding with centre j implies |c_i-c_j| = R_i,
    # so every possible coincidence is inside this overlap table.
    if check_coincident:
        min_bad = (
            torch.where(ov_owner, torch.full_like(ov_dist, 1.0), ov_dist) <= 1.0e-13
        ).any()
        if bool(min_bad.detach().cpu()):
            raise RuntimeError("a ddPCM grid node coincides with a distinct sphere centre.")

    safe_dist = torch.where(ov_owner, torch.ones_like(ov_dist), ov_dist)
    ov_ratios = torch.where(
        ov_owner, torch.ones_like(ov_dist), safe_dist / nbr_radii[None, :, None, :]
    )
    if centres.dtype is torch.float32:
        chi, fi, ui = stable_fp32_partition(ov_ratios, ov_owner, eta=eta)
        normalizer = fp32_partition_normalizer(ov_ratios, ov_owner, fi, eta=eta)
    else:
        chi = torch.where(ov_owner, torch.zeros_like(ov_ratios), _switch_fp64(ov_ratios, eta))
        fi = torch.sum(chi, dim=-1)
        ui = torch.clamp(1.0 - fi, min=0.0)
        normalizer = torch.clamp(fi, min=1.0)
    return ov_delta, ov_ratios, ov_owner, chi, fi, ui, normalizer


# ---------------------------------------------------------------------------
# CPU / generic PyTorch fallbacks for long-range operators (chunked over atoms)
# ---------------------------------------------------------------------------


def _torch_point_source_phi(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor,
) -> torch.Tensor:
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    nodes = centres[:, :, None, :] + radii[None, :, None, None] * directions[None, None, :, :]
    phi = centres.new_zeros((B, N, P))
    chunk = max(1, 32)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        delta = nodes[:, start:end, :, None, :] - centres[:, None, None, :, :]
        dist = torch.linalg.vector_norm(delta, dim=-1)
        inv_r = 1.0 / dist
        inv_r3 = inv_r * inv_r * inv_r
        dot = (delta * dipoles[:, None, None, :, :]).sum(dim=-1)
        phi[:, start:end] = (charges[:, None, None, :] * inv_r + dot * inv_r3).sum(dim=-1)
    return phi


def _torch_point_source_bwd(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor,
    weight_phi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.enable_grad():
        c = centres.detach().clone().requires_grad_(True)
        q = charges.detach().clone().requires_grad_(True)
        d = dipoles.detach().clone().requires_grad_(True)
        phi = _torch_point_source_phi(c, radii, directions, q, d)
        gc, gq, gd = torch.autograd.grad((weight_phi * phi).sum(), (c, q, d))
    return gc, gq, gd


def _torch_point_source_jvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    charges: torch.Tensor,
    dot_charges: torch.Tensor,
    dipoles: torch.Tensor,
    dot_dipoles: torch.Tensor,
) -> torch.Tensor:
    with torch.autograd.forward_ad.dual_level():
        c = torch.autograd.forward_ad.make_dual(centres, dot_centres)
        q = torch.autograd.forward_ad.make_dual(charges, dot_charges)
        d = torch.autograd.forward_ad.make_dual(dipoles, dot_dipoles)
        phi = _torch_point_source_phi(c, radii, directions, q, d)
        tan = torch.autograd.forward_ad.unpack_dual(phi).tangent
        return torch.zeros_like(phi) if tan is None else tan


def _torch_point_source_hvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    charges: torch.Tensor,
    dot_charges: torch.Tensor,
    dipoles: torch.Tensor,
    dot_dipoles: torch.Tensor,
    weight_phi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.enable_grad():
        c = centres.detach().clone().requires_grad_(True)
        q = charges.detach().clone().requires_grad_(True)
        d = dipoles.detach().clone().requires_grad_(True)
        phi = _torch_point_source_phi(c, radii, directions, q, d)
        gc, gq, gd = torch.autograd.grad((weight_phi * phi).sum(), (c, q, d), create_graph=True)
        dot = (gc * dot_centres).sum() + (gq * dot_charges).sum() + (gd * dot_dipoles).sum()
        hc, hq, hd = torch.autograd.grad(dot, (c, q, d), allow_unused=True)
    return (
        torch.zeros_like(centres) if hc is None else hc,
        torch.zeros_like(charges) if hq is None else hq,
        torch.zeros_like(dipoles) if hd is None else hd,
    )


def _torch_d_offdiag_matvec(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    ui: torch.Tensor,
    v_scaled: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    nodes = centres[:, :, None, :] + radii[None, :, None, None] * directions[None, None, :, :]
    out = centres.new_zeros((B, N, P))
    for i in range(N):
        if not bool((ui[:, i] > 0.0).any()):
            continue
        acc = centres.new_zeros((B, P))
        for j in range(N):
            if j == i:
                continue
            delta = nodes[:, i] - centres[:, j : j + 1]  # (B, P, 3)
            vec = delta / radii[j]
            irr = irregular_solid_harmonics(vec, lmax)  # (B, P, Q)
            acc = acc + (irr * v_scaled[:, j : j + 1, :]).sum(dim=-1)
        out[:, i] = torch.where(ui[:, i] > 0.0, acc, torch.zeros_like(acc))
    return out


def _torch_dt_offdiag_matvec(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    lam_grid: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    B, N, _ = centres.shape
    Q = (lmax + 1) ** 2
    nodes = centres[:, :, None, :] + radii[None, :, None, None] * directions[None, None, :, :]
    out = centres.new_zeros((B, N, Q))
    for j in range(N):
        acc = centres.new_zeros((B, Q))
        for i in range(N):
            if i == j or not bool((lam_grid[:, i] != 0.0).any()):
                continue
            delta = nodes[:, i] - centres[:, j : j + 1]
            irr = irregular_solid_harmonics(delta / radii[j], lmax)
            acc = acc + (lam_grid[:, i, :, None] * irr).sum(dim=1)
        out[:, j] = acc
    return out


def _torch_d_offdiag_grad(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    lam_grid: torch.Tensor,
    v0_scaled: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    B, N, _ = centres.shape
    g_t, _ = get_irregular_derivative_matrices(
        lmax, str(centres.dtype), str(centres.device)
    )
    gcoeff = torch.einsum("bnq,aqk->bnak", v0_scaled, g_t)
    nodes = centres[:, :, None, :] + radii[None, :, None, None] * directions[None, None, :, :]
    gc = centres.new_zeros((B, N, 3))
    for i in range(N):
        if not bool((lam_grid[:, i] != 0.0).any()):
            continue
        for j in range(N):
            if j == i:
                continue
            delta = nodes[:, i] - centres[:, j : j + 1]
            irr1 = irregular_solid_harmonics(delta / radii[j], lmax + 1)  # (B, P, Q1)
            # (B, P, 3)
            grad_v = torch.einsum("bpk,bak->bpa", irr1, gcoeff[:, j])
            contrib = (lam_grid[:, i, :, None] * grad_v).sum(dim=1) / radii[j]
            gc[:, i] = gc[:, i] + contrib
            gc[:, j] = gc[:, j] - contrib
    return gc


def _torch_d_offdiag_jvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    ui: torch.Tensor,
    v_scaled: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    B, N, _ = centres.shape
    P = int(directions.shape[0])
    g_t, _ = get_irregular_derivative_matrices(
        lmax, str(centres.dtype), str(centres.device)
    )
    gcoeff = torch.einsum("bnq,aqk->bnak", v_scaled, g_t)
    nodes = centres[:, :, None, :] + radii[None, :, None, None] * directions[None, None, :, :]
    out = centres.new_zeros((B, N, P))
    for i in range(N):
        if not bool((ui[:, i] > 0.0).any()):
            continue
        acc = centres.new_zeros((B, P))
        for j in range(N):
            if j == i:
                continue
            dv = (dot_centres[:, i] - dot_centres[:, j]) / radii[j]  # (B, 3)
            delta = nodes[:, i] - centres[:, j : j + 1]
            irr1 = irregular_solid_harmonics(delta / radii[j], lmax + 1)
            coeff_dir = torch.einsum("ba,bak->bk", dv, gcoeff[:, j])
            acc = acc + (irr1 * coeff_dir[:, None, :]).sum(dim=-1)
        out[:, i] = torch.where(ui[:, i] > 0.0, acc, torch.zeros_like(acc))
    return out


def _torch_dt_offdiag_jvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    lam_grid: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    B, N, _ = centres.shape
    g_t, _ = get_irregular_derivative_matrices(
        lmax, str(centres.dtype), str(centres.device)
    )
    q1 = (lmax + 2) ** 2
    nodes = centres[:, :, None, :] + radii[None, :, None, None] * directions[None, None, :, :]
    accum = centres.new_zeros((B, N, 3, q1))
    for j in range(N):
        for i in range(N):
            if i == j or not bool((lam_grid[:, i] != 0.0).any()):
                continue
            dv = (dot_centres[:, i] - dot_centres[:, j]) / radii[j]  # (B, 3)
            delta = nodes[:, i] - centres[:, j : j + 1]
            irr1 = irregular_solid_harmonics(delta / radii[j], lmax + 1)  # (B, P, Q1)
            w_ir = (lam_grid[:, i, :, None] * irr1).sum(dim=1)  # (B, Q1)
            accum[:, j] = accum[:, j] + dv[:, :, None] * w_ir[:, None, :]
    return torch.einsum("bnak,aqk->bnq", accum, g_t)


def _torch_d_offdiag_hvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    lam_grid: torch.Tensor,
    v0_scaled: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    B, N, _ = centres.shape
    _, h_t = get_irregular_derivative_matrices(
        lmax, str(centres.dtype), str(centres.device)
    )
    hcoeff = torch.einsum("bnq,sqk->bnsk", v0_scaled, h_t)  # (B, N, 6, Q2)
    nodes = centres[:, :, None, :] + radii[None, :, None, None] * directions[None, None, :, :]
    hc = centres.new_zeros((B, N, 3))
    for i in range(N):
        if not bool((lam_grid[:, i] != 0.0).any()):
            continue
        for j in range(N):
            if j == i:
                continue
            dc = dot_centres[:, i] - dot_centres[:, j]  # (B, 3)
            delta = nodes[:, i] - centres[:, j : j + 1]
            irr2 = irregular_solid_harmonics(delta / radii[j], lmax + 2)  # (B, P, Q2)
            # Contract 6 symmetric components with irr2 -> (B, P, 6)
            h6 = torch.einsum("bpk,bsk->bps", irr2, hcoeff[:, j])
            hx = h6[..., 0] * dc[:, None, 0] + h6[..., 1] * dc[:, None, 1] + h6[..., 2] * dc[:, None, 2]
            hy = h6[..., 1] * dc[:, None, 0] + h6[..., 3] * dc[:, None, 1] + h6[..., 4] * dc[:, None, 2]
            hz = h6[..., 2] * dc[:, None, 0] + h6[..., 4] * dc[:, None, 1] + h6[..., 5] * dc[:, None, 2]
            hvec = torch.stack((hx, hy, hz), dim=-1)
            contrib = (lam_grid[:, i, :, None] * hvec).sum(dim=1) / (radii[j] * radii[j])
            hc[:, i] = hc[:, i] + contrib
            hc[:, j] = hc[:, j] - contrib
    return hc


# ---------------------------------------------------------------------------
# Batched Left-Preconditioned Restarted GMRES (exact residual verification)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _batched_gmres(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    precond: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    *,
    tol: float,
    restart: int = 40,
    max_restarts: int = 5,
    x0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve ``A x = rhs`` simultaneously for ``B`` batch members of shape ``(B, N, Q)``.

    Uses batched Classical Gram-Schmidt with re-orthogonalization (CGS2) via
    ``torch.bmm`` on a preallocated Krylov buffer (O(1) kernel launches per
    iteration instead of O(j^2)), with Givens rotations in FP64 and exact
    unpreconditioned relative residual verification.
    """
    B = int(rhs.shape[0])
    dtype = rhs.dtype
    device = rhs.device
    rhs_flat = rhs.reshape(B, -1)
    dim = int(rhs_flat.shape[1])
    rhs_norm = torch.linalg.vector_norm(rhs_flat, dim=-1)  # (B,)
    rhs_scale = torch.maximum(rhs_norm, rhs.new_tensor(1.0))

    if x0 is None:
        x = torch.zeros_like(rhs)
        r = rhs
    else:
        x = x0.clone()
        r = rhs - matvec(x)

    if bool((torch.linalg.vector_norm(r.reshape(B, -1), dim=-1) <= tol * rhs_scale).all()):
        rel = torch.linalg.vector_norm(r.reshape(B, -1), dim=-1) / rhs_scale
        return x, rel

    m_rhs = precond(rhs).reshape(B, -1)
    m_rhs_scale = torch.maximum(
        torch.linalg.vector_norm(m_rhs, dim=-1), rhs.new_tensor(1.0)
    )
    inner_tol = tol * 0.25

    V_buf = torch.empty((B, dim, restart + 1), dtype=dtype, device=device)

    for _cycle in range(max_restarts):
        mr = precond(r).reshape(B, -1)
        beta = torch.linalg.vector_norm(mr, dim=-1)  # (B,)
        if bool((beta <= inner_tol * m_rhs_scale).all()):
            res_true = torch.linalg.vector_norm((rhs - matvec(x)).reshape(B, -1), dim=-1) / rhs_scale
            if bool((res_true <= tol).all()):
                return x, res_true

        safe_beta = torch.where(beta > 0.0, beta, torch.ones_like(beta))
        V_buf[:, :, 0] = mr / safe_beta[:, None]
        H_gpu = torch.zeros((B, restart + 1, restart), dtype=dtype, device=device)
        beta_cpu = beta.to(torch.float64).cpu()
        m_rhs_scale_cpu = m_rhs_scale.to(torch.float64).cpu()

        steps_done = 0
        y_sol_cpu = None
        for j in range(restart):
            w = precond(matvec(V_buf[:, :, j].reshape_as(rhs))).reshape(B, -1)
            # CGS2 via two batched GEMVs: exact orthogonality with 4 GPU ops per step.
            V_cur = V_buf[:, :, : j + 1]  # (B, D, j+1)
            h1 = torch.bmm(V_cur.transpose(1, 2), w.unsqueeze(-1)).squeeze(-1)
            w = w - torch.bmm(V_cur, h1.unsqueeze(-1)).squeeze(-1)
            h2 = torch.bmm(V_cur.transpose(1, 2), w.unsqueeze(-1)).squeeze(-1)
            w = w - torch.bmm(V_cur, h2.unsqueeze(-1)).squeeze(-1)
            H_gpu[:, : j + 1, j] = h1 + h2

            h_next = torch.linalg.vector_norm(w, dim=-1)
            H_gpu[:, j + 1, j] = h_next
            safe_h = torch.where(h_next > 1.0e-30, h_next, torch.ones_like(h_next))
            V_buf[:, :, j + 1] = torch.where(
                (h_next > 1.0e-30)[:, None], w / safe_h[:, None], torch.zeros_like(w)
            )
            steps_done = j + 1

            # Check convergence every 4 steps on CPU (tiny (B, s+1, s) QR in <0.05 ms,
            # completely eliminating ~1,400 per-step Givens GPU kernel launches).
            if steps_done >= 4 and (steps_done % 4 == 0 or steps_done == restart):
                H_sub = H_gpu[:, : steps_done + 1, :steps_done].to(torch.float64).cpu()
                e1 = torch.zeros((B, steps_done + 1, 1), dtype=torch.float64)
                e1[:, 0, 0] = beta_cpu
                # QR solve of min ||H_sub y - beta e1||_2 in FP64 on CPU
                Q_mat, R_mat = torch.linalg.qr(H_sub, mode="reduced")  # (B, s+1, s), (B, s, s)
                rhs_q = torch.bmm(Q_mat.transpose(1, 2), e1)  # (B, s, 1)
                # Guard any exact-zero diagonal from early-converged batch members
                diag = torch.diagonal(R_mat, dim1=-2, dim2=-1)
                zero_diag = diag.abs() < 1.0e-30
                if bool(zero_diag.any()):
                    eye_s = torch.eye(steps_done, dtype=torch.float64)
                    R_mat = torch.where(
                        zero_diag[:, :, None] & eye_s[None].bool(),
                        torch.ones_like(R_mat),
                        R_mat,
                    )
                    rhs_q = torch.where(zero_diag[:, :, None], torch.zeros_like(rhs_q), rhs_q)
                y_try = torch.linalg.solve_triangular(R_mat, rhs_q, upper=True)  # (B, s, 1)
                res_est = torch.linalg.vector_norm(
                    torch.bmm(H_sub, y_try) - e1, dim=(-2, -1)
                )
                if bool((res_est <= inner_tol * m_rhs_scale_cpu).all()):
                    y_sol_cpu = y_try.squeeze(-1)
                    break
                if steps_done == restart:
                    y_sol_cpu = y_try.squeeze(-1)

        assert y_sol_cpu is not None
        y_sol = y_sol_cpu.to(device=device, dtype=dtype)
        dx = torch.bmm(V_buf[:, :, :steps_done], y_sol.unsqueeze(-1)).squeeze(-1).reshape_as(rhs)
        x = x + dx
        r = rhs - matvec(x)
        true_rel = torch.linalg.vector_norm(r.reshape(B, -1), dim=-1) / rhs_scale
        if bool((true_rel <= tol).all()):
            return x, true_rel

    true_rel = torch.linalg.vector_norm((rhs - matvec(x)).reshape(B, -1), dim=-1) / rhs_scale
    return x, true_rel


# ---------------------------------------------------------------------------
# Matrix-free ddPCM Operators & Exact Adjoint / Tangent-Adjoint Engine
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _MatrixFreeState:
    centres: torch.Tensor
    source: torch.Tensor
    radii: torch.Tensor
    directions: torch.Tensor
    weights: torch.Tensor
    design: torch.Tensor
    single_scale: torch.Tensor
    double_scale: torch.Tensor
    lmax: int
    eta: float
    dielectric: float
    solve_tol: float
    use_triton: bool
    limit_bytes: int | None
    table: _OverlapTable
    ui: torch.Tensor
    phi: torch.Tensor
    b: torch.Tensor
    y: torch.Tensor
    x: torch.Tensor
    v0: torch.Tensor
    f_tot: torch.Tensor
    l_blocks: torch.Tensor | None  # (B, N, K, Q, Q) or None when use_cuda=True
    reps_diag_lu: tuple[torch.Tensor, torch.Tensor]
    reps_residuals: torch.Tensor
    l_residuals: torch.Tensor
    use_cuda: bool = False
    rev_table: _OverlapTable | None = None
    inv_norm: torch.Tensor | None = None
    exp_idx: torch.Tensor | None = None
    n_exp: torch.Tensor | None = None
    flat_xyz: torch.Tensor | None = None
    flat_atom: torch.Tensor | None = None
    flat_p: torch.Tensor | None = None
    flat_off: torch.Tensor | None = None
    flat_cnt: torch.Tensor | None = None
    d_diag: torch.Tensor | None = None
    warm_cache: DDPCMWarmStartCache | None = None


class _MatrixFreeOperators:
    """Stateless wrappers applying L, L^T, D, D^T, R_eps, R_eps^T, R_inf, R_inf^T."""

    def __init__(self, state: _MatrixFreeState) -> None:
        self.s = state
        self.gamma_eps = 2.0 * math.pi * (state.dielectric + 1.0) / (state.dielectric - 1.0)
        self.gamma_inf = 2.0 * math.pi

    def apply_L(self, v: torch.Tensor) -> torch.Tensor:
        s = self.s
        out = v * s.single_scale[None, None, :]
        if s.table.k_max > 0:
            v_nbr = v[:, s.table.index, :]  # (B, N, K, Q)
            # l_blocks: (B, N, K, Q, Q) -> contract last axis with v_nbr
            contrib = torch.einsum("bnkpq,bnkq->bnp", s.l_blocks, v_nbr)
            out = out + contrib
        return out

    def apply_LT(self, mu: torch.Tensor) -> torch.Tensor:
        s = self.s
        out = mu * s.single_scale[None, None, :]
        if s.table.k_max > 0:
            # For each (b, i, k) with j = index[i, k]: add L_{b,i,k}^T @ mu_{b,i} to out[b, j]
            contrib = torch.einsum("bnkpq,bnp->bnkq", s.l_blocks, mu)  # (B, N, K, Q)
            B, N, K, Q = contrib.shape
            idx_flat = s.table.index.reshape(1, N * K, 1).expand(B, N * K, Q)
            out = out.scatter_add(1, idx_flat, contrib.reshape(B, N * K, Q))
        return out

    def precond_L(self, v: torch.Tensor) -> torch.Tensor:
        return v / self.s.single_scale[None, None, :]

    def apply_D_field(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(D v, F_tot)`` where ``F_tot`` is total surface field ``(B, N, P)``."""
        s = self.s
        v_scaled_d = v * s.double_scale[None, None, :]
        if s.use_triton:
            f_off = triton_d_offdiag_matvec(
                s.centres, s.radii, s.directions, s.ui, v_scaled_d, s.lmax,
                _native_cuda_hvp=s.use_cuda,
            )
        else:
            f_off = _torch_d_offdiag_matvec(
                s.centres, s.radii, s.directions, s.ui, v_scaled_d, s.lmax
            )
        f_self = -0.5 * ((v * s.single_scale[None, None, :]) @ s.design.T)
        f_tot = f_off + f_self
        dv = (s.weights[None, None, :] * s.ui * f_tot) @ s.design
        return dv, f_tot

    def apply_D(self, v: torch.Tensor) -> torch.Tensor:
        return self.apply_D_field(v)[0]

    def apply_DT(self, lam: torch.Tensor) -> torch.Tensor:
        s = self.s
        lam_grid = s.weights[None, None, :] * s.ui * (lam @ s.design.T)
        if s.use_triton:
            dt_off = (
                triton_dt_offdiag_matvec(
                    s.centres, s.radii, s.directions, lam_grid, s.lmax
                )
                * s.double_scale[None, None, :]
            )
        else:
            dt_off = (
                _torch_dt_offdiag_matvec(
                    s.centres, s.radii, s.directions, lam_grid, s.lmax
                )
                * s.double_scale[None, None, :]
            )
        dt_self = -0.5 * s.single_scale[None, None, :] * (lam_grid @ s.design)
        return dt_off + dt_self

    def apply_R_eps(self, v: torch.Tensor) -> torch.Tensor:
        return self.gamma_eps * v - self.apply_D(v)

    def apply_R_eps_T(self, lam: torch.Tensor) -> torch.Tensor:
        return self.gamma_eps * lam - self.apply_DT(lam)

    def apply_R_inf(self, v: torch.Tensor) -> torch.Tensor:
        return self.gamma_inf * v - self.apply_D(v)

    def apply_R_inf_T(self, lam: torch.Tensor) -> torch.Tensor:
        return self.gamma_inf * lam - self.apply_DT(lam)

    def precond_R_eps(self, v: torch.Tensor) -> torch.Tensor:
        lu_f, lu_p = self.s.reps_diag_lu
        return torch.linalg.lu_solve(lu_f, lu_p, v.unsqueeze(-1), adjoint=False).squeeze(-1)

    def precond_R_eps_T(self, lam: torch.Tensor) -> torch.Tensor:
        lu_f, lu_p = self.s.reps_diag_lu
        return torch.linalg.lu_solve(lu_f, lu_p, lam.unsqueeze(-1), adjoint=True).squeeze(-1)


def _source_to_charges_dipoles_psi(
    source: torch.Tensor, radii: torch.Tensor, lmax: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract ``(charges (B,N), dipoles_bohr (B,N,3), psi (B,N,Q))`` from ``source (B,N,8)``."""
    charges = source[..., 0]
    dipoles_bohr = torch.stack((source[..., 4], source[..., 2], source[..., 3]), dim=-1) / Bohr
    Q = (lmax + 1) ** 2
    B, N, _ = source.shape
    psi = source.new_zeros((B, N, Q))
    psi[..., 0] = math.sqrt(4.0 * math.pi) * source[..., 0]
    dipole_normalizer = Bohr * math.sqrt(4.0 * math.pi / 3.0)
    multipoles_l1 = source[..., (2, 3, 4)] / dipole_normalizer
    psi[..., 1:4] = (4.0 * math.pi / 3.0) * multipoles_l1 / radii[None, :, None]
    return charges, dipoles_bohr, psi


def _accumulate_source_grad_from_qd(
    grad_source: torch.Tensor,
    grad_charges: torch.Tensor,
    grad_dipoles_bohr: torch.Tensor,
) -> None:
    """Scatter ``(grad_q, grad_dipoles_bohr)`` into active columns ``(0, 4, 2, 3)`` of ``grad_source``."""
    grad_source[..., 0] = grad_source[..., 0] + grad_charges
    grad_source[..., 4] = grad_source[..., 4] + grad_dipoles_bohr[..., 0] / Bohr
    grad_source[..., 2] = grad_source[..., 2] + grad_dipoles_bohr[..., 1] / Bohr
    grad_source[..., 3] = grad_source[..., 3] + grad_dipoles_bohr[..., 2] / Bohr


def _add_psi_source_grad(
    grad_source: torch.Tensor,
    scale_b: torch.Tensor,
    x_vec: torch.Tensor,
    radii: torch.Tensor,
) -> None:
    """Add ``grad_s [ 0.5 * scale_b * psi(s) . x_vec ]`` to ``grad_source``."""
    half_c = 0.5 * scale_b[:, None]
    grad_source[..., 0] = grad_source[..., 0] + half_c * math.sqrt(4.0 * math.pi) * x_vec[..., 0]
    factor_l1 = (4.0 * math.pi / 3.0) / (Bohr * math.sqrt(4.0 * math.pi / 3.0))
    l1_coeff = half_c[:, :, None] * factor_l1 / radii[None, :, None]
    grad_source[..., 2] = grad_source[..., 2] + l1_coeff[..., 0] * x_vec[..., 1]
    grad_source[..., 3] = grad_source[..., 3] + l1_coeff[..., 0] * x_vec[..., 2]
    grad_source[..., 4] = grad_source[..., 4] + l1_coeff[..., 0] * x_vec[..., 3]


def _overlap_grad_chunked(
    centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    single_scale: torch.Tensor,
    table: _OverlapTable,
    eta: float,
    lmax: int,
    mu_grid_w: torch.Tensor,
    x_scaled: torch.Tensor,
    u_weight: torch.Tensor,
    *,
    atom_chunk: int = 32,
) -> torch.Tensor:
    """Memory-bounded exact short-range gradient on overlapping pairs (chunked over target atoms).

    Keeps peak VRAM proportional to ``atom_chunk`` (~20-40 MiB even for B=8, N=200).
    """
    B, N, _ = centres.shape
    K = table.k_max
    if K == 0:
        return torch.zeros_like(centres)

    grad_c = torch.zeros_like(centres)
    for start in range(0, N, atom_chunk):
        end = min(start + atom_chunk, N)
        idx_c = table.index[start:end]  # (Nc, K)
        val_c = table.valid[start:end]  # (Nc, K)
        r_i = radii[start:end]  # (Nc,)
        r_nbr = radii[idx_c]  # (Nc, K)
        ov_owner = (~val_c)[:, None, :]  # (Nc, 1, K)
        mu_c = mu_grid_w[:, start:end]  # (B, Nc, P)
        uw_c = u_weight[:, start:end]  # (B, Nc, P)
        x_nbr = x_scaled[:, idx_c, :]  # (B, Nc, K, Q)

        with torch.enable_grad():
            c_live = centres.detach().clone().requires_grad_(True)
            c_i = c_live[:, start:end]  # (B, Nc, 3)
            c_nbr = c_live[:, idx_c, :]  # (B, Nc, K, 3)
            nodes_c = c_i[:, :, None, :] + r_i[None, :, None, None] * directions[None, None, :, :]
            ov_delta = nodes_c[:, :, :, None, :] - c_nbr[:, :, None, :, :]
            ov_dist = torch.linalg.vector_norm(ov_delta, dim=-1)
            safe_dist = torch.where(ov_owner, torch.ones_like(ov_dist), ov_dist)
            ov_ratios = torch.where(
                ov_owner, torch.ones_like(ov_dist), safe_dist / r_nbr[None, :, None, :]
            )
            if centres.dtype is torch.float32:
                chi, fi, ui = stable_fp32_partition(ov_ratios, ov_owner, eta=eta)
                normalizer = fp32_partition_normalizer(ov_ratios, ov_owner, fi, eta=eta)
            else:
                chi = torch.where(
                    ov_owner, torch.zeros_like(ov_ratios), _switch_fp64(ov_ratios, eta)
                )
                fi = torch.sum(chi, dim=-1)
                ui = torch.clamp(1.0 - fi, min=0.0)
                normalizer = torch.clamp(fi, min=1.0)
            vec = ov_delta / r_nbr[None, :, None, :, None]
            reg = regular_solid_harmonics(vec, lmax)
            pot_k = (reg * x_nbr[:, :, None, :, :]).sum(dim=-1)
            num = (chi * pot_k).sum(dim=-1)
            s_chunk = (uw_c * ui).sum() + (mu_c * (num / normalizer)).sum()
            grad_c = grad_c + torch.autograd.grad(s_chunk, c_live)[0]
    return grad_c


def _overlap_tangents_jvp(
    centres: torch.Tensor,
    dot_centres: torch.Tensor,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    design: torch.Tensor,
    single_scale: torch.Tensor,
    table: _OverlapTable,
    eta: float,
    lmax: int,
    x_vec: torch.Tensor,
    mu_vec: torch.Tensor,
    *,
    atom_chunk: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact forward-mode tangents ``(dot_u, dot_Lx, dot_LTmu)`` chunked over target atoms."""
    x_scaled = x_vec * single_scale[None, None, :]
    mu_grid_w = weights[None, None, :] * (mu_vec @ design.T)  # (B, N, P)
    B, N, Q = x_vec.shape
    P = int(directions.shape[0])
    dot_u = centres.new_zeros((B, N, P))
    dot_lx = torch.zeros_like(x_vec)
    dot_ltmu = torch.zeros_like(mu_vec)
    K = table.k_max
    if K == 0:
        return dot_u, dot_lx, dot_ltmu

    for start in range(0, N, atom_chunk):
        end = min(start + atom_chunk, N)
        idx_c = table.index[start:end]
        val_c = table.valid[start:end]
        r_i = radii[start:end]
        r_nbr = radii[idx_c]
        ov_owner = (~val_c)[:, None, :]
        mu_c = mu_grid_w[:, start:end]
        x_nbr = x_scaled[:, idx_c, :]
        Nc = end - start

        with torch.autograd.forward_ad.dual_level():
            c_dual = torch.autograd.forward_ad.make_dual(centres, dot_centres)
            c_i = c_dual[:, start:end]
            c_nbr = c_dual[:, idx_c, :]
            nodes_c = c_i[:, :, None, :] + r_i[None, :, None, None] * directions[None, None, :, :]
            ov_delta = nodes_c[:, :, :, None, :] - c_nbr[:, :, None, :, :]
            ov_dist = torch.linalg.vector_norm(ov_delta, dim=-1)
            safe_dist = torch.where(ov_owner, torch.ones_like(ov_dist), ov_dist)
            ov_ratios = torch.where(
                ov_owner, torch.ones_like(ov_dist), safe_dist / r_nbr[None, :, None, :]
            )
            if centres.dtype is torch.float32:
                chi, fi, ui = stable_fp32_partition(ov_ratios, ov_owner, eta=eta)
                normalizer = fp32_partition_normalizer(ov_ratios, ov_owner, fi, eta=eta)
            else:
                chi = torch.where(
                    ov_owner, torch.zeros_like(ov_ratios), _switch_fp64(ov_ratios, eta)
                )
                fi = torch.sum(chi, dim=-1)
                ui = torch.clamp(1.0 - fi, min=0.0)
                normalizer = torch.clamp(fi, min=1.0)
            vec = ov_delta / r_nbr[None, :, None, :, None]
            reg = regular_solid_harmonics(vec, lmax)
            overlap = chi / normalizer[..., None]
            lx_grid = (overlap * (reg * x_nbr[:, :, None, :, :]).sum(dim=-1)).sum(dim=-1)
            lx_c = -((weights[None, None, :] * lx_grid) @ design)
            lt_k = -torch.einsum("bnpk,bnpkq->bnkq", mu_c[..., None] * overlap, reg)
            lt_k = lt_k * single_scale[None, None, None, :]

            du_c = torch.autograd.forward_ad.unpack_dual(ui).tangent
            dlx_c = torch.autograd.forward_ad.unpack_dual(lx_c).tangent
            dlt_k = torch.autograd.forward_ad.unpack_dual(lt_k).tangent

        if du_c is not None:
            dot_u[:, start:end] = du_c
        if dlx_c is not None:
            dot_lx[:, start:end] = dlx_c
        if dlt_k is not None:
            idx_flat = idx_c.reshape(1, Nc * K, 1).expand(B, Nc * K, Q)
            dot_ltmu = dot_ltmu.scatter_add(1, idx_flat, dlt_k.reshape(B, Nc * K, Q))

    return dot_u, dot_lx, dot_ltmu


def _apply_cuda_topology_flags(
    topo_flags: tuple[int, ...],
    *,
    dtype: torch.dtype,
    check_topo: bool,
    topology_ambiguity: str,
) -> None:
    """Enforce exact topology warnings/errors matching TorchDDPCM._topology_gate_matrix_free."""
    if topo_flags[0]:
        raise RuntimeError("a ddPCM grid node coincides with a distinct sphere centre.")
    if topo_flags[5]:
        raise RuntimeError(
            "TorchDDPCM matrix-free diagonal block preconditioner is singular."
        )
    if not check_topo:
        return
    if dtype is torch.float32:
        warning_codes = []
        if topo_flags[1]:
            warning_codes.append("fp32_c2_switch_endpoint_margin")
        if topo_flags[2]:
            warning_codes.append("fp32_single_interior_complementary_branch")
        if topo_flags[3]:
            warning_codes.append("fp32_plateau_one_buried_branch")
        if warning_codes:
            warnings.warn(
                "ddPCM FP32 topology used a mathematically certified "
                "one-sided/C2 branch: " + ", ".join(warning_codes),
                RuntimeWarning,
                stacklevel=5,
            )
        if topo_flags[4]:
            if topology_ambiguity == "warn":
                warnings.warn(
                    "ddPCM FP32 multi-interior f=1 branch ambiguity was evaluated "
                    "on the FP32 branch and recorded, not rejected: "
                    "topology_branch_margin",
                    RuntimeWarning,
                    stacklevel=5,
                )
            else:
                raise RuntimeError(
                    "ddPCM topology is within the certified branch-change margin."
                )
    else:
        if topo_flags[1] or topo_flags[4]:
            raise RuntimeError(
                "ddPCM topology is within the certified branch-change margin."
            )


@torch.no_grad()
def _solve_primal_state(
    positions: torch.Tensor,
    source: torch.Tensor,
    *,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    design: torch.Tensor,
    single_scale: torch.Tensor,
    double_scale: torch.Tensor,
    lmax: int,
    eta: float,
    dielectric: float,
    solve_tol: float,
    topology_margin: float,
    topology_ambiguity: str,
    topology_callback: Callable[[Any, Any, Any], None] | None,
    warm_cache: DDPCMWarmStartCache | None = None,
    limit_bytes: int | None = None,
) -> _MatrixFreeState:
    """Assemble matrix-free state and solve primal ``R_eps y = R_inf b`` and ``L x = y``."""
    centres = positions.detach() / Bohr  # (B, N, 3)
    src = source.detach()
    B, N, _ = centres.shape
    Q = (lmax + 1) ** 2
    use_triton = centres.device.type == "cuda" and triton_ddpcm_available()
    use_cuda = (
        centres.device.type == "cuda"
        and lmax == 5
        and int(directions.shape[0]) <= 590
        and cuda_ddpcm_available(centres.device)
        and (
            topology_callback is None
            or _is_builtin_topology_callback(topology_callback)
        )
    )

    if use_cuda:
        nbr_idx, nbr_val, k_fwd, rev_idx, rev_val, k_rev = cuda_build_overlap_tables(
            centres, radii, eta, _OVERLAP_SAFETY_BOHR
        )
        table = _OverlapTable(nbr_idx, nbr_val, k_fwd)
        rev_table = _OverlapTable(rev_idx, rev_val, k_rev)
        _check_overlap_budget(centres, directions, lmax, max(k_fwd, k_rev), 1, limit_bytes)
        charges, dipoles_bohr, _ = _source_to_charges_dipoles_psi(src, radii, lmax)
        check_topo = topology_callback is not None
        v0_init = x_init = None
        if warm_cache is not None:
            v0_init, x_init = warm_cache.predict_primal(centres)
        pr = cuda_primal_solve(
            centres,
            radii,
            directions,
            weights,
            design,
            single_scale,
            double_scale,
            charges,
            dipoles_bohr,
            table.index,
            table.valid,
            eta=eta,
            dielectric=dielectric,
            solve_tol=solve_tol,
            topo_margin=topology_margin,
            check_topo=check_topo,
            v0_init=v0_init,
            x_init=x_init,
        )
        _apply_cuda_topology_flags(
            pr["topo_flags"],
            dtype=centres.dtype,
            check_topo=check_topo,
            topology_ambiguity=topology_ambiguity,
        )
        reps_res = pr["reps_residuals"]
        l_res = pr["l_residuals"]
        limit = max(100.0 * float(torch.finfo(torch.float64).eps), solve_tol)
        max_res = float(torch.maximum(reps_res, l_res).max().cpu())
        if not math.isfinite(max_res):
            raise RuntimeError("TorchDDPCM matrix-free solve produced a non-finite residual.")
        if max_res > limit:
            raise RuntimeError(
                f"TorchDDPCM matrix-free solve residual {max_res:.3e} exceeded tolerance {limit:.3e}."
            )
        if warm_cache is not None:
            warm_cache.update_primal(centres, pr["v0"], pr["x"])
        return _MatrixFreeState(
            centres=centres,
            source=src,
            radii=radii,
            directions=directions,
            weights=weights,
            design=design,
            single_scale=single_scale,
            double_scale=double_scale,
            lmax=lmax,
            eta=eta,
            dielectric=dielectric,
            solve_tol=solve_tol,
            use_triton=use_triton,
            limit_bytes=limit_bytes,
            table=table,
            ui=pr["ui"],
            phi=pr["phi"],
            b=pr["b"],
            y=pr["y"],
            x=pr["x"],
            v0=pr["v0"],
            f_tot=pr["f_tot"],
            l_blocks=None,
            reps_diag_lu=(pr["lu_f"], pr["lu_p"]),
            reps_residuals=reps_res,
            l_residuals=l_res,
            use_cuda=True,
            rev_table=rev_table,
            inv_norm=pr["inv_norm"],
            exp_idx=pr["exp_idx"],
            n_exp=pr["n_exp"],
            flat_xyz=pr["flat_xyz"],
            flat_atom=pr["flat_atom"],
            flat_p=pr["flat_p"],
            flat_off=pr["flat_off"],
            flat_cnt=pr["flat_cnt"],
            d_diag=pr["d_diag"],
            warm_cache=warm_cache,
        )

    table = _build_overlap_table(centres, radii, eta)
    _check_overlap_budget(centres, directions, lmax, table.k_max, 1, limit_bytes)
    ov_delta, ov_ratios, ov_owner, chi, fi, ui, normalizer = _overlap_partition(
        centres, radii, directions, table, eta, check_coincident=True
    )

    if topology_callback is not None:
        topology_callback(ov_ratios, ov_owner, fi)

    # Sparse off-diagonal L blocks: (B, N, K, Q, Q), chunked over target atoms for low peak VRAM.
    if table.k_max > 0:
        l_blocks = centres.new_zeros((B, N, table.k_max, Q, Q))
        atom_chunk = 32
        for start in range(0, N, atom_chunk):
            end = min(start + atom_chunk, N)
            nbr_r_c = radii[table.index[start:end]]  # (Nc, K)
            vec_c = ov_delta[:, start:end] / nbr_r_c[None, :, None, :, None]
            if use_triton and lmax == 5:
                reg_c = triton_regular_solid_harmonics_l5(vec_c)
            else:
                reg_c = regular_solid_harmonics(vec_c, lmax)  # (B, Nc, P, K, Q)
            overlap_c = chi[:, start:end] / normalizer[:, start:end, :, None]
            w_ov_c = -(weights[None, None, :, None] * overlap_c)
            blk = (
                torch.einsum("gp,bngk,bngkq->bnkpq", design, w_ov_c, reg_c)
                * single_scale[None, None, None, None, :]
            )
            l_blocks[:, start:end] = torch.where(
                table.valid[None, start:end, :, None, None], blk, torch.zeros_like(blk)
            )
    else:
        l_blocks = centres.new_zeros((B, N, 0, Q, Q))
    # Release temporary overlapping geometry immediately before linear solves.
    del ov_delta, ov_ratios, ov_owner, chi, fi, normalizer

    # Block-diagonal preconditioner for R_eps: M_{b,i} = gamma_eps * I - D_{b,i,i}
    gamma_eps = 2.0 * math.pi * (dielectric + 1.0) / (dielectric - 1.0)
    self_pot = -0.5 * design * single_scale[None, :]  # (P, Q)
    wu = weights[None, None, :] * ui  # (B, N, P)
    d_diag = torch.einsum("gp,bng,gq->bnpq", design, wu, self_pot)  # (B, N, Q, Q)
    eye_q = torch.eye(Q, dtype=centres.dtype, device=centres.device)
    m_reps = gamma_eps * eye_q[None, None, :, :] - d_diag
    lu_f, lu_p, lu_info = torch.linalg.lu_factor_ex(m_reps)
    if bool((lu_info != 0).any().cpu()):
        raise RuntimeError("TorchDDPCM matrix-free diagonal block preconditioner is singular.")

    # Point-source potential Phi and RHS b = -Y^T (w * u * Phi)
    charges, dipoles_bohr, _ = _source_to_charges_dipoles_psi(src, radii, lmax)
    if use_triton:
        phi = triton_point_source_phi(centres, radii, directions, charges, dipoles_bohr)
    else:
        phi = _torch_point_source_phi(centres, radii, directions, charges, dipoles_bohr)
    b_rhs = -(wu * phi) @ design  # (B, N, Q)

    state = _MatrixFreeState(
        centres=centres,
        source=src,
        radii=radii,
        directions=directions,
        weights=weights,
        design=design,
        single_scale=single_scale,
        double_scale=double_scale,
        lmax=lmax,
        eta=eta,
        dielectric=dielectric,
        solve_tol=solve_tol,
        use_triton=use_triton,
        limit_bytes=limit_bytes,
        table=table,
        ui=ui,
        phi=phi,
        b=b_rhs,
        y=torch.empty(0, dtype=centres.dtype, device=centres.device),
        x=torch.empty(0, dtype=centres.dtype, device=centres.device),
        v0=torch.empty(0, dtype=centres.dtype, device=centres.device),
        f_tot=torch.empty(0, dtype=centres.dtype, device=centres.device),
        l_blocks=l_blocks,
        reps_diag_lu=(lu_f, lu_p),
        reps_residuals=torch.empty(0, dtype=centres.dtype, device=centres.device),
        l_residuals=torch.empty(0, dtype=centres.dtype, device=centres.device),
    )
    ops = _MatrixFreeOperators(state)

    # Solve R_eps y = R_inf b and L x = y
    solver_target = min(
        0.25 * solve_tol, 1.0e-6 if centres.dtype is torch.float32 else 1.0e-13
    )
    reps_rhs = ops.apply_R_inf(b_rhs)
    y_sol, reps_res = _batched_gmres(
        ops.apply_R_eps, ops.precond_R_eps, reps_rhs, tol=solver_target
    )
    x_sol, l_res = _batched_gmres(
        ops.apply_L, ops.precond_L, y_sol, tol=solver_target
    )

    limit = max(100.0 * float(torch.finfo(torch.float64).eps), solve_tol)
    max_res = float(torch.maximum(reps_res, l_res).max().cpu())
    if not math.isfinite(max_res):
        raise RuntimeError("TorchDDPCM matrix-free solve produced a non-finite residual.")
    if max_res > limit:
        raise RuntimeError(
            f"TorchDDPCM matrix-free solve residual {max_res:.3e} exceeded tolerance {limit:.3e}."
        )

    v0 = y_sol - b_rhs
    _, f_tot = ops.apply_D_field(v0)

    state.y = y_sol
    state.x = x_sol
    state.v0 = v0
    state.f_tot = f_tot
    state.reps_residuals = reps_res
    state.l_residuals = l_res
    return state


def _solve_adjoints(
    state: _MatrixFreeState, scale_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve ``L^T mu = 0.5 * scale_b * psi``, ``R_eps^T lam = mu``, ``alpha = R_inf^T lam``."""
    with torch.no_grad():
        _, _, psi = _source_to_charges_dipoles_psi(state.source, state.radii, state.lmax)
        rhs_mu = 0.5 * scale_b[:, None, None] * psi
        limit = max(100.0 * float(torch.finfo(torch.float64).eps), state.solve_tol)
        if state.use_cuda:
            assert state.rev_table is not None
            assert state.inv_norm is not None and state.exp_idx is not None and state.n_exp is not None
            assert state.flat_xyz is not None and state.flat_atom is not None
            assert state.flat_off is not None and state.flat_cnt is not None
            assert state.d_diag is not None
            lu_f, lu_p = state.reps_diag_lu
            mu_init = lam_init = None
            if state.warm_cache is not None:
                mu_init, lam_init = state.warm_cache.predict_adjoint(state.centres, scale_b)
            mu, lam, alpha, max_res = cuda_adjoint_solve(
                state.centres,
                state.radii,
                state.directions,
                state.weights,
                state.design,
                state.single_scale,
                state.double_scale,
                state.rev_table.index,
                state.rev_table.valid,
                state.ui,
                state.inv_norm,
                state.exp_idx,
                state.n_exp,
                state.flat_xyz,
                state.flat_atom,
                state.flat_off,
                state.flat_cnt,
                state.d_diag,
                lu_f,
                lu_p,
                rhs_mu,
                eta=state.eta,
                dielectric=state.dielectric,
                solve_tol=state.solve_tol,
                mu_init=mu_init,
                lam_init=lam_init,
            )
            if not math.isfinite(max_res) or max_res > limit:
                raise RuntimeError(
                    f"TorchDDPCM matrix-free adjoint solve residual {max_res:.3e} exceeded tolerance {limit:.3e}."
                )
            if state.warm_cache is not None:
                state.warm_cache.update_adjoint(state.centres, scale_b, mu, lam)
            return mu, lam, alpha
        ops = _MatrixFreeOperators(state)
        solver_target = min(
            0.25 * state.solve_tol,
            1.0e-6 if state.centres.dtype is torch.float32 else 1.0e-13,
        )
        mu, mu_res = _batched_gmres(
            ops.apply_LT, ops.precond_L, rhs_mu, tol=solver_target
        )
        lam, lam_res = _batched_gmres(
            ops.apply_R_eps_T, ops.precond_R_eps_T, mu, tol=solver_target
        )
        max_res = float(torch.maximum(mu_res, lam_res).max().cpu())
        if not math.isfinite(max_res) or max_res > limit:
            raise RuntimeError(
                f"TorchDDPCM matrix-free adjoint solve residual {max_res:.3e} exceeded tolerance {limit:.3e}."
            )
        alpha = ops.apply_R_inf_T(lam)
    return mu, lam, alpha


def _compute_first_order_grads(
    state: _MatrixFreeState,
    scale_b: torch.Tensor,
    mu: torch.Tensor,
    lam: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``(grad_positions (B,N,3), grad_source (B,N,8))`` from primal + adjoints."""
    s = state
    charges, dipoles_bohr, _ = _source_to_charges_dipoles_psi(s.source, s.radii, s.lmax)
    grad_source = torch.zeros_like(s.source)
    _add_psi_source_grad(grad_source, scale_b, s.x, s.radii)

    # 1. Native CUDA C++ fused grad-prep + 1st-order gradients (0 Python/ATen prep ops!)
    if s.use_cuda:
        assert s.exp_idx is not None and s.n_exp is not None
        assert s.flat_xyz is not None and s.flat_atom is not None
        assert s.flat_p is not None and s.flat_cnt is not None
        dreg = get_regular_gradient_matrix(s.lmax, str(s.centres.dtype), str(s.centres.device))
        dirr, _ = get_irregular_derivative_matrices(
            s.lmax, str(s.centres.dtype), str(s.centres.device)
        )
        grad_c, gq_phi, gd_phi = cuda_first_order_grads_fused(
            s.centres,
            s.radii,
            s.directions,
            s.weights,
            s.design,
            s.single_scale,
            s.double_scale,
            dreg,
            dirr,
            s.table.index,
            s.table.valid,
            s.exp_idx,
            s.n_exp,
            s.flat_xyz,
            s.flat_atom,
            s.flat_p,
            s.flat_cnt,
            charges,
            dipoles_bohr,
            s.ui,
            s.phi,
            s.f_tot,
            s.x,
            s.v0,
            mu,
            lam,
            alpha,
            eta=s.eta,
        )
        _accumulate_source_grad_from_qd(grad_source, gq_phi, gd_phi)
        return grad_c / Bohr, grad_source

    # Surface grid projections of adjoints (Triton / CPU fallback path)
    y_mu = mu @ s.design.T  # (B, N, P)
    y_lam = lam @ s.design.T
    y_alpha = alpha @ s.design.T
    w_row = s.weights[None, None, :]
    mu_grid_w = w_row * y_mu
    u_weight = w_row * (y_lam * s.f_tot - y_alpha * s.phi)
    x_scaled = s.x * s.single_scale[None, None, :]

    # 1. Short-range overlapping contraction (-mu^T dL x + u_weight * du)
    if s.use_triton and s.lmax == 5:
        grad_c = triton_overlap_grad_l5(
            s.centres,
            s.radii,
            s.directions,
            s.table.index,
            s.table.valid,
            mu_grid_w,
            u_weight,
            x_scaled,
            s.eta,
        )
    else:
        grad_c = _overlap_grad_chunked(
            s.centres,
            s.radii,
            s.directions,
            s.weights,
            s.single_scale,
            s.table,
            s.eta,
            s.lmax,
            mu_grid_w,
            x_scaled,
            u_weight,
        )

    # 2. Long-range point-source potential gradient (a_weight * dPhi)
    a_weight = -(w_row * s.ui * y_alpha)
    if s.use_triton:
        gc_phi, gq_phi, gd_phi = triton_point_source_bwd(
            s.centres, s.radii, s.directions, charges, dipoles_bohr, a_weight
        )
    else:
        gc_phi, gq_phi, gd_phi = _torch_point_source_bwd(
            s.centres, s.radii, s.directions, charges, dipoles_bohr, a_weight
        )
    grad_c = grad_c + gc_phi
    _accumulate_source_grad_from_qd(grad_source, gq_phi, gd_phi)

    # 3. Long-range off-diagonal double-layer gradient (lam_grid * dF_off(v0))
    lam_grid = w_row * s.ui * y_lam
    v0_scaled = s.v0 * s.double_scale[None, None, :]
    if s.use_triton:
        gc_d = triton_d_offdiag_grad(
            s.centres, s.radii, s.directions, lam_grid, v0_scaled, s.lmax
        )
    else:
        gc_d = _torch_d_offdiag_grad(
            s.centres, s.radii, s.directions, lam_grid, v0_scaled, s.lmax
        )
    grad_c = grad_c + gc_d
    grad_positions = grad_c / Bohr
    return grad_positions, grad_source


def _compute_second_order_hvp(
    state: _MatrixFreeState,
    scale_b: torch.Tensor,
    mu: torch.Tensor,
    lam: torch.Tensor,
    alpha: torch.Tensor,
    v_pos: torch.Tensor,
    v_src: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact tangent-adjoint HVP ``(hvp_pos (B,N,3), hvp_src (B,N,8))``."""
    s = state
    k = max(s.table.k_max, s.rev_table.k_max if s.rev_table is not None else 0)
    _check_overlap_budget(s.centres, s.directions, s.lmax, k, 2, s.limit_bytes)
    ops = _MatrixFreeOperators(s)
    dot_c = v_pos.detach() / Bohr
    dot_src = v_src.detach()
    charges, dipoles_bohr, _ = _source_to_charges_dipoles_psi(s.source, s.radii, s.lmax)
    dot_q, dot_dip, dot_psi = _source_to_charges_dipoles_psi(dot_src, s.radii, s.lmax)

    w_row = s.weights[None, None, :]
    y_mu = mu @ s.design.T
    y_lam = lam @ s.design.T
    y_alpha = alpha @ s.design.T
    lam_grid = w_row * s.ui * y_lam
    v0_scaled = s.v0 * s.double_scale[None, None, :]

    # 1. Forward tangents (dot_u, dot_Lx, dot_LTmu, dot_Phi, dot_b, dot_Dv0, dot_DTlam)
    x_scaled = s.x * s.single_scale[None, None, :]
    mu_grid_w = w_row * y_mu
    dreg = dirr = gcoeff_reg = None
    if s.use_cuda:
        assert s.flat_xyz is not None and s.flat_atom is not None
        assert s.flat_p is not None and s.flat_cnt is not None
        dreg = get_regular_gradient_matrix(s.lmax, str(s.centres.dtype), str(s.centres.device))
        dirr, _ = get_irregular_derivative_matrices(
            s.lmax, str(s.centres.dtype), str(s.centres.device)
        )
        gcoeff_reg = torch.einsum("bnq,aqk->bnak", x_scaled, dreg)
        dot_u, dot_lx, dot_ltmu = cuda_overlap_tangents_jvp(
            s.centres,
            dot_c,
            s.radii,
            s.directions,
            s.weights,
            s.design,
            s.single_scale,
            dreg,
            s.table.index,
            s.table.valid,
            x_scaled,
            gcoeff_reg,
            mu_grid_w,
            eta=s.eta,
        )
    else:
        dot_u, dot_lx, dot_ltmu = _overlap_tangents_jvp(
            s.centres,
            dot_c,
            s.radii,
            s.directions,
            s.weights,
            s.design,
            s.single_scale,
            s.table,
            s.eta,
            s.lmax,
            s.x,
            mu,
        )
    # The primal compact table contains only ui > 0. At a partition
    # boundary ui may vanish without its directional derivative vanishing.
    # Check support before the blocking linear solves, not after launching
    # the second-order kernels. Never discard a nonzero buried tangent.
    buried_tangent = grid_flags = None
    if (
        s.use_cuda and s.use_triton
        and s.centres.dtype is torch.float32 and s.ui.shape[-1] == 194
    ):
        buried_tangent = (~(s.ui > 0) & (dot_u != 0)).any()
        # Packing two coefficient sets only amortizes on large batches.
        # Reuse the existing host check, not a second synchronization.
        if s.ui.shape[0] * s.ui.shape[1] >= 1024:
            assert s.n_exp is not None
            grid_flags = torch.stack((buried_tangent, (s.n_exp > D_GRAD_PAIR_TILE).any()))

    if s.use_triton:
        dot_phi = triton_point_source_jvp(
            s.centres, dot_c, s.radii, s.directions, charges, dot_q, dipoles_bohr, dot_dip
        )
        dot_f_off = triton_d_offdiag_jvp(
            s.centres, dot_c, s.radii, s.directions, s.ui, v0_scaled, s.lmax
        )
        dot_lam_grid_u = w_row * dot_u * y_lam
        dot_dt_u_off = (
            triton_dt_offdiag_matvec(
                s.centres, s.radii, s.directions, dot_lam_grid_u, s.lmax
            )
            * s.double_scale[None, None, :]
        )
        if s.use_cuda:
            assert dirr is not None
            dot_dt_i_off = cuda_dt_offdiag_jvp(
                s.centres,
                dot_c,
                s.radii,
                s.double_scale,
                dirr,
                lam_grid,
                s.flat_xyz,
                s.flat_atom,
                s.flat_p,
                s.flat_cnt,
            )
        else:
            dot_dt_i_off = (
                triton_dt_offdiag_jvp(
                    s.centres, dot_c, s.radii, s.directions, lam_grid, s.lmax
                )
                * s.double_scale[None, None, :]
            )
    else:
        dot_phi = _torch_point_source_jvp(
            s.centres, dot_c, s.radii, s.directions, charges, dot_q, dipoles_bohr, dot_dip
        )
        dot_f_off = _torch_d_offdiag_jvp(
            s.centres, dot_c, s.radii, s.directions, s.ui, v0_scaled, s.lmax
        )
        dot_lam_grid_u = w_row * dot_u * y_lam
        dot_dt_u_off = (
            _torch_dt_offdiag_matvec(
                s.centres, s.radii, s.directions, dot_lam_grid_u, s.lmax
            )
            * s.double_scale[None, None, :]
        )
        dot_dt_i_off = (
            _torch_dt_offdiag_jvp(
                s.centres, dot_c, s.radii, s.directions, lam_grid, s.lmax
            )
            * s.double_scale[None, None, :]
        )

    dot_b = -(w_row * (dot_u * s.phi + s.ui * dot_phi)) @ s.design
    dot_d_v0 = (w_row * (dot_u * s.f_tot + s.ui * dot_f_off)) @ s.design
    dot_dt_u_self = -0.5 * s.single_scale[None, None, :] * (dot_lam_grid_u @ s.design)
    dot_dt_lam = dot_dt_u_self + dot_dt_u_off + dot_dt_i_off

    # 2. Four matrix-free tangent linear solves
    solver_target = min(
        0.25 * s.solve_tol, 1.0e-6 if s.centres.dtype is torch.float32 else 1.0e-13
    )
    rhs_dy = ops.apply_R_inf(dot_b) + dot_d_v0
    rhs_dmu = 0.5 * scale_b[:, None, None] * dot_psi - dot_ltmu
    if s.use_cuda:
        assert s.rev_table is not None
        assert s.inv_norm is not None and s.exp_idx is not None and s.n_exp is not None
        assert s.flat_xyz is not None and s.flat_atom is not None
        assert s.flat_off is not None and s.flat_cnt is not None
        assert s.d_diag is not None
        lu_f, lu_p = s.reps_diag_lu
        common_args = (
            s.centres,
            s.radii,
            s.directions,
            s.weights,
            s.design,
            s.single_scale,
            s.double_scale,
        )
        common_state = (
            s.ui,
            s.inv_norm,
            s.exp_idx,
            s.n_exp,
            s.flat_xyz,
            s.flat_atom,
            s.flat_off,
            s.flat_cnt,
            s.d_diag,
            lu_f,
            lu_p,
        )
        dot_y, r1 = cuda_linear_solve(
            0, *common_args, s.table.index, s.table.valid, *common_state, rhs_dy,
            eta=s.eta, dielectric=s.dielectric, tol=solver_target,
        )
        dot_x, r2 = cuda_linear_solve(
            2, *common_args, s.table.index, s.table.valid, *common_state, dot_y - dot_lx,
            eta=s.eta, dielectric=s.dielectric, tol=solver_target,
        )
        dot_mu, r3 = cuda_linear_solve(
            3, *common_args, s.rev_table.index, s.rev_table.valid, *common_state, rhs_dmu,
            eta=s.eta, dielectric=s.dielectric, tol=solver_target,
        )
        dot_lam, r4 = cuda_linear_solve(
            1, *common_args, s.rev_table.index, s.rev_table.valid, *common_state, dot_mu + dot_dt_lam,
            eta=s.eta, dielectric=s.dielectric, tol=solver_target,
        )
        limit = max(100.0 * float(torch.finfo(torch.float64).eps), s.solve_tol)
        max_res = float(torch.stack((r1, r2, r3, r4)).max().cpu())
        if not math.isfinite(max_res) or max_res > limit:
            raise RuntimeError(
                f"TorchDDPCM matrix-free tangent solve residual {max_res:.3e} exceeded tolerance {limit:.3e}."
            )
        c_shift = 4.0 * math.pi / (s.dielectric - 1.0)
        dot_alpha = dot_mu - c_shift * dot_lam
    else:
        dot_y, r1 = _batched_gmres(ops.apply_R_eps, ops.precond_R_eps, rhs_dy, tol=solver_target)
        dot_x, r2 = _batched_gmres(ops.apply_L, ops.precond_L, dot_y - dot_lx, tol=solver_target)
        dot_mu, r3 = _batched_gmres(ops.apply_LT, ops.precond_L, rhs_dmu, tol=solver_target)
        dot_lam, r4 = _batched_gmres(
            ops.apply_R_eps_T, ops.precond_R_eps_T, dot_mu + dot_dt_lam, tol=solver_target
        )
        limit = max(100.0 * float(torch.finfo(torch.float64).eps), s.solve_tol)
        max_res = float(torch.stack((r1, r2, r3, r4)).max().cpu())
        if not math.isfinite(max_res) or max_res > limit:
            raise RuntimeError(
                f"TorchDDPCM matrix-free tangent solve residual {max_res:.3e} exceeded tolerance {limit:.3e}."
            )
        dot_alpha = ops.apply_R_inf_T(dot_lam) - dot_dt_lam
    if grid_flags is not None:
        buried, wide_sphere = grid_flags.tolist()
        compact_vjp = not buried
        pair_d = compact_vjp and not wide_sphere
    else:
        compact_vjp = buried_tangent is not None and not bool(buried_tangent)
        pair_d = False
    dot_v0 = dot_y - dot_b

    # Surface field of dot_v0
    _, f_tot_dv0 = ops.apply_D_field(dot_v0)

    # 3. Assemble all exact 2nd-order HVP terms
    hvp_src = torch.zeros_like(s.source)
    _add_psi_source_grad(hvp_src, scale_b, dot_x, s.radii)

    y_dmu = dot_mu @ s.design.T
    y_dlam = dot_lam @ s.design.T
    y_dalpha = dot_alpha @ s.design.T
    mu_grid_w = w_row * y_mu
    dmu_grid_w = w_row * y_dmu
    x_scaled = s.x * s.single_scale[None, None, :]
    dx_scaled = dot_x * s.single_scale[None, None, :]

    u_weight_fixed = w_row * (y_lam * s.f_tot - y_alpha * s.phi)
    u_weight_tangent = w_row * (
        y_dlam * s.f_tot
        + y_lam * (f_tot_dv0 + dot_f_off)
        - y_dalpha * s.phi
        - y_alpha * dot_phi
    )

    # 3a. Short-range overlapping HVP + linear tangent response
    if s.use_cuda:
        assert dreg is not None and gcoeff_reg is not None
        hreg = get_regular_hessian_matrix(s.lmax, str(s.centres.dtype), str(s.centres.device))
        dgcoeff_reg = torch.einsum("bnq,aqk->bnak", dx_scaled, dreg)
        hcoeff_reg = torch.einsum("bnq,sqk->bnsk", x_scaled, hreg)
        hvp_c = cuda_overlap_hvp(
            s.centres,
            dot_c,
            s.radii,
            s.directions,
            s.table.index,
            s.table.valid,
            mu_grid_w,
            dmu_grid_w,
            u_weight_fixed,
            u_weight_tangent,
            x_scaled,
            dx_scaled,
            gcoeff_reg,
            dgcoeff_reg,
            hcoeff_reg,
            eta=s.eta,
        )
    else:
        hvp_c = torch.zeros_like(s.centres)
        if s.table.k_max > 0:
            N_atoms = int(s.centres.shape[1])
            atom_chunk = 32
            for start in range(0, N_atoms, atom_chunk):
                end = min(start + atom_chunk, N_atoms)
                idx_c = s.table.index[start:end]
                val_c = s.table.valid[start:end]
                r_i = s.radii[start:end]
                r_nbr = s.radii[idx_c]
                ov_owner = (~val_c)[:, None, :]
                mu_c = mu_grid_w[:, start:end]
                dmu_c = dmu_grid_w[:, start:end]
                uf_c = u_weight_fixed[:, start:end]
                ut_c = u_weight_tangent[:, start:end]
                x_nbr = x_scaled[:, idx_c, :]
                dx_nbr = dx_scaled[:, idx_c, :]

                with torch.enable_grad():
                    c_live = s.centres.detach().clone().requires_grad_(True)
                    c_i = c_live[:, start:end]
                    c_nbr = c_live[:, idx_c, :]
                    nodes_c = c_i[:, :, None, :] + r_i[None, :, None, None] * s.directions[None, None, :, :]
                    ov_delta = nodes_c[:, :, :, None, :] - c_nbr[:, :, None, :, :]
                    ov_dist = torch.linalg.vector_norm(ov_delta, dim=-1)
                    safe_dist = torch.where(ov_owner, torch.ones_like(ov_dist), ov_dist)
                    ov_ratios = torch.where(
                        ov_owner, torch.ones_like(ov_dist), safe_dist / r_nbr[None, :, None, :]
                    )
                    if s.centres.dtype is torch.float32:
                        chi, fi, ui = stable_fp32_partition(ov_ratios, ov_owner, eta=s.eta)
                        normalizer = fp32_partition_normalizer(ov_ratios, ov_owner, fi, eta=s.eta)
                    else:
                        chi = torch.where(
                            ov_owner, torch.zeros_like(ov_ratios), _switch_fp64(ov_ratios, s.eta)
                        )
                        fi = torch.sum(chi, dim=-1)
                        ui = torch.clamp(1.0 - fi, min=0.0)
                        normalizer = torch.clamp(fi, min=1.0)
                    vec = ov_delta / r_nbr[None, :, None, :, None]
                    reg = regular_solid_harmonics(vec, s.lmax)
                    overlap = chi / normalizer[..., None]
                    pot_x = (overlap * (reg * x_nbr[:, :, None, :, :]).sum(dim=-1)).sum(dim=-1)
                    pot_dx = (overlap * (reg * dx_nbr[:, :, None, :, :]).sum(dim=-1)).sum(dim=-1)
                    s_fixed = (uf_c * ui).sum() + (mu_c * pot_x).sum()
                    s_tangent = (ut_c * ui).sum() + (dmu_c * pot_x + mu_c * pot_dx).sum()
                    g_fixed = torch.autograd.grad(s_fixed, c_live, create_graph=True)[0]
                    hvp_2nd = torch.autograd.grad((g_fixed * dot_c).sum(), c_live, retain_graph=True)[0]
                    hvp_tan = torch.autograd.grad(s_tangent, c_live)[0]
                hvp_c = hvp_c + hvp_2nd + hvp_tan

    # 3b. Long-range Phi linear tangent (dot_a_tot * dPhi) + 2nd partial (a_fixed * d^2 Phi)
    a_fixed = -(w_row * s.ui * y_alpha)
    a_tangent = -(w_row * (dot_u * y_alpha + s.ui * y_dalpha))
    if s.use_triton:
        if compact_vjp:
            assert s.exp_idx is not None and s.n_exp is not None
            assert s.flat_xyz is not None and s.flat_atom is not None
            assert s.flat_p is not None and s.flat_cnt is not None
            hc_phi_t, hq_phi_t, hd_phi_t = cuda_point_source_bwd(
                s.centres, s.radii, s.directions, charges, dipoles_bohr, a_tangent,
                s.flat_xyz, s.flat_atom, s.flat_p, s.flat_cnt, s.exp_idx, s.n_exp,
            )
        else:
            hc_phi_t, hq_phi_t, hd_phi_t = triton_point_source_bwd(
                s.centres, s.radii, s.directions, charges, dipoles_bohr, a_tangent,
                _native_cuda_hvp=s.use_cuda,
            )
        hc_phi_2, hq_phi_2, hd_phi_2 = triton_point_source_hvp(
            s.centres, dot_c, s.radii, s.directions, charges, dot_q, dipoles_bohr, dot_dip, a_fixed,
            _native_cuda_hvp=s.use_cuda,
        )
    else:
        hc_phi_t, hq_phi_t, hd_phi_t = _torch_point_source_bwd(
            s.centres, s.radii, s.directions, charges, dipoles_bohr, a_tangent
        )
        hc_phi_2, hq_phi_2, hd_phi_2 = _torch_point_source_hvp(
            s.centres, dot_c, s.radii, s.directions, charges, dot_q, dipoles_bohr, dot_dip, a_fixed
        )
    hvp_c = hvp_c + hc_phi_t + hc_phi_2
    _accumulate_source_grad_from_qd(hvp_src, hq_phi_t + hq_phi_2, hd_phi_t + hd_phi_2)

    # 3c. Long-range off-diagonal D linear tangents + 2nd partial
    lam_grid_tan = w_row * (dot_u * y_lam + s.ui * y_dlam)
    dv0_scaled = dot_v0 * s.double_scale[None, None, :]
    if s.use_triton:
        if pair_d:
            assert s.exp_idx is not None and s.n_exp is not None
            hc_d_t1, hc_d_t2 = triton_d_offdiag_grad_pair(
                s.centres, s.radii, s.directions, lam_grid_tan, v0_scaled,
                lam_grid, dv0_scaled, s.lmax, s.exp_idx, s.n_exp,
            )
        else:
            hc_d_t1 = triton_d_offdiag_grad(
                s.centres, s.radii, s.directions, lam_grid_tan, v0_scaled, s.lmax,
                _native_cuda_hvp=s.use_cuda,
            )
            hc_d_t2 = triton_d_offdiag_grad(
                s.centres, s.radii, s.directions, lam_grid, dv0_scaled, s.lmax,
                _native_cuda_hvp=s.use_cuda,
            )
        hc_d_2 = triton_d_offdiag_hvp(
            s.centres, dot_c, s.radii, s.directions, lam_grid, v0_scaled, s.lmax
        )
    else:
        hc_d_t1 = _torch_d_offdiag_grad(
            s.centres, s.radii, s.directions, lam_grid_tan, v0_scaled, s.lmax
        )
        hc_d_t2 = _torch_d_offdiag_grad(
            s.centres, s.radii, s.directions, lam_grid, dv0_scaled, s.lmax
        )
        hc_d_2 = _torch_d_offdiag_hvp(
            s.centres, dot_c, s.radii, s.directions, lam_grid, v0_scaled, s.lmax
        )
    hvp_c = hvp_c + hc_d_t1 + hc_d_t2 + hc_d_2
    hvp_pos = hvp_c / Bohr
    return hvp_pos, hvp_src


class _MatrixFreeDDPCMBackwardFunction(torch.autograd.Function):
    """Differentiable wrapper around 1st-order gradients for exact 2nd-order HVP/Hessian."""

    @staticmethod
    def forward(
        ctx,
        positions: torch.Tensor,
        source: torch.Tensor,
        state: _MatrixFreeState,
        unbatched: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale_b = positions.new_full((state.centres.shape[0],), HARTREE_TO_EV)
        mu, lam, alpha = _solve_adjoints(state, scale_b)
        grad_pos, grad_src = _compute_first_order_grads(state, scale_b, mu, lam, alpha)
        ctx.state = state
        ctx.unbatched = unbatched
        ctx.save_for_backward(scale_b, mu, lam, alpha)
        if unbatched:
            return grad_pos[0], grad_src[0]
        return grad_pos, grad_src

    @staticmethod
    def backward(ctx, v_pos: torch.Tensor, v_src: torch.Tensor):
        scale_b, mu, lam, alpha = ctx.saved_tensors
        # Autograd materializes zeros for an unused output of this Function.
        hvp_pos, hvp_src = _compute_second_order_hvp(
            ctx.state, scale_b, mu, lam, alpha,
            v_pos.unsqueeze(0) if ctx.unbatched else v_pos,
            v_src.unsqueeze(0) if ctx.unbatched else v_src,
        )
        if ctx.unbatched:
            return hvp_pos[0], hvp_src[0], None, None
        return hvp_pos, hvp_src, None, None


class _MatrixFreeDDPCMFunction(torch.autograd.Function):
    """Differentiable matrix-free ddPCM energy with exact 1st- and 2nd-order adjoints."""

    @staticmethod
    def forward(
        ctx,
        positions: torch.Tensor,
        source: torch.Tensor,
        radii: torch.Tensor,
        directions: torch.Tensor,
        weights: torch.Tensor,
        design: torch.Tensor,
        single_scale: torch.Tensor,
        double_scale: torch.Tensor,
        lmax: int,
        eta: float,
        dielectric: float,
        solve_tol: float,
        topology_margin: float,
        topology_ambiguity: str,
        topology_callback: Any,
        warm_cache: DDPCMWarmStartCache | None,
        limit_bytes: int | None,
    ) -> torch.Tensor:
        unbatched = positions.ndim == 2
        pos_b = positions.unsqueeze(0) if unbatched else positions
        src_b = source.unsqueeze(0) if unbatched else source

        state = _solve_primal_state(
            pos_b,
            src_b,
            radii=radii,
            directions=directions,
            weights=weights,
            design=design,
            single_scale=single_scale,
            double_scale=double_scale,
            lmax=lmax,
            eta=eta,
            dielectric=dielectric,
            solve_tol=solve_tol,
            topology_margin=topology_margin,
            topology_ambiguity=topology_ambiguity,
            topology_callback=topology_callback,
            warm_cache=warm_cache,
            limit_bytes=limit_bytes,
        )
        with torch.no_grad():
            _, _, psi = _source_to_charges_dipoles_psi(src_b.detach(), radii, lmax)
            energy_b = 0.5 * (psi * state.x).sum(dim=(-2, -1)) * HARTREE_TO_EV
        if not bool(torch.isfinite(energy_b).all().cpu()):
            raise RuntimeError("TorchDDPCM matrix-free solve produced a non-finite energy.")

        ctx.state = state
        ctx.unbatched = unbatched
        ctx.save_for_backward(positions, source)
        return energy_b[0] if unbatched else energy_b

    @staticmethod
    def backward(ctx, grad_energy: torch.Tensor):
        positions, source = ctx.saved_tensors
        state = ctx.state
        unbatched = ctx.unbatched

        # Solve for the unit energy gradient. Applying the cotangent outside
        # the solver preserves d(w grad E)/dw = grad E even at zero weight,
        # and avoids treating a tiny weighted RHS as already converged.
        grad_pos, grad_src = _MatrixFreeDDPCMBackwardFunction.apply(
            positions, source, state, unbatched
        )
        weight = grad_energy[..., None, None]
        return (weight * grad_pos, weight * grad_src) + (None,) * 15


def matrix_free_ddpcm_energy(
    positions: torch.Tensor,
    source: torch.Tensor,
    *,
    radii: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    design: torch.Tensor,
    single_scale: torch.Tensor,
    double_scale: torch.Tensor,
    lmax: int,
    eta: float,
    dielectric: float,
    solve_tol: float,
    topology_margin: float,
    topology_ambiguity: str,
    topology_callback: Any = None,
    warm_cache: DDPCMWarmStartCache | None = None,
    limit_bytes: int | None = None,
) -> torch.Tensor:
    """Evaluate exact matrix-free ddPCM energy (eV) with analytic 1st/2nd derivatives."""
    if not isinstance(positions, torch.Tensor):
        raise TypeError("positions must be a torch.Tensor.")
    validate_ddpcm_controls(
        lmax=lmax, eta=eta, dielectric=dielectric, solve_tol=solve_tol,
        topology_margin=topology_margin, topology_ambiguity=topology_ambiguity,
        dtype=positions.dtype,
    )
    _validate_matrix_free_inputs(
        positions, source, radii, directions, weights, design,
        single_scale, double_scale, lmax,
    )
    return _MatrixFreeDDPCMFunction.apply(
        positions,
        source,
        radii,
        directions,
        weights,
        design,
        single_scale,
        double_scale,
        int(lmax),
        float(eta),
        float(dielectric),
        float(solve_tol),
        float(topology_margin),
        str(topology_ambiguity),
        topology_callback,
        warm_cache,
        limit_bytes,
    )


def _is_builtin_topology_callback(callback: Any) -> bool:
    """Return true only for TorchDDPCM's actual built-in bound gate."""
    if callback is None:
        return False
    from .torch_ddpcm import TorchDDPCM

    return getattr(callback, "__func__", None) is TorchDDPCM._topology_gate_matrix_free


def _validate_matrix_free_inputs(
    positions: Any,
    source: Any,
    radii: Any,
    directions: Any,
    weights: Any,
    design: Any,
    single_scale: Any,
    double_scale: Any,
    lmax: int,
) -> None:
    """Validate the public raw tensor API before any solver or native dispatch."""
    tensors = {
        "positions": positions,
        "source": source,
        "radii": radii,
        "directions": directions,
        "weights": weights,
        "design": design,
        "single_scale": single_scale,
        "double_scale": double_scale,
    }
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")
        if tensor.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"{name} dtype must be torch.float32 or float64.")
        if tensor.dtype != positions.dtype:
            raise TypeError(f"{name} dtype must match positions dtype {positions.dtype}.")
        if tensor.device != positions.device:
            raise ValueError(f"{name} device must match positions device {positions.device}.")

    if positions.ndim not in (2, 3) or positions.shape[-1] != 3 or not positions.numel():
        raise ValueError("positions must be non-empty with shape (N, 3) or (B, N, 3).")
    if directions.ndim != 2 or not directions.shape[0]:
        raise ValueError("directions must contain a non-empty quadrature grid.")
    expected_source = (*positions.shape[:-1], 8)
    if tuple(source.shape) != expected_source:
        raise ValueError(f"source shape must be {expected_source}.")
    atoms = int(positions.shape[-2])
    points = int(directions.shape[0])
    basis = (lmax + 1) ** 2
    expected = {
        "radii": (atoms,),
        "directions": (points, 3),
        "weights": (points,),
        "design": (points, basis),
        "single_scale": (basis,),
        "double_scale": (basis,),
    }
    for name, shape in expected.items():
        if tuple(tensors[name].shape) != shape:
            raise ValueError(f"{name} shape must be {shape}.")


def _check_overlap_budget(centres, directions, lmax, degree, order, limit_bytes):
    """Recheck the engineering envelope using the observed batch union degree."""
    if limit_bytes is None:
        return
    members, atoms, _ = centres.shape
    estimated = members * matrix_free_resource_bytes(
        atoms, lmax, len(directions), order, centres.element_size(), overlap_degree=degree
    )[order]
    if estimated > limit_bytes:
        raise MemoryError(
            f"ddPCM overlap degree {degree} requires an estimated {estimated} bytes "
            f"at derivative order {order}, exceeding the limit of {limit_bytes} bytes."
        )


def matrix_free_resource_bytes(
    atom_count: int,
    lmax: int,
    n_lebedev: int,
    derivative_order: int,
    scalar_bytes: int,
    *,
    overlap_degree: int | None = None,
) -> tuple[int, int, int]:
    """Estimate per-member memory. Recheck the actual union degree before assembling L."""
    per_atom_basis = (lmax + 1) ** 2
    # 24 is a planning estimate, not a physical limit on the overlap degree.
    k_est = min(max(atom_count - 1, 1), 24) if overlap_degree is None else overlap_degree
    # Generic overlap construction uses dense distances, masks and sorted indices.
    table_build = atom_count ** 2 * (2 * scalar_bytes + 32)
    sparse_l = atom_count * k_est * per_atom_basis * per_atom_basis * scalar_bytes
    diag_reps = 2 * atom_count * per_atom_basis * per_atom_basis * scalar_bytes
    krylov = 41 * atom_count * per_atom_basis * scalar_bytes
    overlap_slice = 12 * atom_count * n_lebedev * k_est * scalar_bytes
    fwd = max(table_build, sparse_l + diag_reps + krylov + overlap_slice)
    first = int(1.5 * fwd)
    second = int(2.2 * fwd)
    return fwd, first, second


__all__ = [
    "DDPCMWarmStartCache",
    "matrix_free_ddpcm_energy",
    "matrix_free_resource_bytes",
]
