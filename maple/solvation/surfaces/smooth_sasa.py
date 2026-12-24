"""Smooth, fully vectorized solvent-accessible surface areas.

Each atom ``k`` carries a sphere of radius ``R_k`` (van der Waals radius plus
probe radius).  Its accessible area is integrated on a fixed Lebedev rule
``{u_p, w_p}`` (weights summing to ``4*pi``):

    A_k = R_k**2 * sum_p w_p * prod_{j != k} h(t_kpj),
    t_kpj = (|r_k + R_k u_p - r_j| - R_j) / w + 1/2,

where ``h`` is the C2 quintic step ``h(t) = t**3 (6 t**2 - 15 t + 10)`` on
``0 < t < 1``, ``h = 0`` for ``t <= 0`` and ``h = 1`` for ``t >= 1``.  The
step is centred on the sphere surface of atom ``j`` and has total width
``w`` (Angstrom).  In the limit ``w -> 0`` and an exact angular rule, ``A_k``
is the exposed area of the union of spheres (the quantity computed
analytically by DAREAL).  For ``w > 0`` the area is a C2 function of every
coordinate and radius, so first and second derivatives exist everywhere and
no topology branch can be rejected.

Neighbour pruning is exact, not an approximation: if
``|r_k - r_j| >= R_k + R_j + w/2`` then every grid point on sphere ``k`` lies
at least ``R_j + w/2`` from ``r_j``, so ``t >= 1`` and ``h = 1``.

Approximation statement: the fixed laboratory-frame grid makes the area only
approximately rotation invariant (grid ripple); this and the finite ``w``
define a distinct surface identity that must not be relabelled as DAREAL.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .lebedev import ordered_lebedev_grid
from .smooth_sasa_cuda import (
    cuda_sasa_neighbour_table,
    cuda_smooth_sasa_available,
    smooth_sasa_areas_cuda,
)
from .smooth_sasa_triton import (
    _smooth_sasa_chunked_torch,
    smooth_sasa_areas_triton,
    triton_smooth_sasa_available,
)


@dataclass(frozen=True, slots=True)
class SmoothSASAConfig:
    # 2702 points with w = 0.3 A: Hessian grid ripple (rotation-covariance
    # error) 8-10x below 1202/0.2 at <=6% HVP cost; CDS energy within
    # 0.018 kcal/mol (mean) of DAREAL on 265 development geometries.
    n_lebedev: int = 2702
    switch_width_angstrom: float = 0.3
    implementation_version: str = "smooth-lebedev-quintic-sasa-v1"

    def __post_init__(self) -> None:
        if isinstance(self.n_lebedev, bool) or not isinstance(self.n_lebedev, int):
            raise TypeError("n_lebedev must be an integer.")
        ordered_lebedev_grid(self.n_lebedev)  # validates the supported order
        width = float(self.switch_width_angstrom)
        if not np.isfinite(width) or width <= 0.0:
            raise ValueError("switch_width_angstrom must be finite and positive.")


@dataclass(frozen=True, slots=True)
class SmoothSASADiagnostics:
    implementation_version: str
    n_lebedev: int
    switch_width_angstrom: float
    grid_sha256: str
    floating_dtype: str
    maximum_neighbour_count: int
    fully_buried_atom_count: int


@dataclass(frozen=True, slots=True)
class SmoothSASAResult:
    areas_angstrom2: torch.Tensor
    diagnostics: SmoothSASADiagnostics


def quintic_step(t: torch.Tensor) -> torch.Tensor:
    """C2 step ``h(t)``; exactly 0 below 0 and exactly 1 above 1."""

    clamped = t.clamp(0.0, 1.0)
    return clamped * clamped * clamped * (clamped * (6.0 * clamped - 15.0) + 10.0)


def _neighbour_table(
    positions: torch.Tensor, radii: torch.Tensor, width: float
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Padded neighbour indices from a detached geometry snapshot.

    The selection is discrete but exact: excluded atoms contribute ``h = 1`` to
    every grid point of the sphere, so changing the set at the cutoff does not
    change the area or any of its derivatives.  For a batch of geometries
    ``(B, N, 3)`` the table is the union over members, which is exact for the
    same reason.
    """

    with torch.no_grad():
        n = positions.shape[-2]
        distance = torch.cdist(positions, positions)
        cutoff = radii[:, None] + radii[None, :] + 0.5 * width
        mask = (distance < cutoff) & ~torch.eye(
            n, dtype=torch.bool, device=positions.device
        )
        if mask.ndim == 3:
            mask = mask.any(dim=0)
        counts = mask.sum(dim=1)
        width_k = int(counts.max().item()) if n > 1 else 0
        if width_k == 0:
            empty = torch.zeros((n, 0), dtype=torch.long, device=positions.device)
            return empty, torch.zeros((n, 0), dtype=torch.bool, device=positions.device), 0
        # Stable ordering: neighbours by original index, padding last.
        # Use int64 (never int8, which overflows for n >= 128).
        order = torch.argsort(
            (~mask).to(torch.long) * n + torch.arange(n, device=positions.device),
            dim=1,
            stable=True,
        )[:, :width_k]
        valid = torch.gather(mask, 1, order)
        index = torch.where(valid, order, torch.zeros_like(order))
    return index, valid, width_k


def lebedev_tensors(
    config: SmoothSASAConfig, *, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the configured rule as (directions, 4*pi-normalized weights)."""

    grid = ordered_lebedev_grid(config.n_lebedev)
    directions = torch.tensor(np.array(grid.directions), dtype=dtype, device=device)
    weights = torch.tensor(np.array(grid.weights), dtype=dtype, device=device)
    return directions, weights


def smooth_sasa_areas_torch(
    positions_angstrom: torch.Tensor,
    radii_angstrom: torch.Tensor,
    config: SmoothSASAConfig = SmoothSASAConfig(),
    *,
    grid_tensors: tuple[torch.Tensor, torch.Tensor] | None = None,
    compute_diagnostics: bool = True,
    _validated_finite_positive: bool = False,
) -> SmoothSASAResult:
    """Return per-atom smooth accessible areas in Angstrom**2.

    ``positions_angstrom`` is ``(N, 3)`` or a batch ``(B, N, 3)`` of one
    molecule's geometries (areas ``(N,)`` or ``(B, N)``).  ``grid_tensors`` may
    pass the rule from ``lebedev_tensors`` once per component; it must match
    ``config``, the input dtype and device.
    """

    if not isinstance(positions_angstrom, torch.Tensor) or not isinstance(
        radii_angstrom, torch.Tensor
    ):
        raise TypeError("positions and radii must be Torch tensors.")
    if positions_angstrom.ndim not in (2, 3) or positions_angstrom.shape[-1] != 3:
        raise ValueError("positions must have shape (N, 3) or (B, N, 3).")
    n = positions_angstrom.shape[-2]
    if n < 1 or radii_angstrom.shape != (n,):
        raise ValueError("radii must have shape (N,) for a nonempty molecule.")
    dtype = positions_angstrom.dtype
    if dtype not in (torch.float32, torch.float64) or radii_angstrom.dtype != dtype:
        raise TypeError("smooth SASA supports matching float32/float64 inputs.")
    if radii_angstrom.device != positions_angstrom.device:
        raise ValueError("positions and radii must share one device.")
    device = positions_angstrom.device
    use_cuda_native = (
        device.type == "cuda"
        and cuda_smooth_sasa_available(device)
        and not radii_angstrom.requires_grad
    )
    if not _validated_finite_positive:
        if use_cuda_native:
            if not bool((radii_angstrom > 0.0).all().item()):
                raise ValueError("positions must be finite and radii positive.")
        else:
            if not bool(
                (torch.isfinite(positions_angstrom).all() & (radii_angstrom > 0.0).all()).item()
            ):
                raise ValueError("positions must be finite and radii positive.")

    grid = ordered_lebedev_grid(config.n_lebedev)
    if grid_tensors is None:
        directions, weights = lebedev_tensors(config, dtype=dtype, device=device)
    else:
        directions, weights = grid_tensors
        if (
            directions.shape != (config.n_lebedev, 3)
            or weights.shape != (config.n_lebedev,)
            or directions.dtype != dtype
            or weights.dtype != dtype
            or directions.device != device
            or weights.device != device
        ):
            raise ValueError("grid_tensors do not match the configured rule.")
    width = float(config.switch_width_angstrom)

    if use_cuda_native:
        index, valid, neighbour_count = cuda_sasa_neighbour_table(
            positions_angstrom.detach(),
            radii_angstrom.detach(),
            width,
            check_finite=True,
        )
        areas = smooth_sasa_areas_cuda(
            positions_angstrom,
            radii_angstrom,
            directions,
            weights,
            index,
            valid,
            width,
        )
    else:
        index, valid, neighbour_count = _neighbour_table(
            positions_angstrom.detach(), radii_angstrom.detach(), width
        )
        if (
            device.type == "cuda"
            and triton_smooth_sasa_available()
            and not radii_angstrom.requires_grad
        ):
            areas = smooth_sasa_areas_triton(
                positions_angstrom,
                radii_angstrom,
                directions,
                weights,
                index,
                valid,
                width,
            )
        else:
            areas = _smooth_sasa_chunked_torch(
                positions_angstrom,
                radii_angstrom,
                directions,
                weights,
                index,
                valid,
                width,
                chunk_p=512,
            )
    if compute_diagnostics:
        with torch.no_grad():
            buried = int((areas.detach() == 0.0).sum().item())
        diagnostics = SmoothSASADiagnostics(
            implementation_version=config.implementation_version,
            n_lebedev=config.n_lebedev,
            switch_width_angstrom=width,
            grid_sha256=grid.sha256,
            floating_dtype=str(dtype),
            maximum_neighbour_count=neighbour_count,
            fully_buried_atom_count=buried,
        )
    else:
        diagnostics = SmoothSASADiagnostics(
            implementation_version=config.implementation_version,
            n_lebedev=config.n_lebedev,
            switch_width_angstrom=width,
            grid_sha256=grid.sha256,
            floating_dtype=str(dtype),
            maximum_neighbour_count=neighbour_count,
            fully_buried_atom_count=-1,
        )
    return SmoothSASAResult(areas_angstrom2=areas, diagnostics=diagnostics)


__all__ = [
    "SmoothSASAConfig",
    "SmoothSASADiagnostics",
    "SmoothSASAResult",
    "lebedev_tensors",
    "quintic_step",
    "smooth_sasa_areas_torch",
]
