"""Pure-real orthonormal solid and spherical harmonics for ddPCM.

Uses the standard real Cartesian recurrence in MAPLE's signed-order layout
``(ell, m)`` for ``ell = 0..lmax`` and ``m = -ell..ell`` (``m < 0`` sine,
``m >= 0`` cosine, orthonormal on the unit sphere so
``int Y_{lm} Y_{l'm'} dOmega = delta_{ll'} delta_{mm'}``).

Evaluating regular solid harmonics ``R_{lm}(v) = |v|^ell Y_{lm}(v/|v|)``
directly in Cartesian coordinates avoids complex tensors, ``sqrt``, and
transcendental ``pow`` while remaining algebraically identical to
``_torch_real_harmonic_design(v/|v|, lmax) * |v|^ell`` and smooth to all
derivative orders in PyTorch autograd.
"""

from __future__ import annotations

import functools
import math

import torch


@functools.lru_cache(maxsize=32)
def _recurrence_constants(
    lmax: int,
) -> tuple[
    tuple[float, ...],
    tuple[float, ...],
    dict[tuple[int, int], tuple[float, float]],
]:
    """Precompute scalar recurrence coefficients for orders up to ``lmax``."""
    sectoral = tuple(
        1.0
        if m == 0
        else (math.sqrt(3.0) if m == 1 else math.sqrt((2 * m + 1) / (2.0 * m)))
        for m in range(lmax + 1)
    )
    subdiagonal = tuple(math.sqrt(2 * m + 3) for m in range(lmax + 1))
    vertical: dict[tuple[int, int], tuple[float, float]] = {}
    for m in range(lmax + 1):
        for ell in range(m + 2, lmax + 1):
            denom = (ell - m) * (ell + m)
            a = math.sqrt((2 * ell + 1) * (2 * ell - 1) / denom)
            b = math.sqrt(
                (2 * ell + 1)
                * (ell - m - 1)
                * (ell + m - 1)
                / ((2 * ell - 3) * denom)
            )
            vertical[(ell, m)] = (a, b)
    return sectoral, subdiagonal, vertical


def _regular_columns(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    r2: torch.Tensor | None,
    lmax: int,
) -> list[torch.Tensor]:
    """Return ordered list of ``(lmax+1)^2`` regular solid harmonic tensors.

    When ``r2 is None``, inputs are assumed to lie on the unit sphere
    (``x^2 + y^2 + z^2 == 1``), yielding unit spherical harmonics ``Y_{lm}``.
    """
    sectoral, subdiagonal, vertical = _recurrence_constants(lmax)
    c00 = torch.full_like(z, 1.0 / math.sqrt(4.0 * math.pi))
    c: dict[tuple[int, int], torch.Tensor] = {(0, 0): c00}
    s: dict[tuple[int, int], torch.Tensor] = {}

    for m in range(lmax + 1):
        if m == 1:
            scale = sectoral[1] * (1.0 / math.sqrt(4.0 * math.pi))
            c[(1, 1)] = scale * x
            s[(1, 1)] = scale * y
        elif m >= 2:
            factor = sectoral[m]
            cm_prev = c[(m - 1, m - 1)]
            sm_prev = s[(m - 1, m - 1)]
            c[(m, m)] = factor * (x * cm_prev - y * sm_prev)
            s[(m, m)] = factor * (x * sm_prev + y * cm_prev)

        if m < lmax:
            sub_z = subdiagonal[m] * z
            c[(m + 1, m)] = sub_z * c[(m, m)]
            if m > 0:
                s[(m + 1, m)] = sub_z * s[(m, m)]

        for ell in range(m + 2, lmax + 1):
            a, b = vertical[(ell, m)]
            az = a * z
            if r2 is None:
                c[(ell, m)] = az * c[(ell - 1, m)] - b * c[(ell - 2, m)]
                if m > 0:
                    s[(ell, m)] = az * s[(ell - 1, m)] - b * s[(ell - 2, m)]
            else:
                br2 = b * r2
                c[(ell, m)] = az * c[(ell - 1, m)] - br2 * c[(ell - 2, m)]
                if m > 0:
                    s[(ell, m)] = az * s[(ell - 1, m)] - br2 * s[(ell - 2, m)]

    columns: list[torch.Tensor] = []
    for ell in range(lmax + 1):
        for m in range(-ell, ell + 1):
            columns.append(s[(ell, -m)] if m < 0 else c[(ell, m)])
    return columns


def real_spherical_harmonics(directions: torch.Tensor, lmax: int) -> torch.Tensor:
    """Evaluate orthonormal real spherical harmonics ``Y_{lm}`` on unit vectors."""
    if directions.ndim < 1 or directions.shape[-1] != 3:
        raise ValueError("directions must have shape (..., 3).")
    x, y, z = directions.unbind(-1)
    return torch.stack(_regular_columns(x, y, z, None, lmax), dim=-1)


def regular_solid_harmonics(vectors: torch.Tensor, lmax: int) -> torch.Tensor:
    """Evaluate ``R_{lm}(v) = |v|^ell Y_{lm}(v/|v|)`` without sqrt/pow/complex."""
    if vectors.ndim < 1 or vectors.shape[-1] != 3:
        raise ValueError("vectors must have shape (..., 3).")
    x, y, z = vectors.unbind(-1)
    r2 = x * x + y * y + z * z
    return torch.stack(_regular_columns(x, y, z, r2, lmax), dim=-1)


def regular_and_irregular_solid_harmonics(
    vectors: torch.Tensor,
    lmax: int,
    *,
    distance_ratio: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(R_{lm}(v), I_{lm}(v))`` where ``I_{lm}(v) = |v|^{-(2l+1)} R_{lm}(v)``.

    Avoids ``torch.pow`` by multiplying successive factors of ``1 / |v|^2``.
    ``distance_ratio`` may pass precomputed ``|v|`` so no second norm is taken.
    """
    if vectors.ndim < 1 or vectors.shape[-1] != 3:
        raise ValueError("vectors must have shape (..., 3).")
    x, y, z = vectors.unbind(-1)
    r2 = x * x + y * y + z * z
    regular_cols = _regular_columns(x, y, z, r2, lmax)
    regular = torch.stack(regular_cols, dim=-1)

    if distance_ratio is None:
        inv_r = torch.rsqrt(r2)
        inv_r2 = 1.0 / r2
    else:
        inv_r = 1.0 / distance_ratio
        inv_r2 = inv_r * inv_r

    irregular_cols: list[torch.Tensor] = []
    radial_factor = inv_r  # |v|^{-(2*0+1)}
    idx = 0
    for ell in range(lmax + 1):
        width = 2 * ell + 1
        for _ in range(width):
            irregular_cols.append(regular_cols[idx] * radial_factor)
            idx += 1
        if ell < lmax:
            radial_factor = radial_factor * inv_r2
    irregular = torch.stack(irregular_cols, dim=-1)
    return regular, irregular


def irregular_solid_harmonics(
    vectors: torch.Tensor,
    lmax: int,
    *,
    distance_ratio: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate ``I_{lm}(v) = |v|^{-(l+1)} Y_{lm}(v/|v|)`` without ``torch.pow``."""
    return regular_and_irregular_solid_harmonics(
        vectors, lmax, distance_ratio=distance_ratio
    )[1]


__all__ = [
    "irregular_solid_harmonics",
    "real_spherical_harmonics",
    "regular_and_irregular_solid_harmonics",
    "regular_solid_harmonics",
]
