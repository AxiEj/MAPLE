"""Differentiable real spherical harmonics for the Torch ddPCM solver.

The former Galerkin assembly belongs to the historical PCM experiments
(e8213df0). ddPCM uses only the Cartesian recurrence below.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _torch():
    return __import__("torch")


def _torch_real_harmonic_design(directions: Any, *, lmax: int):
    """Evaluate MAPLE's real harmonic basis with Cartesian recurrences."""

    torch = _torch()
    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError("directions must have shape (point_count, 3).")
    x, y, z = directions.unbind(-1)
    values: dict[tuple[int, int, str], Any] = {}
    complex_xy = torch.complex(x, y)
    for order in range(lmax + 1):
        if order == 0:
            cosine = torch.ones_like(z)
            sine = torch.zeros_like(z)
        else:
            sectoral = complex_xy**order
            double_factorial = math.prod(range(1, 2 * order, 2))
            phase = (-1) ** order * double_factorial
            cosine = phase * sectoral.real
            sine = phase * sectoral.imag
        cosine_sequence = {order: cosine}
        sine_sequence = {order: sine}
        if order < lmax:
            cosine_sequence[order + 1] = (2 * order + 1) * z * cosine
            sine_sequence[order + 1] = (2 * order + 1) * z * sine
        for ell in range(order + 2, lmax + 1):
            cosine_sequence[ell] = (
                (2 * ell - 1) * z * cosine_sequence[ell - 1]
                - (ell + order - 1) * cosine_sequence[ell - 2]
            ) / (ell - order)
            sine_sequence[ell] = (
                (2 * ell - 1) * z * sine_sequence[ell - 1]
                - (ell + order - 1) * sine_sequence[ell - 2]
            ) / (ell - order)
        for ell in range(order, lmax + 1):
            values[(ell, order, "c")] = cosine_sequence[ell]
            values[(ell, order, "s")] = sine_sequence[ell]

    columns = []
    for ell in range(lmax + 1):
        for signed_order in range(-ell, ell + 1):
            order = abs(signed_order)
            normalization = math.sqrt(
                (2 * ell + 1)
                * math.exp(math.lgamma(ell - order + 1) - math.lgamma(ell + order + 1))
                / (4.0 * np.pi)
            )
            if signed_order < 0:
                column = (
                    math.sqrt(2.0)
                    * ((-1) ** order)
                    * normalization
                    * values[(ell, order, "s")]
                )
            elif signed_order == 0:
                column = normalization * values[(ell, 0, "c")]
            else:
                column = (
                    math.sqrt(2.0)
                    * ((-1) ** order)
                    * normalization
                    * values[(ell, order, "c")]
                )
            columns.append(column)
    return torch.stack(columns, dim=-1)


__all__ = []
