"""Float64 automatic differentiation of admitted geometric constraints."""

import math
from typing import cast

import numpy as np
from numpy.typing import ArrayLike
import torch

from .domain import (ConstraintDomainError, GeometryEvaluation, TargetInstance,
                     _float64_array, _validate_target_instance)


def _torch_coordinate(kind: str, indices: tuple[int, ...], x: torch.Tensor) -> torch.Tensor:
    if kind == "cartesian":
        return x[indices[0], indices[1]]
    points = [x[i] for i in indices]
    if kind == "bond":
        return torch.linalg.vector_norm(points[1] - points[0])
    if kind == "angle":
        left = points[0] - points[1]
        right = points[2] - points[1]
        cross = torch.linalg.vector_norm(torch.linalg.cross(left, right))
        dot = torch.dot(left, right)
        return torch.atan2(cross, dot)
    if kind == "dihedral":
        b0 = points[0] - points[1]
        b1 = points[2] - points[1]
        b2 = points[3] - points[2]
        b1u = b1 / torch.linalg.vector_norm(b1)
        v = b0 - torch.dot(b0, b1u) * b1u
        w = b2 - torch.dot(b2, b1u) * b1u
        return torch.atan2(torch.dot(torch.linalg.cross(b1u, v), w), torch.dot(v, w))
    raise ConstraintDomainError(f"unknown canonical row kind {kind!r}")


def coordinate_value(kind: str, indices: tuple[int, ...], positions: np.ndarray) -> float:
    array = _float64_array(positions, "geometry positions")
    if kind == "angle":
        left = array[indices[0]] - array[indices[1]]
        right = array[indices[2]] - array[indices[1]]
        if min(np.linalg.norm(left), np.linalg.norm(right)) <= 1e-14:
            raise ConstraintDomainError("undefined angle with a zero-length arm")
    if kind == "dihedral":
        b0 = array[indices[0]] - array[indices[1]]
        b1 = array[indices[2]] - array[indices[1]]
        b2 = array[indices[3]] - array[indices[2]]
        b1_norm = np.linalg.norm(b1)
        if b1_norm <= 1e-14:
            raise ConstraintDomainError("undefined dihedral central bond")
        b1u = b1 / b1_norm
        if min(np.linalg.norm(b0 - np.dot(b0, b1u) * b1u),
               np.linalg.norm(b2 - np.dot(b2, b1u) * b1u)) <= 1e-14:
            raise ConstraintDomainError("undefined collinear dihedral")
    x = torch.as_tensor(array, dtype=torch.float64)
    value = float(_torch_coordinate(kind, indices, x))
    if not math.isfinite(value):
        raise ConstraintDomainError(f"undefined or singular {kind} coordinate")
    if kind == "bond" and value <= 1e-14:
        raise ConstraintDomainError("zero bond is singular")
    if kind == "angle" and (value <= 1e-14 or math.pi - value <= 1e-14):
        raise ConstraintDomainError("exact linear angle is singular")
    return value


def _wrap_dihedral(delta: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(delta), torch.cos(delta))


def evaluate_geometry(positions: ArrayLike, instance: TargetInstance) -> GeometryEvaluation:
    instance = _validate_target_instance(instance)
    shape = (len(instance.masses_amu), 3)
    array = _float64_array(positions, "geometry positions")
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ConstraintDomainError("geometry must be finite float64 Nx3 positions")
    flat = torch.tensor(array.reshape(-1), dtype=torch.float64, requires_grad=True)
    values: list[float] = []
    residuals: list[float] = []
    jacobians: list[np.ndarray] = []
    hessians: list[np.ndarray] = []
    for row in instance.definition.rows:
        def residual_fn(raw: torch.Tensor) -> torch.Tensor:
            x = raw.reshape(shape)
            value = _torch_coordinate(row.kind, row.indices, x)
            delta = value - row.target
            if row.kind == "dihedral":
                delta = _wrap_dihedral(delta)
            return delta / row.scale

        x_view = flat.reshape(shape)
        value_tensor = _torch_coordinate(row.kind, row.indices, x_view)
        value = float(value_tensor.detach())
        residual = float(residual_fn(flat).detach())
        if not math.isfinite(value) or not math.isfinite(residual):
            raise ConstraintDomainError(f"undefined or nonfinite {row.kind} geometry")
        coordinate_value(row.kind, row.indices, array)
        if row.kind == "dihedral" and abs(abs(residual * row.scale) - math.pi) <= 1e-8:
            raise ConstraintDomainError("dihedral residual is at the branch boundary")
        jacobian = cast(torch.Tensor, torch.autograd.functional.jacobian(
            residual_fn, flat, create_graph=False))
        hessian = cast(torch.Tensor, torch.autograd.functional.hessian(
            residual_fn, flat, create_graph=False))
        j = jacobian.detach().numpy()
        hc = hessian.detach().numpy()
        if not np.all(np.isfinite(j)) or not np.all(np.isfinite(hc)):
            raise ConstraintDomainError(f"nonfinite {row.kind} geometry derivatives")
        values.append(value); residuals.append(residual); jacobians.append(j); hessians.append(hc)
    n = array.size
    return GeometryEvaluation(
        np.asarray(values, dtype=np.float64), np.asarray(residuals, dtype=np.float64),
        np.asarray(jacobians, dtype=np.float64).reshape((-1, n)),
        np.asarray(hessians, dtype=np.float64).reshape((-1, n, n)),
    )
