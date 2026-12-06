# -*- coding: utf-8 -*-
"""GDIIS (Geometry DIIS) Accelerator (Csaszar & Pulay 1984; Farkas & Schlegel 2002)."""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import warnings
import numpy as np
from ase import Atoms


@dataclass
class DIISParams:
    memory: int = 6
    min_vectors: int = 3
    regularization: float = 1e-10


class DIISAccelerator:
    def __init__(self, params: Optional[DIISParams] = None):
        self.params = params if params is not None else DIISParams()
        self.x_vectors: List[np.ndarray] = []
        self.error_vectors: List[np.ndarray] = []
        self._last_reject_reason: Optional[str] = None

    def store(self, x: np.ndarray, error: np.ndarray) -> None:
        self.x_vectors.append(x.copy())
        self.error_vectors.append(error.copy())
        if len(self.x_vectors) > self.params.memory:
            self.x_vectors.pop(0)
            self.error_vectors.pop(0)

    def can_extrapolate(self) -> bool:
        return len(self.error_vectors) >= self.params.min_vectors

    def extrapolate(self, step_scale: float = 0.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        self._last_reject_reason = None
        if not self.can_extrapolate():
            self._last_reject_reason = "insufficient vectors"
            return None
        E = np.stack([e.ravel() for e in self.error_vectors], axis=0)
        m = E.shape[0]
        B = E @ E.T
        B += self.params.regularization * np.max(np.abs(np.diag(B))) * np.eye(m)
        A = np.zeros((m + 1, m + 1))
        A[:m, :m] = B
        A[m, :m] = A[:m, m] = -1.0
        b = np.zeros(m + 1); b[m] = -1.0
        try:
            result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            self._last_reject_reason = "singular matrix"
            return None
        coeffs = result[:m]
        new_position = sum(c * (x + step_scale * e) for c, x, e in zip(coeffs, self.x_vectors, self.error_vectors))
        return new_position, coeffs

    def drop_oldest(self) -> None:
        if self.x_vectors:
            self.x_vectors.pop(0)
            self.error_vectors.pop(0)

    def reset(self) -> None:
        self.x_vectors.clear()
        self.error_vectors.clear()


class OptimizationStorage:
    """[DEPRECATED] Use DIISAccelerator instead."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.diis_x_vectors, self.diis_error_vectors, self.iteration = [], [], 0


def DIIS(atoms: Atoms, output: str, memory: int = 10, max_step_size: float = 0.2,
         maxiterations: int = 128, storage: Optional[OptimizationStorage] = None) -> int:
    """[DEPRECATED] Use SD class with diis_enabled=True instead."""
    warnings.warn("DIIS() function is deprecated. Use SD class with diis_enabled=True.", DeprecationWarning, stacklevel=2)
    xs = storage.diis_x_vectors if storage is not None else []
    es = storage.diis_error_vectors if storage is not None else []
    iteration = storage.iteration if storage is not None else 0
    m = len(es)
    if m < 3:
        return iteration
    E = np.stack([e.ravel() for e in es], axis=0)
    A = np.zeros((m + 1, m + 1))
    A[:m, :m] = E @ E.T
    A[m, :m] = A[:m, m] = -1.0
    b = np.zeros(m + 1); b[m] = -1.0
    try:
        coeff = np.linalg.solve(A, b)[:m]
    except np.linalg.LinAlgError:
        return iteration
    new_pos = sum(c * x for c, x in zip(coeff, xs))
    step = new_pos - atoms.get_positions()
    step_len = float(np.linalg.norm(step))
    if step_len > max_step_size:
        new_pos = atoms.get_positions() + step * (max_step_size / step_len)
    atoms.set_positions(new_pos)
    return iteration
