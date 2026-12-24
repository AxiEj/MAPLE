# -*- coding: utf-8 -*-
"""GDIIS (Geometry DIIS) Accelerator (Csaszar & Pulay 1984; Farkas & Schlegel 2002)."""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class DIISParams:
    """GDIIS accelerator parameters."""
    memory: int = 6
    min_vectors: int = 3
    regularization: float = 1e-10


class DIISAccelerator:
    """Geometry DIIS accelerator extrapolating x_tilde_i = x_i + step_scale * f_i."""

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
        m = len(self.error_vectors)
        E = np.stack([v.ravel() for v in self.error_vectors], axis=0)
        B = E @ E.T
        B += (self.params.regularization * float(np.max(np.abs(np.diag(B))))) * np.eye(m)

        A = np.zeros((m + 1, m + 1))
        A[:m, :m] = B
        A[m, :m] = -1.0
        A[:m, m] = -1.0
        b = np.zeros(m + 1)
        b[m] = -1.0
        try:
            result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            self._last_reject_reason = "singular matrix"
            return None

        coeffs = result[:m]
        new_pos = sum(c * (x + step_scale * e) for c, x, e in zip(coeffs, self.x_vectors, self.error_vectors))
        return new_pos, coeffs

    def drop_oldest(self) -> None:
        if self.x_vectors:
            self.x_vectors.pop(0)
            self.error_vectors.pop(0)

    def reset(self) -> None:
        self.x_vectors.clear()
        self.error_vectors.clear()
