"""SVD-only full-feasible-tangent Lagrangian reduction."""

import numpy as np

from .domain import (
    ConstraintDomainError,
    ManifoldNumericalError,
    ManifoldReduction,
    SVDEvidence,
    _float64_array,
)


def _relative_antisymmetry(matrix: np.ndarray) -> float:
    numerator = np.linalg.norm(matrix - matrix.T, ord=2)
    denominator = max(np.linalg.norm(matrix, ord=2), 1e-30)
    return float(numerator / denominator)


def _ratio(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else float("inf")
    return numerator / denominator


def reduce_lagrangian(forces, hessian, jacobian, constraint_hessians,
                      masses_amu) -> ManifoldReduction:
    """Reduce canonical raw forces and Hessian over the complete feasible tangent.

    ``forces`` are unprojected PES forces in eV/Angstrom.  The energy gradient
    is formed exactly once here as ``g = -forces``.  This raw-array API has no
    geometry identity, so its failure evidence intentionally contains SVD data
    only; Stage2 will bind model derivatives to an issued feasible point.
    """
    g = -_float64_array(forces, "forces").reshape(-1)
    h = _float64_array(hessian, "Hessian")
    j = _float64_array(jacobian, "constraint Jacobian")
    hc = _float64_array(constraint_hessians, "constraint Hessians")
    masses = _float64_array(masses_amu, "masses").reshape(-1)
    n = g.size
    if masses.size * 3 == n:
        masses = np.repeat(masses, 3)
    if masses.size != n or h.shape != (n, n) or j.ndim != 2 or j.shape[1] != n:
        raise ConstraintDomainError("incompatible Cartesian derivative shapes")
    m = j.shape[0]
    if hc.shape != (m, n, n) or np.any(masses <= 0.0):
        raise ConstraintDomainError("incompatible constraint Hessians or masses")
    if not all(np.all(np.isfinite(value)) for value in (g, h, j, hc, masses)):
        raise ConstraintDomainError("nonfinite manifold input")

    d = 1.0 / np.sqrt(masses)
    jw = j * d[np.newaxis, :]
    dg = d * g
    if m:
        u, singular, vt = np.linalg.svd(jw, full_matrices=True)
        norm_jw = float(singular[0]) if singular.size else 0.0
        tau = max(1e-12, 100.0 * np.finfo(np.float64).eps * max(m, n)) * norm_jw
        rank = int(np.count_nonzero(singular > tau))
        condition = (float(singular[0] / singular[-1])
                     if singular.size and singular[-1] > 0.0 else None)
        svd = SVDEvidence(tuple(float(value) for value in singular), tau, rank, m, condition)
        if rank != m:
            raise ManifoldNumericalError("constraint_row_rank_loss", svd)
        if condition is None or condition > 1e10:
            raise ManifoldNumericalError("constraint_condition_limit", svd)
        multipliers = -u @ ((vt[:m] @ dg) / singular)
        z = vt[m:].T.copy()
    else:
        singular = np.empty(0, dtype=np.float64)
        svd = SVDEvidence((), 0.0, 0, 0, 1.0)
        multipliers = np.empty(0, dtype=np.float64)
        z = np.eye(n, dtype=np.float64)

    ry = dg + jw.T @ multipliers
    jw_norm = float(np.linalg.norm(jw, ord=2)) if jw.size else 0.0
    numerator = float(np.linalg.norm(jw @ ry))
    denominator = (jw_norm ** 2 * float(np.linalg.norm(multipliers))
                   + jw_norm * float(np.linalg.norm(dg)))
    eta = _ratio(numerator, denominator)
    if eta > 1e-10:
        raise ManifoldNumericalError("kkt_multiplier_qa", svd)

    h_raw = h + np.tensordot(multipliers, hc, axes=(0, 0))
    hl_antisym = _relative_antisymmetry(h_raw)
    hl = 0.5 * (h + h.T)
    if m:
        hl += np.tensordot(multipliers, 0.5 * (hc + hc.transpose(0, 2, 1)),
                           axes=(0, 0))
    hred_raw = z.T @ ((d[:, None] * hl) * d[None, :]) @ z
    hred_antisym = _relative_antisymmetry(hred_raw)
    hred = 0.5 * (hred_raw + hred_raw.T)
    tangent_matrix = jw @ z
    tangent_norm = (float(np.linalg.norm(tangent_matrix, ord=2))
                    if tangent_matrix.size else 0.0)
    tangency = _ratio(tangent_norm, max(jw_norm, 1e-30))
    orthogonality = float(np.linalg.norm(z.T @ z - np.eye(z.shape[1]), ord=2))
    if tangency > 1e-10 or orthogonality > 1e-10:
        raise ManifoldNumericalError("full_feasible_null_basis_qa", svd)
    if hl_antisym > 1e-10 or hred_antisym > 1e-10:
        raise ManifoldNumericalError("lagrangian_hessian_symmetry_qa", svd)
    return ManifoldReduction(
        d, jw, z, multipliers, hl, z.T @ dg, hred, svd, eta, tangency,
        orthogonality, hl_antisym, hred_antisym,
    )
