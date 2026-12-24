"""Exact dense Torch implementation of the ddX 0.8.0 ddPCM scalar.

This is a bounded correctness backend, not a scalable PCM solver.  It follows
the operator definitions in ddX 0.8.0 (commit
``4d79e3d9caeae5e602683572a71cb550414f9b09``): the regularized union-of-
spheres characteristic function, full single-layer operator, double-layer
self jump, two dense solves, and the general-source half coupling.  pyddx is
an optional test oracle only and is never called by this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import functools
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Sequence
import warnings

import numpy as np
from ase.data import atomic_numbers
from ase.units import Bohr

from maple.solvation.api.units import HARTREE_TO_EV
from maple.solvation.coupling.metrics import MACE_POLAR_RADIAL_GTO_PAIRING
from maple.solvation.coupling.operator import source_files_sha256
from maple.solvation.coupling.spaces import (
    MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE,
    MACE_POLAR_RADIAL_GTO_SOURCE_SPACE,
)
from maple.solvation.numerical_precision import (
    default_solve_residual_tolerance,
    default_topology_margin,
    validate_ddpcm_controls,
)
from maple.solvation.surfaces.lebedev import ordered_lebedev_grid

from .functional import ContinuumEnergyFunctional
from .fp32_partition import (
    FP32_PARTITION_POLICY,
    FP32PartitionDiagnostics,
    assess_fp32_partition,
    assess_fp32_partition_fast,
    fp32_partition_normalizer,
    fp32_partition_upper_branch,
    stable_fp32_partition,
)
from .harmonic_torch_primitives import _torch_real_harmonic_design
from .real_harmonics import (
    irregular_solid_harmonics,
    real_spherical_harmonics,
    regular_and_irregular_solid_harmonics,
    regular_solid_harmonics,
)

TORCH_DDPCM_PROVIDER_ID = "maple.route2.continuum.torch-ddpcm-dense.impl.v1"
TORCH_DDPCM_PROVENANCE = (
    "ddx-0.8.0-4d79e3d9caeae5e602683572a71cb550414f9b09-equations-v1"
)
_UNUSED_SOURCE_INDICES = (1, 5, 6, 7)
_LEARNED_SOURCE_INDICES = (0, 2, 3, 4)
_CUDA_PAIR_CHUNK_SIZE = 128

# Operator assembly policies.  ``device-default`` is the historical dispatch
# (CUDA-FP32 bounded pair batches, every other device/dtype the reference pair
# loop).  ``batched-fp32`` applies the same bounded pair batches on every device
# for float32; the operator algebra is unchanged and differences are float32
# summation-order rounding only.
_OPERATOR_ASSEMBLY_POLICIES = frozenset({"device-default", "batched-fp32", "matrix-free"})

# Matrix stability policies.  ``full-spectrum-svd`` is the historical exact
# singular spectrum.  ``guarded-lu-power-estimate`` estimates the two extreme
# singular values in O(n^2) work per iteration and defers to the exact spectrum
# inside a guard band (see ``_assess_matrix_stability_estimated``).
# ``residual-certified`` (for ``operator_assembly='matrix-free'``) certifies
# both primal and adjoint Krylov solves via exact unpreconditioned relative
# residuals without forming dense matrices.
_STABILITY_CHECK_POLICIES = frozenset(
    {"full-spectrum-svd", "guarded-lu-power-estimate", "residual-certified"}
)
_STABILITY_ESTIMATE_ITERATIONS = 12
# Elements per (pairs x Lebedev x basis) intermediate in one recomputed chunk.
_RECOMPUTE_PAIR_CHUNK_ELEMENTS = 4_194_304
# Guard factor between the estimate and the unchanged thresholds.  2 (was 10
# until 2026-12-02): on V5 L and R_epsilon of (Ala)n peptides, 83-203 atoms
# (dimension 2988-7308), the 12-iteration estimates matched FP64 SVD to within
# 3.2% (sigma_max) and 0.4% (sigma_min).  The factor 10 sent R_epsilon
# (cond ~110) to the exact SVD from about 230 atoms on, which took ~60 s.
_STABILITY_ESTIMATE_GUARD = 2.0
_STABILITY_ESTIMATE_SEED = 20261126
_STABILITY_ESTIMATE_BLOCK_SIZE = 4
_CUDA_LOOPED_LU_MIN_DIM = 512
_ORIG_TORCH_LINALG_SOLVE: Any = None


def _get_orig_linalg_solve():
    global _ORIG_TORCH_LINALG_SOLVE
    if _ORIG_TORCH_LINALG_SOLVE is None:
        _ORIG_TORCH_LINALG_SOLVE = __import__("torch").linalg.solve
    return _ORIG_TORCH_LINALG_SOLVE


def _lu_factor_ex_fast(matrix: Any):
    """LU factorization avoiding MAGMA's slow small-matrix batched path on large CUDA matrices."""
    torch = __import__("torch")
    if (
        matrix.ndim == 3
        and matrix.device.type == "cuda"
        and matrix.shape[-1] >= _CUDA_LOOPED_LU_MIN_DIM
    ):
        f_list, p_list, i_list = [], [], []
        for b in range(matrix.shape[0]):
            f, p, info = torch.linalg.lu_factor_ex(matrix[b])
            f_list.append(f)
            p_list.append(p)
            i_list.append(info)
        return torch.stack(f_list), torch.stack(p_list), torch.stack(i_list)
    return torch.linalg.lu_factor_ex(matrix)


def _lu_solve_fast(factors: Any, pivots: Any, rhs: Any, *, adjoint: bool = False):
    """Triangular solve matching ``_lu_factor_ex_fast``."""
    torch = __import__("torch")
    if (
        factors.ndim == 3
        and factors.device.type == "cuda"
        and factors.shape[-1] >= _CUDA_LOOPED_LU_MIN_DIM
    ):
        return torch.stack(
            [
                torch.linalg.lu_solve(factors[b], pivots[b], rhs[b], adjoint=adjoint)
                for b in range(factors.shape[0])
            ]
        )
    return torch.linalg.lu_solve(factors, pivots, rhs, adjoint=adjoint)


_DENSE_SOLVE_LU_CLASS: Any = None


def _orthonormalize_columns(matrix: Any):
    """Modified Gram-Schmidt for small column blocks ``(..., n, k)`` (``k <= 4``).

    Avoids cuSOLVER ``geqrf`` launch overhead on CUDA while keeping exact
    orthonormal columns for block power iteration.
    """
    torch = __import__("torch")
    cols = matrix.unbind(-1)
    basis = []
    for vec in cols:
        for prev in basis:
            vec = vec - (vec * prev).sum(dim=-1, keepdim=True) * prev
        norm = torch.linalg.vector_norm(vec, dim=-1, keepdim=True).clamp(min=1.0e-30)
        basis.append(vec / norm)
    return torch.stack(basis, dim=-1)


def _get_dense_solve_lu_class():
    global _DENSE_SOLVE_LU_CLASS
    if _DENSE_SOLVE_LU_CLASS is None:
        torch = __import__("torch")

        class _DenseLinearSolveWithLU(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b, lu_f, lu_p, adjoint: bool):
                x = _lu_solve_fast(
                    lu_f, lu_p, b.unsqueeze(-1), adjoint=adjoint
                ).squeeze(-1)
                ctx.save_for_backward(a, x, lu_f, lu_p)
                ctx.adjoint = adjoint
                return x

            @staticmethod
            def backward(ctx, grad_output):
                a, x, lu_f, lu_p = ctx.saved_tensors
                adjoint = ctx.adjoint
                grad_b = _DenseLinearSolveWithLU.apply(
                    a, grad_output, lu_f, lu_p, not adjoint
                )
                if adjoint:
                    grad_a = -(x.unsqueeze(-1) * grad_b.unsqueeze(-2))
                else:
                    grad_a = -(grad_b.unsqueeze(-1) * x.unsqueeze(-2))
                return grad_a, grad_b, None, None, None

        _DENSE_SOLVE_LU_CLASS = _DenseLinearSolveWithLU
    return _DENSE_SOLVE_LU_CLASS


def _solve_with_lu(matrix: Any, rhs: Any, factors: Any, pivots: Any):
    """Differentiable linear solve reusing precomputed detached LU factors.

    Supports arbitrary-order autograd (``create_graph=True``) by invoking itself
    in reverse mode with the transposed system, avoiding redundant O(n^3) LU
    factorizations across forward, stability estimation, and backward passes.
    """
    return _get_dense_solve_lu_class().apply(matrix, rhs, factors, pivots, False)

# Reverse-mode memory policies.  ``retain`` keeps every assembly intermediate
# for autograd (historical).  ``recompute-pair-chunks`` checkpoints each bounded
# pair chunk of the batched assembly, so its harmonic intermediates are rebuilt
# during the reverse pass instead of being stored.  Values and derivatives are
# the same computation; only the retained-graph memory changes.
_MEMORY_POLICIES = frozenset({"retain", "recompute-pair-chunks", "adjoint"})

# FP32 multi-interior f=1 branch ambiguity (``topology_branch_margin``: a node
# with several interior switch contributions, none on the one-plateau, and
# |f-1| <= topology_margin).  ``reject`` (historical) fails the evaluation.
# ``warn`` evaluates the branch that the FP32 sum selects, keeps the code in
# ``fp32_partition.hard_failures`` and emits a RuntimeWarning.  Evidence for
# ``warn`` (2026-12-02): the gate rejected 1-20% of evaluations of 9-163 atom
# molecules (0.02 A random displacements), so multi-step tasks rarely finished.
# FP64 replays of 16 gated nodes (paracetamol, ibuprofen, (Ala)8) bracketing f=1
# found only near-plateau tails (one chi within 1e-3 of 1, the other <= 1e-3):
# force jump median 4e-6, max 1.5e-4 eV/A and HVP jump 5e-6 to 6e-4 eV/A^2,
# the maxima including the smooth change across the 1e-3 A bracket.  Both are
# below the FP32 noise of this model (about 1e-3 eV/A and 2e-3 eV/A^2).


def _sha(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _immutable_float64(values: object, shape: tuple[int, ...]) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=np.float64)
    if contiguous.shape != shape or not np.all(np.isfinite(contiguous)):
        raise ValueError(f"immutable array must be finite with shape {shape}.")
    return np.frombuffer(contiguous.tobytes(order="C"), dtype=np.float64).reshape(shape)


@functools.lru_cache(maxsize=1)
def _runtime_versions() -> tuple[tuple[str, str], ...]:
    result = []
    for distribution in ("ase", "numpy", "pyscf", "torch"):
        try:
            result.append((distribution, version(distribution)))
        except PackageNotFoundError as exc:  # pragma: no cover - required runtime
            raise RuntimeError(
                f"TorchDDPCM runtime dependency {distribution!r} is unavailable."
            ) from exc
    return tuple(result)


def _implementation_files_sha256() -> tuple[tuple[str, str], ...]:
    solvation = Path(__file__).resolve().parents[1]
    return source_files_sha256(
        {
            "solvation._native_cuda": solvation / "_native_cuda.py",
            "solvation.api.units": solvation / "api" / "units.py",
            "solvation.continuum.functional": solvation / "continuum" / "functional.py",
            "solvation.continuum.ddpcm_cuda": solvation / "continuum" / "ddpcm_cuda.py",
            "solvation.continuum.ddpcm_cuda_kernels": solvation
            / "continuum"
            / "ddpcm_cuda_kernels.cu",
            "solvation.continuum.ddpcm_triton": solvation
            / "continuum"
            / "ddpcm_triton.py",
            "solvation.continuum.fp32_partition": solvation
            / "continuum"
            / "fp32_partition.py",
            "solvation.continuum.solid_harmonic_response": solvation
            / "continuum"
            / "solid_harmonic_response.py",
            "solvation.continuum.harmonic_torch_primitives": solvation
            / "continuum"
            / "harmonic_torch_primitives.py",
            "solvation.continuum.matrix_free_ddpcm": solvation
            / "continuum"
            / "matrix_free_ddpcm.py",
            "solvation.continuum.real_harmonics": solvation
            / "continuum"
            / "real_harmonics.py",
            "solvation.continuum.torch_ddpcm": Path(__file__),
            "solvation.coupling.metrics": solvation / "coupling" / "metrics.py",
            "solvation.coupling.operator": solvation / "coupling" / "operator.py",
            "solvation.coupling.spaces": solvation / "coupling" / "spaces.py",
            "solvation.numerical_precision": solvation / "numerical_precision.py",
            "solvation.surfaces.lebedev": solvation / "surfaces" / "lebedev.py",
        }
    )


def _dense_resource_estimate(
    atom_count: int,
    lmax: int,
    n_lebedev: int,
    limit_bytes: int,
    derivative_order: int,
    scalar_bytes: int = 8,
    *,
    memory_policy: str = "retain",
) -> DenseResourceEstimate:
    basis = atom_count * (lmax + 1) ** 2
    matrix_bytes = scalar_bytes * basis * basis
    # Retained harmonic recurrences dominate the first reverse pass.  The
    # factor 12 is calibrated conservatively against measured float64 CPU and
    # CUDA energy+gradient peaks; it is deliberately separate from process
    # baseline memory and from a caller's full-Hessian row retention.
    retained_first_order_peak = (
        16 * matrix_bytes + 12 * scalar_bytes * atom_count * n_lebedev * (basis + 32)
    )
    if memory_policy == "retain":
        first_order_peak = retained_first_order_peak
        second_order_peak = 4 * first_order_peak
    elif memory_policy == "recompute-pair-chunks":
        # Checkpointed pair chunks keep only per-pair geometry scalars between
        # the passes; one bounded chunk of harmonic intermediates is live while
        # it is (re)computed.  A second reverse pass under create_graph retains
        # the recomputed graph, so its envelope follows the retained first-order
        # estimate.  Measured CUDA-FP32 lmax5/n194 peaks for 20-68 atoms
        # (2026-11-26): first order 129-346 MiB against these 264-770 MiB
        # envelopes; second order 0.26-2.76 GiB against 0.32-3.64 GiB.
        per_atom_basis = (lmax + 1) ** 2
        chunk_pairs = max(
            1,
            min(
                _RECOMPUTE_PAIR_CHUNK_ELEMENTS // (n_lebedev * per_atom_basis),
                atom_count * (atom_count - 1),
            ),
        )
        first_order_peak = (
            16 * matrix_bytes
            + 12 * scalar_bytes * atom_count * atom_count * n_lebedev
            + 12 * scalar_bytes * chunk_pairs * n_lebedev * (per_atom_basis + 32)
        )
        second_order_peak = 2 * retained_first_order_peak
    elif memory_policy == "adjoint":
        from .matrix_free_ddpcm import matrix_free_resource_bytes

        forward_peak, first_order_peak, second_order_peak = matrix_free_resource_bytes(
            atom_count, lmax, n_lebedev, derivative_order, scalar_bytes
        )
        selected = (forward_peak, first_order_peak, second_order_peak)[derivative_order]
        return DenseResourceEstimate(
            atom_count=atom_count,
            basis_dimension=basis,
            bytes_per_matrix=0,
            forward_peak_bytes=forward_peak,
            first_order_peak_bytes=first_order_peak,
            second_order_peak_bytes=second_order_peak,
            derivative_order=derivative_order,
            conservative_peak_bytes=selected,
            limit_bytes=limit_bytes,
        )
    else:
        raise ValueError(f"Unsupported TorchDDPCM memory policy {memory_policy!r}.")
    forward_peak = max(matrix_bytes * 8, (first_order_peak + 1) // 2)
    selected = (forward_peak, first_order_peak, second_order_peak)[derivative_order]
    return DenseResourceEstimate(
        atom_count=atom_count,
        basis_dimension=basis,
        bytes_per_matrix=matrix_bytes,
        forward_peak_bytes=forward_peak,
        first_order_peak_bytes=first_order_peak,
        second_order_peak_bytes=second_order_peak,
        derivative_order=derivative_order,
        conservative_peak_bytes=selected,
        limit_bytes=limit_bytes,
    )


@dataclass(frozen=True, slots=True)
class DenseResourceEstimate:
    atom_count: int
    basis_dimension: int
    bytes_per_matrix: int
    forward_peak_bytes: int
    first_order_peak_bytes: int
    second_order_peak_bytes: int
    derivative_order: int
    conservative_peak_bytes: int
    limit_bytes: int

    @property
    def within_limit(self) -> bool:
        return self.conservative_peak_bytes <= self.limit_bytes


@dataclass(frozen=True, slots=True)
class DDPCMTopologyCertificate:
    contract: str
    topology_sha256: str
    active_node_count: int
    buried_plateau_count: int
    transition_node_count: int
    minimum_switch_margin: float | None
    minimum_active_f_margin: float | None


@dataclass(frozen=True, slots=True)
class MatrixStabilityDiagnostics:
    matrix_name: str
    dimension: int
    numerical_rank: int
    condition_number: float
    reciprocal_condition: float
    minimum_reciprocal_condition: float
    rank_tolerance: float
    maximum_singular_value: float
    minimum_singular_value: float
    # ``full-spectrum-svd``: exact singular values.  ``guarded-lu-power-
    # estimate-v2``: power/inverse-iteration (LU-solve) estimates that cleared both
    # thresholds by the guard factor; the extreme singular values reported are
    # then estimates, and ``numerical_rank`` is the guarded full-rank decision.
    assessment: str = "full-spectrum-svd"


@dataclass(frozen=True, slots=True)
class TorchDDPCMState:
    """Graph-bearing internal state plus detached observability metadata."""

    energy: Any
    L: Any
    D: Any
    rhs: Any
    dielectric_rhs: Any
    solution: Any
    topology: DDPCMTopologyCertificate
    resource: DenseResourceEstimate
    l_stability: MatrixStabilityDiagnostics
    reps_stability: MatrixStabilityDiagnostics
    reps_relative_residual: float
    l_relative_residual: float
    solve_residual_limit: float
    assessment_gate_failures: tuple[str, ...]
    fp32_partition: FP32PartitionDiagnostics | None = None


class TorchDDPCM(ContinuumEnergyFunctional):
    """Dense differentiable ddPCM for the frozen MACE-POLAR point source.

    Defaults: FP32, lmax=5, Lebedev 194. Explicit FP64 callers retain their
    original numerical contract. Residual and topology checks use resolved,
    dtype-aware engineering tolerances and remain fail-closed.
    """

    __slots__ = (
        "_cached_tensors",
        "_configuration_sha256",
        "_dielectric",
        "_eta",
        "_grid_directions",
        "_grid_sha256",
        "_grid_tensors",
        "_grid_weights",
        "_lmax",
        "_max_dense_bytes",
        "_memory_policy",
        "_mf_warm_cache",
        "_n_lebedev",
        "_numerical_policy",
        "_operator_assembly",
        "_provenance_sha256",
        "_radii_angstrom",
        "_solve_residual_tolerance",
        "_stability_check",
        "_symbols",
        "_topology_ambiguity",
        "_topology_margin",
    )

    provider_id = TORCH_DDPCM_PROVIDER_ID
    capability_admitted = False

    def __init__(
        self,
        symbols: Sequence[str],
        radii_angstrom: object,
        *,
        dielectric: float,
        lmax: int = 5,
        n_lebedev: int = 194,
        eta: float = 0.1,
        device: object = "cpu",
        dtype: object = None,
        max_dense_bytes: int = 1_000_000_000,
        solve_residual_tolerance: float | None = None,
        topology_margin: float | None = None,
        operator_assembly: str = "device-default",
        stability_check: str = "full-spectrum-svd",
        memory_policy: str = "retain",
        topology_ambiguity: str = "reject",
        warm_start: bool = False,
    ) -> None:
        torch = __import__("torch")
        if not isinstance(warm_start, bool):
            raise TypeError("warm_start must be a bool.")
        if warm_start and operator_assembly != "matrix-free":
            raise ValueError("warm_start requires operator_assembly='matrix-free'.")
        dtype = torch.float32 if dtype is None else dtype
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("TorchDDPCM supports only torch.float32 and torch.float64.")
        if operator_assembly not in _OPERATOR_ASSEMBLY_POLICIES:
            raise ValueError(
                "operator_assembly must be one of "
                f"{sorted(_OPERATOR_ASSEMBLY_POLICIES)}."
            )
        if stability_check not in _STABILITY_CHECK_POLICIES:
            raise ValueError(
                f"stability_check must be one of {sorted(_STABILITY_CHECK_POLICIES)}."
            )
        if memory_policy not in _MEMORY_POLICIES:
            raise ValueError(
                f"memory_policy must be one of {sorted(_MEMORY_POLICIES)}."
            )
        if operator_assembly == "matrix-free":
            if memory_policy == "recompute-pair-chunks":
                raise ValueError(
                    "memory_policy='recompute-pair-chunks' is incompatible with "
                    "operator_assembly='matrix-free'; use memory_policy='adjoint' or 'retain'."
                )
            if stability_check != "residual-certified":
                raise ValueError(
                    "operator_assembly='matrix-free' requires stability_check='residual-certified'."
                )
        else:
            if stability_check == "residual-certified":
                raise ValueError(
                    "stability_check='residual-certified' requires "
                    "operator_assembly='matrix-free'."
                )
            if memory_policy == "adjoint":
                raise ValueError(
                    "memory_policy='adjoint' requires operator_assembly='matrix-free'."
                )
            if dtype is not torch.float32 and (
                operator_assembly != "device-default"
                or stability_check != "full-spectrum-svd"
                or memory_policy != "retain"
                or topology_ambiguity != "reject"
            ):
                # The batched kernel carries the float32 partition normalizer, and
                # the historical float64 paths keep their exact reference contract.
                raise ValueError(
                    "Non-default TorchDDPCM execution policies require torch.float32."
                )
            if memory_policy != "retain" and operator_assembly != "batched-fp32":
                raise ValueError(
                    "memory_policy='recompute-pair-chunks' requires "
                    "operator_assembly='batched-fp32'."
                )
        requested_device = torch.device(device)
        if requested_device.type not in {"cpu", "cuda"}:
            raise ValueError("TorchDDPCM device must be CPU or CUDA.")
        if requested_device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA was requested for TorchDDPCM but is unavailable."
                )
            index = (
                torch.cuda.current_device()
                if requested_device.index is None
                else requested_device.index
            )
            if index < 0 or index >= torch.cuda.device_count():
                raise RuntimeError(
                    f"requested CUDA device cuda:{index} is unavailable."
                )
            requested_device = torch.device("cuda", index)

        symbol_tuple = tuple(str(symbol) for symbol in symbols)
        if not symbol_tuple or any(
            symbol not in atomic_numbers for symbol in symbol_tuple
        ):
            raise ValueError("symbols must contain recognized element symbols.")
        radii = np.asarray(radii_angstrom, dtype=np.float64)
        if (
            radii.shape != (len(symbol_tuple),)
            or not np.all(np.isfinite(radii))
            or np.any(radii <= 0.0)
        ):
            raise ValueError("radii_angstrom must be finite and positive per atom.")
        dielectric_value = float(dielectric)
        eta_value = float(eta)
        if (
            isinstance(max_dense_bytes, bool)
            or not isinstance(max_dense_bytes, int)
            or max_dense_bytes <= 0
        ):
            raise ValueError("max_dense_bytes must be a positive integer.")
        residual_tolerance = (
            default_solve_residual_tolerance(dtype)
            if solve_residual_tolerance is None
            else float(solve_residual_tolerance)
        )
        margin = (
            default_topology_margin(dtype)
            if topology_margin is None
            else float(topology_margin)
        )
        validate_ddpcm_controls(
            lmax=lmax, eta=eta_value, dielectric=dielectric_value,
            solve_tol=residual_tolerance, topology_margin=margin,
            topology_ambiguity=topology_ambiguity, dtype=dtype,
        )

        preflight = _dense_resource_estimate(
            len(symbol_tuple),
            lmax,
            n_lebedev,
            max_dense_bytes,
            1,
            torch.finfo(dtype).bits // 8,
            memory_policy=(
                "adjoint" if operator_assembly == "matrix-free" else memory_policy
            ),
        )
        if not preflight.within_limit:
            raise MemoryError(
                "TorchDDPCM dense preflight rejected allocation: estimated "
                f"{preflight.conservative_peak_bytes} bytes exceeds limit "
                f"{preflight.limit_bytes} bytes (B={preflight.basis_dimension})."
            )
        grid = ordered_lebedev_grid(n_lebedev)
        radii = _immutable_float64(radii, (len(symbol_tuple),))
        directions = _immutable_float64(grid.directions, (n_lebedev, 3))
        weights = _immutable_float64(grid.weights, (n_lebedev,))
        dtype_name = str(dtype)
        dtype_epsilon = torch.finfo(dtype).eps
        policy = {
            "policy_id": "torch-ddpcm-dense-numerical-policy-v2",
            "backend": "dense-direct-two-solve",
            "dtype": dtype_name,
            "device": str(requested_device),
            "max_dense_bytes": max_dense_bytes,
            "solve_residual_tolerance": residual_tolerance,
            "solve_residual_metric": "l2(Ax-b)/max(l2(b),1)",
            "topology_margin": margin,
            "matrix_peak_factor": 16,
            "condition_estimator": "torch.linalg.svdvals-on-requested-device-detached",
            "minimum_reciprocal_condition": math.sqrt(dtype_epsilon),
            "rank_tolerance": (
                "dimension*float64-epsilon*maximum-singular-value"
                if dtype is torch.float64
                else "dimension*float32-epsilon*maximum-singular-value"
            ),
            "conditioning_claim": "numerical-stability-guard-not-Hessian-error-bound",
            "fallback": "forbidden",
        }
        if dtype is torch.float32:
            policy.update(
                {
                    "autocast": "forbidden",
                    "tf32": "forbidden",
                    "partition_policy": FP32_PARTITION_POLICY,
                }
            )
        # Non-default execution policies enter the numerical identity.  The
        # historical defaults add no keys, so their policy payload is unchanged.
        if operator_assembly != "device-default":
            policy["operator_assembly"] = operator_assembly
        if operator_assembly == "matrix-free":
            policy["backend"] = "matrix-free-adjoint"
            policy["condition_estimator"] = "block-jacobi-krylov-residual-certified-v1"
        elif stability_check != "full-spectrum-svd":
            policy["condition_estimator"] = (
                "guarded-lu-power-estimate-v2:detached-lu-solves+"
                f"{_STABILITY_ESTIMATE_ITERATIONS}-power-iterations-on-ATA-and-BBT;"
                "exact-svdvals-decides-inside-guard"
            )
            policy["condition_estimate_guard_factor"] = _STABILITY_ESTIMATE_GUARD
            policy["condition_estimate_iterations"] = _STABILITY_ESTIMATE_ITERATIONS
        if memory_policy != "retain":
            policy["reverse_memory_policy"] = memory_policy
        if topology_ambiguity != "reject":
            policy["fp32_branch_ambiguity"] = (
                "warn-v1:multi-interior-near-f1-evaluated-on-fp32-branch-and-recorded"
            )
        object.__setattr__(self, "_symbols", symbol_tuple)
        object.__setattr__(self, "_radii_angstrom", radii)
        object.__setattr__(self, "_dielectric", dielectric_value)
        object.__setattr__(self, "_lmax", lmax)
        object.__setattr__(self, "_n_lebedev", n_lebedev)
        object.__setattr__(self, "_eta", eta_value)
        object.__setattr__(self, "_max_dense_bytes", max_dense_bytes)
        object.__setattr__(self, "_solve_residual_tolerance", residual_tolerance)
        object.__setattr__(self, "_topology_margin", margin)
        object.__setattr__(self, "_operator_assembly", operator_assembly)
        object.__setattr__(self, "_stability_check", stability_check)
        object.__setattr__(self, "_memory_policy", memory_policy)
        object.__setattr__(self, "_topology_ambiguity", topology_ambiguity)
        object.__setattr__(self, "_grid_directions", directions)
        object.__setattr__(self, "_grid_weights", weights)
        object.__setattr__(self, "_grid_sha256", grid.sha256)
        grid_tensors = None
        if operator_assembly in ("batched-fp32", "matrix-free"):
            # Geometry-independent constants of the batched/matrix-free paths,
            # built once on the configured device: Lebedev directions, weights
            # and the real harmonic design Y of the target grid.
            grid_np_dtype = np.float32 if dtype is torch.float32 else np.float64
            grid_directions = torch.tensor(
                np.array(directions, dtype=grid_np_dtype),
                dtype=dtype,
                device=requested_device,
            )
            grid_tensors = (
                grid_directions,
                torch.tensor(
                    np.array(weights, dtype=grid_np_dtype),
                    dtype=dtype,
                    device=requested_device,
                ),
                real_spherical_harmonics(grid_directions, lmax),
            )
        object.__setattr__(self, "_grid_tensors", grid_tensors)
        # Krylov warm start reuses the previous geometry's solution as the
        # initial guess: same certified residual, but results then depend on
        # the evaluation history at the solver tolerance.  Opt-in only (it
        # enters the numerical policy and configuration hash); registered
        # profiles solve from zero so one input always gives one result.
        warm_cache = None
        if warm_start:
            from .matrix_free_ddpcm import DDPCMWarmStartCache

            warm_cache = DDPCMWarmStartCache()
        object.__setattr__(self, "_mf_warm_cache", warm_cache)
        # Cache geometry-independent operator constants on the configured device.
        np_dtype = np.float32 if dtype is torch.float32 else np.float64
        radii_bohr_t = torch.tensor(
            np.array(radii / Bohr, dtype=np_dtype, copy=True),
            dtype=dtype,
            device=requested_device,
        )
        ell_np = np.concatenate(
            [np.full(2 * l + 1, l, dtype=np_dtype) for l in range(lmax + 1)]
        )
        ell_t = torch.tensor(ell_np, dtype=dtype, device=requested_device)
        single_scale_t = (4.0 * math.pi) / (2.0 * ell_t + 1.0)
        double_scale_t = ell_t * single_scale_t
        owner_t = torch.eye(
            len(symbol_tuple), dtype=torch.bool, device=requested_device
        )
        object.__setattr__(
            self,
            "_cached_tensors",
            (radii_bohr_t, ell_t, single_scale_t, double_scale_t, owner_t),
        )
        if warm_start:
            policy["krylov_initial_guess"] = "two-step-trajectory-warm-start"
        object.__setattr__(self, "_numerical_policy", MappingProxyType(policy))
        configuration_sha256 = _sha(self._current_configuration_payload())
        object.__setattr__(self, "_configuration_sha256", configuration_sha256)
        object.__setattr__(
            self,
            "_provenance_sha256",
            _sha(
                {
                    "configuration_sha256": configuration_sha256,
                    "source": TORCH_DDPCM_PROVENANCE,
                }
            ),
        )
        super().__init__(
            source_space=MACE_POLAR_RADIAL_GTO_SOURCE_SPACE,
            field_space=MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE,
            pairing=MACE_POLAR_RADIAL_GTO_PAIRING,
            dtype=dtype,
            device=requested_device,
            expected_atomic_numbers=tuple(atomic_numbers[s] for s in symbol_tuple),
        )

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    @property
    def radii_angstrom(self) -> np.ndarray:
        return self._radii_angstrom

    def _current_configuration_payload(self) -> dict[str, object]:
        return {
            "provider_id": self.provider_id,
            "provenance": TORCH_DDPCM_PROVENANCE,
            "symbols": self._symbols,
            "radii_angstrom": self._radii_angstrom.tolist(),
            "dielectric": self._dielectric,
            "lmax": self._lmax,
            "n_lebedev": self._n_lebedev,
            "eta": self._eta,
            "grid_sha256": self._grid_sha256,
            "source_layout": {
                "learned": _LEARNED_SOURCE_INDICES,
                "zero": _UNUSED_SOURCE_INDICES,
            },
            "numerical_policy": dict(self._numerical_policy),
            "runtime_versions": dict(_runtime_versions()),
            "source_files_sha256": dict(_implementation_files_sha256()),
        }

    def configuration_sha256(self) -> str:
        if _sha(self._current_configuration_payload()) != self._configuration_sha256:
            raise RuntimeError("TorchDDPCM implementation configuration changed.")
        return self._configuration_sha256

    @property
    def provenance_sha256(self) -> str:
        self.configuration_sha256()
        return self._provenance_sha256

    @property
    def numerical_policy(self):
        return self._numerical_policy

    @property
    def device(self):
        return self._torch_device

    @property
    def dtype(self):
        return self._torch_dtype

    @property
    def lmax(self) -> int:
        return self._lmax

    @property
    def n_lebedev(self) -> int:
        return self._n_lebedev

    @property
    def dielectric(self) -> float:
        return self._dielectric

    def estimate_resources(
        self,
        atom_count: int | None = None,
        *,
        derivative_order: int = 1,
        limit_bytes: int | None = None,
    ) -> DenseResourceEstimate:
        count = len(self._symbols) if atom_count is None else atom_count
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("atom_count must be a positive integer.")
        if (
            isinstance(derivative_order, bool)
            or not isinstance(derivative_order, int)
            or derivative_order not in (0, 1, 2)
        ):
            raise ValueError("derivative_order must be exactly 0, 1, or 2.")
        limit = self._max_dense_bytes if limit_bytes is None else limit_bytes
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit_bytes must be a positive integer.")
        return _dense_resource_estimate(
            count,
            self._lmax,
            self._n_lebedev,
            limit,
            derivative_order,
            __import__("torch").finfo(self._torch_dtype).bits // 8,
            memory_policy=(
                "adjoint"
                if self._operator_assembly == "matrix-free"
                else self._memory_policy
            ),
        )

    @property
    def execution_policies(self) -> dict[str, str]:
        """Return the assembly, stability, reverse-memory and topology policies."""

        return {
            "operator_assembly": self._operator_assembly,
            "stability_check": self._stability_check,
            "memory_policy": self._memory_policy,
            "topology_ambiguity": self._topology_ambiguity,
        }

    def preflight_resources(
        self,
        *,
        derivative_order: int,
        atom_count: int | None = None,
        limit_bytes: int | None = None,
    ) -> DenseResourceEstimate:
        estimate = self.estimate_resources(
            atom_count,
            derivative_order=derivative_order,
            limit_bytes=limit_bytes,
        )
        if not estimate.within_limit:
            raise MemoryError(
                "TorchDDPCM dense preflight rejected derivative order "
                f"{derivative_order}: estimated {estimate.conservative_peak_bytes} "
                f"bytes exceeds limit {estimate.limit_bytes} bytes "
                f"(B={estimate.basis_dimension})."
            )
        return estimate

    def _constant(self, reference: Any, values: object):
        torch = __import__("torch")
        numpy_dtype = np.float32 if reference.dtype is torch.float32 else np.float64
        return torch.tensor(
            np.array(values, dtype=numpy_dtype, copy=True),
            dtype=reference.dtype,
            device=reference.device,
        )

    def _switch(self, distance_ratio: Any):
        """Evaluate the historical switch used by the unchanged FP64 path."""

        torch = __import__("torch")
        shifted = distance_ratio - 0.5 * self._eta
        a = 1.0 - shifted
        z = a / self._eta
        polynomial = z**3 * (z * (6.0 * z - 15.0) + 10.0)
        return torch.where(
            a <= 0.0,
            torch.zeros_like(a),
            torch.where(a >= self._eta, torch.ones_like(a), polynomial),
        )

    def _geometry_with_ratios(self, positions: Any):
        torch = __import__("torch")
        if self._grid_tensors is not None:
            directions, weights, _ = self._grid_tensors
        else:
            directions = self._constant(positions, self._grid_directions)
            weights = self._constant(positions, self._grid_weights)
        radii_bohr, _, _, _, owner_2d = self._cached_tensors
        centres_bohr = positions / Bohr
        # Optional leading batch axis: (B, N, 3) geometries of this molecule.
        nodes = centres_bohr[..., :, None, :] + radii_bohr[:, None, None] * directions
        pair_delta = nodes[..., :, :, None, :] - centres_bohr[..., None, None, :, :]
        pair_distance = torch.linalg.vector_norm(pair_delta, dim=-1)
        owner_mask = owner_2d[:, None, :]
        safe_distance = torch.where(
            owner_mask, torch.ones_like(pair_distance), pair_distance
        )
        # Single masked reduction (avoids indexing/allocating a compacted nonself vector).
        nonself_min_ok = (
            torch.where(
                owner_mask,
                torch.full_like(pair_distance, 1.0),
                pair_distance,
            )
            <= 1.0e-13
        ).any()
        if bool(nonself_min_ok.detach().cpu()):
            raise RuntimeError(
                "a ddPCM grid node coincides with a distinct sphere centre."
            )
        ratios = torch.where(
            owner_mask,
            torch.ones_like(pair_distance),
            safe_distance / radii_bohr[None, None, :],
        )
        if positions.dtype is torch.float32:
            chi, fi, ui = stable_fp32_partition(ratios, owner_mask, eta=self._eta)
        else:
            chi = torch.where(
                owner_mask, torch.zeros_like(ratios), self._switch(ratios)
            )
            fi = torch.sum(chi, dim=-1)
            ui = torch.clamp(1.0 - fi, min=0.0)
        return (
            (
                directions,
                weights,
                radii_bohr,
                centres_bohr,
                nodes,
                pair_delta,
                pair_distance,
                chi,
                fi,
                ui,
            ),
            ratios,
            owner_mask,
        )

    def _geometry(self, positions: Any):
        return self._geometry_with_ratios(positions)[0]

    def _assess_topology(
        self, ratios: Any, chi: Any, fi: Any, ui: Any
    ) -> tuple[DDPCMTopologyCertificate, tuple[str, ...]]:
        torch = __import__("torch")
        count = len(self._symbols)
        nonself = ~torch.eye(count, dtype=torch.bool, device=fi.device)[:, None, :]
        relevant_ratios = ratios[nonself.expand_as(ratios)]
        lower = 1.0 - 0.5 * self._eta
        upper = 1.0 + 0.5 * self._eta
        switch_margin = torch.minimum(
            torch.abs(relevant_ratios - lower), torch.abs(relevant_ratios - upper)
        )
        transition = (chi > 0.0) & (chi < 1.0) & nonself
        transition_per_node = torch.any(transition, dim=-1)
        plateau_buried = (fi == 1.0) & ~transition_per_node
        active_f_margin_values = torch.abs(fi[transition_per_node] - 1.0)
        minimum_active = (
            float(active_f_margin_values.min().detach().cpu())
            if active_f_margin_values.numel()
            else None
        )
        minimum_switch = (
            float(switch_margin.min().detach().cpu()) if switch_margin.numel() else None
        )
        ambiguous_f = transition_per_node & (
            torch.abs(fi - 1.0) <= self._topology_margin
        )
        branch_margin_failed = (
            minimum_switch is not None and minimum_switch <= self._topology_margin
        ) or bool(ambiguous_f.any().detach().cpu())
        support = torch.where(
            chi == 0.0,
            torch.zeros_like(chi, dtype=torch.int8),
            torch.where(
                chi == 1.0,
                torch.full_like(chi, 2, dtype=torch.int8),
                torch.ones_like(chi, dtype=torch.int8),
            ),
        )
        topology_digest = hashlib.sha256(b"ddx-v0.8.0-discrete-topology-v1")
        for metadata in (support, ui > 0.0, fi > 1.0):
            array = np.ascontiguousarray(metadata.detach().cpu().numpy())
            topology_digest.update(str(array.shape).encode())
            topology_digest.update(b"\0")
            topology_digest.update(array.tobytes(order="C"))
        certificate = DDPCMTopologyCertificate(
            contract="ddx-v0.8.0-fixed-branch-margin-v1",
            topology_sha256=topology_digest.hexdigest(),
            active_node_count=int((ui > 0.0).sum().detach().cpu()),
            buried_plateau_count=int(plateau_buried.sum().detach().cpu()),
            transition_node_count=int(transition_per_node.sum().detach().cpu()),
            minimum_switch_margin=minimum_switch,
            minimum_active_f_margin=minimum_active,
        )
        failures = ("topology_branch_margin",) if branch_margin_failed else ()
        return certificate, failures

    def _certify_topology(
        self, ratios: Any, chi: Any, fi: Any, ui: Any
    ) -> DDPCMTopologyCertificate:
        torch = __import__("torch")
        if fi.dtype is torch.float32:
            owner = torch.eye(len(self._symbols), dtype=torch.bool, device=fi.device)[
                :, None, :
            ]
            partition = assess_fp32_partition(
                ratios,
                owner,
                chi,
                fi,
                ui,
                eta=self._eta,
                margin=self._topology_margin,
            )
            certificate = DDPCMTopologyCertificate(
                contract=partition.contract,
                topology_sha256=partition.support_sha256,
                active_node_count=partition.active_node_count,
                buried_plateau_count=partition.buried_plateau_node_count,
                transition_node_count=partition.transition_node_count,
                minimum_switch_margin=partition.minimum_switch_margin,
                minimum_active_f_margin=partition.minimum_active_f_margin,
            )
            failures = partition.hard_failures
        else:
            certificate, failures = TorchDDPCM._assess_topology(
                self, ratios, chi, fi, ui
            )
        if failures:
            raise RuntimeError(
                "ddPCM topology is within the certified branch-change margin."
            )
        return certificate

    def _point_source(
        self,
        nodes: Any,
        centres_bohr: Any,
        radii_bohr: Any,
        source: Any,
        *,
        pair_delta: Any = None,
        pair_distance: Any = None,
    ):
        torch = __import__("torch")
        # Optional leading batch axis on nodes/centres/source (same ops unbatched).
        delta = (
            nodes[..., :, :, None, :] - centres_bohr[..., None, None, :, :]
            if pair_delta is None
            else pair_delta
        )
        distance = (
            torch.linalg.vector_norm(delta, dim=-1)
            if pair_distance is None
            else pair_distance
        )
        if pair_distance is None:
            if bool((distance <= 1.0e-13).any().detach().cpu()):
                raise RuntimeError("a point source coincides with a ddPCM surface node.")
        charges = source[..., 0]
        dipoles_bohr = (
            torch.stack((source[..., 4], source[..., 2], source[..., 3]), dim=-1) / Bohr
        )
        if distance.dtype is torch.float64:
            phi = torch.sum(
                charges[..., None, None, :] / distance
                + torch.sum(delta * dipoles_bohr[..., None, None, :, :], dim=-1)
                / (distance ** 3),
                dim=-1,
            )
        else:
            inv_dist = 1.0 / distance
            inv_dist3 = inv_dist * inv_dist * inv_dist
            phi = torch.sum(
                charges[..., None, None, :] * inv_dist
                + torch.sum(delta * dipoles_bohr[..., None, None, :, :], dim=-1)
                * inv_dist3,
                dim=-1,
            )

        basis = (self._lmax + 1) ** 2
        batch_shape = tuple(source.shape[:-2])
        psi = source.new_zeros((*batch_shape, len(self._symbols), basis))
        psi[..., 0] = math.sqrt(4.0 * math.pi) * source[..., 0]
        dipole_normalizer = Bohr * math.sqrt(4.0 * math.pi / 3.0)
        multipoles_l1 = source[..., (2, 3, 4)] / dipole_normalizer
        psi[..., 1:4] = (4.0 * math.pi / 3.0) * multipoles_l1 / radii_bohr[:, None]
        return phi, psi.reshape(*batch_shape, -1)

    def _operators(self, positions: Any, geometry: tuple[Any, ...]):
        torch = __import__("torch")
        if self._operator_assembly == "batched-fp32" or (
            positions.device.type == "cuda" and positions.dtype is torch.float32
        ):
            return self._operators_batched(positions, geometry)
        return self._operators_reference(positions, geometry)

    def _pair_chunk_blocks(
        self,
        design: Any,
        weights: Any,
        single_scale: Any,
        double_scale: Any,
        distance: Any,
        delta: Any,
        source_radius: Any,
        overlap: Any,
        target_weight: Any,
    ):
        """Return the ``L`` and ``D`` blocks of one bounded chunk of atom pairs.

        Uses pure-real orthonormal solid harmonics directly on ``delta / R_j``:
        ``R_lm = (r/R_j)^l Y_lm`` and ``I_lm = (r/R_j)^{-(l+1)} Y_lm``,
        eliminating complex tensors and transcendental ``pow`` calls while
        evaluating the exact ddX 0.8.0 operator algebra.
        """
        vectors = delta / source_radius[:, :, None]
        ratio = distance / source_radius
        regular, irregular = regular_and_irregular_solid_harmonics(
            vectors, self._lmax, distance_ratio=ratio
        )
        l_potential = -regular * (
            overlap[:, :, None] * single_scale[None, None, :]
        )
        l_block = design.T @ (weights[None, :, None] * l_potential)
        d_block = design.T @ (
            (target_weight[:, :, None] * double_scale[None, None, :]) * irregular
        )
        return l_block, d_block

    def _pair_chunk_l_only(
        self,
        design: Any,
        weights: Any,
        single_scale: Any,
        delta: Any,
        source_radius: Any,
        overlap: Any,
    ):
        """Return ``L`` blocks only (for overlapping pairs on a buried target)."""
        vectors = delta / source_radius[:, :, None]
        regular = regular_solid_harmonics(vectors, self._lmax)
        l_potential = -regular * (overlap[:, :, None] * single_scale[None, None, :])
        return design.T @ (weights[None, :, None] * l_potential)

    def _pair_chunk_d_only(
        self,
        design: Any,
        double_scale: Any,
        distance: Any,
        delta: Any,
        source_radius: Any,
        target_weight: Any,
    ):
        """Return ``D`` blocks only (for non-overlapping pairs where ``L_ij = 0``)."""
        vectors = delta / source_radius[:, :, None]
        ratio = distance / source_radius
        irregular = irregular_solid_harmonics(
            vectors, self._lmax, distance_ratio=ratio
        )
        return design.T @ (
            (target_weight[:, :, None] * double_scale[None, None, :]) * irregular
        )

    def _operators_batched(
        self, positions: Any, geometry: tuple[Any, ...], *, ratios: Any = None
    ):
        """Assemble the same dense operators in bounded batches of atom pairs.

        Skips identically-zero off-diagonal ``L_ij`` blocks whenever sphere ``i``
        does not overlap the ``(1 + eta/2) R_j`` support of sphere ``j`` (exact
        zero in value and all derivatives), and skips ``D_ij`` blocks for fully
        buried spheres where ``ui == 0`` everywhere.
        """
        torch = __import__("torch")
        (
            directions,
            weights,
            radii,
            centres,
            _,
            pair_delta,
            pair_distance,
            chi,
            fi,
            ui,
        ) = geometry
        atom_count = len(self._symbols)
        basis = (self._lmax + 1) ** 2
        design = (
            self._grid_tensors[2]
            if self._grid_tensors is not None
            else real_spherical_harmonics(directions, self._lmax)
        )
        _, _, single_scale, double_scale, owner = self._cached_tensors
        if ratios is None:
            ratios = torch.where(
                owner[:, None, :],
                torch.ones_like(pair_distance),
                pair_distance / radii[None, None, :],
            )
        normalizer = fp32_partition_normalizer(
            ratios, owner[:, None, :], fi, eta=self._eta
        )
        # An optional leading batch axis (B geometries of this molecule) is
        # folded into the target axis: row b*N+i is target atom i of member b,
        # whose sources are the N atoms of member b.  Unbatched, every reshape
        # below is a view and the pair schedule is unchanged.
        batch_shape = tuple(positions.shape[:-2])
        rows = math.prod(batch_shape) * atom_count
        pair_distance = pair_distance.reshape(rows, *pair_distance.shape[-2:])
        pair_delta = pair_delta.reshape(rows, *pair_delta.shape[-3:])
        chi = chi.reshape(rows, *chi.shape[-2:])
        normalizer = normalizer.reshape(rows, -1)
        ui_flat = ui.reshape(rows, -1)
        L = positions.new_zeros((rows, atom_count, basis, basis))
        D = positions.new_zeros((rows, atom_count, basis, basis))
        ids = torch.arange(rows, device=positions.device)
        L[ids, ids % atom_count] = torch.diag(single_scale)
        target_weight = weights[None, :] * ui_flat
        self_potential = -0.5 * design * single_scale[None, :]
        D[ids, ids % atom_count] = design.T @ (
            target_weight[:, :, None] * self_potential
        )

        # Exact geometric pruning on detached centres/exposure:
        # Outside |r_i - r_j| >= R_i + (1 + eta/2) R_j every grid node on sphere i
        # satisfies r_ij / R_j >= 1 + eta/2 so chi_ij == 0 and all derivatives vanish.
        # Add a tiny 1e-4 Bohr margin so FP32 boundary rounding never drops an active pair.
        with torch.no_grad():
            centres_detached = centres.detach()
            center_dist = torch.cdist(centres_detached, centres_detached)
            overlap_cutoff = (
                radii[:, None] + (1.0 + 0.5 * self._eta) * radii[None, :] + 1.0e-4
            )
            nonself_mask = (~owner).expand_as(center_dist)
            overlap_mask = ((center_dist < overlap_cutoff) & nonself_mask).reshape(
                rows, atom_count
            )
            exposed_mask = (ui_flat.detach() > 0.0).any(dim=-1)[:, None] & nonself_mask.reshape(
                rows, atom_count
            )
            both_idx = (overlap_mask & exposed_mask).nonzero(as_tuple=False)
            l_only_idx = (overlap_mask & ~exposed_mask).nonzero(as_tuple=False)
            d_only_idx = (~overlap_mask & exposed_mask).nonzero(as_tuple=False)

        if self._memory_policy == "recompute-pair-chunks":
            # Checkpointed chunks are transient in both passes, so fewer,
            # larger launches are bounded by one chunk rather than by N^2.
            chunk_size = max(
                1, _RECOMPUTE_PAIR_CHUNK_ELEMENTS // (self._n_lebedev * basis)
            )
        else:
            chunk_size = min(
                _CUDA_PAIR_CHUNK_SIZE,
                max(1, 1_048_576 // (self._n_lebedev * basis)),
            )
        recompute = self._memory_policy == "recompute-pair-chunks"
        if recompute:
            from torch.utils.checkpoint import checkpoint

        def _run_chunk(fn, *inputs):
            if recompute:
                return checkpoint(
                    fn,
                    *inputs,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            return fn(*inputs)

        # 1. Overlapping + exposed pairs: need both L_ij and D_ij
        both_count = int(both_idx.shape[0])
        if both_count:
            both_t, both_s = both_idx[:, 0], both_idx[:, 1]
            for first in range(0, both_count, chunk_size):
                target = both_t[first : first + chunk_size]
                source_index = both_s[first : first + chunk_size]
                l_block, d_block = _run_chunk(
                    self._pair_chunk_blocks,
                    design,
                    weights,
                    single_scale,
                    double_scale,
                    pair_distance[target, :, source_index],
                    pair_delta[target, :, source_index, :],
                    radii[source_index, None],
                    chi[target, :, source_index] / normalizer[target],
                    target_weight[target],
                )
                L[target, source_index] = l_block
                D[target, source_index] = d_block

        # 2. Overlapping + buried pairs: need L_ij only (D_ij == 0 identically)
        l_only_count = int(l_only_idx.shape[0])
        if l_only_count:
            l_t, l_s = l_only_idx[:, 0], l_only_idx[:, 1]
            for first in range(0, l_only_count, chunk_size):
                target = l_t[first : first + chunk_size]
                source_index = l_s[first : first + chunk_size]
                L[target, source_index] = _run_chunk(
                    self._pair_chunk_l_only,
                    design,
                    weights,
                    single_scale,
                    pair_delta[target, :, source_index, :],
                    radii[source_index, None],
                    chi[target, :, source_index] / normalizer[target],
                )

        # 3. Non-overlapping + exposed pairs: need D_ij only (L_ij == 0 identically)
        d_only_count = int(d_only_idx.shape[0])
        if d_only_count:
            d_t, d_s = d_only_idx[:, 0], d_only_idx[:, 1]
            for first in range(0, d_only_count, chunk_size):
                target = d_t[first : first + chunk_size]
                source_index = d_s[first : first + chunk_size]
                D[target, source_index] = _run_chunk(
                    self._pair_chunk_d_only,
                    design,
                    double_scale,
                    pair_distance[target, :, source_index],
                    pair_delta[target, :, source_index, :],
                    radii[source_index, None],
                    target_weight[target],
                )

        dimension = atom_count * basis
        blocks = (*batch_shape, atom_count, atom_count, basis, basis)
        return (
            L.reshape(blocks).transpose(-3, -2).reshape(*batch_shape, dimension, -1),
            D.reshape(blocks).transpose(-3, -2).reshape(*batch_shape, dimension, -1),
            design,
            ui,
        )

    def _operators_reference(self, positions: Any, geometry: tuple[Any, ...]):
        """Historical CPU/FP64 pair-loop implementation, unchanged."""
        torch = __import__("torch")
        (
            directions,
            weights,
            radii,
            centres,
            nodes,
            pair_delta,
            pair_distance,
            chi,
            fi,
            ui,
        ) = geometry
        atom_count = len(self._symbols)
        design = _torch_real_harmonic_design(directions, lmax=self._lmax)
        ell = self._constant(
            positions,
            np.concatenate(
                [np.full(2 * l + 1, l, dtype=np.float64) for l in range(self._lmax + 1)]
            ),
        )
        single_scale = 4.0 * math.pi / (2.0 * ell + 1.0)
        diagonal_l = torch.diag(single_scale)
        fp32_normalizer = None
        if positions.dtype is torch.float32:
            owner_mask = torch.eye(
                atom_count, dtype=torch.bool, device=positions.device
            )[:, None, :]
            ratios = torch.where(
                owner_mask,
                torch.ones_like(pair_distance),
                pair_distance / radii[None, None, :],
            )
            fp32_normalizer = fp32_partition_normalizer(
                ratios, owner_mask, fi, eta=self._eta
            )
        l_rows = []
        d_rows = []
        for target in range(atom_count):
            l_blocks = []
            d_blocks = []
            target_weight = weights * ui[target]
            for source_index in range(atom_count):
                if target == source_index:
                    l_blocks.append(diagonal_l)
                    self_potential = -0.5 * design * single_scale[None, :]
                    d_blocks.append(
                        design.T @ (target_weight[:, None] * self_potential)
                    )
                    continue
                distance = pair_distance[target, :, source_index]
                unit = pair_delta[target, :, source_index, :] / distance[:, None]
                source_design = _torch_real_harmonic_design(unit, lmax=self._lmax)
                ratio = distance / radii[source_index]
                if positions.dtype is torch.float32:
                    # For the proven lower branch, the ddX normalizer is the
                    # exact constant one even if rounded f itself equals one.
                    # On the buried branch it remains f, as in ddX.
                    normalizer = fp32_normalizer[target]
                else:
                    normalizer = torch.clamp(fi[target], min=1.0)
                overlap = chi[target, :, source_index] / normalizer
                l_potential = -source_design * (
                    overlap[:, None]
                    * ratio[:, None] ** ell[None, :]
                    * single_scale[None, :]
                )
                l_blocks.append(design.T @ (weights[:, None] * l_potential))
                d_scale = (
                    4.0
                    * math.pi
                    * ell
                    / (2.0 * ell + 1.0)
                    * ratio[:, None] ** (-(ell[None, :] + 1.0))
                )
                d_blocks.append(
                    design.T @ (target_weight[:, None] * source_design * d_scale)
                )
            l_rows.append(torch.cat(l_blocks, dim=1))
            d_rows.append(torch.cat(d_blocks, dim=1))
        return torch.cat(l_rows, dim=0), torch.cat(d_rows, dim=0), design, ui

    @staticmethod
    def _relative_residual(matrix: Any, solution: Any, rhs: Any) -> float:
        torch = __import__("torch")
        residual = torch.linalg.vector_norm(matrix @ solution - rhs)
        scale = torch.maximum(torch.linalg.vector_norm(rhs), rhs.new_tensor(1.0))
        return float((residual / scale).detach().cpu())

    @staticmethod
    def _assess_matrix_stability(
        matrix_name: str, matrix: Any
    ) -> tuple[MatrixStabilityDiagnostics, tuple[str, ...]]:
        """Assess numerical rank/conditioning outside the energy graph."""

        torch = __import__("torch")
        if (
            not torch.is_tensor(matrix)
            or matrix.ndim != 2
            or matrix.shape[0] != matrix.shape[1]
            or matrix.shape[0] < 1
        ):
            raise ValueError(f"{matrix_name} must be a nonempty square tensor.")
        with torch.no_grad():
            # QR computes the full singular spectrum without the costly default
            # CUDA Jacobi iteration. This is not the approximate gesvda driver;
            # all rank/condition thresholds below remain unchanged.
            if matrix.device.type == "cuda" and matrix.dtype is torch.float32:
                singular_values = torch.linalg.svdvals(matrix.detach(), driver="gesvd")
            else:
                singular_values = torch.linalg.svdvals(matrix.detach())
            if not bool(torch.isfinite(singular_values).all().detach().cpu()):
                raise RuntimeError(
                    f"TorchDDPCM {matrix_name} singular values are non-finite."
                )
            maximum = float(singular_values[0].detach().cpu())
            minimum = float(singular_values[-1].detach().cpu())
            dimension = int(matrix.shape[0])
            epsilon = torch.finfo(matrix.dtype).eps
            rank_tolerance = dimension * epsilon * maximum
            numerical_rank = int(
                torch.count_nonzero(singular_values > rank_tolerance).detach().cpu()
            )
            reciprocal_condition = minimum / maximum if maximum > 0.0 else 0.0
            minimum_reciprocal = math.sqrt(epsilon)
            condition_number = maximum / minimum if minimum > 0.0 else math.inf
        diagnostics = MatrixStabilityDiagnostics(
            matrix_name=matrix_name,
            dimension=dimension,
            numerical_rank=numerical_rank,
            condition_number=condition_number,
            reciprocal_condition=reciprocal_condition,
            minimum_reciprocal_condition=minimum_reciprocal,
            rank_tolerance=rank_tolerance,
            maximum_singular_value=maximum,
            minimum_singular_value=minimum,
        )
        failures = (
            (f"{matrix_name}_rank_or_condition",)
            if numerical_rank != dimension or reciprocal_condition <= minimum_reciprocal
            else ()
        )
        return diagnostics, failures

    @staticmethod
    def _assess_matrix_stability_estimated_with_lu(
        matrix_name: str, matrix: Any
    ):
        """Block-subspace stability check returning reusable ``(factors, pivots, info)``.

        Uses a ``k = min(4, n)`` orthonormalized block power iteration on
        ``A^T A`` and ``B B^T`` (``B = A^-1``) with periodic thin QR
        re-orthogonalization.  Because every iterate column has unit norm before
        the final operator application, ``s2 = max_j ||A^T A x_j|| <= sigma_max^2``
        and ``r2 = max_j ||B B^T z_j|| <= sigma_min^-2`` remain strictly
        one-sided while eliminating isolated-mode misses (CE-1).
        """
        torch = __import__("torch")
        if (
            not torch.is_tensor(matrix)
            or matrix.ndim not in (2, 3)
            or matrix.shape[-2] != matrix.shape[-1]
            or matrix.shape[-1] < 1
            or (matrix.ndim == 3 and matrix.shape[0] < 1)
        ):
            raise ValueError(f"{matrix_name} must be a nonempty square tensor.")
        with torch.no_grad():
            A = matrix.detach()
            dimension = int(A.shape[-1])
            factors, pivots, info = _lu_factor_ex_fast(A)
            k = min(_STABILITY_ESTIMATE_BLOCK_SIZE, dimension)
            generator = torch.Generator(device=A.device)
            generator.manual_seed(_STABILITY_ESTIMATE_SEED)
            start = torch.randn(
                (dimension, 2 * k), generator=generator, dtype=A.dtype, device=A.device
            )
            X = _orthonormalize_columns(start[:, :k])
            Z = _orthonormalize_columns(start[:, k:])
            X = X.expand(*A.shape[:-2], dimension, k)
            Z = Z.expand(*A.shape[:-2], dimension, k)
            s2_cols = r2_cols = None
            for step in range(_STABILITY_ESTIMATE_ITERATIONS):
                Y = A.mT @ (A @ X)
                s2_cols = torch.linalg.vector_norm(Y, dim=-2)
                if step + 1 < _STABILITY_ESTIMATE_ITERATIONS:
                    if (step + 1) % 4 == 0 and k > 1:
                        X = _orthonormalize_columns(Y)
                    else:
                        X = Y / s2_cols.unsqueeze(-2).clamp(min=1.0e-30)
                W = _lu_solve_fast(
                    factors,
                    pivots,
                    _lu_solve_fast(factors, pivots, Z, adjoint=True),
                )
                r2_cols = torch.linalg.vector_norm(W, dim=-2)
                if step + 1 < _STABILITY_ESTIMATE_ITERATIONS:
                    if (step + 1) % 4 == 0 and k > 1:
                        Z = _orthonormalize_columns(W)
                    else:
                        Z = W / r2_cols.unsqueeze(-2).clamp(min=1.0e-30)
            s2 = s2_cols.amax(dim=-1)
            r2 = r2_cols.amax(dim=-1)
            # One host transfer for the decision metadata of every member.
            host = torch.stack(
                [
                    value.to(torch.float64).reshape(-1)
                    for value in (s2, r2, info)
                ]
            ).cpu()
        epsilon = torch.finfo(matrix.dtype).eps
        minimum_reciprocal = math.sqrt(epsilon)
        results = []
        all_lu_ok = True
        for index, (s2_host, r2_host, info_host) in enumerate(host.T.tolist()):
            member = matrix if matrix.ndim == 2 else matrix[index]
            if info_host != 0.0:
                all_lu_ok = False
            if (
                info_host != 0.0
                or not math.isfinite(s2_host)
                or not math.isfinite(r2_host)
                or s2_host <= 0.0
                or r2_host <= 0.0
            ):
                results.append(TorchDDPCM._assess_matrix_stability(matrix_name, member))
                continue
            maximum = math.sqrt(s2_host)
            minimum = 1.0 / math.sqrt(r2_host)
            rank_tolerance = dimension * epsilon * maximum
            reciprocal_condition = minimum / maximum
            if not (
                reciprocal_condition >= _STABILITY_ESTIMATE_GUARD * minimum_reciprocal
                and minimum >= _STABILITY_ESTIMATE_GUARD * rank_tolerance
            ):
                results.append(TorchDDPCM._assess_matrix_stability(matrix_name, member))
                continue
            diagnostics = MatrixStabilityDiagnostics(
                matrix_name=matrix_name,
                dimension=dimension,
                numerical_rank=dimension,
                condition_number=maximum / minimum,
                reciprocal_condition=reciprocal_condition,
                minimum_reciprocal_condition=minimum_reciprocal,
                rank_tolerance=rank_tolerance,
                maximum_singular_value=maximum,
                minimum_singular_value=minimum,
                assessment="guarded-lu-power-estimate-v2",
            )
            results.append((diagnostics, ()))
        out = results[0] if matrix.ndim == 2 else results
        return out, (factors if all_lu_ok else None), (pivots if all_lu_ok else None)

    @staticmethod
    def _assess_matrix_stability_estimated(
        matrix_name: str, matrix: Any
    ) -> tuple[MatrixStabilityDiagnostics, tuple[str, ...]]:
        """Certify rank/conditioning with O(n^2) block iterations, else use the SVD."""
        result, _, _ = TorchDDPCM._assess_matrix_stability_estimated_with_lu(
            matrix_name, matrix
        )
        return result

    @staticmethod
    def _validate_matrix_stability(
        matrix_name: str, matrix: Any
    ) -> MatrixStabilityDiagnostics:
        """Certify numerical rank/conditioning without entering the energy graph."""

        diagnostics, failures = TorchDDPCM._assess_matrix_stability(matrix_name, matrix)
        if failures:
            raise RuntimeError(
                f"TorchDDPCM {matrix_name} is rank deficient or ill-conditioned: "
                f"rank={diagnostics.numerical_rank}/{diagnostics.dimension}, "
                f"rcond={diagnostics.reciprocal_condition:.3e}, "
                f"required>{diagnostics.minimum_reciprocal_condition:.3e}."
            )
        return diagnostics

    def _validate_tensor_inputs(
        self, positions: Any, source: Any, *, batched: bool = False
    ) -> None:
        torch = __import__("torch")
        if not torch.is_tensor(positions) or not torch.is_tensor(source):
            raise TypeError("positions and source must be Torch tensors.")
        # ``batched``: one leading axis of B >= 1 geometries of this molecule.
        members = tuple(positions.shape[:1]) if batched else ()
        if (
            positions.ndim != 2 + len(members)
            or (batched and positions.shape[0] < 1)
            or positions.shape != (*members, len(self._symbols), 3)
            or source.shape
            != (*members, len(self._symbols), self.source_space.component_count)
            or not torch.is_floating_point(positions)
            or not torch.is_floating_point(source)
            or positions.dtype != source.dtype
            or positions.dtype != self._torch_dtype
            or positions.device != source.device
            or positions.device != self._torch_device
            or not bool(torch.isfinite(positions).all())
            or not bool(torch.isfinite(source).all())
        ):
            raise ValueError(
                "positions/source do not satisfy the continuum scalar contract."
            )
        if self._torch_dtype is torch.float32:
            if torch.is_autocast_enabled(positions.device.type):
                raise RuntimeError("TorchDDPCM float32 forbids autocast.")
            if (
                positions.device.type == "cuda"
                and torch.backends.cuda.matmul.allow_tf32
            ):
                raise RuntimeError("TorchDDPCM float32 forbids CUDA TF32 matmul.")

    def _validate_evaluation_inputs(
        self, positions: Any, source: Any, *, batched: bool = False
    ) -> None:
        self.configuration_sha256()
        self._validate_tensor_inputs(positions, source, batched=batched)
        torch = __import__("torch")
        if bool(
            torch.count_nonzero(source[..., _UNUSED_SOURCE_INDICES]).detach().cpu()
        ):
            raise ValueError(
                "TorchDDPCM requires exact zeros in source columns (1,5,6,7)."
            )

    def _topology_gate(self, ratios: Any, owner: Any, chi: Any, fi: Any, ui: Any):
        """Return ``(certificate, failures, fp32_partition)`` of one geometry."""

        torch = __import__("torch")
        fp32_partition = None
        if fi.dtype is torch.float32:
            fp32_partition = assess_fp32_partition(
                ratios,
                owner,
                chi,
                fi,
                ui,
                eta=self._eta,
                margin=self._topology_margin,
            )
            topology = DDPCMTopologyCertificate(
                contract=fp32_partition.contract,
                topology_sha256=fp32_partition.support_sha256,
                active_node_count=fp32_partition.active_node_count,
                buried_plateau_count=fp32_partition.buried_plateau_node_count,
                transition_node_count=fp32_partition.transition_node_count,
                minimum_switch_margin=fp32_partition.minimum_switch_margin,
                minimum_active_f_margin=fp32_partition.minimum_active_f_margin,
            )
            topology_failures = fp32_partition.hard_failures
            if fp32_partition.warnings:
                warnings.warn(
                    "ddPCM FP32 topology used a mathematically certified "
                    "one-sided/C2 branch: " + ", ".join(fp32_partition.warnings),
                    RuntimeWarning,
                    stacklevel=4,
                )
            if (
                self._topology_ambiguity == "warn"
                and "topology_branch_margin" in topology_failures
            ):
                # Recorded in fp32_partition.hard_failures; only downgrade
                # topology_branch_margin and never swallow unrelated codes.
                warnings.warn(
                    "ddPCM FP32 multi-interior f=1 branch ambiguity was evaluated "
                    "on the FP32 branch and recorded, not rejected: "
                    "topology_branch_margin",
                    RuntimeWarning,
                    stacklevel=4,
                )
                topology_failures = tuple(
                    code
                    for code in topology_failures
                    if code != "topology_branch_margin"
                )
        else:
            topology, topology_failures = self._assess_topology(ratios, chi, fi, ui)
        return topology, topology_failures, fp32_partition

    def _state_torch(
        self, positions: Any, source: Any, *, enforce_checks: bool = True
    ) -> TorchDDPCMState:
        torch = __import__("torch")
        self._validate_evaluation_inputs(positions, source)
        resource = self.estimate_resources(len(self._symbols))
        if not resource.within_limit:
            raise MemoryError(
                "TorchDDPCM dense preflight rejected allocation: estimated "
                f"{resource.conservative_peak_bytes} bytes exceeds limit "
                f"{resource.limit_bytes} bytes (B={resource.basis_dimension})."
            )
        geometry, ratios, owner = self._geometry_with_ratios(positions)
        (
            directions,
            weights,
            radii,
            centres,
            nodes,
            pair_delta,
            pair_distance,
            chi,
            fi,
            ui,
        ) = geometry
        topology, topology_failures, fp32_partition = self._topology_gate(
            ratios, owner, chi, fi, ui
        )
        if enforce_checks and topology_failures:
            raise RuntimeError(
                "ddPCM topology is within the certified branch-change margin."
            )
        if positions.dtype is torch.float32:
            phi, psi = self._point_source(
                nodes,
                centres,
                radii,
                source,
                pair_delta=pair_delta,
                pair_distance=pair_distance,
            )
        else:
            phi, psi = self._point_source(nodes, centres, radii, source)
        L, D, design, ui = self._operators(positions, geometry)
        if self._operator_assembly == "batched-fp32":
            # rhs_i = -Y^T (w * U_i * Phi_i) for every sphere in one product.
            rhs = -((weights[None, :] * ui * phi) @ design).reshape(-1)
        else:
            rhs_blocks = [
                -(design.T @ (weights * ui[i] * phi[i]))
                for i in range(len(self._symbols))
            ]
            rhs = torch.cat(rhs_blocks)
        identity = torch.eye(
            resource.basis_dimension, dtype=positions.dtype, device=positions.device
        )
        r_inf = 2.0 * math.pi * identity - D
        r_eps = (
            2.0
            * math.pi
            * (self._dielectric + 1.0)
            / (self._dielectric - 1.0)
            * identity
            - D
        )
        l_lu = reps_lu = None
        if self._stability_check == "guarded-lu-power-estimate":
            (l_stability, l_failures), l_f, l_p = (
                self._assess_matrix_stability_estimated_with_lu("L", L)
            )
            if l_f is not None:
                l_lu = (l_f, l_p)
        else:
            l_stability, l_failures = self._assess_matrix_stability("L", L)
        if enforce_checks and l_failures:
            raise RuntimeError(
                "TorchDDPCM L is rank deficient or ill-conditioned: "
                f"rank={l_stability.numerical_rank}/{l_stability.dimension}, "
                f"rcond={l_stability.reciprocal_condition:.3e}, "
                f"required>{l_stability.minimum_reciprocal_condition:.3e}."
            )
        if self._stability_check == "guarded-lu-power-estimate":
            (reps_stability, reps_failures), reps_f, reps_p = (
                self._assess_matrix_stability_estimated_with_lu("R_epsilon", r_eps)
            )
            if reps_f is not None:
                reps_lu = (reps_f, reps_p)
        else:
            reps_stability, reps_failures = self._assess_matrix_stability(
                "R_epsilon", r_eps
            )
        if enforce_checks and reps_failures:
            raise RuntimeError(
                "TorchDDPCM R_epsilon is rank deficient or ill-conditioned: "
                f"rank={reps_stability.numerical_rank}/{reps_stability.dimension}, "
                f"rcond={reps_stability.reciprocal_condition:.3e}, "
                f"required>{reps_stability.minimum_reciprocal_condition:.3e}."
            )
        reps_rhs = r_inf @ rhs
        can_reuse_lu = torch.linalg.solve is _get_orig_linalg_solve()
        try:
            if can_reuse_lu and reps_lu is not None:
                dielectric_rhs = _solve_with_lu(r_eps, reps_rhs, reps_lu[0], reps_lu[1])
            else:
                dielectric_rhs = torch.linalg.solve(r_eps, reps_rhs)
            if can_reuse_lu and l_lu is not None:
                solution = _solve_with_lu(L, dielectric_rhs, l_lu[0], l_lu[1])
            else:
                solution = torch.linalg.solve(L, dielectric_rhs)
        except torch.OutOfMemoryError:
            raise  # a memory error stays one, so callers can shrink the work
        except RuntimeError as exc:
            raise RuntimeError("TorchDDPCM dense linear solve failed.") from exc
        reps_residual = self._relative_residual(r_eps, dielectric_rhs, reps_rhs)
        l_residual = self._relative_residual(L, solution, dielectric_rhs)
        if not math.isfinite(reps_residual) or not math.isfinite(l_residual):
            raise RuntimeError("TorchDDPCM dense solve produced a non-finite residual.")
        # Keep the historical FP64 machine floor for explicit ultra-tight
        # overrides.  Dtype-aware defaults are resolved in the constructor.
        limit = max(100.0 * np.finfo(np.float64).eps, self._solve_residual_tolerance)
        residual_failures = tuple(
            name
            for name, value in (
                ("R_epsilon_residual", reps_residual),
                ("L_residual", l_residual),
            )
            if value > limit
        )
        if enforce_checks and residual_failures:
            raise RuntimeError(
                "TorchDDPCM dense solve residual exceeded its declared tolerance."
            )
        energy = 0.5 * torch.dot(psi, solution) * HARTREE_TO_EV
        if not bool(torch.isfinite(energy).detach().cpu()):
            raise RuntimeError("TorchDDPCM dense solve produced a non-finite energy.")
        return TorchDDPCMState(
            energy=energy,
            L=L,
            D=D,
            rhs=rhs,
            dielectric_rhs=dielectric_rhs,
            solution=solution,
            topology=topology,
            resource=resource,
            l_stability=l_stability,
            reps_stability=reps_stability,
            reps_relative_residual=reps_residual,
            l_relative_residual=l_residual,
            solve_residual_limit=limit,
            assessment_gate_failures=(
                topology_failures + l_failures + reps_failures + residual_failures
            ),
            fp32_partition=fp32_partition,
        )

    def _topology_gate_fast_fp32(self, ratios: Any, owner: Any, fi: Any) -> None:
        """Fast gate-only FP32 topology check (no CPU support copy / SHA-256)."""
        warning_codes, topology_failures = assess_fp32_partition_fast(
            ratios, owner, fi, eta=self._eta, margin=self._topology_margin
        )
        if warning_codes:
            warnings.warn(
                "ddPCM FP32 topology used a mathematically certified "
                "one-sided/C2 branch: " + ", ".join(warning_codes),
                RuntimeWarning,
                stacklevel=4,
            )
        if (
            self._topology_ambiguity == "warn"
            and "topology_branch_margin" in topology_failures
        ):
            warnings.warn(
                "ddPCM FP32 multi-interior f=1 branch ambiguity was evaluated "
                "on the FP32 branch and recorded, not rejected: "
                "topology_branch_margin",
                RuntimeWarning,
                stacklevel=4,
            )
            topology_failures = tuple(
                code for code in topology_failures if code != "topology_branch_margin"
            )
        if topology_failures:
            raise RuntimeError(
                "ddPCM topology is within the certified branch-change margin."
            )

    def _topology_gate_matrix_free(self, ov_ratios: Any, ov_owner: Any, fi: Any) -> None:
        """Exact topology gate on overlapping pairs for matrix-free ddPCM."""
        torch = __import__("torch")
        if ov_ratios.shape[-1] == 0:
            return
        if fi.dtype is torch.float32:
            self._topology_gate_fast_fp32(ov_ratios, ov_owner, fi)
            return
        with torch.no_grad():
            nonself = ~ov_owner
            lower = 1.0 - 0.5 * self._eta
            upper = 1.0 + 0.5 * self._eta
            switch_margin = torch.minimum(
                torch.abs(ov_ratios - lower), torch.abs(ov_ratios - upper)
            )
            sw_bad = (
                torch.where(nonself, switch_margin, torch.full_like(switch_margin, float("inf")))
                <= self._topology_margin
            ).any()
            interior = nonself & (ov_ratios > lower) & (ov_ratios < upper)
            transition = interior.any(dim=-1)
            f_bad = (transition & (torch.abs(fi - 1.0) <= self._topology_margin)).any()
            if bool((sw_bad | f_bad).cpu()):
                raise RuntimeError(
                    "ddPCM topology is within the certified branch-change margin."
                )

    def _run_matrix_free(self, positions: Any, source: Any, *, batched: bool):
        from .matrix_free_ddpcm import matrix_free_ddpcm_energy

        self._validate_evaluation_inputs(positions, source, batched=batched)
        members = int(positions.shape[0]) if batched else 1
        resource = self.estimate_resources(len(self._symbols))
        if members * resource.conservative_peak_bytes > resource.limit_bytes:
            raise MemoryError(
                "TorchDDPCM matrix-free preflight rejected allocation: estimated "
                f"{members} x {resource.conservative_peak_bytes} bytes exceeds "
                f"limit {resource.limit_bytes} bytes (B={resource.basis_dimension})."
            )
        radii_bohr, _, single_scale, double_scale, _ = self._cached_tensors
        directions, weights, design = self._grid_tensors
        return matrix_free_ddpcm_energy(
            positions,
            source,
            radii=radii_bohr,
            directions=directions,
            weights=weights,
            design=design,
            single_scale=single_scale,
            double_scale=double_scale,
            lmax=self._lmax,
            eta=self._eta,
            dielectric=self._dielectric,
            solve_tol=self._solve_residual_tolerance,
            topology_margin=self._topology_margin,
            topology_ambiguity=self._topology_ambiguity,
            topology_callback=self._topology_gate_matrix_free,
            warm_cache=self._mf_warm_cache,
            limit_bytes=self._max_dense_bytes,
        )

    def _energy_torch(self, positions: Any, source: Any):
        torch = __import__("torch")
        if self._operator_assembly == "matrix-free":
            return self._run_matrix_free(positions, source, batched=False)
        if self._operator_assembly != "batched-fp32" or positions.dtype is not torch.float32:
            return self._state_torch(positions, source).energy
        # Fast scalar path for V5 FP32: identical linear algebra and gates to
        # _state_torch, skipping the discarded (N, 194, N) CPU support SHA-256.
        self._validate_evaluation_inputs(positions, source)
        resource = self.estimate_resources(len(self._symbols))
        if not resource.within_limit:
            raise MemoryError(
                "TorchDDPCM dense preflight rejected allocation: estimated "
                f"{resource.conservative_peak_bytes} bytes exceeds limit "
                f"{resource.limit_bytes} bytes (B={resource.basis_dimension})."
            )
        geometry, ratios, owner = self._geometry_with_ratios(positions)
        (
            _,
            weights,
            radii,
            centres,
            nodes,
            pair_delta,
            pair_distance,
            _,
            fi,
            ui,
        ) = geometry
        self._topology_gate_fast_fp32(ratios, owner, fi)
        if positions.dtype is torch.float32:
            phi, psi = self._point_source(
                nodes,
                centres,
                radii,
                source,
                pair_delta=pair_delta,
                pair_distance=pair_distance,
            )
        else:
            phi, psi = self._point_source(nodes, centres, radii, source)
        L, D, design, ui = self._operators_batched(positions, geometry, ratios=ratios)
        rhs = -((weights[None, :] * ui * phi) @ design).reshape(-1)
        identity = torch.eye(
            resource.basis_dimension, dtype=positions.dtype, device=positions.device
        )
        r_inf = 2.0 * math.pi * identity - D
        r_eps = (
            2.0
            * math.pi
            * (self._dielectric + 1.0)
            / (self._dielectric - 1.0)
            * identity
            - D
        )
        l_lu = reps_lu = None
        if self._stability_check == "guarded-lu-power-estimate":
            (l_stability, l_failures), l_f, l_p = (
                self._assess_matrix_stability_estimated_with_lu("L", L)
            )
            if l_f is not None:
                l_lu = (l_f, l_p)
        else:
            l_stability, l_failures = self._assess_matrix_stability("L", L)
        if l_failures:
            raise RuntimeError(
                "TorchDDPCM L is rank deficient or ill-conditioned: "
                f"rank={l_stability.numerical_rank}/{l_stability.dimension}, "
                f"rcond={l_stability.reciprocal_condition:.3e}, "
                f"required>{l_stability.minimum_reciprocal_condition:.3e}."
            )
        if self._stability_check == "guarded-lu-power-estimate":
            (reps_stability, reps_failures), reps_f, reps_p = (
                self._assess_matrix_stability_estimated_with_lu("R_epsilon", r_eps)
            )
            if reps_f is not None:
                reps_lu = (reps_f, reps_p)
        else:
            reps_stability, reps_failures = self._assess_matrix_stability(
                "R_epsilon", r_eps
            )
        if reps_failures:
            raise RuntimeError(
                "TorchDDPCM R_epsilon is rank deficient or ill-conditioned: "
                f"rank={reps_stability.numerical_rank}/{reps_stability.dimension}, "
                f"rcond={reps_stability.reciprocal_condition:.3e}, "
                f"required>{reps_stability.minimum_reciprocal_condition:.3e}."
            )
        reps_rhs = r_inf @ rhs
        can_reuse_lu = torch.linalg.solve is _get_orig_linalg_solve()
        try:
            if can_reuse_lu and reps_lu is not None:
                dielectric_rhs = _solve_with_lu(r_eps, reps_rhs, reps_lu[0], reps_lu[1])
            else:
                dielectric_rhs = torch.linalg.solve(r_eps, reps_rhs)
            if can_reuse_lu and l_lu is not None:
                solution = _solve_with_lu(L, dielectric_rhs, l_lu[0], l_lu[1])
            else:
                solution = torch.linalg.solve(L, dielectric_rhs)
        except torch.OutOfMemoryError:
            raise
        except RuntimeError as exc:
            raise RuntimeError("TorchDDPCM dense linear solve failed.") from exc
        energy = 0.5 * torch.dot(psi, solution) * HARTREE_TO_EV
        with torch.no_grad():
            res_reps = torch.linalg.vector_norm(
                r_eps.detach() @ dielectric_rhs.detach() - reps_rhs.detach()
            ) / torch.maximum(
                torch.linalg.vector_norm(reps_rhs.detach()), reps_rhs.new_tensor(1.0)
            )
            res_l = torch.linalg.vector_norm(
                L.detach() @ solution.detach() - dielectric_rhs.detach()
            ) / torch.maximum(
                torch.linalg.vector_norm(dielectric_rhs.detach()),
                dielectric_rhs.new_tensor(1.0),
            )
            checks = torch.stack((res_reps, res_l, energy.detach())).cpu().tolist()
        reps_residual, l_residual, energy_host = checks
        if not math.isfinite(reps_residual) or not math.isfinite(l_residual):
            raise RuntimeError("TorchDDPCM dense solve produced a non-finite residual.")
        limit = max(100.0 * np.finfo(np.float64).eps, self._solve_residual_tolerance)
        if reps_residual > limit or l_residual > limit:
            raise RuntimeError(
                "TorchDDPCM dense solve residual exceeded its declared tolerance."
            )
        if not math.isfinite(energy_host):
            raise RuntimeError("TorchDDPCM dense solve produced a non-finite energy.")
        return energy

    def normalizer_branches(self, positions: Any):
        """Detached upper-branch side of ``chi/max(1, f)`` for every grid node.

        The overlap normalizer is the only non-C2 element of the ddPCM scalar
        (the partition switches are quintic, C2).  Comparing these masks of two
        geometries tells whether a finite difference between them crosses the
        kink.  Accepts ``(N,3)`` or ``(B,N,3)`` coordinates.
        """

        torch = __import__("torch")
        with torch.no_grad():
            geometry, ratios, owner = self._geometry_with_ratios(positions.detach())
            fi = geometry[8]
            if fi.dtype is torch.float32:
                return fp32_partition_upper_branch(ratios, owner, fi, eta=self._eta)
            return torch.clamp(fi, min=1.0) > 1.0

    def energy_torch_batch(self, positions: Any, source: Any):
        """Return the energies ``[B]`` (eV) of ``B`` geometries of this molecule.

        ``positions`` is ``(B, N, 3)`` and ``source`` ``(B, N, 8)``.  Every
        member solves the unchanged equations of ``_state_torch``: the same
        bounded pair chunks assemble all ``L``/``D`` blocks, two batched direct
        solves give ``X = L^-1 R_eps^-1 R_inf rhs`` and ``E = psi.X/2``.  Each
        member passes the same topology, stability and residual gates as an
        unbatched evaluation; one failing member fails the call.  Only the
        ``batched-fp32`` assembly policy (V5) is supported.  Batched kernels
        round differently, so members agree with unbatched evaluations to
        float32 rounding, not bitwise.
        """

        torch = __import__("torch")
        if self._operator_assembly == "matrix-free":
            return self._run_matrix_free(positions, source, batched=True)
        if self._operator_assembly != "batched-fp32":
            raise NotImplementedError(
                "Batched ddPCM energies require the batched-fp32 or matrix-free assembly policy."
            )
        self._validate_evaluation_inputs(positions, source, batched=True)
        members = int(positions.shape[0])
        resource = self.estimate_resources(len(self._symbols))
        if members * resource.conservative_peak_bytes > resource.limit_bytes:
            raise MemoryError(
                "TorchDDPCM dense preflight rejected allocation: estimated "
                f"{members} x {resource.conservative_peak_bytes} bytes exceeds "
                f"limit {resource.limit_bytes} bytes (B={resource.basis_dimension})."
            )
        geometry, ratios, owner = self._geometry_with_ratios(positions)
        (
            _,
            weights,
            radii,
            centres,
            nodes,
            pair_delta,
            pair_distance,
            _,
            fi,
            ui,
        ) = geometry
        self._topology_gate_fast_fp32(ratios, owner, fi)
        if positions.dtype is torch.float32:
            phi, psi = self._point_source(
                nodes,
                centres,
                radii,
                source,
                pair_delta=pair_delta,
                pair_distance=pair_distance,
            )
        else:
            phi, psi = self._point_source(nodes, centres, radii, source)
        L, D, design, ui = self._operators_batched(positions, geometry, ratios=ratios)
        # rhs_i = -Y^T (w * U_i * Phi_i) for every sphere of every member.
        rhs = -((weights[None, :] * ui * phi) @ design).reshape(members, -1)
        identity = torch.eye(
            resource.basis_dimension, dtype=positions.dtype, device=positions.device
        )
        r_inf = 2.0 * math.pi * identity - D
        r_eps = (
            2.0
            * math.pi
            * (self._dielectric + 1.0)
            / (self._dielectric - 1.0)
            * identity
            - D
        )
        lu_cache: dict[str, tuple[Any, Any] | None] = {"L": None, "R_epsilon": None}
        for name, matrices in (("L", L), ("R_epsilon", r_eps)):
            # The guarded estimate iterates on the whole stack at once.
            if self._stability_check == "guarded-lu-power-estimate":
                assessed, f_lu, p_lu = self._assess_matrix_stability_estimated_with_lu(
                    name, matrices
                )
                if f_lu is not None:
                    lu_cache[name] = (f_lu, p_lu)
            else:
                assessed = [
                    self._assess_matrix_stability(name, matrix) for matrix in matrices
                ]
            for stability, failures in assessed:
                if failures:
                    raise RuntimeError(
                        f"TorchDDPCM {name} is rank deficient or ill-conditioned: "
                        f"rank={stability.numerical_rank}/{stability.dimension}, "
                        f"rcond={stability.reciprocal_condition:.3e}, "
                        f"required>{stability.minimum_reciprocal_condition:.3e}."
                    )
        reps_rhs = (r_inf @ rhs[..., None])[..., 0]
        can_reuse_lu = torch.linalg.solve is _get_orig_linalg_solve()
        try:
            if can_reuse_lu and lu_cache["R_epsilon"] is not None:
                dielectric_rhs = _solve_with_lu(
                    r_eps, reps_rhs, lu_cache["R_epsilon"][0], lu_cache["R_epsilon"][1]
                )
            else:
                dielectric_rhs = torch.linalg.solve(r_eps, reps_rhs)
            if can_reuse_lu and lu_cache["L"] is not None:
                solution = _solve_with_lu(
                    L, dielectric_rhs, lu_cache["L"][0], lu_cache["L"][1]
                )
            else:
                solution = torch.linalg.solve(L, dielectric_rhs)
        except torch.OutOfMemoryError:
            raise  # a memory error stays one, so callers can shrink the work
        except RuntimeError as exc:
            raise RuntimeError("TorchDDPCM dense linear solve failed.") from exc
        limit = max(100.0 * np.finfo(np.float64).eps, self._solve_residual_tolerance)
        energy = 0.5 * torch.sum(psi * solution, dim=-1) * HARTREE_TO_EV
        with torch.no_grad():
            res_reps = torch.linalg.vector_norm(
                (r_eps.detach() @ dielectric_rhs.detach()[..., None])[..., 0]
                - reps_rhs.detach(),
                dim=-1,
            ) / torch.maximum(
                torch.linalg.vector_norm(reps_rhs.detach(), dim=-1),
                reps_rhs.new_tensor(1.0),
            )
            res_l = torch.linalg.vector_norm(
                (L.detach() @ solution.detach()[..., None])[..., 0]
                - dielectric_rhs.detach(),
                dim=-1,
            ) / torch.maximum(
                torch.linalg.vector_norm(dielectric_rhs.detach(), dim=-1),
                dielectric_rhs.new_tensor(1.0),
            )
            host_checks = (
                torch.stack((res_reps, res_l, energy.detach()), dim=-1).cpu().tolist()
            )
        for r_val, l_val, e_val in host_checks:
            if not math.isfinite(r_val) or not math.isfinite(l_val):
                raise RuntimeError(
                    "TorchDDPCM dense solve produced a non-finite residual."
                )
            if max(r_val, l_val) > limit:
                raise RuntimeError(
                    "TorchDDPCM dense solve residual exceeded its declared tolerance."
                )
            if not math.isfinite(e_val):
                raise RuntimeError("TorchDDPCM dense solve produced a non-finite energy.")
        return energy

    def diagnostics(
        self, positions: Any, source: Any, *, allow_unqualified: bool = False
    ) -> dict[str, object]:
        """Evaluate once and return detached diagnostics; never used for derivatives."""

        if type(allow_unqualified) is not bool:
            raise TypeError("allow_unqualified must be bool.")
        torch = __import__("torch")
        if self._operator_assembly == "matrix-free":
            self.configuration_sha256()
            self._validate_tensor_inputs(positions.detach(), source.detach(), batched=False)
            radii_bohr, _, single_scale, double_scale, _ = self._cached_tensors
            directions, weights, design = self._grid_tensors
            from .matrix_free_ddpcm import _solve_primal_state, _source_to_charges_dipoles_psi

            state = _solve_primal_state(
                positions.detach().unsqueeze(0),
                source.detach().unsqueeze(0),
                radii=radii_bohr,
                directions=directions,
                weights=weights,
                design=design,
                single_scale=single_scale,
                double_scale=double_scale,
                lmax=self._lmax,
                eta=self._eta,
                dielectric=self._dielectric,
                solve_tol=self._solve_residual_tolerance,
                topology_margin=self._topology_margin,
                topology_ambiguity=self._topology_ambiguity,
                topology_callback=(
                    None if allow_unqualified else self._topology_gate_matrix_free
                ),
                limit_bytes=self._max_dense_bytes,
            )
            _, _, psi = _source_to_charges_dipoles_psi(
                source.detach().unsqueeze(0), radii_bohr, self._lmax
            )
            energy_ev = float(
                (0.5 * (psi * state.x).sum() * HARTREE_TO_EV).detach().cpu()
            )
            resource = self.estimate_resources(len(self._symbols))
            reps_res = float(state.reps_residuals[0].detach().cpu())
            l_res = float(state.l_residuals[0].detach().cpu())
            limit = max(100.0 * np.finfo(np.float64).eps, self._solve_residual_tolerance)
            return {
                "provider_id": self.provider_id,
                "configuration_sha256": self.configuration_sha256(),
                "provenance_sha256": self.provenance_sha256,
                "energy_eV": energy_ev,
                "resource": asdict(resource),
                "reps_relative_residual": reps_res,
                "l_relative_residual": l_res,
                "assessment_gate_pass": max(reps_res, l_res) <= limit,
                "assessment_gate_failures": [],
                "failed_gates": [],
                "scientific_admitted": False,
                "execution_receipt": {
                    "contract": "torch-ddpcm-matrix-free-execution-receipt-v1",
                    "observation_mode": ("unqualified-raw" if allow_unqualified else "strict"),
                    "allow_unqualified": allow_unqualified,
                    "dtype": str(self._torch_dtype),
                    "device": str(self._torch_device),
                    "lmax": self._lmax,
                    "n_lebedev": self._n_lebedev,
                    "grid_sha256": self._grid_sha256,
                    "eta": self._eta,
                    "dielectric": self._dielectric,
                    "backend": "matrix-free-adjoint",
                    "storage": "matrix-free-sparse-overlap",
                    "operator_assembly": (
                        "matrix-free-cuda-krylov-v1" if state.use_cuda
                        else "matrix-free-triton-krylov-v1" if state.use_triton
                        else "matrix-free-torch-krylov-v1"
                    ),
                    "operator_assembly_policy": self._operator_assembly,
                    "stability_check": self._stability_check,
                    "reverse_memory_policy": self._memory_policy,
                    "topology_ambiguity": self._topology_ambiguity,
                    "linear_solver": "batched-block-jacobi-krylov",
                    "solve_residual_tolerance": self._solve_residual_tolerance,
                    "effective_solve_residual_limit": limit,
                    "overlap_max_neighbours": state.table.k_max,
                },
            }
        with torch.no_grad():
            state = self._state_torch(
                positions.detach(),
                source.detach(),
                enforce_checks=not allow_unqualified,
            )
        failed_gates = []
        if any(
            name == "topology_branch_margin" for name in state.assessment_gate_failures
        ):
            failed_gates.append("topology")
        if any(
            name.endswith("_rank_or_condition")
            for name in state.assessment_gate_failures
        ):
            failed_gates.append("matrix_stability")
        if any(name.endswith("_residual") for name in state.assessment_gate_failures):
            failed_gates.append("solve_residual")
        execution_receipt = {
            "contract": "torch-ddpcm-dense-execution-receipt-v1",
            "observation_mode": ("unqualified-raw" if allow_unqualified else "strict"),
            "allow_unqualified": allow_unqualified,
            "dtype": str(self._torch_dtype),
            "device": str(self._torch_device),
            "lmax": self._lmax,
            "n_lebedev": self._n_lebedev,
            "grid_sha256": self._grid_sha256,
            "eta": self._eta,
            "dielectric": self._dielectric,
            "backend": self._numerical_policy["backend"],
            "storage": "full-dense",
            "operator_assembly": (
                "bounded-pair-batched-cuda-fp32-v1"
                if self._torch_device.type == "cuda"
                and self._torch_dtype is torch.float32
                else (
                    "bounded-pair-batched-fp32-v1"
                    if self._operator_assembly == "batched-fp32"
                    else "reference-pair-loop-v1"
                )
            ),
            "svd_driver": (
                "gesvd"
                if self._torch_device.type == "cuda"
                and self._torch_dtype is torch.float32
                else "runtime-default"
            ),
            "source_tile": "not-applicable-full-dense",
            "linear_solver": "torch.linalg.solve",
            "linear_solve_count": 2,
            "solve_residual_tolerance": self._solve_residual_tolerance,
            "effective_solve_residual_limit": state.solve_residual_limit,
            "topology_margin": self._topology_margin,
            "L_shape": list(state.L.shape),
            "D_shape": list(state.D.shape),
            "positions_shape": list(positions.shape),
            "source_shape": list(source.shape),
            "positions_dtype": str(positions.dtype),
            "source_dtype": str(source.dtype),
            "positions_device": str(positions.device),
            "source_device": str(source.device),
            "state_tensors": {
                name: {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "device": str(value.device),
                }
                for name, value in (
                    ("energy", state.energy),
                    ("L", state.L),
                    ("D", state.D),
                    ("rhs", state.rhs),
                    ("dielectric_rhs", state.dielectric_rhs),
                    ("solution", state.solution),
                )
            },
            "autocast_policy": self._numerical_policy.get(
                "autocast", "not-applicable-float64"
            ),
            "autocast_active": torch.is_autocast_enabled(positions.device.type),
            "tf32_policy": self._numerical_policy.get("tf32", "not-applicable-float64"),
            "tf32_active": bool(
                positions.device.type == "cuda"
                and torch.backends.cuda.matmul.allow_tf32
            ),
        }
        if (
            self._operator_assembly != "device-default"
            or self._stability_check != "full-spectrum-svd"
            or self._memory_policy != "retain"
            or self._topology_ambiguity != "reject"
        ):
            # Historical receipts keep their exact key set; non-default
            # execution policies report what actually decided each gate.
            execution_receipt.update(
                {
                    "operator_assembly_policy": self._operator_assembly,
                    "stability_check": self._stability_check,
                    "stability_assessments": {
                        "L": state.l_stability.assessment,
                        "R_epsilon": state.reps_stability.assessment,
                    },
                    "reverse_memory_policy": self._memory_policy,
                    "topology_ambiguity": self._topology_ambiguity,
                }
            )
        result = {
            "provider_id": self.provider_id,
            "configuration_sha256": self.configuration_sha256(),
            "provenance_sha256": self.provenance_sha256,
            "energy_eV": float(state.energy.detach().cpu()),
            "topology": asdict(state.topology),
            "resource": asdict(state.resource),
            "L_stability": asdict(state.l_stability),
            "R_epsilon_stability": asdict(state.reps_stability),
            "reps_relative_residual": state.reps_relative_residual,
            "l_relative_residual": state.l_relative_residual,
            "assessment_gate_pass": not state.assessment_gate_failures,
            "assessment_gate_failures": list(state.assessment_gate_failures),
            "failed_gates": failed_gates,
            "scientific_admitted": False,
            "execution_receipt": execution_receipt,
        }
        if state.fp32_partition is not None:
            result["fp32_partition"] = asdict(state.fp32_partition)
            result["topology_warnings"] = list(state.fp32_partition.warnings)
        else:
            result["topology_warnings"] = []
        return result


__all__ = [
    "DDPCMTopologyCertificate",
    "DenseResourceEstimate",
    "MatrixStabilityDiagnostics",
    "TORCH_DDPCM_PROVIDER_ID",
    "TorchDDPCM",
    "TorchDDPCMState",
]
