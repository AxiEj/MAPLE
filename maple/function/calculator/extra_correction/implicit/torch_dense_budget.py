"""Resource admission for dense Torch pair graphs and Cartesian Hessians.

These limits are execution safeguards, not atom-count restrictions or model
physics. Conservative planning estimates charge float64/autograd storage before
a dense pair tensor or Hessian is materialized; these are not proven bounds on
allocator use or total process memory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from numbers import Real
from typing import SupportsInt

# Allow 64 float64-equivalent values per pair for the forward expression and
# double the retained-state allowance at each automatic-differentiation tier.
_PAIR_BYTES_PER_PAIR = (512, 1024, 2048)
_PAIR_WORK_PER_PAIR = (1, 2, 4)
_FLOAT64_BYTES = 8
# The native C++ OBC-II kernel (``_obc2_native``) builds no Torch graph.  Its
# working set per N^2 atom pairs: energy keeps O(N) arrays only; forces keep 8
# float64 arrays over the N(N-1)/2 unordered pairs (32 B); the Hessian keeps 12
# such arrays plus the dense N x N Born-coupling matrix (56 B).  Its (3N)^2
# Cartesian blocks (internal H, the J/C/Q products and the output, together
# 3 * (3N)^2 float64) are what ``admit_dense_hessian`` charges.
_NATIVE_BYTES_PER_PAIR = (0, 32, 56)
# Native energy/force loops visit unordered pairs. One native work unit per
# N^2 therefore covers their two N(N-1)/2 passes while retaining the existing
# default envelope that admitted the 1,923-atom production probe. Hessian/HVP
# construction has the higher second-order charge.
_NATIVE_WORK_PER_PAIR = (1, 1, 4)


def _require_positive_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be a positive integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


@dataclass(frozen=True)
class DenseTorchBudget:
    """Configurable execution limits for research-scale dense Torch kernels."""

    max_pair_graph_bytes: int = 512 * 1024 * 1024
    max_pair_work_units: int = 4_000_000
    max_dense_hessian_bytes: int = 512 * 1024 * 1024
    max_dense_hessian_sweeps: int = 768

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field.name} must be a positive finite integer.")
            # Never round integer budgets through float, even above 2**53.
            try:
                amount = int(value) if isinstance(value, SupportsInt) else math.trunc(value)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{field.name} must be finite.") from exc
            if amount != value:
                raise ValueError(f"{field.name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{field.name} must be positive.")
            object.__setattr__(self, field.name, amount)

    def admit_pair_graph(
        self,
        atom_count: int,
        *,
        derivative_order: int,
        label: str,
        native: bool = False,
        members: int = 1,
    ) -> None:
        """Admit an NxN pair graph before its first dense allocation.

        ``derivative_order`` is 0 for energy, 1 for first derivatives, and 2
        for HVP/second-derivative graphs.  Higher-order AD retention is charged
        more heavily without changing the underlying scientific expression.
        ``native=True`` charges the native kernel's pair arrays instead of a
        Torch graph, for ``members`` geometries resident at once. The same
        work-unit limit still applies because the C++ kernel evaluates every
        atom pair even when its energy-only storage is O(N).
        """
        atom_count = _require_positive_int("atom_count", atom_count)
        members = _require_positive_int("members", members)
        if type(derivative_order) is not int:
            raise TypeError("derivative_order must be an integer.")
        if derivative_order not in (0, 1, 2):
            raise ValueError("derivative_order must be 0, 1, or 2.")
        pairs = atom_count * atom_count
        per_pair = (_NATIVE_BYTES_PER_PAIR if native else _PAIR_BYTES_PER_PAIR)[
            derivative_order
        ]
        projected_bytes = members * pairs * per_pair
        if projected_bytes > self.max_pair_graph_bytes:
            raise RuntimeError(
                f"{label} pair-graph memory budget exceeded: projected "
                f"{projected_bytes} > {self.max_pair_graph_bytes} bytes."
            )
        per_pair_work = (
            _NATIVE_WORK_PER_PAIR if native else _PAIR_WORK_PER_PAIR
        )[derivative_order]
        projected_work = pairs * per_pair_work
        if projected_work > self.max_pair_work_units:
            raise RuntimeError(
                f"{label} pair-work budget exceeded: projected "
                f"{projected_work} > {self.max_pair_work_units} work units."
            )

    def admit_dense_hessian(
        self, atom_count: int, *, label: str, reverse_sweeps: bool = True
    ) -> None:
        """Admit full Cartesian materialization separately from an HVP graph.

        ``reverse_sweeps=False`` (native closed-form Hessian) skips the
        autograd sweep limit; the dense output is charged either way.
        """
        atom_count = _require_positive_int("atom_count", atom_count)
        coordinates = 3 * atom_count
        # Stack output, retained row tensors, and the final NumPy copy.
        projected_bytes = 3 * coordinates * coordinates * _FLOAT64_BYTES
        if projected_bytes > self.max_dense_hessian_bytes:
            raise RuntimeError(
                f"{label} dense-Hessian memory budget exceeded: projected "
                f"{projected_bytes} > {self.max_dense_hessian_bytes} bytes."
            )
        if reverse_sweeps and coordinates > self.max_dense_hessian_sweeps:
            raise RuntimeError(
                f"{label} Hessian sweep budget exceeded: projected "
                f"{coordinates} > {self.max_dense_hessian_sweeps} reverse sweeps."
            )

    def hessian_row_batch(self, atom_count: int) -> int:
        """Number of Hessian rows differentiated together in one batched sweep.

        A batch of ``B`` rows replays the second-order pair graph ``B`` times
        at once while the graph itself stays resident, so the planning
        estimate charges ``1 + B`` order-2 pair graphs against
        ``max_pair_graph_bytes`` (never fewer than one row per sweep).
        Batching only partitions the work: each row remains the exact
        reverse-mode derivative of one gradient component of the same scalar.
        """
        atom_count = _require_positive_int("atom_count", atom_count)
        per_row_bytes = atom_count * atom_count * _PAIR_BYTES_PER_PAIR[2]
        replay_bytes = self.max_pair_graph_bytes - per_row_bytes
        return max(1, min(3 * atom_count, replay_bytes // per_row_bytes))

    def pair_graph_members(
        self, atom_count: int, *, derivative_order: int,
        native_workspace_bytes: int | None = None,
    ) -> int:
        """Limit a resident chunk by both work and storage for all of its members."""
        native = native_workspace_bytes is not None
        self.admit_pair_graph(
            atom_count, derivative_order=derivative_order, label="OBC-II batch",
            native=native,
        )
        pairs = atom_count * atom_count
        if native_workspace_bytes is not None:
            workspace = _require_positive_int("native_workspace_bytes", native_workspace_bytes)
            per_member = max(workspace, pairs * _NATIVE_BYTES_PER_PAIR[derivative_order])
            per_work = _NATIVE_WORK_PER_PAIR[derivative_order]
            if per_member > self.max_pair_graph_bytes:
                raise RuntimeError(
                    f"OBC-II CUDA pair-graph memory budget exceeded: {per_member} bytes."
                )
        else:
            per_member = pairs * _PAIR_BYTES_PER_PAIR[derivative_order]
            per_work = _PAIR_WORK_PER_PAIR[derivative_order]
        return min(
            self.max_pair_graph_bytes // per_member,
            self.max_pair_work_units // (pairs * per_work),
        )


DEFAULT_DENSE_TORCH_BUDGET = DenseTorchBudget()
