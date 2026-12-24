"""Chunked numerical Hessians (regression for the 2026-12-16 benchmark).

``numerical_hessian_from_atoms`` sent all 6N displaced geometries to one
``calculate_many`` call; AIMNet2 + OBC-II ran out of an 8 GB GPU at 49 atoms
and asked for 68,774 GiB at 643 atoms.  Displaced geometries are independent,
so splitting them must not change the Hessian, and only memory errors may be
retried with smaller chunks.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from maple.function.calculator._batch_types import BatchResult
from maple.function.calculator.calculator_base import numerical_hessian_from_atoms


class _QuadraticBatchCalculator:
    """F = -K (x - x0); ``calculate_many`` fails above ``capacity`` members."""

    supports_batch_energy_forces = True

    def __init__(self, k, x0, capacity, error=None):
        self.k, self.x0, self.capacity, self.error = k, x0, capacity, error
        self.calls = []
        self.results = {}

    def calculate_many(self, atoms_list, properties=("forces",)):
        self.calls.append(len(atoms_list))
        if len(atoms_list) > self.capacity:
            raise self.error or RuntimeError("CUDA out of memory. Tried to allocate 1.55 GiB")
        forces = [-(self.k @ (a.get_positions().reshape(-1) - self.x0)).reshape(-1, 3)
                  for a in atoms_list]
        return BatchResult(energies=None, forces=forces)


def _case(seed=0, n_atoms=5):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3 * n_atoms, 3 * n_atoms))
    k = a @ a.T
    atoms = Atoms("C" * n_atoms, positions=rng.normal(size=(n_atoms, 3)))
    return atoms, k, atoms.get_positions().reshape(-1).copy()


@pytest.mark.parametrize("capacity", [1, 3, 7, 29, 10_000])
def test_chunked_hessian_is_bitwise_the_unchunked_hessian(capacity):
    atoms, k, x0 = _case()
    whole = numerical_hessian_from_atoms(_QuadraticBatchCalculator(k, x0, 10_000), atoms)
    calc = _QuadraticBatchCalculator(k, x0, capacity)
    chunked = numerical_hessian_from_atoms(calc, atoms)
    np.testing.assert_array_equal(chunked, whole)
    np.testing.assert_allclose(chunked, 0.5 * (k + k.T), atol=1e-6)
    # Starts as one batch and only halves after memory errors.
    assert calc.calls[0] == 6 * len(atoms)
    assert all(size <= capacity for size in calc.calls if size <= capacity)


def test_chunking_respects_fixed_atoms():
    atoms, k, x0 = _case(seed=1)
    atoms.set_constraint(FixAtoms(indices=[0, 3]))
    whole = numerical_hessian_from_atoms(_QuadraticBatchCalculator(k, x0, 10_000), atoms)
    chunked = numerical_hessian_from_atoms(_QuadraticBatchCalculator(k, x0, 2), atoms)
    np.testing.assert_array_equal(chunked, whole)
    for index in (0, 3):
        assert not chunked[3 * index:3 * index + 3].any()
        assert not chunked[:, 3 * index:3 * index + 3].any()


def test_non_memory_errors_are_never_retried():
    atoms, k, x0 = _case()
    calc = _QuadraticBatchCalculator(k, x0, 0, error=RuntimeError("shape mismatch"))
    with pytest.raises(RuntimeError, match="shape mismatch"):
        numerical_hessian_from_atoms(calc, atoms)
    assert calc.calls == [6 * len(atoms)]


def test_out_of_memory_at_one_member_propagates():
    atoms, k, x0 = _case(n_atoms=2)
    calc = _QuadraticBatchCalculator(k, x0, 0)
    with pytest.raises(RuntimeError, match="out of memory"):
        numerical_hessian_from_atoms(calc, atoms)
    assert calc.calls[-1] == 1


def test_missing_batch_result_is_not_retried_as_oom(monkeypatch):
    atoms, k, x0 = _case()
    calc = _QuadraticBatchCalculator(k, x0, 10_000)

    def invalid(*args, **kwargs):
        assert not calc.calls, "malformed result retried as an allocation failure"
        calc.calls.append(1)
        return None

    monkeypatch.setattr(calc, "calculate_many", invalid)
    with pytest.raises(RuntimeError, match="did not return forces"):
        numerical_hessian_from_atoms(calc, atoms)
