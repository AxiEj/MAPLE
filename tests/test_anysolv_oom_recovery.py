"""Out-of-memory recovery of the AnySolv correction (model-free, CPU).

Regression for the 2026-12-16 benchmark: UMA + AnySolv E+F failed at 323 atoms
and the composite Hessian at 163 atoms on an 8 GB GPU because AnySolv keeps
every edge activation and its Hessian had no fallback.  Properties locked here:

* checkpointing is switched on only for upstream blocks that expose the
  attribute, exactly once (idempotent);
* an out-of-memory error is retried once with checkpointing; any other error,
  or a second out-of-memory error, propagates unchanged;
* when the analytic Hessian still does not fit, the central-difference
  fallback reproduces the analytic Hessian of the same forces, is symmetric,
  and is counted so the frequency output names the method.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase import Atoms

from maple.function.calculator.extra_correction import anysolv as module
from maple.function.calculator.extra_correction.anysolv import AnySolvCorrection


class _Block(torch.nn.Module):
    def __init__(self, checkpoint_size=None):
        super().__init__()
        self.activation_checkpoint_chunk_size = checkpoint_size


class _Model(torch.nn.Module):
    def __init__(self, second_checkpoint=None):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block(), _Block(second_checkpoint)])
        self.other = torch.nn.Linear(1, 1)  # no checkpoint attribute: untouched


def _oom():
    return RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")


def _correction(model=None):
    corr = AnySolvCorrection.__new__(AnySolvCorrection)
    corr._model = model if model is not None else _Model()
    corr.device = "cpu"
    corr.execution_mode = "general"
    corr.hessian_fallbacks = 0
    return corr


def test_checkpointing_is_targeted_and_does_not_leak_to_shared_model():
    model = _Model(second_checkpoint=256)
    corr = _correction(model)
    other = _correction(model)

    def run():
        if model.blocks[0].activation_checkpoint_chunk_size is None:
            raise _oom()
        assert model.blocks[1].activation_checkpoint_chunk_size == 256
        assert not hasattr(model.other, "activation_checkpoint_chunk_size")

    with pytest.warns(RuntimeWarning):
        corr._with_checkpointing_retry(run)
    assert other._with_checkpointing_retry(lambda: model.blocks[0].activation_checkpoint_chunk_size) is None
    assert model.blocks[1].activation_checkpoint_chunk_size == 256
    corr.reset_job_state()
    assert corr._with_checkpointing_retry(lambda: model.blocks[0].activation_checkpoint_chunk_size) is None


def test_oom_is_retried_once_with_checkpointing():
    corr = _correction()
    calls = []

    def run():
        calls.append(corr._model.blocks[0].activation_checkpoint_chunk_size)
        if calls[-1] is None:
            raise _oom()
        return "ok"

    with pytest.warns(RuntimeWarning, match="activation checkpointing"):
        assert corr._with_checkpointing_retry(run) == "ok"
    assert calls == [None, module._CHECKPOINT_EDGE_CHUNK]
    assert corr._model.blocks[0].activation_checkpoint_chunk_size is None
    calls.clear()
    assert corr._with_checkpointing_retry(run) == "ok"
    assert calls == [module._CHECKPOINT_EDGE_CHUNK]


@pytest.mark.parametrize("error", [ValueError("bad input"), RuntimeError("shape mismatch")])
def test_non_memory_errors_are_never_masked(error):
    corr = _correction()

    def run():
        raise error

    with pytest.raises(type(error), match=str(error)):
        corr._with_checkpointing_retry(run)
    assert corr._model.blocks[0].activation_checkpoint_chunk_size is None


def test_second_oom_propagates():
    corr = _correction()

    def run():
        raise _oom()

    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match="out of memory"):
        corr._with_checkpointing_retry(run)
    assert corr._model.blocks[0].activation_checkpoint_chunk_size is None


def _quadratic(seed=0, n_atoms=4):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3 * n_atoms, 3 * n_atoms))
    k = a @ a.T / (3 * n_atoms)  # symmetric force constants, Hartree/Angstrom^2
    atoms = Atoms("C" * n_atoms, positions=rng.normal(size=(n_atoms, 3)))
    atoms.info.update(charge=0, mult=1)
    return atoms, k, atoms.get_positions().reshape(-1).copy()


def test_fd_fallback_matches_analytic_hessian_of_the_same_forces():
    atoms, k, x0 = _quadratic()
    corr = _correction()

    def forces(member):  # F = -K (x - x0): exact for central differences
        return -(k @ (member.get_positions().reshape(-1) - x0)).reshape(-1, 3)

    corr.evaluate_batch = lambda members, need_forces=True: (
        [0.0] * len(members), [forces(m) for m in members])
    hessian = corr._central_difference_hessian(atoms)
    np.testing.assert_allclose(hessian, k, atol=1e-9)
    np.testing.assert_array_equal(hessian, hessian.T)


def test_fd_fallback_moves_fixed_atoms_too():
    from ase.constraints import FixAtoms

    atoms, k, x0 = _quadratic(seed=1)
    atoms.set_constraint(FixAtoms(indices=[0]))
    corr = _correction()
    corr.evaluate_batch = lambda members, need_forces=True: (
        [0.0] * len(members),
        [-(k @ (m.get_positions().reshape(-1) - x0)).reshape(-1, 3) for m in members])
    # Constraints are applied by the caller; the correction Hessian is the full one.
    np.testing.assert_allclose(corr._central_difference_hessian(atoms), k, atol=1e-9)


def test_hessian_oom_falls_back_and_is_counted(monkeypatch):
    atoms, k, x0 = _quadratic(seed=2)
    corr = _correction()
    corr._general_model_for_hessian = lambda: corr._model
    corr._analytic_hessian = lambda member: (_ for _ in ()).throw(_oom())
    corr.evaluate_batch = lambda members, need_forces=True: (
        [0.0] * len(members),
        [-(k @ (m.get_positions().reshape(-1) - x0)).reshape(-1, 3) for m in members])
    with pytest.warns(RuntimeWarning, match="central differences"):
        hessian = corr.evaluate_hessian(atoms)
    np.testing.assert_allclose(hessian, k, atol=1e-9)
    assert corr.hessian_fallbacks == 1

    from maple.function.dispatcher.frequency.frequency import _hessian_description

    class _Calc:
        hessian = "analytic"
        hessian_fallbacks = 0
        additive_correction = corr

    text = _hessian_description(_Calc(), None)
    assert "AnySolv correction part of 1 Hessian(s)" in text
    assert "1 Hessian(s) in this job ran out of memory" not in text  # UMA part was analytic

    from maple.function.calculator.set_calculator import _reset_cached_calculator

    class _Cached:
        hessian_fallbacks = 2
        additive_correction = corr

    cached = _Cached()
    _reset_cached_calculator(cached)  # a cached calculator starts each job at zero
    assert cached.hessian_fallbacks == 0 and corr.hessian_fallbacks == 0


def test_fast_backends_never_switch_on_checkpointing():
    corr = _correction()
    corr.execution_mode = "fast_pt_fp32"

    def run():
        raise _oom()

    with pytest.raises(RuntimeError, match="out of memory"):
        corr._with_checkpointing_retry(run)
    assert corr._model.blocks[0].activation_checkpoint_chunk_size is None


def test_hessian_oom_never_switches_on_checkpointing():
    atoms, k, x0 = _quadratic(seed=3)
    corr = _correction()
    corr._general_model_for_hessian = lambda: corr._model
    corr._analytic_hessian = lambda member: (_ for _ in ()).throw(_oom())
    corr.evaluate_batch = lambda members, need_forces=True: (
        [0.0] * len(members),
        [-(k @ (m.get_positions().reshape(-1) - x0)).reshape(-1, 3) for m in members])
    with pytest.warns(RuntimeWarning, match="central differences"):
        corr.evaluate_hessian(atoms)
    assert corr._model.blocks[0].activation_checkpoint_chunk_size is None


def test_hessian_non_memory_error_propagates():
    atoms, *_ = _quadratic()
    corr = _correction()
    corr._general_model_for_hessian = lambda: corr._model
    corr._analytic_hessian = lambda member: (_ for _ in ()).throw(ValueError("domain"))
    with pytest.raises(ValueError, match="domain"):
        corr.evaluate_hessian(atoms)
    assert corr.hessian_fallbacks == 0
