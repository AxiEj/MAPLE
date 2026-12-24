"""AnySolvCorrection checks that need no checkpoint: source pinning and state."""

import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from maple.function.calculator.extra_correction import anysolv


def test_missing_and_modified_source_files_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing"):
        anysolv._validate_source(tmp_path)
    for relative in anysolv.ANYSOLV_SOURCE_SHA256:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("not the pinned file")
    with pytest.raises(ValueError, match="does not match revision"):
        anysolv._validate_source(tmp_path)


def test_missing_checkpoint_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        anysolv.AnySolvCorrection("water", tmp_path, model_path=tmp_path / "none.pt")


def _atoms(**info):
    atoms = Atoms("OH2", positions=[[0, 0, 0], [0, 0.76, -0.48], [0, -0.76, -0.48]])
    atoms.info.update(info)
    return atoms


def test_state_follows_the_gas_backend_resolution():
    state = anysolv.AnySolvCorrection._state
    assert state(_atoms()) == (0, 1)
    assert state(_atoms(charge=0, total_charge=-1, mult=2)) == (-1, 2)  # total_charge wins
    assert state(_atoms(charge=1, multiplicity=3)) == (1, 3)
    with pytest.raises(ValueError, match="integer total charge"):
        state(_atoms(charge=0.5))
    with pytest.raises(ValueError, match="multiplicity"):
        state(_atoms(mult=0))


@dataclass
class _RegressionConfig:
    forces: bool = True
    hessian: bool = True


class _SharedModel:
    """Controllable shared model used to expose process-global state overlap."""

    def __init__(self):
        self.backbone = SimpleNamespace(regress_config=_RegressionConfig())
        self.output_heads = {"efs": SimpleNamespace(regress_config=_RegressionConfig())}
        self.block = SimpleNamespace(activation_checkpoint_chunk_size=None)
        self.roles = threading.local()
        self.owner_entered = threading.Event()
        self.peer_entered = threading.Event()
        self.owner_observed = threading.Event()
        self.observations = {}

    def modules(self):
        return (self, self.block)

    def __call__(self, data):
        role = self.roles.value
        if role in {"force", "checkpoint"}:
            self.owner_entered.set()
        if role in {"energy", "hessian", "observer"}:
            self.peer_entered.set()
        if role in {"force", "checkpoint"}:
            self.peer_entered.wait(timeout=0.5)
            self.observations[role] = self._state()
            self.owner_observed.set()
        elif role in {"energy", "hessian"}:
            self.owner_observed.wait(timeout=0.5)
        elif role == "observer":
            self.observations[role] = self._state()
        elif role == "failure":
            raise RuntimeError("deliberate shared-model failure")

        positions = data["pos"]
        energy = positions.square().sum().reshape(1)
        return {"energy": energy, "forces": -2 * positions}

    def _state(self):
        return {
            "forces": self.backbone.regress_config.forces,
            "hessian": self.backbone.regress_config.hessian,
            "checkpoint": self.block.activation_checkpoint_chunk_size,
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "precision": torch.get_float32_matmul_precision(),
        }


def _fake_correction(model, *, tf32=False, checkpoint=False):
    class ToyCorrection(anysolv.AnySolvCorrection):
        def _build_batch_data(self, atoms_list, cutoff=6.0, max_neighbors=300):
            positions = np.concatenate([member.get_positions() for member in atoms_list])
            return {"pos": torch.as_tensor(positions, dtype=torch.float32)}

    correction = object.__new__(ToyCorrection)
    correction._model = model
    correction.execution_mode = "general"
    correction._checkpoint_blocks = (model.block,) if checkpoint else ()
    correction.device = "cpu"
    correction.tf32 = tf32
    correction._rmsd = 1.0
    correction._mean = 0.0
    correction._batch_cap = 64
    correction.hessian_chunk = 1
    correction.hessian_fallbacks = 0

    return correction


def _call_as(model, role, call):
    model.roles.value = role
    try:
        return call()
    finally:
        del model.roles.value


def _global_precision_state():
    return (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_float32_matmul_precision(),
    )


def _toy_gradient():
    """E = sum(x^4) + x.A.x/2 -> H = diag(12 x^2) + A (closed form)."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(12, generator=generator, dtype=torch.float64).requires_grad_(True)
    a = torch.randn(12, 12, generator=generator, dtype=torch.float64)
    a = 0.5 * (a + a.T)
    energy = (x ** 4).sum() + 0.5 * x @ a @ x
    (gradient,) = torch.autograd.grad(energy, x, create_graph=True)
    expected = torch.diag(12 * x.detach() ** 2) + a
    return gradient, x, expected.numpy()


@pytest.mark.parametrize("chunk", [None, 1, 5, 12, 64])
def test_hessian_rows_match_closed_form(chunk):
    gradient, x, expected = _toy_gradient()
    rows = anysolv.hessian_rows(gradient, x, chunk).detach().numpy()
    np.testing.assert_allclose(rows, expected, rtol=0, atol=1e-12)


def test_hessian_rows_halve_on_out_of_memory(monkeypatch):
    gradient, x, expected = _toy_gradient()
    real, sizes = anysolv._rows_vmapped, []

    def limited(gradient, positions, index):
        sizes.append(len(index))
        if len(index) > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB (simulated)")
        return real(gradient, positions, index)

    monkeypatch.setattr(anysolv, "_rows_vmapped", limited)
    with pytest.warns(RuntimeWarning, match="does not fit in memory"):
        rows = anysolv.hessian_rows(gradient, x, 8).detach().numpy()
    np.testing.assert_allclose(rows, expected, rtol=0, atol=1e-12)
    assert sizes[:3] == [8, 4, 2]


def test_hessian_rows_fall_back_to_row_loop_without_vmap_rule(monkeypatch):
    gradient, x, expected = _toy_gradient()

    def unsupported(*args):
        raise RuntimeError("Batching rule not implemented for aten::index_reduce_ (simulated)")

    monkeypatch.setattr(anysolv, "_rows_vmapped", unsupported)
    with pytest.warns(RuntimeWarning, match="cannot be vmapped"):
        rows = anysolv.hessian_rows(gradient, x, 8).detach().numpy()
    np.testing.assert_allclose(rows, expected, rtol=0, atol=1e-12)


def test_single_row_out_of_memory_is_raised(monkeypatch):
    gradient, x, _ = _toy_gradient()

    def no_memory(*args):
        raise RuntimeError("CUDA out of memory (simulated)")

    monkeypatch.setattr(anysolv, "_rows_vmapped", no_memory)
    with pytest.raises(RuntimeError, match="out of memory"), pytest.warns(RuntimeWarning):
        anysolv.hessian_rows(gradient, x, 2)


def test_matmul_precision_sets_and_restores_tf32():
    before = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
    with anysolv._matmul_precision(True):
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"
    with anysolv._matmul_precision(False):
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "highest"
    assert (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision()) == before


@pytest.mark.parametrize("peer_kind, shared", [
    ("energy", True), ("hessian", True), ("energy", False),
])
def test_force_is_isolated_from_mutating_evaluation(peer_kind, shared):
    model = _SharedModel()
    peer_model = model if shared else _SharedModel()
    peer_model.peer_entered = model.peer_entered
    peer_model.owner_observed = model.owner_observed
    force = _fake_correction(model, tf32=True)
    peer = _fake_correction(peer_model, tf32=False)
    before = _global_precision_state()

    def peer_call():
        if peer_kind == "energy":
            return peer.evaluate(_atoms(), need_forces=False)
        return peer.evaluate_hessian(_atoms())

    with ThreadPoolExecutor(max_workers=2) as pool:
        force_result = pool.submit(_call_as, model, "force", lambda: force.evaluate(_atoms()))
        assert model.owner_entered.wait(timeout=2)
        peer_result = pool.submit(_call_as, peer_model, peer_kind, peer_call)
        force_result.result(timeout=3)
        result = peer_result.result(timeout=3)

    assert model.observations["force"] == {
        "forces": True,
        "hessian": True,
        "checkpoint": None,
        "allow_tf32": True,
        "precision": "high",
    }
    if peer_kind == "hessian":
        assert result.shape == (9, 9)
    for instance in (model, peer_model):
        assert instance.backbone.regress_config == _RegressionConfig()
        assert instance.output_heads["efs"].regress_config == _RegressionConfig()
    assert _global_precision_state() == before


def test_shared_model_checkpoint_retry_is_isolated_from_batch_evaluation():
    model = _SharedModel()
    checkpoint = _fake_correction(model, checkpoint=True)
    observer = _fake_correction(model)

    with ThreadPoolExecutor(max_workers=2) as pool:
        checkpoint_result = pool.submit(
            _call_as,
            model,
            "checkpoint",
            lambda: checkpoint.evaluate_batch([_atoms()]),
        )
        assert model.owner_entered.wait(timeout=2)
        observer_result = pool.submit(
            _call_as, model, "observer", lambda: observer.evaluate(_atoms())
        )
        checkpoint_result.result(timeout=3)
        observer_result.result(timeout=3)

    assert model.observations["observer"]["checkpoint"] is None
    assert model.block.activation_checkpoint_chunk_size is None


def test_transient_shared_model_state_is_restored_after_public_api_failure():
    model = _SharedModel()
    correction = _fake_correction(model, tf32=True, checkpoint=True)
    before = _global_precision_state()

    with pytest.raises(RuntimeError, match="deliberate shared-model failure"):
        _call_as(
            model,
            "failure",
            lambda: correction.evaluate(_atoms(), need_forces=False),
        )

    assert model.backbone.regress_config == _RegressionConfig()
    assert model.output_heads["efs"].regress_config == _RegressionConfig()
    assert model.block.activation_checkpoint_chunk_size is None
    assert _global_precision_state() == before


def test_clear_calculator_cache_releases_shared_anysolv_models():
    from maple.function.calculator.set_calculator import clear_calculator_cache

    model = _SharedModel()
    reference = weakref.ref(model)
    anysolv._MODELS[("source", "checkpoint", "cpu")] = model
    del model

    clear_calculator_cache()
    gc.collect()

    assert reference() is None


@pytest.mark.parametrize("options", [{"hessian_chunk": 0}, {"hessian_chunk": True},
                                     {"hessian_chunk": "8"}, {"tf32": "yes"}])
def test_invalid_speed_options_are_refused(tmp_path, options):
    with pytest.raises(ValueError, match="hessian_chunk|tf32"):
        anysolv.AnySolvCorrection("water", tmp_path, model_path=tmp_path / "x.pt", **options)


@pytest.mark.parametrize("fail", [False, True])
def test_compiled_model_cannot_change_the_next_jobs_recompile_limit(fail):
    from torch._dynamo import config

    class CompilingModel(_SharedModel):
        def __call__(self, data):
            # Pinned AnySolvModel._prepare sets this on its first forward.
            config.recompile_limit = 32
            if fail:
                raise RuntimeError("lazy compile failure")
            return super().__call__(data)

    model = CompilingModel()
    correction = _fake_correction(model)
    correction.execution_mode = "fast_gpu_fp32"
    correction.solvent = "water"
    correction._merged_state = None
    with config.patch(recompile_limit=9):
        if fail:
            with pytest.raises(RuntimeError, match="lazy compile failure"):
                correction.evaluate(_atoms())
        else:
            _call_as(model, "observer", lambda: correction.evaluate(_atoms()))
        assert config.recompile_limit == 9
