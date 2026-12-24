"""The official FP64 model must not borrow the process default or leak it."""

from contextlib import nullcontext
import os

import numpy as np
import pytest
import torch
from ase.build import molecule

from maple.solvation.experimental.cuda_execution import (
    cuda_model_execution, prepare_cuda_execution,
)
from maple.solvation.models.mace_polar import build_official_mace_polar_1_m_adapter
from maple.solvation.models.mace_polar_torch import MACEPolarTorchGraphAdapter


@pytest.fixture(scope="module")
def official():
    if os.environ.get("MAPLE_ROUTE2_REAL_MACEPOL") != "1":
        pytest.skip("requires the official MACE-POLAR checkpoint")
    device = os.environ.get("MAPLE_ROUTE2_MACE_DEVICE", "cpu")
    if device.startswith("cuda"):
        prepare_cuda_execution()
    with (cuda_model_execution() if device.startswith("cuda") else nullcontext()):
        model = build_official_mace_polar_1_m_adapter(
            device=device, checkpoint_path=os.environ["ROUTE2_MACE_CHECKPOINT"], torch_graph=True,
        )
        atoms = molecule("H2O")
        atoms.info.update(charge=0, mult=1)
        yield model, atoms


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("stage", ["config_from_atoms", "from_config", "from_data_list"])
def test_graph_construction_failure_never_changes_ambient_dtype(official, monkeypatch, batch, stage):
    from mace import data
    from mace.tools import torch_geometric

    model, atoms = official
    adapter = MACEPolarTorchGraphAdapter(model)
    original = torch.get_default_dtype()
    setters = []
    set_dtype = torch.set_default_dtype

    def record(dtype):
        setters.append(dtype)
        set_dtype(dtype)

    def fail(*args, **kwargs):
        raise ArithmeticError("injected graph failure")

    owner = {"config_from_atoms": data, "from_config": data.AtomicData,
             "from_data_list": torch_geometric.Batch}
    monkeypatch.setattr(owner[stage], stage, fail)
    try:
        set_dtype(torch.float32)
        monkeypatch.setattr(torch, "set_default_dtype", record)
        with pytest.raises(ArithmeticError, match="injected graph failure"):
            if batch:
                coordinates = torch.tensor(
                    np.stack([atoms.positions] * 2), dtype=torch.float64, device=model.device,
                )
                adapter.energy_source_torch_batch([atoms, atoms.copy()], coordinates)
            else:
                model.evaluate_vacuum(atoms, need_forces=True)
        assert torch.get_default_dtype() is torch.float32
        assert not setters
        assert not torch.overrides.has_torch_function((atoms,))
    finally:
        set_dtype(original)


def test_fp64_local_field_and_zero_field_are_independent_of_ambient_dtype(official):
    model, atoms = official
    gradient = np.array([0.011, -0.006, 0.009])
    field = np.column_stack(((atoms.positions - atoms.positions.mean(0)) @ gradient,
                             np.tile(gradient, (len(atoms), 1))))
    direction = field / np.linalg.norm(field)
    initial = torch.get_default_dtype()
    config = model.configuration_sha256()
    answers = []
    try:
        for dtype in (torch.float32, torch.float64):
            torch.set_default_dtype(dtype)

            def sample(values):
                return model.evaluate_source(atoms, values, need_fixed_field_forces=True)

            vacuum = model.evaluate_vacuum(atoms, need_forces=True)
            measured = sample(field)
            response = model.source_jvp(atoms, field, direction)
            h = 1e-5
            numerical = (sample(field + h * direction).source
                         - sample(field - h * direction).source) / (2 * h)
            np.testing.assert_allclose(response, numerical, atol=1e-6, rtol=0)
            assert torch.get_default_dtype() is dtype
            assert model.configuration_sha256() == config
            answers.append((vacuum.energy_eV, vacuum.forces_eV_per_A, measured.source,
                            measured.fixed_field_forces_eV_per_A, response))
    finally:
        torch.set_default_dtype(initial)
    for first, second in zip(*answers, strict=True):
        np.testing.assert_allclose(first, second, atol=1e-10, rtol=0)


def test_fp64_owner_is_presealed_and_rejects_foreign_hooks(official):
    model, atoms = official
    identity = model.precision_identity()
    assert identity["policy_id"] == "mace-polar-local-fp64-factories-v1"
    assert identity["buffers_sha256"] == "c422da4bd9a1bcad3f4b1a63b1d94913f62e590dd7f277dfc676dda67c6a0199"
    owner = model._calculator.model.electric_potential_descriptor.realspace_features
    called = []
    handle = owner.operator.register_forward_pre_hook(lambda *a: called.append(True))
    try:
        with pytest.raises(RuntimeError, match="hook"):
            model.evaluate_vacuum(atoms, need_forces=False)
        assert not called
    finally:
        handle.remove()
    assert model.precision_identity() == identity


def _feature_operator():
    from graph_longrange.realspace_electrostatics import (
        RealSpaceFiniteDifferenceElectrostaticFeatures,
    )

    # Recreate the released FP32 checkpoint buffers, then widen exactly once.
    return RealSpaceFiniteDifferenceElectrostaticFeatures(
        1, 1.5, 1, [1.5, 3.0], include_self_interaction=False,
    ).float().double().eval()


def _features():
    from maple.solvation.models.runtime.polar_fp64 import FP64Features

    return FP64Features(_feature_operator())


@pytest.mark.parametrize("n", [3, 5])
def test_workspace_preserves_the_fp64_value_gradient_and_mixed_directional_derivatives(n):
    rng = np.random.default_rng(910 + n)
    x = torch.tensor(rng.normal(size=(n, 3)), dtype=torch.float64, requires_grad=True)
    q = torch.tensor(rng.uniform(-0.2, 0.2, size=(n, 1, 4)), dtype=torch.float64, requires_grad=True)
    batch = torch.zeros(n, dtype=torch.long)
    owner, reference = _features(), _feature_operator()

    def derivatives(op):
        values, self_terms, unused = op(q, x, batch)
        assert unused is None and values.dtype == self_terms.dtype == torch.float64
        loss = values.square().sum() + self_terms.sum()
        dx, dq = torch.autograd.grad(loss, (x, q), create_graph=True)
        vector = (x.detach() * dx).sum() + (q.detach() * dq).sum()
        hx, hq = torch.autograd.grad(vector, (x, q))
        return values, self_terms, dx, dq, hx, hq

    initial = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        expected = derivatives(reference)
        torch.set_default_dtype(torch.float32)
        actual = derivatives(owner)
        assert torch.get_default_dtype() is torch.float32
    finally:
        torch.set_default_dtype(initial)
    for observed, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, target, rtol=1e-10, atol=1e-10)


def test_workspace_is_private_and_rejects_mutation():
    first, second = _features(), _features()
    assert first.identity() == second.identity()
    assert first.operator.get_buffer("x").data_ptr() != second.operator.get_buffer("x").data_ptr()
    first.operator.get_buffer("x").add_(0.01)
    with pytest.raises(RuntimeError, match="drift"):
        first.identity()
    assert second.identity() == _features().identity()


@pytest.mark.parametrize("defect", ["class", "width", "parameter", "buffer", "source", "override"])
def test_unqualified_fp64_stencil_is_rejected(defect, monkeypatch):
    from maple.solvation.models.runtime import polar_fp64 as fp

    op = _feature_operator()
    if defect == "class":
        op = torch.nn.Identity()
    elif defect == "width":
        op.density_smearing_width *= 1.01
    elif defect == "parameter":
        op.register_parameter("trainable", torch.nn.Parameter(torch.ones(1)))
    elif defect == "buffer":
        op.get_buffer("x").add_(0.001)
    elif defect == "source":
        monkeypatch.setattr(fp, "file_sha256_stat_cached", lambda path: "f" * 64)
    else:
        monkeypatch.setattr(op, "call_density_1_feats_1", lambda *args: None)
    with pytest.raises((ValueError, RuntimeError)):
        fp.FP64Features(op)


@pytest.mark.parametrize("defect", ["nan", "shape", "dtype", "batch", "device"])
def test_fp64_input_guard(defect):
    op = _features()
    x = torch.zeros(3, 3, dtype=torch.float64)
    q = torch.zeros(3, 1, 4, dtype=torch.float64)
    batch = torch.zeros(3, dtype=torch.long)
    if defect == "nan":
        q[0, 0, 0] = float("nan")
    elif defect == "shape":
        x = x[:-1]
    elif defect == "dtype":
        q = q.float()
    elif defect == "batch":
        batch = batch.float()
    else:
        x = x.to("meta")
    with pytest.raises(ValueError):
        op(q, x, batch)


def test_rebinding_both_owner_references_cannot_reuse_the_seal(official, monkeypatch):
    from copy import deepcopy
    from maple.solvation.models.runtime.polar_fp64 import FP64Features

    model, _ = official
    calc = model._calculator
    replacement = FP64Features(deepcopy(calc._fp64_features.operator))
    monkeypatch.setattr(calc, "_fp64_features", replacement)
    monkeypatch.setattr(calc.model.electric_potential_descriptor, "realspace_features", replacement)
    with pytest.raises(RuntimeError, match="owner"):
        model.configuration_sha256()


def test_global_module_hooks_cannot_run_inside_precision_boundary():
    owner = _features()
    handle = torch.nn.modules.module.register_module_forward_pre_hook(lambda *args: None)
    try:
        with pytest.raises(RuntimeError, match="hook"):
            owner.identity()
    finally:
        handle.remove()


@pytest.mark.parametrize("name, value", [("use_compile", True), ("pad_num_edges", 2), ("pad_num_atoms", 1)])
def test_registered_fp64_graph_fails_closed_on_padding_or_compile(official, monkeypatch, name, value):
    model, atoms = official
    monkeypatch.setattr(model._calculator._mace, name, value)
    with pytest.raises(RuntimeError, match="unpadded"):
        model.evaluate_source(atoms, np.zeros((len(atoms), 4)), need_fixed_field_forces=False)


@pytest.mark.parametrize("count", [0, 2])
def test_workspace_promotion_count_is_a_contract(monkeypatch, count):
    from maple.solvation.models.runtime.polar_fp64 import _FeatureWorkspace

    owner = _features()
    invoke = _FeatureWorkspace.__torch_function__

    def miscount(self, func, types, args=(), kwargs=None):
        result = invoke(self, func, types, args, kwargs)
        if func is torch.zeros and (kwargs or {}).get("dtype") is torch.float32:
            self.promoted = count
        return result

    monkeypatch.setattr(_FeatureWorkspace, "__torch_function__", miscount)
    x = torch.ones(3, 3, dtype=torch.float64)
    q = torch.ones(3, 1, 4, dtype=torch.float64)
    initial = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with pytest.raises(RuntimeError, match="inventory"):
            owner(q, x, torch.zeros(3, dtype=torch.long))
        assert torch.get_default_dtype() == torch.float32
        assert not torch.overrides.has_torch_function((x, q))
    finally:
        torch.set_default_dtype(initial)


def test_direct_fp64_local_field_and_fp32_graph_interleaving(official):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from maple.solvation.api.scalar_registry import MACE_POLAR_REALSPACE_NODE_FP64_V2
    from maple.solvation.models.mace_polar_fp32 import build_official_mace_polar_fp32_adapter

    first, atoms = official
    checkpoint = os.environ.get("ROUTE2_MACE_CHECKPOINT")
    second = build_official_mace_polar_1_m_adapter(
        device=first.device, checkpoint_path=checkpoint, torch_graph=True,
    )
    mixed = build_official_mace_polar_fp32_adapter(
        device=first.device, checkpoint_path=checkpoint,
        energy_accumulation_policy_id=MACE_POLAR_REALSPACE_NODE_FP64_V2,
    )
    assert first.configuration_sha256() == second.configuration_sha256()
    assert first._calculator._fp64_features is not second._calculator._fp64_features
    assert mixed._graph._calculator._fp64_features is None
    field = np.random.default_rng(7).normal(size=(len(atoms), 4)) * 0.01
    before = torch.get_default_dtype(), torch.nn.Module.__call__

    def evaluate(i):
        molecule_copy = atoms.copy()
        if i == 2:
            x = torch.tensor(molecule_copy.positions, dtype=torch.float32, device=first.device,
                             requires_grad=True)
            energy, source = mixed.energy_source_torch(molecule_copy, x)
            derivative, = torch.autograd.grad(energy, x)
            outputs = tuple(t.detach().cpu().numpy() for t in (energy, source, derivative))
        else:
            state = (first, second)[i].evaluate_source(
                molecule_copy, field if i == 0 else -field, need_fixed_field_forces=True,
            )
            assert state.fixed_field_forces_eV_per_A is not None
            outputs = state.source, state.fixed_field_forces_eV_per_A
        assert before == (torch.get_default_dtype(), torch.nn.Module.__call__)
        assert not torch.overrides.has_torch_function((molecule_copy,))
        return outputs

    expected = [evaluate(i) for i in range(3)]
    start = Barrier(3, timeout=60)

    def concurrent(i):
        for _ in range(3):
            start.wait()
            for got, ref in zip(evaluate(i), expected[i], strict=True):
                scale = max(1.0, float(np.max(np.abs(ref))))
                limit = 1e-10 if i != 2 else float(100 * np.finfo(np.float32).eps * scale)
                np.testing.assert_allclose(got, ref, atol=limit, rtol=0)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(concurrent, range(3)))


def test_foreign_torch_mode_cannot_enter_either_local_owner():
    from types import SimpleNamespace

    class Foreign(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            raise AssertionError(f"A foreign mode saw {func!r}")

    feature = _features()
    positions = torch.ones(3, 3, dtype=torch.float64)
    source = torch.ones(3, 1, 4, dtype=torch.float64)
    batch = torch.zeros(3, dtype=torch.long)
    calculator = SimpleNamespace(
        use_compile=False, pad_num_atoms=0, pad_num_edges=0, default_dtype="float64",
    )
    with Foreign():
        with pytest.raises(RuntimeError, match="Foreign Torch"):
            feature(source, positions, batch)
        with pytest.raises(RuntimeError, match="Foreign Torch"):
            feature.graph_context(calculator)
    assert not torch.overrides.has_torch_function((positions,))


@pytest.mark.parametrize("dependency", [
    "mace.tools.torch_geometric.data", "mace.tools.torch_geometric.batch",
    "mace.data.atomic_data", "mace.data.neighborhood", "mace.tools.utils",
    "mace.tools.scatter", "graph_longrange.utils", "graph_longrange.gto_utils",
])
def test_changed_graph_dependency_invalidates_the_precision_owner(dependency, monkeypatch):
    from importlib import import_module
    from pathlib import Path

    from maple.solvation.models.runtime import polar_fp64 as fp

    feature = _features()
    code = import_module(dependency).__file__
    assert code is not None
    original = fp.file_sha256_stat_cached

    def changed(path):
        return "9" * 64 if path == Path(code) else original(path)

    monkeypatch.setattr(fp, "file_sha256_stat_cached", changed)
    with pytest.raises(RuntimeError, match="source"):
        feature.identity()


def test_factory_scope_uses_the_pinned_inventory_and_bypasses_ambient_double(official, monkeypatch):
    from maple.solvation.models.runtime.polar_fp64 import _FeatureWorkspace

    model, atoms = official
    observations = []
    leave = _FeatureWorkspace.__exit__

    def observe(self, *args):
        observations.append((self.promoted, self.double, torch.get_default_dtype()))
        return leave(self, *args)

    monkeypatch.setattr(_FeatureWorkspace, "__exit__", observe)
    initial = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        model.evaluate_vacuum(atoms, need_forces=False)
        assert observations and set(observations) == {(1, 2, torch.float32)}
        observations.clear()
        torch.set_default_dtype(torch.float64)
        model.evaluate_vacuum(atoms, need_forces=False)
        assert not observations
    finally:
        torch.set_default_dtype(initial)
