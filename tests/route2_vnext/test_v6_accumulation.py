"""Versioned zero-field energy accumulation without changing the FP32 model."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from maple.solvation.models import mace_polar_torch as graph


def _system(x):
    count, n = x.shape[:2]
    ref = torch.tensor([-2100.0, -2118.0])
    local = x[..., 0].square()
    short = local.sum(1)
    electronic = x[..., 1].sum(1) * 0.5
    electrostatic = x[..., 2].double().sum(1) * 0.25
    batch = {
        "positions": x.reshape(-1, 3),
        "batch": torch.arange(count).repeat_interleave(n),
        "node_attrs": torch.eye(n).repeat(count, 1),
        "head": torch.zeros(count, dtype=torch.long),
        "external_field": torch.zeros((count, 3)),
    }
    model = SimpleNamespace(atomic_energies_fn=lambda attrs: (attrs @ ref)[:, None])
    output = {
        "energy": ref.sum() + short + electronic + electrostatic,
        "node_energy": (local.double() + ref.double()).flatten(),
        "interaction_energy": short,
        "electron_energy": electronic,
        "electrostatic_energy": electrostatic,
        "external_field": torch.zeros((count, 3)),
    }
    return model, batch, output


def _ledger(x, *, damage=None):
    model, batch, out = _system(x)
    if damage is not None:
        damage(batch, out)
    return graph._fp64_node_energy(model, batch, out, x.shape[0], x.shape[1])


def test_large_offset_does_not_erase_local_force_or_mix_batch_members():
    x = torch.tensor([[[0.125, 0., 0.], [0., 0., 0.]],
                      [[0.25, 0.5, 0.25], [0., 0., 0.]]], requires_grad=True)
    e = _ledger(x)
    assert e.dtype == torch.float64
    torch.testing.assert_close(e, torch.tensor([-4217.984375, -4217.625], dtype=torch.float64),
                               rtol=0, atol=0)
    raw = _system(x)[2]["energy"]
    grad, = torch.autograd.grad(e[0], x, create_graph=True)
    legacy, = torch.autograd.grad(raw[0], x)
    torch.testing.assert_close(grad, legacy, rtol=0, atol=0)
    assert torch.count_nonzero(grad[1]) == 0
    h, = torch.autograd.grad(grad[0, 0, 0], x)
    assert h[0, 0, 0] == 2.0 and torch.count_nonzero(h[1]) == 0
    delta = torch.zeros_like(x)
    delta[0, 0, 0] = 2**-12
    plus, minus = x + delta, x - delta
    assert _system(plus)[2]["energy"][0] == _system(minus)[2]["energy"][0]
    assert (_ledger(plus)[0] - _ledger(minus)[0]) / (2 * delta[0, 0, 0]) == grad[0, 0, 0]


@pytest.mark.parametrize("damage", [
    lambda b, o: o.pop("electron_energy"),
    lambda b, o: o.update(electrostatic_energy=o["electrostatic_energy"].float()),
    lambda b, o: o.update(electrostatic_energy=o["electrostatic_energy"].detach()),
    lambda b, o: o.update(electron_energy=o["electron_energy"] + 0.5),
    lambda b, o: o.update(node_energy=o["node_energy"] + 1.0),
    lambda b, o: o.update(node_energy=o["node_energy"].float()),
    lambda b, o: o.update(energy=o["energy"] * float("nan")),
    lambda b, o: o["external_field"].fill_(0.1),
    lambda b, o: b["external_field"].fill_(0.1),
    lambda b, o: b["batch"].fill_(0),
    lambda b, o: b["head"].fill_(1),
])
def test_incomplete_or_misbound_component_ledger_fails_closed(damage):
    x = torch.ones((2, 2, 3), dtype=torch.float32, requires_grad=True)
    with pytest.raises((ValueError, RuntimeError), match="MACE-POLAR"):
        _ledger(x, damage=damage)


def test_v6_force_record_requires_complete_mixed_identity_and_exact_sum():
    from maple.solvation.derivatives.analytic import AnalyticForceEvaluation

    profile = "pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v6"
    record = AnalyticForceEvaluation(
        energy_eV=-4217.75,
        forces_eV_per_A=np.zeros((2, 3)),
        geometry_sha256="a" * 64, model_input_sha256="b" * 64, configuration_sha256="c" * 64,
        scalar_contract_id="route2-experimental-" + profile, device="cpu",
        provider_id="maple.pure-macepolar-frozen-ddpcm-smooth-cds.torch-v6", profile_id=profile,
        verification_evidence_id="route2-pure-macepolar-torch-fp32-v6-explicit-numerics-v1",
        computation_dtype="float32",
        component_energies_eV={"vacuum": -4218., "ddpcm": 0.5, "cds": -0.25},
    )
    assert record.energy_accumulation_dtype == "float64"
    assert record.energy_accumulation_policy_id == "mace-polar-realspace-node-fp64-v2"
    for wrong in ({"provider_id": None}, {"device": "cuda:0"}, {"energy_eV": -4218.},
                  {"verification_evidence_id": "route2-pure-macepolar-torch-fp32-v6-engineering-tests"},
                  {"verification_evidence_id": "wrong"}, {"computation_dtype": "float64"}):
        with pytest.raises(ValueError):
            replace(record, evaluation_sha256="", **wrong)


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("v5", float(torch.tensor(1.0, dtype=torch.float32))),
        ("v6", 1.0 + 2.0**-24),
    ],
)
def test_solvation_energy_uses_versioned_term_accumulation(version, expected):
    """V6 casts each FP32 solvent term before summing; V5 stays unchanged."""
    from maple.solvation.experimental.mace_polar_torch import MACEPolarTorchPES

    terms = {
        "ddpcm": torch.tensor(1.0, dtype=torch.float32),
        "cds": torch.tensor(2.0**-24, dtype=torch.float32),
    }
    pes = SimpleNamespace(
        _version=version,
        _execution_context=nullcontext,
        _positions=lambda atoms, requires_grad: torch.zeros((1, 3)),
        _energy_components=lambda atoms, positions: (None, terms, None),
        configuration_sha256=lambda: "a" * 64,
    )

    observed = MACEPolarTorchPES.get_solvation_energy(pes, object())

    assert observed == expected


@pytest.mark.skipif(
    __import__("os").environ.get("MAPLE_ROUTE2_REAL_MACEPOL") != "1",
    reason="requires pinned MACE-POLAR checkpoint",
)
@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("choice", [None, "v5", "v6"])
def test_real_connected_reduction_matches_original_derivative(device, choice):
    from ase.build import molecule

    from maple.solvation.experimental.mace_polar_torch import (
        build_smd_mace_polar_torch_pes,
        torch_profile_name,
    )

    atoms = molecule("H2O")
    atoms.info.update(charge=0, mult=1)
    pes = build_smd_mace_polar_torch_pes(
        tuple(atoms.get_chemical_symbols()), device=device, solvent="water",
        profile=torch_profile_name(device.split(":")[0], choice) if choice else None,
    )
    assert pes.profile_id == torch_profile_name(device.split(":")[0], choice or "v6")
    second = atoms.copy()
    second.positions[1, 0] += 0.015
    from maple.solvation.models.mace_polar_fp32 import MACEPolarFP32Adapter
    assert isinstance(pes.model, MACEPolarFP32Adapter)
    calculator = pes.model._graph._calculator
    captured = []

    def capture(model, inputs, result):
        captured.append(result)

    with pes._execution_context(), calculator.model.register_forward_hook(capture):
        for members in (atoms, [atoms, second]):
            captured.clear()
            pos = pes._positions(members, requires_grad=True)
            total, terms, _ = pes._energy_components(members, pos)
            assert len(captured) == 1
            raw = captured[0]
            dtype = torch.float64 if choice in {None, "v6"} else torch.float32
            assert total.dtype == terms["vacuum"].dtype == dtype
            assert terms["ddpcm"].dtype == terms["cds"].dtype == pos.dtype == torch.float32
            legacy = raw["energy"].reshape_as(total) + terms["ddpcm"] + terms["cds"]
            new_grad, = torch.autograd.grad(total.sum(), pos, retain_graph=True)
            old_grad, = torch.autograd.grad(legacy.sum(), pos, retain_graph=True)
            tolerance = 100 * torch.finfo(pos.dtype).eps * max(1., float(old_grad.abs().max()))
            torch.testing.assert_close(new_grad, old_grad, atol=tolerance, rtol=0)
            if isinstance(members, list):
                first_grad, = torch.autograd.grad(total[0], pos)
                assert torch.count_nonzero(first_grad[1]) == 0


@pytest.mark.skipif(
    __import__("os").environ.get("MAPLE_ROUTE2_REAL_MACEPOL") != "1",
    reason="requires pinned MACE-POLAR checkpoint",
)
def test_v6_stencil_ownership_and_drift():
    from ase.build import molecule
    from maple.solvation.models.mace_polar_fp32 import build_official_mace_polar_fp32_adapter
    from maple.solvation.api.scalar_registry import MACE_POLAR_REALSPACE_NODE_FP64_V2

    legacy = build_official_mace_polar_fp32_adapter()
    old = legacy._graph._calculator.model.coulomb_energy.realspace_energy
    atoms = molecule("H2O")
    atoms.info.update(charge=0, mult=1)
    pos = torch.tensor(atoms.positions, dtype=torch.float32)
    baseline = legacy.energy_source_torch(atoms, pos)
    current = build_official_mace_polar_fp32_adapter(
        energy_accumulation_policy_id=MACE_POLAR_REALSPACE_NODE_FP64_V2
    )
    model = current._graph._calculator.model
    protected = model.coulomb_energy.realspace_energy
    assert protected.operator is not old
    assert protected.operator.x.dtype == torch.float64 and old.x.dtype == torch.float32
    assert current.energy_source_torch(atoms, pos)[0].dtype == torch.float64
    for observed, expected in zip(legacy.energy_source_torch(atoms, pos), baseline):
        torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    original = protected.operator.offset
    protected.operator.offset *= 2
    with pytest.raises(RuntimeError, match="stencil"):
        current.configuration_sha256()
    protected.operator.offset = original
    assert len(current.configuration_sha256()) == 64
    protected.operator.x.add_(0.001)
    with pytest.raises(RuntimeError, match="stencil"):
        current.energy_source_torch(atoms, pos)
    assert torch.get_default_dtype() == torch.float32


@pytest.mark.parametrize("peer", ["load", "forward", "reference"])
def test_checkpoint_fx_trace_excludes_other_mace_calls_and_releases_on_error(monkeypatch, peer):
    """Block one load inside MACE; no other module may enter the FX patch window."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    calculators = pytest.importorskip("mace.calculators")
    first, ready, entered, release = Event(), Event(), Event(), Event()
    before = torch.nn.Module.__call__

    def loader(*, model, **options):
        if model == "first.model":
            first.set()
            assert release.wait(5)
        else:
            entered.set()
        raise ValueError("intentional checkpoint failure")

    def load(path):
        with pytest.raises(RuntimeError, match="Unable to load official") as caught:
            graph.MACEPolCalculator("cpu", model_path=path)
        assert isinstance(caught.value.__cause__, ValueError)

    def evaluate():
        ready.set()
        if peer == "load":
            load("second.model")
        elif peer == "forward":
            calc = graph.MACEPolCalculator.__new__(graph.MACEPolCalculator)
            monkeypatch.setattr(calc, "model", object(), raising=False)
            evaluator = SimpleNamespace(forward_model=lambda *args: entered.set())
            monkeypatch.setattr(calc, "_long_range_evaluator", evaluator, raising=False)
            calc._model_forward({})
        else:
            model, batch, output = _system(torch.zeros(1, 2, 3))
            reference = model.atomic_energies_fn

            def atomic_energies(attrs):
                entered.set()
                return reference(attrs)

            model.atomic_energies_fn = atomic_energies
            graph._fp64_node_energy(model, batch, output, 1, 2)

    monkeypatch.setattr(calculators, "mace_polar", loader)
    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(load, "first.model")
        assert first.wait(5)
        other = pool.submit(evaluate)
        try:
            assert ready.wait(5)
            overlap = entered.wait(0.25)
        finally:
            release.set()
        owner.result(timeout=5)
        other.result(timeout=5)
    assert entered.is_set() and not overlap
    assert torch.nn.Module.__call__ is before


@pytest.mark.skipif(
    __import__("os").environ.get("MAPLE_ROUTE2_REAL_MACEPOL") != "1",
    reason="requires pinned MACE-POLAR checkpoint",
)
@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_real_concurrent_construction_does_not_leak_fx_state(device):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from ase.build import molecule
    from torch.fx import _symbolic_trace as fx

    from maple.solvation.experimental.mace_polar_torch import (
        build_smd_mace_polar_torch_pes, torch_profile_name,
    )

    # ASE lazily populates its shared molecule collection on the first lookup.
    water = molecule("H2O")
    water.info.update(charge=0, mult=1)
    start = Barrier(3, timeout=60)
    before = torch.nn.Module.__call__, fx.CURRENT_PATCHER, torch.get_default_dtype()

    def construct(version):
        atoms = water.copy()
        profile = torch_profile_name(device.split(":")[0], version)
        start.wait()
        pes = build_smd_mace_polar_torch_pes(
            tuple(atoms.get_chemical_symbols()), device=device, solvent="water",
            profile=None if version == "v6" else profile,
        )
        assert pes.profile_id == profile
        return pes, atoms, pes.evaluate_forces(atoms)

    with ThreadPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(construct, ("v3", "v5", "v6")))
    assert before == (torch.nn.Module.__call__, fx.CURRENT_PATCHER, torch.get_default_dtype())
    for pes, atoms, first in runs:
        repeat = pes.evaluate_forces(atoms)
        assert repeat.energy_eV == first.energy_eV
        np.testing.assert_allclose(
            repeat.forces_eV_per_A, first.forces_eV_per_A, rtol=1e-9, atol=1e-9,
        )
