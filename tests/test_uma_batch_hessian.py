"""CPU regressions for UMA batching, analytic Hessians, OOM handling and checkpoint loading.

Software tests only. GPU timings and the frequency/thermochemistry comparison
against the previous finite-difference implementation are recorded separately
(scientific validation, see the branch report).
"""

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from ase.build import molecule
from ase.constraints import FixAtoms

pytest.importorskip("fairchem.core")

import maple.function.calculator.uma._uma_calculator as uma_module  # noqa: E402
from maple.function.calculator._batch import calculate_batch  # noqa: E402
from maple.function.calculator.set_calculator import SetCalculator  # noqa: E402

MODEL = Path(uma_module.__file__).resolve().parents[1] / "model" / "uma-s-1p1.pt"
pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason="local uma-s-1p1 checkpoint not available")
DEVICE = os.environ.get("MAPLE_UMA_TEST_DEVICE", "cpu")


class FakeOOM(RuntimeError):
    def __init__(self):
        super().__init__("CUDA out of memory. Tried to allocate 1.00 GiB (simulated)")


def _molecule(name, shift=None):
    atoms = molecule(name)
    atoms.info.update(charge=0, mult=1)
    if shift is not None:
        atoms.positions[0] += shift
    return atoms


@pytest.fixture(scope="module")
def calc(tmp_path_factory):
    torch.set_num_threads(2)
    cache = tmp_path_factory.mktemp("fairchem_cache")
    saved = uma_module.CACHE_DIR
    uma_module.CACHE_DIR = str(cache)
    try:
        calculator = SetCalculator(
            device=DEVICE, model="uma", output=str(cache / "maple.log"),
            model_options={"size": "uma-s-1p1"},
        ).set_calculator()
    finally:
        uma_module.CACHE_DIR = saved
    calculator._test_cache = cache
    return calculator


def test_local_checkpoint_loads_natively_without_compat_copy(calc):
    assert not (calc._test_cache / "maple_compat").exists()
    assert calc.hessian == "analytic"
    assert set(calc.SUPPORTED_HESSIAN_MODES) == {"analytic", "numerical"}


def test_batch_matches_single(calc):
    members = [_molecule("CH3CH2OH"), _molecule("CH3CH2OH", [0.05, -0.03, 0.02]), _molecule("CH3COOH")]
    single = []
    for atoms in members:
        calc.calculate(atoms, ["energy", "forces"])
        single.append((calc.results["energy"], np.array(calc.results["forces"], dtype=float)))
    batch = calculate_batch(calc, members, ["energy", "forces"])
    for (energy, forces), batch_energy, batch_forces in zip(single, batch["energy"], batch["forces"]):
        assert abs(batch_energy - energy) < 1e-7
        assert np.abs(batch_forces - forces).max() < 1e-6


def test_batch_groups_by_charge_and_multiplicity(calc):
    neutral = _molecule("CH3CH2OH")
    other = _molecule("CH3CH2OH")
    other.info.update(charge=1, mult=2)
    assert calc._batch_key(neutral) != calc._batch_key(other)


def test_analytic_hessian_matches_central_differences(calc):
    atoms = _molecule("CH3CH2OH")
    analytic = calc.get_hessian(atoms)
    calc.hessian = "numerical"
    try:
        numerical = calc.get_hessian(atoms)
    finally:
        calc.hessian = "analytic"
    assert analytic.shape == (27, 27)
    assert np.abs(analytic - analytic.T).max() < 1e-5
    assert np.abs(analytic - numerical).max() < 5e-4 * np.abs(numerical).max()
    # Translational invariance: sum_J H_{i,J beta} = 0 for every row and direction.
    translation = analytic.reshape(27, 9, 3).sum(axis=1)
    assert np.abs(translation).max() < 1e-4


def test_fixed_atoms_rows_and_columns_are_zero(calc, monkeypatch):
    atoms = _molecule("CH3CH2OH")
    free = calc.get_hessian(atoms)
    atoms.set_constraint(FixAtoms(indices=[1]))
    requested = []
    original = uma_module.UMACalculator._hessian_block

    def spy(gradient, positions, index, vmapped):
        requested.extend(index)
        return original(gradient, positions, index, vmapped)

    monkeypatch.setattr(uma_module.UMACalculator, "_hessian_block", staticmethod(spy))
    hessian = calc.get_hessian(atoms)
    assert not set(requested) & {3, 4, 5}  # rows of the fixed atom are not computed
    assert not hessian[3:6].any() and not hessian[:, 3:6].any()
    movable = [i for i in range(27) if i not in (3, 4, 5)]
    assert np.abs(hessian[np.ix_(movable, movable)] - free[np.ix_(movable, movable)]).max() < 1e-6


def test_analytic_hessian_is_exactly_symmetric(calc):
    hessian = calc.get_hessian(_molecule("CH3COOH"))
    assert np.array_equal(hessian, hessian.T)


def test_hessian_blocks_halve_on_out_of_memory(calc, monkeypatch):
    atoms = _molecule("CH3CH2OH")
    reference = calc.get_hessian(atoms)
    original = uma_module.UMACalculator._hessian_block
    sizes = []

    def limited(gradient, positions, index, vmapped):
        sizes.append(len(index))
        if len(index) > 3:
            raise FakeOOM()
        return original(gradient, positions, index, vmapped)

    monkeypatch.setattr(uma_module.UMACalculator, "_hessian_block", staticmethod(limited))
    monkeypatch.setattr(calc, "_hessian_chunk", 16)
    result = calc.get_hessian(atoms)
    assert sizes[0] == 16 and max(sizes[1:]) <= 8 and 2 in sizes
    assert np.abs(result - reference).max() < 1e-6
    assert calc._hessian_chunk == 2  # a fixed block that did not fit is not retried


def test_missing_vmap_rule_uses_row_loop(calc, monkeypatch):
    atoms = _molecule("CH3CH2OH")
    reference = calc.get_hessian(atoms)
    original = uma_module.UMACalculator._hessian_block

    def no_vmap(gradient, positions, index, vmapped):
        if vmapped:
            raise RuntimeError("Batching rule not implemented for aten::example")
        return original(gradient, positions, index, vmapped)

    monkeypatch.setattr(uma_module.UMACalculator, "_hessian_block", staticmethod(no_vmap))
    with pytest.warns(RuntimeWarning, match="row-by-row"):
        result = calc.get_hessian(atoms)
    assert np.abs(result - reference).max() < 1e-6


def test_single_row_oom_falls_back_to_numerical_outside_the_handler(calc, monkeypatch):
    import sys

    atoms = _molecule("CH3CH2OH")
    seen = []
    numerical = uma_module.numerical_hessian_from_atoms

    def always_oom(self, atoms):
        raise FakeOOM()

    def spy(calculator, atoms, delta):
        seen.append(sys.exc_info()[0])  # None: the failed graph's traceback is gone
        return numerical(calculator, atoms, delta)

    monkeypatch.setattr(uma_module.UMACalculator, "_analytic_hessian", always_oom)
    monkeypatch.setattr(uma_module, "numerical_hessian_from_atoms", spy)
    with pytest.warns(RuntimeWarning, match="numerical central differences"):
        hessian = calc.get_hessian(atoms)
    assert seen == [None]
    assert hessian.shape == (27, 27) and np.isfinite(hessian).all()


def test_batch_oom_halves_members_per_pass(calc, monkeypatch):
    members = [_molecule("CH3CH2OH", [0.01 * k, 0.0, 0.0]) for k in range(5)]
    reference = calculate_batch(calc, members, ["energy"])["energy"]
    original = uma_module.UMACalculator._predict_members
    sizes = []

    def limited(self, chunk, units):
        sizes.append(len(chunk))
        if len(chunk) > 2:
            raise FakeOOM()
        return original(self, chunk, units)

    monkeypatch.setattr(uma_module.UMACalculator, "_predict_members", limited)
    energies = calc._calculate_batch(members, ["energy"])["energy"]
    assert sizes[0] == 5 and max(sizes[1:]) <= 2
    assert np.allclose(energies, reference, atol=1e-7)


def test_isolated_atoms_get_their_own_pass(calc):
    hydrogen = molecule("H")
    hydrogen.info.update(charge=0, mult=2)
    ethanol = _molecule("CH3CH2OH")
    members = [ethanol, hydrogen, ethanol, ethanol]
    units = [calc._graph_units(m) for m in members]
    assert calc._members_per_pass(members, units, 0, 4) == 1
    assert calc._members_per_pass(members, units, 1, 3) == 1
    assert calc._members_per_pass(members, units, 2, 2) == 2


def test_graph_units_count_neighbour_pairs(calc):
    atoms = _molecule("CH3CH2OH")
    distances = atoms.get_all_distances()
    assert calc._graph_units(atoms) == len(atoms) + int(((distances < 6.0) & (distances > 0)).sum())


def test_default_hessian_mode():
    from fairchem.core.units.mlip_unit.api.inference import guess_inference_settings

    mode = uma_module.UMACalculator._default_hessian_mode
    default = guess_inference_settings("default")
    assert mode(default, False, None) == "analytic"
    assert mode(default, False, "omol") == "analytic"
    assert mode(default, False, "omat") == "numerical"
    assert mode(default, True, None) == "numerical"
    for flag in ("compile", "tf32", "merge_mole"):
        assert mode(dataclasses.replace(default, **{flag: True}), False, None) == "numerical"


def test_direct_force_checkpoints_refuse_analytic(calc, monkeypatch):
    monkeypatch.setattr(type(calc._predictor_unit), "direct_forces", property(lambda self: True))
    with pytest.raises(NotImplementedError, match="directly"):
        calc._analytic_hessian(_molecule("H2O"))


def test_numerical_mode_batches_displacements(calc, monkeypatch):
    calls = []
    original = uma_module.UMACalculator._calculate_batch

    def spy(self, atoms_list, properties):
        calls.append(len(atoms_list))
        return original(self, atoms_list, properties)

    monkeypatch.setattr(uma_module.UMACalculator, "_calculate_batch", spy)
    calc.hessian = "numerical"
    try:
        calc.get_hessian(_molecule("H2O"))
    finally:
        calc.hessian = "analytic"
    assert calls == [18]  # 2 x 3N displaced structures in one batch call


def test_multi_structure_hessian_request(calc):
    members = [_molecule("CH3CH2OH"), _molecule("CH3CH2OH", [0.05, -0.03, 0.02])]
    batch = calculate_batch(calc, members, ["hessian"])["hessian"]
    for atoms, hessian in zip(members, batch):
        assert np.abs(hessian - calc.get_hessian(atoms)).max() < 1e-6


def test_merged_mole_keeps_per_structure_evaluation(calc, monkeypatch):
    members = [_molecule("CH3CH2OH"), _molecule("CH3COOH")]
    reference = calculate_batch(calc, members, ["energy"])["energy"]
    settings = dataclasses.replace(calc._predictor_unit.inference_settings, merge_mole=True)
    monkeypatch.setattr(calc._predictor_unit, "inference_settings", settings)
    assert calc._calculate_batch(members, ["energy"]) is NotImplemented
    assert np.allclose(calculate_batch(calc, members, ["energy"])["energy"], reference, atol=1e-7)


def test_analytic_requires_default_inference(calc, monkeypatch):
    settings = dataclasses.replace(calc._predictor_unit.inference_settings, tf32=True)
    monkeypatch.setattr(calc._predictor_unit, "inference_settings", settings)
    with pytest.raises(NotImplementedError, match="inference=default"):
        calc._analytic_hessian(_molecule("H2O"))


def test_option_parsing():
    parse = uma_module.UMACalculator._parse_positive
    assert parse(None, "x", integer=True) is None
    assert parse("auto", "x", integer=True) is None
    assert parse("24", "x", integer=True) == 24
    assert parse("1.5", "x", integer=False) == 1.5
    for bad in ("0", "-1", "2.5", "nan", "many"):
        with pytest.raises(ValueError):
            parse(bad, "hessian_chunk", integer=True)


class _Checkpoint:
    def __init__(self, model_config):
        self.model_config = model_config


def test_compat_copy_rewrites_only_neutral_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(uma_module, "CACHE_DIR", str(tmp_path / "cache"))
    source = tmp_path / "uma-test.pt"
    config = {
        "model_id": "x", "supports_single_atoms": True,
        "backbone": {"charge_balanced_channels": [0, 1, 2], "composition_dropout": 0.1,
                     "dataset_mapping": {"omol": "omol", "omat": "omat"}},
        "heads": {"h": {"dataset_mapping": {"omol": "omol_alias"}}},
    }
    torch.save(_Checkpoint(config), source)
    path = uma_module.UMACalculator._prepare_compat_checkpoint("uma-test", str(source))
    rewritten = torch.load(path, weights_only=False).model_config
    assert "model_id" not in rewritten and "supports_single_atoms" not in rewritten
    assert rewritten["backbone"]["charge_balanced_channels"] == [0, 1, 2]
    assert "composition_dropout" not in rewritten["backbone"]
    assert rewritten["backbone"]["dataset_list"] == ["omol", "omat"]
    assert rewritten["heads"]["h"] == {"dataset_mapping": {"omol": "omol_alias"}}
    stamp = os.stat(path).st_mtime_ns
    assert uma_module.UMACalculator._prepare_compat_checkpoint("uma-test", str(source)) == path
    assert os.stat(path).st_mtime_ns == stamp
    assert not [p for p in Path(path).parent.iterdir() if p.suffix == ".tmp"]


def test_block_diagonal_batched_hessian_mixed_sizes_constraints_and_ef(calc, monkeypatch):
    """Block-diagonal batched analytic Hessian shares one forward pass for E+F+H across mixed sizes."""
    eth = _molecule("CH3CH2OH")
    wat = _molecule("H2O", [0.04, -0.02, 0.01])
    fixed_eth = _molecule("CH3CH2OH", [-0.03, 0.02, 0.0])
    fixed_eth.set_constraint(FixAtoms(indices=[0]))
    members = [eth, wat, fixed_eth]

    ref_e, ref_f, ref_h = [], [], []
    for atoms in members:
        calc.calculate(atoms, ["energy", "forces"])
        ref_e.append(float(calc.results["energy"]))
        ref_f.append(np.array(calc.results["forces"], dtype=float))
        ref_h.append(calc.get_hessian(atoms))

    graph_calls = []
    orig_graph = uma_module.UMACalculator._energy_gradient_graph_batch

    def spy_graph(self, chunk_members):
        graph_calls.append(len(chunk_members))
        return orig_graph(self, chunk_members)

    monkeypatch.setattr(uma_module.UMACalculator, "_energy_gradient_graph_batch", spy_graph)
    out = calculate_batch(calc, members, ["energy", "forces", "hessian"])
    assert graph_calls == [3]  # all 3 mixed-size structures evaluated in ONE batched graph
    for idx in range(len(members)):
        assert abs(float(out["energy"][idx]) - ref_e[idx]) < 1e-7
        assert np.abs(out["forces"][idx] - ref_f[idx]).max() < 1e-6
        assert np.array_equal(out["hessian"][idx], out["hessian"][idx].T)
        assert np.abs(out["hessian"][idx] - ref_h[idx]).max() < 1e-6
    assert not out["hessian"][2][:3].any() and not out["hessian"][2][:, :3].any()


def test_block_diagonal_batched_hessian_oom_halves_batch_size(calc, monkeypatch):
    """OOM in batched analytic Hessian halves conformer chunk size without losing accuracy."""
    members = [_molecule("H2O"), _molecule("H2O", [0.02, 0.0, 0.0]), _molecule("H2O", [0.0, 0.03, 0.0])]
    ref_h = [calc.get_hessian(m) for m in members]
    seen_sizes = []
    orig_graph = uma_module.UMACalculator._energy_gradient_graph_batch

    def limited_graph(self, chunk_members):
        seen_sizes.append(len(chunk_members))
        if len(chunk_members) > 1:
            raise FakeOOM()
        return orig_graph(self, chunk_members)

    monkeypatch.setattr(uma_module.UMACalculator, "_energy_gradient_graph_batch", limited_graph)
    out = calculate_batch(calc, members, ["hessian"])["hessian"]
    assert seen_sizes[0] == 3 and 1 in seen_sizes
    for h_got, h_ref in zip(out, ref_h):
        assert np.abs(h_got - h_ref).max() < 1e-6
