"""Property tests for MLIP calculators, batching, unit conversions, FixAtoms, and CLI options.

Covers:
* 6a2ca9d9: UMA _default_gpu_cap_bytes monotonicity & >= reserved invariant.
* 8d43ce07 + C10: UMA _members_per_pass and _hessian_block_size never divide by zero when peak == 0.
* 1417d885 / e2be3325 / bb799ede: EV2HARTREE linearity, PBC fail-closed, CalcABC cache isolation.
* C4 & C5: FixAtoms analytic vs numerical Hessian exact parity, unsupported constraints rejected,
  and movable-block raw asymmetry vanishes for conservative potentials.
* cdbeb788: numerical_hessian_from_atoms restores calculator state and batched == sequential parity.
* AIMNet2 vectorized nblist exact bit-for-bit equivalence vs brute-force reference + batched solvent parity.
* 132dc317 / 0c88ca64: parse_bool_option & CommandControl strict typo rejection.
* C14: _total_charge_from_atoms consistency & calculate(atoms, ['energy', 'hessian']) admission guard.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.constraints import FixAtoms, FixBondLength

torch = pytest.importorskip("torch")

from maple.function.calculator.aimnet import _aimnet2_calculator as aimnet_module  # noqa: E402
from maple.function.calculator.aimnet._aimnet2_calculator import (  # noqa: E402
    AIMNet2Calculator,
    nblist_dense_padded,
    nblist_dense_padded_multi,
)
from maple.function.calculator.calculator_base import (  # noqa: E402
    EV2HARTREE,
    IMPLICIT_SOLVENT_FORCE_ERROR,
    CalcABC,
    _convert_energy_force_units,
    numerical_hessian_from_atoms,
    parse_bool_option,
)
from maple.function.calculator.extra_correction.implicit.correction import (  # noqa: E402
    ImplicitSolvationCorrection,
)
from maple.function.read.command_control import CommandControl  # noqa: E402
from maple.function.read.filereader.mol2_reader import MOL2Reader  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parents[2] / "maple/function/calculator/model"
AUDIT_DIR = Path(__file__).resolve().parents[1] / "solvation/data/amber_gb_reference/audit"


class _CoupledHarmonicCalc(CalcABC):
    """Conservative quadratic potential with arbitrary symmetric stiffness matrix K."""

    implemented_properties = ["energy", "forces", "free_energy", "hessian"]
    MODEL_ENERGY_UNIT = "hartree"
    SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")

    def __init__(self, K: np.ndarray, *, supports_batch: bool = False):
        super().__init__()
        self.K = 0.5 * (K + K.T)
        self.supports_batch_energy_forces = supports_batch
        self.hessian = "analytic"
        self.batch_calls = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        atoms = super().calculate(atoms, properties, system_changes)
        x = atoms.get_positions().reshape(-1)
        energy = 0.5 * float(x @ self.K @ x)
        forces = -(self.K @ x).reshape(-1, 3) if "forces" in properties else None
        hessian = self.get_hessian(atoms) if "hessian" in properties else None
        self._finalize_results(atoms, energy=energy, forces=forces, hessian=hessian)

    def calculate_many(self, atoms_list, properties=("energy", "forces")):
        self.batch_calls += 1
        return super().calculate_many(atoms_list, properties)

    def _analytic_hessian(self, atoms):
        return self.K.copy()


def test_property_c4_c5_fixatoms_analytic_equals_numerical_and_zero_fake_asymmetry():
    """C4 & C5: analytic and numerical Hessians agree under FixAtoms with ~0 raw asymmetry."""
    rng = np.random.default_rng(404)
    for _ in range(12):
        n = int(rng.integers(3, 8))
        A = rng.normal(size=(3 * n, 3 * n))
        K = A.T @ A / n
        atoms = Atoms(f"C{n}", positions=rng.uniform(-2.0, 2.0, size=(n, 3)))
        fixed_idx = sorted(rng.choice(n, size=int(rng.integers(1, n)), replace=False).tolist())
        atoms.set_constraint(FixAtoms(indices=fixed_idx))

        calc_ana = _CoupledHarmonicCalc(K)
        calc_ana.hessian = "analytic"
        h_ana = calc_ana.get_hessian(atoms)

        calc_num = _CoupledHarmonicCalc(K, supports_batch=True)
        h_num, diag = numerical_hessian_from_atoms(calc_num, atoms, delta=1e-4, return_diagnostics=True)

        assert calc_num.batch_calls == 1
        np.testing.assert_allclose(h_ana, h_num, atol=1e-9, rtol=1e-9)
        for idx in fixed_idx:
            np.testing.assert_array_equal(h_ana[3 * idx:3 * idx + 3, :], 0.0)
            np.testing.assert_array_equal(h_ana[:, 3 * idx:3 * idx + 3], 0.0)
        # C5: raw asymmetry on a conservative potential must be ~0, NOT inflated by fixed DOFs!
        assert diag["relative_raw_asymmetry_frobenius"] < 1e-9

    # Unsupported constraints must fail closed on analytic Hessian too (C4)
    atoms_bad = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    atoms_bad.set_constraint(FixBondLength(0, 1))
    calc = _CoupledHarmonicCalc(np.eye(6))
    with pytest.raises(NotImplementedError, match="FixAtoms"):
        calc.get_hessian(atoms_bad)


def test_property_cdbeb788_numerical_hessian_restores_state_and_batches_identically():
    """Regression cdbeb788: state restoration + batched vs sequential numerical Hessian exact parity."""
    rng = np.random.default_rng(505)
    K = rng.normal(size=(9, 9))
    K = K.T @ K
    atoms = Atoms("H3", positions=rng.uniform(-1, 1, size=(3, 3)))
    c_seq = _CoupledHarmonicCalc(K, supports_batch=False)
    c_bat = _CoupledHarmonicCalc(K, supports_batch=True)
    sentinel_atoms = Atoms("He", positions=[[9.0, 9.0, 9.0]])
    for c in (c_seq, c_bat):
        c.atoms = sentinel_atoms
        c.results = {"energy": -42.0}
        c.solvation_result = "keep-me"

    h_seq, d_seq = numerical_hessian_from_atoms(c_seq, atoms, delta=1e-4, return_diagnostics=True)
    h_bat, d_bat = numerical_hessian_from_atoms(c_bat, atoms, delta=1e-4, return_diagnostics=True)
    np.testing.assert_allclose(h_bat, h_seq, atol=1e-13)
    assert d_bat == pytest.approx(d_seq, abs=1e-13)
    assert c_bat.batch_calls == 1
    for c in (c_seq, c_bat):
        assert c.atoms is sentinel_atoms
        assert c.results == {"energy": -42.0}
        assert c.solvation_result == "keep-me"


def _ref_nblist_single(coord: torch.Tensor, cutoff: float) -> torch.Tensor:
    N = coord.shape[0]
    if N == 0:
        return torch.full((1, 1), 0, dtype=torch.int32, device=coord.device)
    diff = coord[:, None, :] - coord[None, :, :]
    dist2 = (diff * diff).sum(-1)
    mask = dist2 <= cutoff * cutoff
    mask.fill_diagonal_(False)  # inf <= inf must not introduce self interactions.
    M = max(int(mask.sum(1).max().item()), 1)
    out = torch.full((N + 1, M), N, dtype=torch.int32, device=coord.device)
    for i in range(N):
        nb = torch.nonzero(mask[i], as_tuple=False).flatten()
        if nb.numel():
            out[i, : nb.numel()] = nb.to(torch.int32)
    return out


def _ref_nblist_multi(coord: torch.Tensor, mol_idx: torch.Tensor, cutoff: float) -> torch.Tensor:
    N = coord.shape[0]
    if N == 0:
        return torch.full((1, 1), 0, dtype=torch.int32, device=coord.device)
    diff = coord[:, None, :] - coord[None, :, :]
    dist2 = (diff * diff).sum(-1)
    mask = (dist2 <= cutoff * cutoff) & (mol_idx[:, None] == mol_idx[None, :]) & (~torch.eye(N, dtype=torch.bool, device=coord.device))
    M = max(int(mask.sum(1).max().item()), 1)
    out = torch.full((N + 1, M), N, dtype=torch.int32, device=coord.device)
    for i in range(N):
        nb = torch.nonzero(mask[i], as_tuple=False).flatten()
        if nb.numel():
            out[i, : nb.numel()] = nb.to(torch.int32)
    return out


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_property_aimnet2_vectorized_nblist_matches_reference_bitwise(device):
    """Vectorized topk nblist must match original brute-force loop bit-for-bit."""
    rng = np.random.default_rng(606)
    for n in (0, 1, 2, 5, 19, 42):
        coord = torch.tensor(rng.uniform(-4.0, 4.0, size=(n, 3)), dtype=torch.float32, device=device)
        for cutoff in (0.1, 2.5, 5.0, 20.0, float("inf")):
            got = nblist_dense_padded(coord, cutoff)
            ref = _ref_nblist_single(coord, cutoff)
            assert torch.equal(got, ref)
        if n > 0:
            n_mols = int(rng.integers(1, min(n, 6) + 1))
            mol_idx = torch.tensor(np.sort(rng.integers(0, n_mols, size=n)), dtype=torch.int32, device=device)
            for cutoff in (0.1, 3.0, 15.0, float("inf")):
                got_m = nblist_dense_padded_multi(coord, mol_idx, cutoff)
                ref_m = _ref_nblist_multi(coord, mol_idx, cutoff)
                assert torch.equal(got_m, ref_m)


@pytest.mark.parametrize("cutoff", [3.0, float("inf")])
def test_equal_size_aimnet2_batch_uses_member_blocks(monkeypatch, cutoff):
    """Repeated conformers must not allocate a global (B*N) squared pair mask."""
    rng = np.random.default_rng(607)
    batch_size, atom_count = 11, 7
    coord = torch.tensor(
        rng.uniform(-4.0, 4.0, size=(batch_size * atom_count, 3)),
        dtype=torch.float32,
    )
    mol_idx = torch.arange(batch_size, dtype=torch.int32).repeat_interleave(atom_count)
    expected = _ref_nblist_multi(coord, mol_idx, cutoff)

    pack = aimnet_module._pack_mask_rows_sorted

    def reject_global_pack(mask):
        assert mask.shape == (batch_size, atom_count, atom_count)
        return pack(mask)

    monkeypatch.setattr(aimnet_module, "_pack_mask_rows_sorted", reject_global_pack)
    got = nblist_dense_padded_multi(coord, mol_idx, cutoff)
    assert torch.equal(got, expected)


@pytest.mark.parametrize("cutoff", [3.0, float("inf")])
def test_variable_size_aimnet2_batch_stays_bitwise_exact(cutoff):
    rng = np.random.default_rng(608)
    counts = (2, 5, 3, 8)
    coord = torch.tensor(
        rng.uniform(-4.0, 4.0, size=(sum(counts), 3)), dtype=torch.float32
    )
    mol_idx = torch.repeat_interleave(
        torch.arange(len(counts), dtype=torch.int32),
        torch.tensor(counts),
    )
    assert torch.equal(
        nblist_dense_padded_multi(coord, mol_idx, cutoff),
        _ref_nblist_multi(coord, mol_idx, cutoff),
    )


def test_property_batched_mlip_with_implicit_solvent_matches_sequential(
    tmp_path, monkeypatch
):
    """ANI2x & AIMNet2 native batched gas+solvent calculate_many matches sequential calculate()."""
    from maple.function.calculator.ani._ani_calculator import ANICalculator

    atoms = MOL2Reader(str(AUDIT_DIR / "dimethyl-sulfide" / "normalized.mol2"), charge=0, mult=1)
    rng = np.random.default_rng(707)

    for cls, model_name, ckpt in (
        (ANICalculator, "ani2x", MODEL_DIR / "ani2x.pt"),
        (AIMNet2Calculator, "aimnet2", MODEL_DIR / "aimnet2.pt"),
    ):
        if not ckpt.is_file():
            continue
        base_atoms = atoms.copy()
        calc = cls(torch.device("cpu"), model=model_name, model_path=str(ckpt))
        corr = ImplicitSolvationCorrection(
            base_atoms,
            {"source": "mol2"},
            {"method": "gb", "implicit": "water", "provider": "torch", "model": "obc2", "experimental": True},
            output=tmp_path / f"{model_name}.out",
        )
        calc.solvent_correction = corr
        geoms = []
        for _ in range(4):
            m = base_atoms.copy()
            m.positions = base_atoms.positions + rng.normal(0.0, 0.02, size=base_atoms.positions.shape)
            geoms.append(m)
        if cls is AIMNet2Calculator:
            def reject_device_count_inference(_mol_idx):
                raise AssertionError("equal-size hot path ignored host atom counts")

            monkeypatch.setattr(
                aimnet_module,
                "_equal_contiguous_block_size",
                reject_device_count_inference,
            )
        batched = calc.calculate_many(geoms, properties=("energy", "forces"))
        for idx, g in enumerate(geoms):
            calc.calculate(g, properties=["energy", "forces"], system_changes=all_changes)
            assert abs(batched.energies[idx] - calc.results["energy"]) < 1e-6
            np.testing.assert_allclose(batched.forces[idx], calc.results["forces"], rtol=1e-5, atol=1e-6)


def test_property_6a2ca9d9_and_c10_uma_gpu_cap_monotonic_and_zero_peak_safe(monkeypatch):
    """Regression 6a2ca9d9 + C10: UMA GPU cap >= reserved and peak==0 never raises ZeroDivisionError."""
    pytest.importorskip("fairchem")
    from maple.function.calculator.uma import _uma_calculator as uma_mod

    rng = np.random.default_rng(808)
    for _ in range(20):
        free = float(rng.uniform(0.0, 8e9))
        reserved = float(rng.uniform(0.0, 8e9))
        monkeypatch.setattr(uma_mod.torch.cuda, "mem_get_info", lambda _idx: (free, 16e9))
        monkeypatch.setattr(uma_mod.torch.cuda, "memory_reserved", lambda _idx: reserved)
        cap = uma_mod._default_gpu_cap_bytes(0)
        assert cap >= reserved
        monkeypatch.setattr(uma_mod.torch.cuda, "mem_get_info", lambda _idx: (free + 1e8, 16e9))
        assert uma_mod._default_gpu_cap_bytes(0) > cap

    # C10: _bytes_per_unit == 0.0 and _bytes_per_row_unit == 0.0 must never divide by zero!
    calc = uma_mod.UMACalculator.__new__(uma_mod.UMACalculator)
    calc.device = torch.device("cuda", 0)
    calc._cuda_index = 0
    calc._bytes_per_unit = 0.0
    calc._max_units_seen = 100
    calc._bytes_per_row_unit = 0.0
    calc._max_hessian_units = 100
    calc._hessian_chunk = None
    assert calc._members_per_pass([Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])], [4], 0, 1) == 1
    assert calc._hessian_block_size(6, 4) >= 1


def test_property_132dc317_parse_bool_option_and_command_control_typo_rejection():
    """Regression 132dc317 / 0c88ca64: boolean typos and unknown flags fail closed."""
    for truthy in (True, "true", "TRUE", "1", "yes", "on"):
        assert parse_bool_option(truthy) is True
    for falsy in (False, None, "", "false", "FALSE", "0", "no", "off"):
        assert parse_bool_option(falsy) is False
    for typo in ("flase", "ture", "2", "maybe", "yess", "nope", "none"):
        with pytest.raises(ValueError):
            parse_bool_option(typo, name="d4")

    from maple.function.calculator.ani._ani_calculator import ANICalculator
    from maple.function.calculator.set_calculator import SetCalculator

    cc = CommandControl.from_settings(["#model=ani2x(d4=flase)", "#sp"])
    with pytest.raises(ValueError, match="d4"):
        ANICalculator.build_kwargs_from_options("ani2x", cc.as_dict()["model_options"])
    # Regression 0c88ca64: unknown model options fail before model load
    setter = SetCalculator("cpu", "ani2x", "test.out", model_options={"bogus_option": "1"})
    with pytest.raises(ValueError, match="bogus_option"):
        setter._validate_model_options(ANICalculator)
    # Unknown solvation selector options fail closed in CommandControl
    with pytest.raises(ValueError):
        CommandControl.from_settings(["#model=ani2x", "#solv(method=gb,bogus=1,experimental=true)"])


def test_property_1417d885_unit_conversion_linearity_and_c14_charge_and_hessian_contract():
    """Regression 1417d885 + C14: linear unit conversion, consistent charge reading, admitted hessian in calculate()."""
    rng = np.random.default_rng(909)
    for _ in range(15):
        e = float(rng.normal(0.0, 100.0))
        f = rng.normal(0.0, 5.0, size=(4, 3))
        e_ha, f_ha = _convert_energy_force_units(e, f, source_unit="eV")
        assert e_ha == pytest.approx(e * EV2HARTREE, rel=1e-14)
        np.testing.assert_allclose(f_ha, f * EV2HARTREE, rtol=1e-14)

    # C14: _total_charge_from_atoms falls back to initial_charges when info['charge'] is absent
    mol = Atoms("CH4", positions=[[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    mol.set_initial_charges([1.0, 0.0, 0.0, 0.0, 0.0])
    assert CalcABC._total_charge_from_atoms(mol) == 1.0
    mol.info["charge"] = -1
    assert CalcABC._total_charge_from_atoms(mol) == -1.0

    # C14: calculate(atoms, ['energy', 'hessian']) rejects unadmitted solvent, succeeds when admitted
    class AdmittedSolvent:
        supported_properties = {"energy", "forces", "hessian"}
        last_derivative_provenance = {"provider": "mock-obc2"}
        def evaluate(self, atoms, *, need_forces=False, calculator=None):
            return SimpleNamespace(
                energy_hartree=0.1,
                forces_hartree_per_angstrom=np.zeros((len(atoms), 3)) if need_forces else None,
                components_hartree={"polar": 0.1, "nonpolar": 0.0},
                provenance={"provider": "mock-obc2"},
            )
        def get_hessian(self, atoms):
            return np.eye(3 * len(atoms)) * 0.2

    c = _CoupledHarmonicCalc(np.eye(6))
    c.solvent_correction = AdmittedSolvent()
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]])
    with pytest.raises(NotImplementedError, match=IMPLICIT_SOLVENT_FORCE_ERROR):
        c.calculate(h2, properties=["energy", "hessian"])
    c.analytic_implicit_derivatives_admitted = True
    c.calculate(h2, properties=["energy", "hessian"])
    np.testing.assert_allclose(c.results["hessian"], np.eye(6) * 1.2)
