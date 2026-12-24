"""Additive E/F/H correction (AnySolv slot) on CalcABC and through SetCalculator.

A toy gas model (E = A |r|^2) and a toy correction (dE = C sum x^3 + E0) have
closed-form forces and Hessians, so every composed quantity is checked against
an independent sum. No real model is loaded.
"""

import importlib

import numpy as np
import pytest
from ase import Atoms

from maple.function.calculator import _batch
from maple.function.calculator.calculator_base import CalcABC, register_calculator

A = 0.3     # Ha/Å^2
C = 0.05    # Ha/Å^3
E0 = -0.01  # Ha


def gas_energy(atoms):
    return A * float(np.sum(atoms.positions ** 2))


def gas_forces(atoms):
    return -2.0 * A * atoms.positions


def gas_hessian(atoms):
    return 2.0 * A * np.eye(3 * len(atoms))


class FakeCorrection:
    solvent = "water"
    provenance = {
        "solvent": "water", "anysolv_checkpoint": "/fake/model_moe.pt",
        "anysolv_checkpoint_sha256": "0" * 64, "anysolv_source_root": "/fake/src",
        "anysolv_source_revision": "a4fa252e", "device": "cpu",
        "model_dtype": "float32 (TF32 off)", "hessian_rows": "one reverse pass per row",
    }

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = 0

    def evaluate(self, atoms, need_forces=True):
        self.calls += 1
        x = atoms.positions.reshape(-1)
        forces = (-3.0 * C * x ** 2).reshape(-1, 3)
        return C * float(np.sum(x ** 3)) + E0, (forces if need_forces else None)

    def evaluate_hessian(self, atoms):
        return np.diag(6.0 * C * atoms.positions.reshape(-1))


@register_calculator
class ToyGas(CalcABC):
    MODEL_NAMES = ("toy-additive-gas",)
    MODEL_ENERGY_UNIT = "hartree"
    SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
    implemented_properties = ["energy", "free_energy", "forces", "hessian"]

    def __init__(self, device="cpu", model=None, implicit="none", solvent="none", **kwargs):
        super().__init__()
        assert implicit == "none" and solvent == "none"  # AnySolv never reaches the backend
        self.device = device
        self.hessian = "analytic"
        self.solvent_correction = None
        self.batch_calls = 0

    def _calculate(self, atoms_list, properties):
        out = {"energy": [gas_energy(a) for a in atoms_list],
               "forces": [gas_forces(a) for a in atoms_list]}
        if "hessian" in properties:
            out["hessian"] = [gas_hessian(a) for a in atoms_list]
        return out

    def _calculate_batch(self, atoms_list, properties):
        self.batch_calls += 1
        return self._calculate(atoms_list, properties)

    def _analytic_hessian(self, atoms):
        return gas_hessian(atoms)

    def get_hvp(self, atoms, n):  # gas-only native HVP, like MACEModelCalculator
        n = np.asarray(n, dtype=float).reshape(-1)
        return gas_hessian(atoms) @ n, gas_forces(atoms).reshape(-1), gas_energy(atoms)


def molecule(shift=0.0):
    atoms = Atoms("OH2", positions=[[0.1 + shift, 0.2, 0.119],
                                    [0.0, 0.763, -0.477],
                                    [0.3, -0.763, -0.477]])
    atoms.info.update({"charge": 0, "mult": 1})
    return atoms


def expected(atoms):
    correction = FakeCorrection()
    delta_e, delta_f = correction.evaluate(atoms)
    return (gas_energy(atoms) + delta_e, gas_forces(atoms) + delta_f,
            gas_hessian(atoms) + correction.evaluate_hessian(atoms))


@pytest.fixture
def bound():
    calc = ToyGas()
    calc.bind_additive_correction(FakeCorrection())
    return calc


def test_energy_forces_and_hessian_are_composed(bound):
    atoms = molecule()
    atoms.calc = bound
    energy, forces, hessian = expected(atoms)
    assert atoms.get_potential_energy() == pytest.approx(energy, abs=1e-14)
    np.testing.assert_allclose(atoms.get_forces(), forces, atol=1e-14)
    assert bound.results["forces"].dtype == np.float64
    np.testing.assert_allclose(bound.get_hessian(atoms), hessian, atol=1e-14)
    bound.calculate(atoms, ["energy", "hessian"])  # hessian through calculate()
    np.testing.assert_allclose(bound.results["hessian"], hessian, atol=1e-14)


def test_numerical_hessian_matches_composed_analytic(bound):
    atoms = molecule()
    bound.hessian = "numerical"
    numerical = bound.get_hessian(atoms, delta=1e-3)
    np.testing.assert_allclose(numerical, expected(atoms)[2], atol=1e-8)


def test_batch_does_not_return_gas_only_results(bound):
    members = [molecule(), molecule(0.2)]
    result = _batch.calculate_batch(bound, members, ["energy", "forces"])
    assert bound.batch_calls == 0  # backend batch would skip the correction
    for index, atoms in enumerate(members):
        energy, forces, _ = expected(atoms)
        assert result["energy"][index] == pytest.approx(energy, abs=1e-14)
        np.testing.assert_allclose(result["forces"][index], forces, atol=1e-14)
    unbound = ToyGas()
    _batch.calculate_batch(unbound, members, ["energy"])
    assert unbound.batch_calls == 1  # gas-only calculators keep their batch path


def test_hvp_skips_native_gas_only_product(bound):
    atoms = molecule()
    atoms.calc = bound
    direction = np.random.default_rng(0).normal(size=3 * len(atoms))
    direction /= np.linalg.norm(direction)
    hn, forces, energy = _batch.hvp_single(bound, atoms, direction, delta=1e-4)
    composed_e, composed_f, composed_h = expected(atoms)
    np.testing.assert_allclose(hn, composed_h @ direction, atol=1e-7)
    np.testing.assert_allclose(forces, composed_f.reshape(-1), atol=1e-14)
    assert energy == pytest.approx(composed_e, abs=1e-14)


def test_bound_correction_rejects_pbc(bound):
    atoms = molecule()
    atoms.set_cell([10, 10, 10])
    atoms.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        bound.get_potential_energy(atoms)


def test_set_calculator_binds_anysolv(monkeypatch, tmp_path):
    from maple.function.calculator import set_calculator
    from maple.function.calculator.extra_correction import anysolv

    monkeypatch.setattr(anysolv, "AnySolvCorrection", FakeCorrection)
    output = tmp_path / "job.out"
    options = {"method": "anysolv", "implicit": "methanol", "experimental": True,
               "source_root": "/fake/src", "model_path": "/fake/model_moe.pt"}
    setter = set_calculator.SetCalculator(
        "cpu", "toy-additive-gas", str(output), atoms=molecule(),
        implicit="anysolv", solvent="methanol", solvation_options=options,
    )
    calc = setter.set_calculator()
    correction = calc.additive_correction
    assert isinstance(correction, FakeCorrection)
    assert correction.kwargs == {"solvent": "methanol", "source_root": "/fake/src",
                                 "model_path": "/fake/model_moe.pt", "device": "cpu",
                                 "hessian_chunk": None, "tf32": False}
    banner = output.read_text()
    assert "gas model + AnySolv (additive)" in banner
    assert "a4fa252e" in banner and "0" * 64 in banner


@pytest.mark.parametrize("options, message", [
    ({"implicit": "water"}, "experimental"),
    ({"implicit": "water", "experimental": True}, "source_root"),
])
def test_set_calculator_validates_anysolv(options, message, tmp_path):
    from maple.function.calculator.set_calculator import SetCalculator

    setter = SetCalculator("cpu", "toy-additive-gas", str(tmp_path / "x.out"),
                           implicit="anysolv", solvent="water", solvation_options=options)
    with pytest.raises(ValueError, match=message):
        setter._validate_solvent_config()
    setter = SetCalculator("cpu", "toy-additive-gas", str(tmp_path / "x.out"),
                           implicit="anysolv", solvent="none",
                           solvation_options={"experimental": True, "source_root": "/s"})
    with pytest.raises(ValueError, match="solvent name"):
        setter._validate_solvent_config()


class JaxPatternGas(ToyGas):
    """FeNNol/SO3LR/GRACE pattern: _calculate fills 'hessian' via self.get_hessian()."""

    def _calculate(self, atoms_list, properties):
        out = {"energy": [gas_energy(a) for a in atoms_list],
               "forces": [gas_forces(a) for a in atoms_list]}
        if "hessian" in properties:
            out["hessian"] = [self.get_hessian(a) for a in atoms_list]
        return out


@pytest.mark.parametrize("backend", [ToyGas, JaxPatternGas])
@pytest.mark.parametrize("mode", ["analytic", "numerical"])
def test_hessian_request_adds_correction_exactly_once(backend, mode):
    """Every Hessian route must give gas + correction, not gas + 2 x correction."""
    from maple.function.dispatcher.optimization.algorithm._common import batch_tensors

    calc = backend()
    calc.hessian = mode
    calc.bind_additive_correction(FakeCorrection())
    members = [molecule(), molecule(0.2)]
    expect = [expected(atoms)[2] for atoms in members]
    tol = 1e-12 if mode == "analytic" else 1e-8

    calc.calculate(members[0], ["energy", "hessian"])
    np.testing.assert_allclose(calc.results["hessian"], expect[0], atol=tol)
    np.testing.assert_allclose(calc.get_property("hessian", members[1]), expect[1], atol=tol)
    result = _batch.calculate_batch(calc, members, ["energy", "hessian"])
    for hessian, reference in zip(result["hessian"], expect):
        np.testing.assert_allclose(hessian, reference, atol=tol)
    _, _, batched = batch_tensors(calc, members, 9, "cpu", hessian=True)
    for hessian, reference in zip(batched.numpy(), expect):
        np.testing.assert_allclose(hessian, reference, atol=tol)


def test_single_and_multi_structure_frequencies_agree_with_correction(tmp_path):
    from maple.function.dispatcher.frequency.frequency import Frequency

    calc = JaxPatternGas()
    calc.bind_additive_correction(FakeCorrection())
    members = [molecule(), molecule(0.2)]
    for atoms in members:
        atoms.calc = calc
    multi = Frequency(str(tmp_path / "many.out"), members, paras={})
    multi.run()
    single = molecule()
    single.calc = calc
    one = Frequency(str(tmp_path / "one.out"), single, paras={})
    one.run()
    np.testing.assert_allclose(multi.results[0]["freqs_cm1"], one.results["freqs_cm1"], atol=1e-8)


def test_composed_analytic_hessian_zeroes_fixed_atoms(bound):
    from ase.constraints import FixAtoms

    atoms = molecule()
    atoms.set_constraint(FixAtoms(indices=[1]))
    hessian = bound.get_hessian(atoms)
    assert not hessian[3:6].any() and not hessian[:, 3:6].any()
    np.testing.assert_allclose(hessian[:3, :3], expected(atoms)[2][:3, :3], atol=1e-14)


def test_bind_refuses_backends_outside_the_lifecycle():
    class Legacy(CalcABC):
        implemented_properties = ["energy"]

    class OwnHessian(ToyGas):
        def get_hessian(self, atoms, delta=0.002):
            return gas_hessian(atoms)

    with pytest.raises(NotImplementedError, match="lifecycle"):
        Legacy().bind_additive_correction(FakeCorrection())
    with pytest.raises(NotImplementedError, match="overrides get_hessian"):
        OwnHessian().bind_additive_correction(FakeCorrection())


def test_set_calculator_passes_speed_options(monkeypatch, tmp_path):
    from maple.function.calculator import set_calculator
    from maple.function.calculator.extra_correction import anysolv

    monkeypatch.setattr(anysolv, "AnySolvCorrection", FakeCorrection)
    options = {"method": "anysolv", "implicit": "water", "experimental": True,
               "source_root": "/fake/src", "hessian_chunk": 16, "tf32": True}
    calc = set_calculator.SetCalculator(
        "cpu", "toy-additive-gas", str(tmp_path / "job.out"), atoms=molecule(),
        implicit="anysolv", solvent="water", solvation_options=options).set_calculator()
    assert calc.additive_correction.kwargs["hessian_chunk"] == 16
    assert calc.additive_correction.kwargs["tf32"] is True


HVP_BACKENDS = [
    ("maple.function.calculator.aimnet._aimnet2_calculator", "AIMNet2Calculator"),
    ("maple.function.calculator.ani._ani_calculator", "ANICalculator"),
    ("maple.function.calculator.mace._mace_calculator", "MACECalculator"),
    ("maple.function.calculator.mace._macepol_calculator", "MACEPolCalculator"),
    ("maple.function.calculator.mace._mace_general_calculator", "MACEModelCalculator"),
    ("maple.function.calculator.nequip._nequip_calculator", "NequIPCalculator"),
    ("maple.function.calculator.fennol._fennol_calculator", "FeNNolCalculator"),
    ("maple.function.calculator.grace._grace_calculator", "GRACECalculator"),
    ("maple.function.calculator.so3lr._so3lr_calculator", "SO3LRCalculator"),
]


@pytest.mark.parametrize("module_name, class_name", HVP_BACKENDS)
def test_native_hvp_refuses_bound_additive_correction(module_name, class_name):
    """A direct get_hvp() call must not return the gas-only (Hn, F, E) under AnySolv."""
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    calc = object.__new__(cls)  # no model: the guard must fire before any evaluation
    calc.solvent_correction = None
    calc.additive_correction = FakeCorrection()
    with pytest.raises(NotImplementedError, match="additive correction"):
        calc.get_hvp(molecule(), np.ones(9) / 3.0)


@pytest.mark.parametrize(
    "module_name,class_name,dependency,model",
    [
        ("maple.function.calculator.grace._grace_calculator", "GRACECalculator",
         "tensorflow", "grace-off-2m"),
        ("maple.function.calculator.so3lr._so3lr_calculator", "SO3LRCalculator",
         "jax", "so3lr"),
    ],
)
def test_optional_backend_construction_still_requires_its_runtime(
    module_name, class_name, dependency, model, monkeypatch
):
    """Lazy module import must not pretend an unavailable numeric backend works."""
    import builtins

    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    original = builtins.__import__

    def reject(name, *args, **kwargs):
        if name == dependency or name.startswith(dependency + "."):
            raise ModuleNotFoundError(f"No module named {dependency!r}", name=dependency)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject)
    with pytest.raises(ModuleNotFoundError) as error:
        cls(device="cpu", model=model)
    assert error.value.name == dependency


def test_every_native_hvp_defers_to_the_correction_guard():
    """Static check over all backends, including backends with optional numerical runtimes."""
    import ast
    from pathlib import Path

    import maple.function.calculator as package

    root = Path(package.__file__).parent
    found = {}
    for path in sorted(root.rglob("*.py")):
        if "model" in path.relative_to(root).parts or path.name == "calculator_base.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef) and node.name == "get_hvp":
                guarded = any(isinstance(call, ast.Attribute)
                              and call.attr == "_native_hvp_is_gas_only"
                              for call in ast.walk(node))
                found[f"{path.relative_to(root)}"] = guarded
    assert len(found) >= 7, found
    assert all(found.values()), {name: ok for name, ok in found.items() if not ok}
    # Consolidated MACE subclasses inherit the guarded _MACEBaseCalculator.get_hvp
    from maple.function.calculator.mace._mace_calculator import MACECalculator, _MACEBaseCalculator
    from maple.function.calculator.mace._mace_general_calculator import MACEModelCalculator
    from maple.function.calculator.mace._macepol_calculator import MACEPolCalculator
    for cls in (MACECalculator, MACEModelCalculator, MACEPolCalculator):
        assert cls.get_hvp is _MACEBaseCalculator.get_hvp
