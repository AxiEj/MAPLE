from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING

import ase.calculators.calculator
import numpy as np

if TYPE_CHECKING:
    import torch

_REGISTRY: dict[str, type] = {}
_NONE_OPTIONS = {"", "none", "null", "false", "0"}
EV2HARTREE = 1.0 / 27.211386245988
IMPLICIT_SOLVENT_FORCE_ERROR = (
    "Experimental implicit GB-polar solvation is energy-only. Forces, stress, "
    "Hessians, and HVPs are disabled because QEq charges are "
    "geometry-dependent and are not coupled variationally to the solvent energy."
)
IMPLICIT_SOLVENT_DERIVATIVE_PROPERTIES = {"forces", "force", "stress", "stresses", "virial", "virials", "hessian"}


def register_calculator(cls):
    for raw_name in cls.MODEL_NAMES:
        name = raw_name.lower()
        existing = _REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(f"Calculator name '{name}' is already registered to {existing.__name__}; refusing to overwrite with {cls.__name__}.")
        _REGISTRY[name] = cls
    return cls


def get_registered_calculator(name: str) -> type:
    return _REGISTRY[name.lower()]


def import_calculator_plugin(module_path: str) -> None:
    importlib.import_module(module_path)


def load_calculator_plugins_from_env() -> None:
    for entry in (s.strip() for s in os.environ.get("MAPLE_CALCULATOR_PLUGINS", "").split(",") if s.strip()):
        import_calculator_plugin(entry)


def _property_list(properties):
    return ["energy"] if properties is None else ([properties] if isinstance(properties, str) else list(properties))


def reject_implicit_solvent_derivatives(calculator, properties):
    normalized = _property_list(properties)
    if getattr(calculator, "solvent_correction", None) and {str(p).lower() for p in normalized} & IMPLICIT_SOLVENT_DERIVATIVE_PROPERTIES:
        raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
    return normalized


def normalize_none_option(value):
    if value is None:
        return "none"
    text = str(value).strip().lower()
    return "none" if text in _NONE_OPTIONS else text


def validate_implicit_solvent_choice(implicit, solvent):
    imp, slv = normalize_none_option(implicit), normalize_none_option(solvent)
    if imp == "gbsa" and slv == "none":
        raise ValueError("implicit='gbsa' requires an explicit solvent name such as solvent='water'; use implicit='none' to disable implicit solvent.")
    return imp, slv


def parse_bool_option(value, *, name="option"):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off", ""):
        return False
    raise ValueError(f"Cannot parse {name}={value!r} as a boolean; use one of true/false/1/0/yes/no.")


def _convert_properties(result, *, source_unit):
    if source_unit not in ("eV", "hartree"):
        raise ValueError(f"Unknown source_unit: {source_unit!r}; expected 'eV' or 'hartree'.")
    converted = dict(result)
    if source_unit == "eV":
        def conv(v):
            return type(v)(conv(i) for i in v) if isinstance(v, (list, tuple)) else v * EV2HARTREE
        for name in ("energy", "free_energy", "forces", "hessian", "hvp", "virial"):
            if result.get(name) is not None:
                converted[name] = conv(result[name])
    elif result.get("stress") is not None:
        converted["stress"] = result["stress"] / EV2HARTREE
    return converted


def _convert_energy_force_units(energy, forces, *, source_unit):
    res = _convert_properties({"energy": energy, "forces": forces}, source_unit=source_unit)
    return res["energy"], res["forces"]


def init_implicit_solvent(calc, implicit, solvent, device):
    implicit, solvent = validate_implicit_solvent_choice(implicit, solvent)
    if implicit == "gbsa":
        from .extra_correction import GBSA, QEqTorch
        calc.solvent_correction = GBSA(solvent=solvent, device=device)
        calc.chargecalc = QEqTorch(device=device)
    else:
        calc.solvent_correction = None


def atoms_has_pbc(atoms) -> bool:
    return atoms is not None and bool(np.any(getattr(atoms, "pbc", False)))


def reject_periodic_atoms(atoms, backend_name: str) -> None:
    if atoms_has_pbc(atoms):
        raise NotImplementedError(f"{backend_name} is a no-PBC molecular wrapper. Use UMA or a backend-native PBC calculator for periodic systems.")


def numerical_hessian_from_atoms(calc, atoms, delta=0.002):
    from ._batch import numerical_hessian
    return numerical_hessian(calc, atoms, delta)


def hessian_via_double_autograd(energy_fn, leaf):
    import torch
    energy = energy_fn()
    n = leaf.numel()
    hess = torch.zeros((n, n), dtype=leaf.dtype, device=leaf.device)
    grad = torch.autograd.grad(energy, leaf, create_graph=True)[0].reshape(-1)
    for i in range(n):
        hess[i, :] = torch.autograd.grad(grad[i], leaf, retain_graph=True)[0].reshape(-1)
    return hess.detach().cpu().numpy()


def _state_value(value):
    if isinstance(value, np.ndarray):
        return (value.shape, value.dtype.str, value.tobytes())
    if isinstance(value, dict):
        return tuple((k, _state_value(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_state_value(v) for v in value)
    return value if isinstance(value, (str, int, float, bool, type(None))) else str(value)


class CalcABC(ase.calculators.calculator.Calculator):
    MODEL_NAMES: tuple = ()
    MODEL_ENERGY_UNIT: str = "eV"
    SUPPORTED_HESSIAN_MODES: tuple = ("numerical",)
    SUPPORTS_CHARGE_MULT: bool = False
    SUPPORTS_PBC: bool = False
    CHECKPOINT_FILENAME: dict | None = None
    REQUIRES_LOCAL_MODEL_FILE: bool = False
    OPTION_KEYS: tuple | None = None

    def __init__(self):
        super().__init__()
        self._input_state = None

    def _calculation_state(self, atoms):
        info, arrays = getattr(atoms, "info", {}), getattr(atoms, "arrays", {})
        return _state_value((
            [(k, info.get(k)) for k in ("charge", "total_charge", "mult", "multiplicity", "external_field", "external_potential")],
            [(k, arrays.get(k)) for k in ("external_field", "external_potential")],
            [(k, getattr(self, k, None)) for k in ("device", "dtype", "lr", "lr_cutoff", "hessian", "d4", "implicit", "solvent")],
        ))

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol=tol)
        if self._input_state != self._calculation_state(atoms):
            changes.append("calculation_context")
        return changes

    def calculate_batch(self, atoms_list, properties=None, batch_size=None):
        from ._batch import calculate_batch
        return calculate_batch(self, atoms_list, properties, batch_size)

    def _calculate_batch(self, atoms_list, properties):
        return NotImplemented

    def _batch_key(self, atoms):
        return ()

    def _store_properties(self, atoms, result):
        self._finalize_results(atoms, energy=result["energy"][0], forces=result.get("forces", [None])[0],
                               hessian=result.get("hessian", [None])[0], unit="hartree")
        for name, vals in result.items():
            if name not in {"energy", "forces", "hessian"}:
                self.results[name] = vals[0]

    def bind_additive_correction(self, correction) -> None:
        self.check_additive_correction_support()
        self.additive_correction = correction
        self.results, self._input_state = {}, None

    def check_additive_correction_support(self) -> None:
        if getattr(self, "_calculate", None) is None:
            raise NotImplementedError(f"{type(self).__name__} writes results outside the _calculate/_finalize_results lifecycle; an additive correction would be skipped.")
        if type(self).get_hessian is not CalcABC.get_hessian:
            raise NotImplementedError(f"{type(self).__name__} overrides get_hessian; an additive correction would be missing from its Hessian.")

    def _reject_unsupported_pbc(self, atoms) -> None:
        if getattr(self, "solvent_correction", None) is not None and atoms_has_pbc(atoms):
            raise ValueError("Implicit GBSA/QEq solvent correction has no periodic implementation")
        if getattr(self, "additive_correction", None) is not None and atoms_has_pbc(atoms):
            raise ValueError("The additive implicit-solvent correction is non-periodic only")
        if not self.SUPPORTS_PBC:
            reject_periodic_atoms(atoms, type(self).__name__)

    @staticmethod
    def _normalize_properties(properties):
        return _property_list(properties)

    @staticmethod
    def _total_charge_from_atoms(atoms) -> float:
        info = getattr(atoms, "info", {})
        charge = info.get("total_charge", info.get("charge"))
        if charge is not None:
            return float(charge)
        if hasattr(atoms, "get_initial_charges"):
            ic = np.asarray(atoms.get_initial_charges(), dtype=float)
            if ic.size and np.all(np.isfinite(ic)):
                return float(ic.sum())
        return 0.0

    def calculate(self, atoms=None, properties=None, system_changes=ase.calculators.calculator.all_changes):
        properties = self._normalize_properties(properties)
        target = atoms if atoms is not None else getattr(self, "atoms", None)
        self.results = {}
        self._reject_unsupported_pbc(target)
        properties = reject_implicit_solvent_derivatives(self, properties)
        unknown = set(properties) - set(self.implemented_properties)
        if unknown:
            raise ase.calculators.calculator.PropertyNotImplementedError(f"Unsupported calculator properties: {sorted(unknown)}")
        if system_changes is None:
            system_changes = ase.calculators.calculator.all_changes
        super().calculate(atoms, properties, system_changes)
        self._input_state = self._calculation_state(target)
        evaluate = getattr(self, "_calculate", None)
        if evaluate is None:
            return target
        requested = list(dict.fromkeys(["energy", *("energy" if p == "free_energy" else p for p in properties)]))
        separate_h = "hessian" in requested and (
            getattr(self, "hessian", self.SUPPORTED_HESSIAN_MODES[0]) == "numerical"
            or getattr(self, "additive_correction", None) is not None
        )
        if separate_h:
            requested.remove("hessian")
        result = evaluate([target], requested)
        if separate_h:
            result["hessian"] = [self.get_hessian(target)]
        self._store_properties(target, result)

    @classmethod
    def build_kwargs_from_options(cls, model, model_options, *, resolved_model_path=None):
        return {}

    def _finalize_results(self, atoms, *, energy, forces=None, hessian=None, unit=None):
        energy_ha, forces_ha = _convert_energy_force_units(energy, forces, source_unit=unit if unit is not None else self.MODEL_ENERGY_UNIT)
        if getattr(self, "solvent_correction", None) is not None:
            if forces_ha is not None:
                raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
            se = self.implicit_solv_energy(atoms)
            energy_ha = energy_ha + (se.item() if hasattr(se, "item") else float(se))
        corr = getattr(self, "additive_correction", None)
        if corr is not None:
            de, df = corr.evaluate(atoms, need_forces=forces_ha is not None)
            energy_ha = float(energy_ha) + de
            if forces_ha is not None:
                forces_ha = np.asarray(forces_ha, dtype=np.float64) + df
        self.results = {"energy": float(energy_ha), "free_energy": float(energy_ha)}
        if forces_ha is not None:
            self.results["forces"] = forces_ha
        if hessian is not None:
            self.results["hessian"] = hessian

    def get_hessian(self, atoms, delta: float = 0.002):
        mode = getattr(self, "hessian", self.SUPPORTED_HESSIAN_MODES[0])
        if mode == "analytic":
            self._reject_unsupported_pbc(atoms)
            if getattr(self, "solvent_correction", None) is not None:
                raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
            hess = np.asarray(self._analytic_hessian(atoms))
            corr = getattr(self, "additive_correction", None)
            if corr is not None:
                hess = hess.astype(np.float64) + corr.evaluate_hessian(atoms)
            if atoms.constraints:
                from ase.constraints import FixAtoms
                fixed = [idx for c in atoms.constraints if isinstance(c, FixAtoms) for idx in c.get_indices()]
                if fixed:
                    hess = np.array(hess, copy=True)
                    for idx in fixed:
                        hess[3 * idx:3 * idx + 3] = 0.0
                        hess[:, 3 * idx:3 * idx + 3] = 0.0
            return hess
        if mode == "numerical":
            if getattr(self, "solvent_correction", None) is not None:
                raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
            from ._batch import numerical_hessian
            return numerical_hessian(self, atoms, delta)
        raise ValueError(f"Unknown hessian mode: {mode!r}")

    def _analytic_hessian(self, atoms):
        raise NotImplementedError(f"{type(self).__name__} does not implement analytic Hessian; set hessian='numerical' or override _analytic_hessian.")

    def log_error(self, error_message: str) -> None:
        with open(self.output, "a") as f:
            f.write(f"ERROR: {error_message}\n")

    def log_info(self, info_message: list) -> None:
        with open(self.output, "a") as f:
            f.writelines(f"{info}" for info in info_message)

    def get_hvp(self, atoms, n: np.ndarray):
        if getattr(self, "solvent_correction", None) is not None:
            raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
        if getattr(self, "additive_correction", None) is not None:
            raise NotImplementedError(f"{type(self).__name__}.get_hvp would omit the bound additive correction (AnySolv); use calculator._batch.hvp_single, which differentiates the composed forces.")
        raise NotImplementedError(f"{type(self).__name__} does not implement get_hvp; Dimer-mode TS requires a backend-specific Hessian-vector product.")

    def _native_hvp_is_gas_only(self) -> bool:
        return getattr(self, "solvent_correction", None) is not None or getattr(self, "additive_correction", None) is not None

    def implicit_solv_init(self, implicit: str, solvent: str):
        init_implicit_solvent(self, implicit, solvent, self.device)

    def implicit_solv_energy(self, atoms: ase.Atoms) -> torch.Tensor:
        atoms.atomic_charges = self.chargecalc(atoms, total_charge=self._total_charge_from_atoms(atoms))
        return self.solvent_correction.get_energy(atoms)[0]

    def implicit_solv_energy_and_force(self, atoms: ase.Atoms) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
