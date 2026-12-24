from __future__ import annotations

from contextlib import nullcontext
from typing import Any, TYPE_CHECKING
from collections.abc import Iterable, Mapping

import numpy as np

import ase.calculators.calculator

from ._batch_types import BatchResult
from ._batch_utils import default_calculate_many, is_out_of_memory

if TYPE_CHECKING:
    import torch


_REGISTRY: dict[str, type] = {}


def register_calculator(cls):
    """Register a calculator class under each name in cls.MODEL_NAMES.

    Raises ValueError on duplicate registration to surface accidental name
    collisions instead of silently overwriting.
    """
    for raw_name in cls.MODEL_NAMES:
        name = raw_name.lower()
        existing = _REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Calculator name '{name}' is already registered to {existing.__name__}; "
                f"refusing to overwrite with {cls.__name__}."
            )
        _REGISTRY[name] = cls
    return cls


def get_registered_calculator(name: str) -> type:
    return _REGISTRY[name.lower()]


def import_calculator_plugin(module_path: str) -> None:
    import importlib
    importlib.import_module(module_path)


def load_calculator_plugins_from_env() -> None:
    import os
    raw = os.environ.get('MAPLE_CALCULATOR_PLUGINS', '')
    for entry in (s.strip() for s in raw.split(',') if s.strip()):
        import_calculator_plugin(entry)


_NONE_OPTIONS = {'', 'none', 'null', 'false', '0'}


IMPLICIT_SOLVENT_FORCE_ERROR = (
    "The selected implicit-solvent provider does not supply the requested "
    "energy-consistent derivative."
)
IMPLICIT_SOLVENT_DERIVATIVE_PROPERTIES = {
    "forces",
    "force",
    "stress",
    "stresses",
    "virial",
    "virials",
    "hessian",
}

def reject_implicit_solvent_derivatives(calculator, properties):
    """Fail fast when a selected provider lacks the requested derivative."""
    if not getattr(calculator, "solvent_correction", None):
        return _property_list(properties)
    normalized = _property_list(properties)
    requested = {str(prop).lower() for prop in normalized}
    correction = calculator.solvent_correction
    supported = set(getattr(correction, "supported_properties", {"energy"}))
    unsupported = requested.intersection(IMPLICIT_SOLVENT_DERIVATIVE_PROPERTIES)
    if "forces" in supported:
        unsupported.difference_update({"forces", "force"})
    if getattr(calculator, "analytic_implicit_derivatives_admitted", False) is True:
        unsupported.discard("hessian")
    if unsupported:
        raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
    return normalized


def normalize_none_option(value):
    """Normalize user-facing none-like option values to the literal 'none'."""
    if value is None:
        return 'none'
    text = str(value).strip().lower()
    return 'none' if text in _NONE_OPTIONS else text


def validate_implicit_solvent_choice(implicit, solvent):
    """Normalize and validate implicit-solvent selector pair."""
    implicit_norm = normalize_none_option(implicit)
    solvent_norm = normalize_none_option(solvent)
    if implicit_norm == 'gbsa':
        raise ValueError(
            "The legacy implicit='gbsa' + QEqTorch path is removed because it "
            "is not the audited Route 1 fixed-charge composition. Use the "
            "#charge(...) and #solv(method=gb|pb,experimental=true) provider "
            "framework, or implicit='none' to disable solvent."
        )
    return implicit_norm, solvent_norm


def parse_bool_option(value, *, name='option'):
    """Parse a model-option flag into a real bool.

    Accepts actual bools and the strings true/false/1/0/yes/no/on/off
    (case-insensitive). Raises ValueError on anything else so a typo like
    d4=flase fails loudly instead of silently enabling the flag — note that
    bool('false') is True, the exact trap this guards against.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in ('true', '1', 'yes', 'on'):
        return True
    if text in ('false', '0', 'no', 'off', ''):
        return False
    raise ValueError(
        f"Cannot parse {name}={value!r} as a boolean; use one of true/false/1/0/yes/no."
    )


EV2HARTREE = 1.0 / 27.211386245988


def _convert_energy_force_units(energy, forces, *, source_unit):
    """Convert backend (energy, forces) to Hartree and Hartree/Å.

    Backends declare MODEL_ENERGY_UNIT honestly. Hartree is a no-op; eV
    multiplies through by EV2HARTREE.
    """
    if source_unit == 'hartree':
        return energy, forces
    if source_unit == 'eV':
        energy_ha = energy * EV2HARTREE
        forces_ha = forces * EV2HARTREE if forces is not None else None
        return energy_ha, forces_ha
    raise ValueError(
        f"Unknown source_unit: {source_unit!r}; expected 'eV' or 'hartree'."
    )


def init_implicit_solvent(calc, implicit, solvent, device):
    """Initialize the legacy constructor surface without enabling old GBSA."""
    validate_implicit_solvent_choice(implicit, solvent)
    calc.solvent_correction = None


def atoms_has_pbc(atoms) -> bool:
    """Return True when an Atoms-like object carries any periodic boundary."""
    return atoms is not None and bool(np.any(getattr(atoms, 'pbc', False)))


def reject_periodic_atoms(atoms, backend_name: str) -> None:
    """Fail loudly for molecular wrappers that do not implement PBC graphs."""
    if atoms_has_pbc(atoms):
        raise NotImplementedError(
            f"{backend_name} is a no-PBC molecular wrapper. "
            "Use UMA or a backend-native PBC calculator for periodic systems."
        )


def _release_device_cache() -> None:
    import sys

    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def numerical_hessian_from_atoms(
    calc,
    atoms,
    delta=0.002,
    *,
    return_diagnostics=False,
):
    """Numerical Hessian via central finite difference on forces.

    Polymorphic: works for any calculator with the ASE protocol
    (calc.calculate(atoms, properties=['forces'], system_changes=...) writes
    calc.results['forces'] as a (N, 3) ndarray). Returns float64 ndarray of
    shape (3N, 3N). With ``return_diagnostics=True``, also return absolute and
    scale-aware raw pre-symmetrization diagnostics so validation workflows can
    audit finite-difference quality instead of observing a symmetry imposed by
    construction.
    """
    from ase.constraints import FixAtoms
    from ase.calculators.calculator import all_changes

    old_results = dict(getattr(calc, 'results', {}) or {})
    old_atoms = getattr(calc, 'atoms', None)
    missing = object()
    old_solvation_result = getattr(calc, 'solvation_result', missing)
    try:
        delta = float(delta)
        if not np.isfinite(delta) or delta <= 0.0:
            raise ValueError(
                "Numerical Hessian displacement must be positive and finite."
            )
        N = len(atoms)
        pos0 = atoms.get_positions().copy()
        constraints = list(getattr(atoms, 'constraints', []) or [])
        unsupported_constraints = [
            type(constraint).__name__
            for constraint in constraints
            if not isinstance(constraint, FixAtoms)
        ]
        if unsupported_constraints:
            raise NotImplementedError(
                "Numerical Cartesian Hessians currently support ASE FixAtoms "
                "constraints only. Reduced-coordinate/projection behavior is "
                "not implemented for: "
                + ", ".join(sorted(set(unsupported_constraints)))
                + "."
            )
        fixed = {
            i
            for c in constraints
            if isinstance(c, FixAtoms)
            for i in c.get_indices()
        }
        movable = [i for i in range(N) if i not in fixed]

        H = np.zeros((3 * N, 3 * N), dtype=np.float64)
        if not movable:
            diagnostics = {
                "cartesian_displacement_angstrom": delta,
                "maximum_absolute_raw_hessian_hartree_per_angstrom2": 0.0,
                "maximum_raw_asymmetry_hartree_per_angstrom2": 0.0,
                "raw_hessian_frobenius_norm_hartree_per_angstrom2": 0.0,
                "raw_asymmetry_frobenius_norm_hartree_per_angstrom2": 0.0,
                "relative_raw_asymmetry_frobenius": 0.0,
            }
            return (H, diagnostics) if return_diagnostics else H

        displaced_cols = [(3 * a + k, a, k) for a in movable for k in range(3)]
        use_batch = (
            bool(getattr(calc, "supports_batch_energy_forces", False))
            and callable(getattr(calc, "calculate_many", None))
            and len(displaced_cols) > 1
        )
        if use_batch:
            displaced_atoms = []
            for _col, a, k in displaced_cols:
                pos_p = pos0.copy()
                pos_p[a, k] += delta
                at_p = atoms.copy()
                at_p.set_positions(pos_p)
                if constraints:
                    at_p.set_constraint(constraints)
                displaced_atoms.append(at_p)

                pos_m = pos0.copy()
                pos_m[a, k] -= delta
                at_m = atoms.copy()
                at_m.set_positions(pos_m)
                if constraints:
                    at_m.set_constraint(constraints)
                displaced_atoms.append(at_m)
            # All 6N displaced geometries are independent; evaluate them in
            # chunks that start as one batch and halve on out-of-memory (a
            # 49-atom AIMNet2 batch of 294 geometries exceeded an 8 GB GPU).
            displaced_forces = []
            chunk = len(displaced_atoms)
            while len(displaced_forces) < len(displaced_atoms):
                members = displaced_atoms[len(displaced_forces):len(displaced_forces) + chunk]
                try:
                    batch_result = calc.calculate_many(members, properties=("forces",))
                except Exception as error:
                    if chunk == 1 or not is_out_of_memory(error):
                        raise
                else:
                    if (batch_result is None or batch_result.forces is None
                            or len(batch_result.forces) != len(members)):
                        raise RuntimeError("calculate_many did not return forces for every displaced geometry.")
                    displaced_forces.extend(batch_result.forces)
                    continue
                # Outside the handler, so the failed batch is released first.
                _release_device_cache()
                chunk = max(1, chunk // 2)
            for idx, (col, _a, _k) in enumerate(displaced_cols):
                Fp = np.asarray(displaced_forces[2 * idx], dtype=np.float64)
                Fm = np.asarray(displaced_forces[2 * idx + 1], dtype=np.float64)
                H[:, col] = (-(Fp - Fm) / (2.0 * delta)).reshape(-1)
        else:
            def force_at(positions):
                at = atoms.copy()
                at.set_positions(positions)
                if constraints:
                    at.set_constraint(constraints)
                calc.calculate(at, properties=['forces'], system_changes=all_changes)
                return np.asarray(calc.results['forces'], dtype=np.float64)

            for col, a, k in displaced_cols:
                # Displacing DOF j and measuring all forces yields -dF_i/dx_j = H[i, j],
                # i.e. column j of the Hessian. Fill the column, then symmetrize to
                # absorb finite-difference noise (the exact Hessian is symmetric).
                pos_p = pos0.copy(); pos_p[a, k] += delta
                Fp = force_at(pos_p)
                pos_m = pos0.copy(); pos_m[a, k] -= delta
                Fm = force_at(pos_m)
                H[:, col] = (-(Fp - Fm) / (2.0 * delta)).reshape(-1)

        if fixed:
            # PHVA embedding: zero fixed rows/columns BEFORE computing raw
            # asymmetry diagnostics so movable->fixed force couplings do not
            # masquerade as finite-difference asymmetry (C5).
            fixed_dofs = [3 * i + k for i in sorted(fixed) for k in range(3)]
            H[fixed_dofs, :] = 0.0
            H[:, fixed_dofs] = 0.0
        raw_asymmetry = H - H.T
        maximum_absolute_raw_hessian = float(np.max(np.abs(H)))
        maximum_raw_asymmetry = float(np.max(np.abs(raw_asymmetry)))
        raw_hessian_frobenius_norm = float(np.linalg.norm(H, ord="fro"))
        raw_asymmetry_frobenius_norm = float(
            np.linalg.norm(raw_asymmetry, ord="fro")
        )
        relative_raw_asymmetry_frobenius = (
            raw_asymmetry_frobenius_norm / raw_hessian_frobenius_norm
            if raw_hessian_frobenius_norm
            else 0.0
        )
        H = 0.5 * (H + H.T)
        diagnostics = {
            "cartesian_displacement_angstrom": delta,
            "maximum_absolute_raw_hessian_hartree_per_angstrom2": (
                maximum_absolute_raw_hessian
            ),
            "maximum_raw_asymmetry_hartree_per_angstrom2": (
                maximum_raw_asymmetry
            ),
            "raw_hessian_frobenius_norm_hartree_per_angstrom2": (
                raw_hessian_frobenius_norm
            ),
            "raw_asymmetry_frobenius_norm_hartree_per_angstrom2": (
                raw_asymmetry_frobenius_norm
            ),
            "relative_raw_asymmetry_frobenius": (
                relative_raw_asymmetry_frobenius
            ),
        }
        return (H, diagnostics) if return_diagnostics else H
    finally:
        calc.results = old_results
        calc.atoms = old_atoms
        if old_solvation_result is missing:
            if hasattr(calc, 'solvation_result'):
                del calc.solvation_result
        else:
            calc.solvation_result = old_solvation_result


def hessian_via_double_autograd(energy_fn, leaf):
    """Row-by-row analytic Hessian via double autograd.

    Shared by every CalcABC backend whose ``_analytic_hessian`` builds the
    Hessian one column at a time. ``leaf`` is the position tensor created with
    ``requires_grad=True``; ``energy_fn()`` must return a scalar energy tensor
    that depends on ``leaf`` **already in the target unit** (eV-native backends
    multiply by ``EV2HARTREE`` inside ``energy_fn``; ANI is Hartree-native).

    Returns a ``(3N, 3N)`` float ndarray. Polymorphic over ``leaf`` shape —
    ``(N, 3)`` for MACE-style backends and ``(1, N, 3)`` for ANI both flatten to
    ``3N`` — because it only ever reshapes gradients to 1-D.
    """
    import torch

    energy = energy_fn()
    n = leaf.numel()
    hessian = torch.zeros((n, n), dtype=leaf.dtype, device=leaf.device)
    grad = torch.autograd.grad(energy, leaf, create_graph=True)[0].reshape(-1)
    for i in range(n):
        grad2 = torch.autograd.grad(grad[i], leaf, retain_graph=True)[0].reshape(-1)
        hessian[i, :] = grad2
    return hessian.detach().cpu().numpy()


def _property_list(properties):
    return ['energy'] if properties is None else properties


def calculator_execution(calculator) -> dict[str, Any]:
    """Report component placement without equating MLIP GPU with solver GPU.

    Parameter metadata is inspected without transfers or inference. Keeping
    this live (rather than caching it at construction) reflects a backend's
    numerical-derivative precision preparation. Unknown metadata stays unknown.
    """
    model = getattr(calculator, 'model', None)
    parameter = None
    parameters = getattr(model, 'parameters', None)
    if callable(parameters):
        candidates = parameters()
        if isinstance(candidates, Iterable):
            parameter = next(iter(candidates), None)
    correction = getattr(calculator, 'solvent_correction', None)
    provider = getattr(correction, 'provider', None)
    # Read-only inspection: prefer pre-built static provenance dict to avoid
    # per-step deepcopy() inside IndependentOBC2.provenance.
    raw_prov = getattr(provider, '_static_provenance', None)
    if raw_prov is None:
        raw_prov = getattr(provider, '_provenance', None)
    if isinstance(raw_prov, Mapping):
        provenance = raw_prov
    else:
        provenance = getattr(provider, 'provenance', {}) or {}
        if callable(provenance):
            provenance = provenance()
    if not isinstance(provenance, Mapping):
        raise TypeError('Provider execution provenance must be a mapping.')
    wrapper_provenance = provenance
    underlying_provenance = provenance.get('underlying_provider')
    if isinstance(underlying_provenance, Mapping):
        provenance = underlying_provenance
    device = getattr(calculator, 'device', None)
    dtype = getattr(parameter, 'dtype', getattr(calculator, 'dtype', None))
    parameter_device = getattr(parameter, 'device', None)
    result: dict[str, Any] = {
        'model': {
            'backend': type(calculator).__name__,
            'requested_device': getattr(calculator, 'requested_device', None),
            'reported_device': str(device) if device is not None else None,
            'first_parameter_device': str(parameter_device) if parameter_device is not None else None,
            'effective_dtype': str(dtype) if dtype is not None else None,
            'hessian_mode': getattr(calculator, 'hessian', None),
        },
        'solvent': None,
    }
    if provider is not None:
        result['solvent'] = {
            'provider': provenance.get('provider', type(provider).__name__),
            'platform': provenance.get('platform', 'CPU'),
            'platform_properties': provenance.get('platform_properties', {}),
            'selection': {
                **(provenance.get('execution') or {}),
                'testing_only': wrapper_provenance.get('testing_only', False),
                'native_force': wrapper_provenance.get(
                    'native_force', 'forces' in getattr(provider, 'supported_properties', ())
                ),
                'numerical_force': wrapper_provenance.get('numerical_force', False),
            },
        }
    return result


class CalcABC(ase.calculators.calculator.Calculator):
    # Protocol attributes — each subclass overrides what's relevant.
    MODEL_NAMES: tuple = ()
    MODEL_ENERGY_UNIT: str = 'eV'
    SUPPORTED_HESSIAN_MODES: tuple = ('numerical',)
    SUPPORTS_CHARGE_MULT: bool = False
    SUPPORTS_PBC: bool = False
    SUPPORTS_IMPLICIT_SOLVATION: bool = False
    ANALYTIC_IMPLICIT_HESSIAN_MODELS: tuple = ()
    CHECKPOINT_FILENAME: dict | None = None
    REQUIRES_LOCAL_MODEL_FILE: bool = False
    # None keeps legacy/plugins permissive. Shipped backends set an explicit
    # tuple so input typos fail before a model is loaded.
    OPTION_KEYS: tuple | None = None
    # Constructor kwarg that accepts an explicit user model_path, if any.
    MODEL_PATH_OPTION: str | None = None
    # Every CalcABC backend satisfies the return-value batch contract through
    # the safe sequential fallback below. Native model-level batch backends
    # override calculate_many and set this flag to True.
    supports_batch_energy_forces: bool = False
    device: Any
    output: Any
    solvent_correction: Any
    execution_provenance: dict[str, Any]

    def __init__(self):
        super().__init__()
        self.analytic_implicit_derivatives_admitted = False

    def _reject_unsupported_pbc(self, atoms) -> None:
        if not self.SUPPORTS_PBC:
            reject_periodic_atoms(atoms, type(self).__name__)

    @staticmethod
    def _normalize_properties(properties):
        return _property_list(properties)

    @staticmethod
    def _total_charge_from_atoms(atoms) -> float:
        charge = getattr(atoms, "info", {}).get("charge", None)
        if charge is not None:
            return float(charge)

        if hasattr(atoms, "get_initial_charges"):
            initial_charges = np.asarray(atoms.get_initial_charges(), dtype=float)
            if initial_charges.size and np.all(np.isfinite(initial_charges)):
                return float(initial_charges.sum())

        return 0.0

    def calculate(
        self,
        atoms=None,
        properties=None,
        system_changes=ase.calculators.calculator.all_changes,
    ):
        target_atoms = atoms if atoms is not None else getattr(self, 'atoms', None)
        self._reject_unsupported_pbc(target_atoms)
        properties = reject_implicit_solvent_derivatives(self, properties)
        super().calculate(atoms, properties, system_changes)
        return target_atoms

    def calculate_many(
        self,
        atoms_list,
        properties=("energy", "forces"),
    ) -> BatchResult:
        """Evaluate structures through a uniform, result-driven batch API.

        The base implementation deliberately calls each backend's validated
        single-structure path. Backends may override this only when their native
        model supports an equivalent energy/force batch without changing units,
        ordering, PBC policy, or implicit-solvent semantics.
        """
        return default_calculate_many(
            self,
            atoms_list,
            properties,
        )

    @classmethod
    def build_kwargs_from_options(cls, model, model_options, *, resolved_model_path=None):
        """Translate input-header options into ctor kwargs. Backends override."""
        return {}

    def _finalize_results(self, atoms, *, energy, forces=None, hessian=None, unit=None):
        """Single entry: unit conversion + implicit-solvent + write self.results.

        Backends pass the pure model outputs (in the unit declared by
        MODEL_ENERGY_UNIT). This method converts to Hartree, then optionally
        adds the implicit-solvent correction, then writes self.results.
        """
        source_unit = unit if unit is not None else self.MODEL_ENERGY_UNIT
        energy_ha, forces_ha = _convert_energy_force_units(
            energy, forces, source_unit=source_unit
        )
        gas_energy_ha = float(energy_ha)
        structured_solvation_result = None

        if getattr(self, 'solvent_correction', None) is not None:
            if hessian is not None and self.analytic_implicit_derivatives_admitted is not True:
                raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
            if hasattr(self.solvent_correction, "evaluate"):
                solvent_result = self.solvent_correction.evaluate(
                    atoms,
                    need_forces=forces_ha is not None,
                    calculator=self,
                )
                energy_ha = energy_ha + float(solvent_result.energy_hartree)
                if forces_ha is not None:
                    if solvent_result.forces_hartree_per_angstrom is None:
                        raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
                    forces_ha = np.asarray(forces_ha) + np.asarray(
                        solvent_result.forces_hartree_per_angstrom
                    )
                self.solvation_result = solvent_result
                structured_solvation_result = solvent_result
            else:
                raise RuntimeError(
                    "Unstructured legacy implicit-solvent corrections are no "
                    "longer supported; attach an ImplicitSolvationCorrection."
                )

        # Sole results-writing chokepoint for every CalcABC backend: clear first
        # so an energy-only call cannot inherit stale forces/hessian from a
        # previous forces/hessian call on the same calculator instance.
        self.results = {}
        self.results['energy'] = float(energy_ha)
        self.results['free_energy'] = float(energy_ha)
        self.execution_provenance = calculator_execution(self)
        if forces_ha is not None:
            self.results['forces'] = forces_ha
        if hessian is not None:
            self.results['hessian'] = hessian
        precision = getattr(self, 'inference_precision_provenance', None)
        if precision is not None:
            if not isinstance(precision, dict):
                raise TypeError('Inference precision provenance must be a dictionary.')
            self.results['inference_precision'] = dict(precision)
        if structured_solvation_result is not None:
            result = structured_solvation_result
            provenance = dict(result.provenance)
            structured = {
                'energy_hartree': float(result.energy_hartree),
                'gas_energy_hartree': gas_energy_ha,
                'combined_energy_hartree': float(energy_ha),
                'components_hartree': dict(result.components_hartree),
                'provenance': provenance,
                'ase_free_energy_is_thermochemical_gibbs': False,
            }
            if precision is not None:
                structured['gas_inference_precision'] = dict(precision)
            if provenance.get('reference_only') is True:
                structured['reference_correction_hartree'] = float(result.energy_hartree)
            elif provenance.get('absolute_solvation_free_energy_claim') is False:
                structured['cluster_continuum_correction_hartree'] = float(
                    result.energy_hartree
                )
            else:
                structured['delta_g_solv_hartree'] = float(result.energy_hartree)
            self.results['solvation'] = structured
        elif hasattr(self, 'solvation_result'):
            del self.solvation_result

    def prepare_numerical_derivatives(self) -> float | None:
        """Prepare backend precision before finite differences, with an optional step hint."""
        return None

    def prepare_analytic_derivatives(self) -> None:
        """Prepare backend precision for an admitted analytic composition."""
        raise NotImplementedError(
            f"{type(self).__name__} has no admitted analytic implicit-solvent "
            "derivative preparation."
        )

    def get_hessian(self, atoms, delta: float | None = None):
        """Return the gas or complete composed-potential Hessian.

        Analytic composition is admitted only when both the gas backend and the
        attached solvent correction expose analytic Hessians.  The numerical
        path differentiates the calculator's reported forces, so it includes
        any attached energy-consistent solvent force exactly once.
        """
        self.last_numerical_hessian_diagnostics = None
        self.last_analytic_hessian_provenance = None
        self._reject_unsupported_pbc(atoms)
        mode = getattr(self, 'hessian', self.SUPPORTED_HESSIAN_MODES[0])
        if mode == 'analytic':
            from ase.constraints import FixAtoms

            constraints = list(getattr(atoms, 'constraints', []) or [])
            unsupported_constraints = [
                type(constraint).__name__
                for constraint in constraints
                if not isinstance(constraint, FixAtoms)
            ]
            if unsupported_constraints:
                raise NotImplementedError(
                    "Analytic Cartesian Hessians currently support ASE FixAtoms "
                    "constraints only. Reduced-coordinate/projection behavior is "
                    "not implemented for: "
                    + ", ".join(sorted(set(unsupported_constraints)))
                    + "."
                )
            fixed = sorted({
                int(i)
                for c in constraints
                if isinstance(c, FixAtoms)
                for i in c.get_indices()
            })

            def _apply_fixatoms(matrix: np.ndarray) -> np.ndarray:
                if fixed:
                    matrix = matrix.copy()
                    fixed_dofs = [3 * i + k for i in fixed for k in range(3)]
                    matrix[fixed_dofs, :] = 0.0
                    matrix[:, fixed_dofs] = 0.0
                return matrix

            gas_hessian = np.asarray(self._analytic_hessian(atoms), dtype=np.float64)
            expected_shape = (3 * len(atoms),) * 2
            if gas_hessian.shape != expected_shape or not np.isfinite(gas_hessian).all():
                raise ValueError(
                    "The analytic gas Hessian must be a finite (3N, 3N) array."
                )
            correction = getattr(self, 'solvent_correction', None)
            if correction is None:
                self.last_analytic_hessian_provenance = {
                    "composition": "gas-analytic",
                    "gas_backend": type(self).__name__,
                }
                return _apply_fixatoms(gas_hessian)
            if self.analytic_implicit_derivatives_admitted is not True:
                raise NotImplementedError(
                    IMPLICIT_SOLVENT_FORCE_ERROR
                    + " The gas backend has not passed analytic implicit-solvent "
                    "derivative preparation."
                )
            solvent_hessian_fn = getattr(correction, "get_hessian", None)
            if not callable(solvent_hessian_fn):
                raise NotImplementedError(
                    IMPLICIT_SOLVENT_FORCE_ERROR
                    + " The attached correction has no admitted analytic solvent Hessian; "
                    "use hessian=numerical for the complete composed-force fallback."
                )
            solvent_hessian = np.asarray(
                solvent_hessian_fn(atoms), dtype=np.float64
            )
            if (
                solvent_hessian.shape != expected_shape
                or not np.isfinite(solvent_hessian).all()
            ):
                raise ValueError(
                    "The analytic solvent Hessian must be a finite (3N, 3N) array."
                )
            solvent_provenance = dict(
                getattr(correction, "last_derivative_provenance", {}) or {}
            )
            solvent_provider = str(
                solvent_provenance.get("provider", "solvent")
            )
            self.last_analytic_hessian_provenance = {
                "composition": f"gas-analytic+{solvent_provider}-analytic",
                "gas_backend": type(self).__name__,
                "solvent": solvent_provenance,
            }
            return _apply_fixatoms(gas_hessian + solvent_hessian)
        if mode == 'numerical':
            correction = getattr(self, 'solvent_correction', None)
            if correction is not None and "forces" not in set(
                getattr(correction, "supported_properties", {"energy"})
            ):
                raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
            recommended_step = self.prepare_numerical_derivatives()
            resolve_outer_step = getattr(
                correction, "resolve_outer_curvature_step", None
            )
            if correction is not None and callable(resolve_outer_step):
                numerical_solvent = (
                    getattr(correction, "force_mode", None) == "numerical"
                )
                delta = resolve_outer_step(
                    task_delta=None if numerical_solvent else delta,
                    backend_hint=recommended_step,
                    task=getattr(correction, "task", "freq"),
                )
                preflight = getattr(
                    correction, "preflight_cartesian_outer_displacements", None
                )
                if callable(preflight):
                    preflight(atoms, delta)
            elif delta is None:
                delta = 0.002 if recommended_step is None else recommended_step
            reserve_operation = getattr(
                getattr(correction, "provider", None),
                "reserve_force_operation",
                None,
            )
            operation_context = (
                reserve_operation(
                    atom_count=len(atoms),
                    force_call_count=2 * 3 * len(atoms),
                    operation=(
                        "frequency"
                        if getattr(correction, "task", "freq") == "freq"
                        else "prfo-hessian"
                    ),
                )
                if callable(reserve_operation)
                else nullcontext()
            )
            with operation_context:
                hessian, diagnostics = numerical_hessian_from_atoms(
                    self, atoms, delta, return_diagnostics=True
                )
            if not np.isfinite(hessian).all():
                raise ValueError('Numerical Hessian contains non-finite values.')
            self.last_numerical_hessian_diagnostics = dict(diagnostics)
            if correction is not None and hasattr(
                correction, "last_outer_curvature_resolution"
            ):
                self.last_numerical_hessian_diagnostics["outer_step_resolution"] = dict(
                    correction.last_outer_curvature_resolution
                )
            return hessian
        raise ValueError(f"Unknown hessian mode: {mode!r}")

    def _analytic_hessian(self, atoms):
        """Backend autograd Hessian. Override in subclasses that can autodiff."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement analytic Hessian; "
            "set hessian='numerical' or override _analytic_hessian."
        )


    def log_error(self, error_message: str) -> None:
        """
        Logs error messages to the output file.

        Args:
            error_message: The error message to log.
        """
        with open(self.output, 'a') as file:
            file.write(f"ERROR: {error_message}\n")

    def log_info(self, info_message: list) -> None:
        """
        Logs info messages to the output file.

        Args:
            info_message: The info message to log.
        """
        with open(self.output, 'a') as file:
            for info in info_message:   
                file.write(f"{info}")

    def get_hvp(self, atoms, n: np.ndarray):
        """Hessian-vector product Hn. Override in backends that support Dimer-mode TS.

        There is deliberately no shared default: the autograd forward shape
        differs per backend, so a single implementation would silently misread
        non-matching models. Backends that can autodiff their forward override
        this; everyone else fails loudly here instead of returning garbage.
        """
        if getattr(self, 'solvent_correction', None) is not None:
            raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
        raise NotImplementedError(
            f"{type(self).__name__} does not implement get_hvp; Dimer-mode TS "
            "requires a backend-specific Hessian-vector product."
        )

    def implicit_solv_init(self, implicit: str, solvent: str):
        init_implicit_solvent(self, implicit, solvent, self.device)
    
    def implicit_solv_energy(self, atoms: ase.Atoms) -> torch.Tensor:
        """
        Compute implicit solvent correction energy if applicable.

        Args:
            atoms (ase.Atoms): Atomic structure.

        Returns:
            torch.Tensor: Implicit solvent correction energy in Hartree.
        """
        if not hasattr(self.solvent_correction, 'evaluate'):
            raise RuntimeError(
                "Unstructured legacy implicit-solvent corrections are no "
                "longer supported; attach an ImplicitSolvationCorrection."
            )
        return self.solvent_correction.evaluate(atoms).energy_hartree

    def implicit_solv_energy_and_force(self, atoms: ase.Atoms) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute implicit solvent correction energy and forces if applicable.

        Args:
            atoms (ase.Atoms): Atomic structure.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Implicit solvent correction energy in Hartree and forces in Hartree/Å.
        """
        if hasattr(self.solvent_correction, 'evaluate'):
            result = self.solvent_correction.evaluate(atoms, need_forces=True)
            if result.forces_hartree_per_angstrom is None:
                raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
            return result.energy_hartree, result.forces_hartree_per_angstrom
        raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)
