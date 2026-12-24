"""ASE bridge for versioned full-Torch analytic MACE-POLAR scalars."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import warnings
from pathlib import Path
from typing import TypeGuard

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from maple.function.calculator.calculator_base import (
    EV2HARTREE,
    CalcABC,
    ResultComposition,
    _convert_energy_force_units,
)
from maple.function.route2_smd_profiles import (
    PURE_TORCH_FP32_V4_WORKFLOW_POLICY,
    SUPPORTED_TORCH_SMD_PROFILES as _TORCH_PROFILE_NAMES,
    Route2SMDProfileSpec,
    pure_macepolar_expected_device,
    route2_smd_profile_spec,
)
from maple.function.route2_solvents import normalize_route2_solvent_name
from maple.solvation.coupling.state_equation import geometry_sha256
from maple.solvation.derivatives.analytic import (
    AnalyticForceEvaluation,
    AnalyticHessianEvaluation,
    AnalyticHVPEvaluation,
)
from maple.solvation.models.base import (
    model_charge_and_multiplicity,
    model_input_sha256,
)

_TEST_PES_FACTORY_TOKEN = object()
_COLLECTION_PES_FACTORY_TOKEN = object()
_REGISTERED_COLLECTION_CALCULATOR_FACTORY_TOKEN = object()
_SP_COLLECTION_PROFILE_NAMES = frozenset(
    name for name in _TORCH_PROFILE_NAMES
    if route2_smd_profile_spec(name).workflow_policy_id == PURE_TORCH_FP32_V4_WORKFLOW_POLICY
)


_IDENTIFIED_HESSIAN_TOKEN = object()


def is_registered_sp_collection_authority(
    value: object,
) -> TypeGuard["RegisteredSPCollectionCalculatorFactory"]:
    """Return whether value is the sealed calculator-layer collection authority."""

    return bool(
        type(value) is RegisteredSPCollectionCalculatorFactory
        and getattr(value, "_registration_token", None)
        is _REGISTERED_COLLECTION_CALCULATOR_FACTORY_TOKEN
    )


class _IdentifiedAnalyticHessianEvaluation:
    """One Hessian plus the exact model input used to evaluate it."""

    __slots__ = (
        "evaluation", "model_input_sha256", "charge", "multiplicity",
        "configuration_sha256", "profile_id", "scalar_contract_id", "device",
    )

    def __init__(
        self, *, evaluation, model_input_sha256, charge, multiplicity,
        configuration_sha256, profile_id, scalar_contract_id, device, _token,
    ):
        if _token is not _IDENTIFIED_HESSIAN_TOKEN:
            raise TypeError("identified Hessian contexts are calculator-issued only.")
        values = {
            "evaluation": evaluation,
            "model_input_sha256": model_input_sha256,
            "charge": charge,
            "multiplicity": multiplicity,
            "configuration_sha256": configuration_sha256,
            "profile_id": profile_id,
            "scalar_contract_id": scalar_contract_id,
            "device": device,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError("identified Hessian contexts are immutable.")


def is_identified_hessian_evaluation(value: object) -> bool:
    return type(value) is _IdentifiedAnalyticHessianEvaluation


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _normalize_torch_device(device: object) -> str:
    text = str(device).strip().lower()
    if text == "cpu":
        return text
    if text == "cuda":
        return "cuda:0"
    if text.startswith("cuda:") and text[5:].isdigit():
        return f"cuda:{int(text[5:])}"
    raise ValueError("Pure Torch MACE-POLAR device must be cpu, cuda, or cuda:N.")


def _validate_cuda_device(device: str) -> None:
    if not device.startswith("cuda:"):
        return
    import torch

    if not torch.cuda.is_available():
        raise ValueError(f"Requested {device}, but CUDA is not available.")
    index = int(device.split(":", 1)[1])
    count = int(torch.cuda.device_count())
    if index >= count:
        raise ValueError(
            f"Requested {device}, but only {count} CUDA device(s) are available."
        )


def torch_workflow_info(profile: Route2SMDProfileSpec, device: object) -> list[str]:
    """Describe the registered arithmetic without inspecting or running the model."""
    v6 = profile.name.endswith("-v6")
    fast = v6 or profile.name.endswith("-v5")
    fp32 = profile.workflow_policy_id == PURE_TORCH_FP32_V4_WORKFLOW_POLICY
    dtype = "float32" if fp32 else "float64"
    if fast and pure_macepolar_expected_device(profile) == "cuda":
        ddpcm = (
            "torch-matrix-free-l5/n194/tol=100eps(float32)/eta0.1"
            "/residual-certified-gmres/adjoint-derivatives"
        )
    elif fast:
        ddpcm = (
            "torch-dense-l5/n194/tol=100eps(float32)/eta0.1"
            "/batched-assembly/guarded-lu-stability-estimate/recompute-pair-chunks"
        )
    elif fp32:
        ddpcm = "torch-dense-l5/n194/tol=100eps(float32)/eta0.1"
    else:
        ddpcm = "torch-dense-l15/n1202/tol1e-12/eta0.1"

    if profile.nonpolar_model == "torch-smooth-sm8-ols-a-cds":
        # Exploratory Branch A (docs/route2/CDS_FIRST_OLS_STATUS.md).
        ddpcm += "/coulomb-radii=1.1*SMD+0.10A"
        cds = f"torch-smooth-lebedev2702-w0.3-sm8-ols-a-cds-{dtype}(fitted-neutral-candidate,not-adopted)"
    elif fast:
        cds = f"torch-smooth-lebedev2702-w0.3-smd-cds-{dtype}"
    else:
        cds = f"torch-legacy-smd-cds-{dtype}"

    return [
        " [EXPERIMENTAL] Route 2 pure Torch analytic total-PES workflow.\n",
        " [INFO] provider=torch\n",
        f" [INFO] profile={profile.name}\n",
        f" [INFO] execution_route={profile.execution_route}\n",
        f" [INFO] scalar_contract_id={profile.scalar_contract_id}\n",
        f" [INFO] model=macepolm device={device} dtype={dtype} response=frozen\n",
        (" [INFO] energy_accumulation=mace-polar-realspace-node-fp64-v2 "
         "dtype=float64; real-space electrostatics=float64; network/source/derivatives=float32\n"
         if v6 else ""),
        f" [INFO] ddPCM={ddpcm}; CDS={cds}\n",
        (" [INFO] Upstream precision-preserving reductions may use explicit float64 intermediates.\n"
         if fp32 else ""),
        (" [INFO] Hessian policy: analytic autograd; labelled force differences on memory exhaustion only.\n"
         if fast else
         f" [INFO] Hessian policy: analytic torch.{dtype} autograd only; "
         "no coordinate finite differences or legacy fallback.\n"),
        " [WARNING] Experimental execution is not physical or release certification.\n",
    ]


class PureMACEPolarTorchCalculator(CalcABC):
    """Expose a registered single-graph Torch scalar to MAPLE jobs.

    Public results follow MAPLE's mainline calculator convention: Hartree,
    Hartree/A and Hartree/A^2 (``_finalize_results`` converts the eV-native
    PES; ``get_hessian``/``get_hvp`` convert the eV evaluation records).  The
    immutable evaluation records themselves stay in eV.

    This facade is intentionally separate from the legacy pyddx/PySCF wrapper.
    It never constructs a Richardson derivative backend and has no fallback to
    legacy continuum or CDS kernels.
    """

    implemented_properties = ["energy", "free_energy", "forces"]
    workflow_kind = "pure-torch-analytic-total-pes"
    MODEL_ENERGY_UNIT = "eV"
    SUPPORTS_PBC = False
    SUPPORTS_CHARGE_MULT = True
    SUPPORTED_HESSIAN_MODES = ("analytic",)
    RESULT_COMPOSITION = ResultComposition.COMPLETE_TOTAL_PES
    get_spin_polarized = Calculator._deprecated_get_spin_polarized

    def __init__(
        self,
        *,
        atoms,
        solvent: str,
        device: object = "cpu",
        model: str = "macepolm",
        profile_spec: Route2SMDProfileSpec,
        _testing_pes: object | None = None,
        _testing_token: object | None = None,
        _registered_collection_pes: object | None = None,
        _registered_collection_token: object | None = None,
    ) -> None:
        super().__init__()
        normalized_device = _normalize_torch_device(device)
        if str(model).strip().lower() != "macepolm":
            raise ValueError("The pure Torch workflow requires model=macepolm.")
        if (
            not isinstance(profile_spec, Route2SMDProfileSpec)
            or profile_spec.name not in _TORCH_PROFILE_NAMES
            or profile_spec is not route2_smd_profile_spec(profile_spec.name)
            or profile_spec.provider != "torch"
            or profile_spec.execution_route != self.workflow_kind
            or profile_spec.allowed_response_modes != ("frozen",)
        ):
            raise ValueError("profile_spec is not a registered pure Torch profile.")
        expected_device = pure_macepolar_expected_device(profile_spec)
        if (expected_device == "cpu" and normalized_device != "cpu") or (
            expected_device == "cuda" and not normalized_device.startswith("cuda:")
        ):
            raise ValueError(
                f"Route 2 profile={profile_spec.name} requires device={expected_device}."
            )
        _validate_cuda_device(normalized_device)

        normalized_solvent = normalize_route2_solvent_name(solvent)
        if not profile_spec.supports_solvent(normalized_solvent):
            raise ValueError(
                f"Route 2 profile={profile_spec.name} does not support solvent={solvent}."
            )
        profile_spec.validate_atoms(atoms)
        if _testing_pes is not None and _testing_token is not _TEST_PES_FACTORY_TOKEN:
            raise ValueError("test PES injection is not a public construction path.")
        if (
            _registered_collection_pes is not None
            and _registered_collection_token is not _COLLECTION_PES_FACTORY_TOKEN
        ):
            raise ValueError(
                "collection PES injection is not a public construction path."
            )
        if _testing_pes is not None and _registered_collection_pes is not None:
            raise ValueError("Torch calculator accepts exactly one private PES path.")
        if _testing_pes is None and _registered_collection_pes is None:
            from maple.solvation.experimental.mace_polar_torch import (
                build_smd_mace_polar_torch_pes,
            )

            pes = build_smd_mace_polar_torch_pes(
                tuple(atoms.get_chemical_symbols()),
                solvent=normalized_solvent,
                device=normalized_device,
                profile=profile_spec.name,
            )
        elif _testing_pes is not None:
            pes = _testing_pes
        else:
            pes = _registered_collection_pes
        if pes is None:
            raise RuntimeError("Torch calculator PES construction returned no PES.")
        if getattr(pes, "scalar_contract_id", None) != profile_spec.scalar_contract_id:
            raise ValueError(
                "Torch PES does not implement the profile scalar contract."
            )
        pes_device = getattr(pes, "device", None)
        if (
            pes_device is not None
            and _normalize_torch_device(pes_device) != normalized_device
        ):
            raise ValueError(
                "Torch PES device does not match the requested profile device."
            )

        self._device = normalized_device
        self._model_name = "macepolm"
        self._solvent = normalized_solvent
        self._profile_spec = profile_spec
        self._pes = pes
        self.chargecalc = None
        self._configured_symbols = tuple(atoms.get_chemical_symbols())
        self._cache_key: tuple[str, str, str, str, str] | None = None
        self._hessian_cache_key: tuple[str, str, str, str, str] | None = None
        self._hessian_evaluation: object | None = None

    @classmethod
    def _from_test_pes(
        cls,
        *,
        atoms,
        solvent: str,
        pes: object,
        device: object = "cpu",
        model: str = "macepolm",
        profile_spec: Route2SMDProfileSpec,
    ) -> "PureMACEPolarTorchCalculator":
        """Build an engineering-test facade without loading the real model."""

        return cls(
            atoms=atoms,
            solvent=solvent,
            device=device,
            model=model,
            profile_spec=profile_spec,
            _testing_pes=pes,
            _testing_token=_TEST_PES_FACTORY_TOKEN,
        )

    @classmethod
    def _from_registered_collection_pes(
        cls,
        *,
        atoms,
        solvent: str,
        pes: object,
        device: object,
        profile_spec: Route2SMDProfileSpec,
    ) -> "PureMACEPolarTorchCalculator":
        return cls(
            atoms=atoms,
            solvent=solvent,
            device=device,
            model="macepolm",
            profile_spec=profile_spec,
            _registered_collection_pes=pes,
            _registered_collection_token=_COLLECTION_PES_FACTORY_TOKEN,
        )

    @property
    def device(self) -> str:
        return self._device

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def solvent(self) -> str:
        return self._solvent

    @property
    def profile_spec(self) -> Route2SMDProfileSpec:
        return self._profile_spec

    @property
    def pes(self) -> object:
        return self._pes

    @property
    def last_hessian_evaluation(self) -> object | None:
        return self._hessian_evaluation

    def _validate_atoms(self, atoms) -> tuple[str, str, str, str, str]:
        expected_device = pure_macepolar_expected_device(self._profile_spec)
        if (
            self._profile_spec.provider != "torch"
            or self._profile_spec.execution_route != self.workflow_kind
            or self._profile_spec.allowed_response_modes != ("frozen",)
            or getattr(self._pes, "scalar_contract_id", None)
            != self._profile_spec.scalar_contract_id
            or (expected_device == "cpu" and self._device != "cpu")
            or (expected_device == "cuda" and not self._device.startswith("cuda:"))
        ):
            raise RuntimeError("pure Torch workflow configuration drifted.")
        pes_device = getattr(self._pes, "device", None)
        if (
            pes_device is not None
            and _normalize_torch_device(pes_device) != self._device
        ):
            raise RuntimeError("pure Torch PES device drifted.")
        self._profile_spec.validate_atoms(atoms)
        if tuple(atoms.get_chemical_symbols()) != self._configured_symbols:
            raise ValueError("atoms differ from the calculator's configured symbols.")
        configuration = getattr(self._pes, "configuration_sha256", None)
        configuration_sha256 = (
            str(configuration())
            if callable(configuration)
            else str(configuration or "")
        )
        if not _is_sha256(configuration_sha256):
            raise RuntimeError("pure Torch PES configuration identity is not SHA256.")
        return (
            model_input_sha256(atoms),
            configuration_sha256,
            self._profile_spec.name,
            str(self._profile_spec.scalar_contract_id),
            self._device,
        )

    @staticmethod
    def _reject_hessian_constraints(atoms) -> None:
        if tuple(getattr(atoms, "constraints", ()) or ()):
            raise ValueError(
                "The pure Torch workflow does not support constrained Hessians."
            )

    def get_property(self, name, atoms=None, allow_calculation=True):
        target = atoms if atoms is not None else self.atoms
        if target is not None:
            cache_key = self._validate_atoms(target)
            # ASE's geometry change detector does not track atoms.info.
            # Charge/spin are model inputs and must invalidate detached results.
            if cache_key != self._cache_key:
                self.results = {}
        return super().get_property(name, atoms, allow_calculation)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        target = atoms if atoms is not None else self.atoms
        if target is None:
            raise ValueError("PureMACEPolarTorchCalculator requires atoms.")
        cache_key = self._validate_atoms(target)
        requested = frozenset(properties or self.implemented_properties)
        super().calculate(target, properties, system_changes)
        self._cache_key = None

        if "forces" in requested:
            evaluation = self._pes.evaluate_forces(target)
            self._validate_force_evaluation(evaluation, target, cache_key)
            energy = evaluation.energy_eV
            forces = np.asarray(evaluation.forces_eV_per_A, dtype=float)
        else:
            energy = float(self._pes.get_potential_energy(target))
            if not np.isfinite(energy):
                raise RuntimeError("pure Torch total-PES energy is invalid.")
            forces = None
        if self._validate_atoms(target) != cache_key:
            raise RuntimeError(
                "pure Torch model input or configuration changed during evaluation."
            )
        try:
            self._finalize_results(
                target,
                energy=energy,
                forces=None if forces is None else np.array(forces, copy=True),
                unit="eV",
            )
        except BaseException:
            self.results = {}
            raise
        self._cache_key = cache_key
        if cache_key != self._hessian_cache_key:
            self._hessian_cache_key = None
            self._hessian_evaluation = None

    @property
    def native_batch(self) -> bool:
        """Whether the PES evaluates several structures in one graph (V5/V6)."""
        return bool(getattr(self._pes, "native_batch", False))

    def _calculate_batch(self, atoms_list, properties):
        """Batched energy/forces for ``CalcABC.calculate_batch`` (Hartree units).

        Uses the PES's native batch (V5/V6: one graph for all members; a single
        structure keeps the single-evaluation path) and returns
        ``NotImplemented`` otherwise, so the caller evaluates members one by
        one.  A batch rejected by a physical/numerical gate (``RuntimeError``
        or ``ValueError`` other than out-of-memory) is also handed back, with a
        ``RuntimeWarning``, so the members are re-evaluated singly and each
        failure is reported for its own structure exactly as a single
        evaluation reports it.  Memory errors propagate: the caller halves
        the batch.
        """
        if not self.native_batch:
            return NotImplemented
        keys = [self._validate_atoms(atoms) for atoms in atoms_list]
        if len(atoms_list) == 1:
            # One structure keeps the exact single-evaluation kernels.
            evaluations = [self._pes.evaluate_forces(atoms_list[0])]
        else:
            try:
                evaluations = self._pes.evaluate_forces_batch(list(atoms_list))
            except NotImplementedError:
                return NotImplemented
            except (RuntimeError, ValueError) as error:
                from .._batch import _oom

                if _oom(error):
                    raise
                warnings.warn(
                    f"{self.profile_spec.name} batch of {len(atoms_list)} structures failed ({error}); "
                    "evaluating its members one by one.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return NotImplemented
        results = {name: [] for name in ("energy", "free_energy", "forces")}
        for atoms, key, evaluation in zip(atoms_list, keys, evaluations):
            self._validate_force_evaluation(evaluation, atoms, key)
            if self._validate_atoms(atoms) != key:
                raise RuntimeError(
                    "pure Torch model input or configuration changed during evaluation."
                )
            energy, forces = _convert_energy_force_units(
                evaluation.energy_eV,
                np.array(evaluation.forces_eV_per_A, dtype=float, copy=True),
                source_unit="eV",
            )
            results["energy"].append(float(energy))
            results["free_energy"].append(float(energy))
            results["forces"].append(forces)
        return {name: results[name] for name in properties}

    def _validate_force_evaluation(self, evaluation, atoms, cache_key) -> None:
        """Shared identity boundary for first-order and composed HVP results."""
        if not isinstance(evaluation, AnalyticForceEvaluation):
            raise RuntimeError(
                "pure Torch PES did not return an analytic force evaluation."
            )
        if evaluation.model_input_sha256 != cache_key[0]:
            raise RuntimeError(
                "pure Torch force evaluation model input identity changed."
            )
        if evaluation.configuration_sha256 != cache_key[1]:
            raise RuntimeError(
                "pure Torch force evaluation configuration identity changed."
            )
        if evaluation.provider_id != self._pes.provider_id:
            raise RuntimeError("pure Torch force evaluation provider identity changed.")
        if (
            evaluation.scalar_contract_id != cache_key[3]
            or evaluation.profile_id != cache_key[2]
            or evaluation.device != cache_key[4]
            or evaluation.geometry_sha256 != geometry_sha256(atoms)
        ):
            raise RuntimeError(
                "pure Torch force evaluation scalar/profile/device/geometry identity changed."
            )
        forces = evaluation.forces_eV_per_A
        if forces.shape != (len(atoms), 3) or not np.all(np.isfinite(forces)):
            raise RuntimeError("pure Torch total-PES forces are invalid.")
        if not np.isfinite(evaluation.energy_eV):
            raise RuntimeError("pure Torch total-PES energy is invalid.")

    def get_hessian_evaluation(self, atoms):
        self._reject_hessian_constraints(atoms)
        return self._hessian_for_input(atoms, self._validate_atoms(atoms))

    def _hessian_for_input(self, atoms, cache_key):
        if (
            cache_key == self._hessian_cache_key
            and self._hessian_evaluation is not None
        ):
            return self._hessian_evaluation
        evaluation = self._pes.evaluate_hessian(atoms)
        # The force-difference Hessian is V5's memory fallback; its record
        # states the method, step and raw antisymmetry.
        if getattr(evaluation, "derivative_method", None) not in (
            "torch-autograd",
            "central-difference-of-autograd-forces",
        ):
            raise RuntimeError(
                "pure Torch PES returned an unsupported Hessian derivative method."
            )
        hessian = np.asarray(getattr(evaluation, "hessian_eV_per_A2"), dtype=float)
        if hessian.shape != (3 * len(atoms), 3 * len(atoms)) or not np.all(
            np.isfinite(hessian)
        ):
            raise RuntimeError("pure Torch total-PES Hessian is invalid.")
        if self._validate_atoms(atoms) != cache_key:
            raise RuntimeError(
                "pure Torch model input or configuration changed during Hessian evaluation."
            )
        self._hessian_cache_key = cache_key
        self._hessian_evaluation = evaluation
        return evaluation

    def get_identified_hessian_evaluation(
        self, atoms
    ) -> _IdentifiedAnalyticHessianEvaluation:
        """Bind a Hessian to the charge/spin-aware input used for its evaluation."""

        cache_key = self._validate_atoms(atoms)
        self._reject_hessian_constraints(atoms)
        evaluation = self._hessian_for_input(atoms, cache_key)
        if not isinstance(evaluation, AnalyticHessianEvaluation):
            raise RuntimeError(
                "identified Hessian context requires AnalyticHessianEvaluation."
            )
        if (
            evaluation.geometry_sha256 != geometry_sha256(atoms)
            or evaluation.configuration_sha256 != cache_key[1]
            or evaluation.scalar_contract_id != cache_key[3]
            or evaluation.profile_id != cache_key[2]
            or evaluation.device != cache_key[4]
            or evaluation.provider_id != self._pes.provider_id
        ):
            raise RuntimeError(
                "pure Torch Hessian evaluation identity changed during evaluation."
            )
        if self._validate_atoms(atoms) != cache_key:
            raise RuntimeError(
                "pure Torch model input changed while binding Hessian identity."
            )
        charge, multiplicity = model_charge_and_multiplicity(atoms)
        return _IdentifiedAnalyticHessianEvaluation(
            evaluation=evaluation,
            model_input_sha256=cache_key[0],
            charge=charge,
            multiplicity=multiplicity,
            configuration_sha256=cache_key[1],
            profile_id=cache_key[2],
            scalar_contract_id=cache_key[3],
            device=cache_key[4],
            _token=_IDENTIFIED_HESSIAN_TOKEN,
        )

    def get_hessian(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, atoms, delta: float | None = None
    ) -> np.ndarray:
        if delta is not None:
            raise ValueError(
                "The analytic Torch workflow does not accept a finite-difference step."
            )
        evaluation = self.get_hessian_evaluation(atoms)
        return np.array(evaluation.hessian_eV_per_A2, dtype=float, copy=True) * EV2HARTREE

    def get_hvp(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, atoms, n: np.ndarray
    ):
        self._reject_hessian_constraints(atoms)
        cache_key = self._validate_atoms(atoms)
        direction = np.array(n, dtype=np.float64, copy=True, order="C")
        if direction.size != 3 * len(atoms) or not np.all(np.isfinite(direction)):
            raise ValueError("HVP direction must contain 3N finite components.")
        method = getattr(self._pes, "evaluate_hvp", None)
        if not callable(method):
            raise RuntimeError("pure Torch PES does not expose analytic HVP.")
        evaluation = method(atoms, direction.reshape(len(atoms), 3).copy())
        if not isinstance(evaluation, AnalyticHVPEvaluation):
            raise RuntimeError(
                "pure Torch PES did not return an analytic HVP evaluation."
            )
        try:
            evaluation = replace(evaluation)
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "pure Torch HVP evaluation failed content verification."
            ) from error
        self._validate_force_evaluation(evaluation.force_evaluation, atoms, cache_key)
        hvp = np.array(evaluation.hvp_eV_per_A2, dtype=float, copy=True)
        if hvp.shape != (len(atoms), 3) or not np.all(np.isfinite(hvp)):
            raise RuntimeError("pure Torch total-PES HVP is invalid.")
        dtype = np.float32 if evaluation.computation_dtype == "float32" else np.float64
        expected_probe = np.asarray(direction.reshape(len(atoms), 3), dtype=dtype)
        if not np.array_equal(evaluation.direction, expected_probe):
            raise RuntimeError("pure Torch HVP evaluation direction identity changed.")
        if not np.array_equal(np.asarray(n, dtype=np.float64), direction):
            raise RuntimeError("HVP direction changed during evaluation.")
        if self._validate_atoms(atoms) != cache_key:
            raise RuntimeError(
                "pure Torch model input or configuration changed during HVP evaluation."
            )
        # The record is immutable; legacy tuple consumers receive independent,
        # writable CPU arrays/tensors rather than views into its storage.
        # Hartree-family tuple (Hn, forces, energy), as every MAPLE HVP consumer.
        hvp = hvp * EV2HARTREE
        forces = np.array(
            evaluation.force_evaluation.forces_eV_per_A, dtype=float, copy=True
        ) * EV2HARTREE
        energy = evaluation.force_evaluation.energy_eV * EV2HARTREE
        try:
            import torch

            return (
                torch.as_tensor(hvp.reshape(-1), dtype=torch.float64, device="cpu"),
                torch.as_tensor(forces.reshape(-1), dtype=torch.float64, device="cpu"),
                torch.as_tensor(energy, dtype=torch.float64, device="cpu"),
            )
        except ImportError:  # pragma: no cover - Torch is a v3 prerequisite
            return hvp.reshape(-1), forces.reshape(-1), energy


@dataclass(frozen=True, slots=True)
class SPCollectionSeedRecipe:
    """Invariant registered identity retained after the seed is released."""

    model: str
    solvent: str
    device: str
    dtype: str
    profile: str
    scalar_contract_id: str
    provider_id: str
    model_provider_id: str
    model_profile_id: str
    model_configuration_sha256: str
    checkpoint_sha256: str
    continuum_lmax: int
    continuum_n_lebedev: int
    continuum_dielectric: float
    continuum_eta: float
    continuum_max_dense_bytes: int
    continuum_solve_residual_tolerance: float
    continuum_topology_margin: float
    continuum_settings_sha256: str
    cds_settings: tuple[tuple[str, str], ...]
    cds_settings_sha256: str
    source_configuration_epoch: str
    adapter_production: bool
    adapter_sealed: bool


@dataclass(frozen=True, slots=True)
class ExpectedChildIdentity:
    """Complete preflight identity for exactly one collection frame."""

    ordered_symbols: tuple[str, ...]
    exact_masses_amu: tuple[float, ...]
    charge: int
    multiplicity: int
    model_input_sha256: str
    solvent: str
    profile: str
    scalar_contract_id: str
    device: str
    dtype: str
    provider_id: str
    model_provider_id: str
    model_profile_id: str
    model_configuration_sha256: str
    checkpoint_sha256: str
    ddpcm_configuration_sha256: str
    cds_configuration_sha256: str
    pes_configuration_sha256: str
    source_configuration_epoch: str

    @classmethod
    def _from_frame(
        cls, seed: SPCollectionSeedRecipe, atoms, charge, multiplicity, *,
        input_digest: str, ddpcm_digest: str, cds_digest: str, pes_digest: str,
    ) -> "ExpectedChildIdentity":
        """Pack either the independently predicted or the observed component identities."""
        return cls(
            ordered_symbols=tuple(atoms.get_chemical_symbols()),
            exact_masses_amu=tuple(float(value) for value in atoms.get_masses()),
            charge=charge,
            multiplicity=multiplicity,
            model_input_sha256=input_digest,
            solvent=seed.solvent,
            profile=seed.profile,
            scalar_contract_id=seed.scalar_contract_id,
            device=seed.device,
            dtype=seed.dtype,
            provider_id=seed.provider_id,
            model_provider_id=seed.model_provider_id,
            model_profile_id=seed.model_profile_id,
            model_configuration_sha256=seed.model_configuration_sha256,
            checkpoint_sha256=seed.checkpoint_sha256,
            ddpcm_configuration_sha256=ddpcm_digest,
            cds_configuration_sha256=cds_digest,
            pes_configuration_sha256=pes_digest,
            source_configuration_epoch=seed.source_configuration_epoch,
        )

    def to_record(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }


class RegisteredSPCollectionCalculatorFactory:
    """Sealed authority that creates one independent CalcABC child at a time."""

    __slots__ = ("_pes_factory", "_registration_token", "record")

    def __init__(
        self,
        pes_factory: object,
        record: SPCollectionSeedRecipe,
        *,
        _token: object | None = None,
    ) -> None:
        if _token is not _REGISTERED_COLLECTION_CALCULATOR_FACTORY_TOKEN:
            raise ValueError(
                "Registered collection factories require a verified seed."
            )
        object.__setattr__(self, "_pes_factory", pes_factory)
        object.__setattr__(self, "_registration_token", _token)
        object.__setattr__(self, "record", record)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Registered collection factories are immutable.")

    @classmethod
    def from_seed(
        cls, seed: PureMACEPolarTorchCalculator
    ) -> "RegisteredSPCollectionCalculatorFactory":
        if type(seed) is not PureMACEPolarTorchCalculator:
            raise TypeError(
                "SP collection requires the canonical Torch calculator seed."
            )
        profile = seed.profile_spec
        if profile.name not in _SP_COLLECTION_PROFILE_NAMES:
            raise ValueError("SP collection is registered only for Route-2 V4/V5/V6.")
        from maple.solvation.experimental.mace_polar_torch import (
            MACEPolarTorchPES,
            RegisteredMACEPolarTorchPESFactory,
        )

        seed_pes = seed.pes
        if not isinstance(seed_pes, MACEPolarTorchPES):
            raise TypeError("SP collection seed has an invalid PES type.")
        pes_factory = RegisteredMACEPolarTorchPESFactory.from_seed_pes(seed_pes)
        source = pes_factory.record
        source_epoch = hashlib.sha256(
            Path(__file__).read_bytes() + source.source_configuration_epoch.encode("ascii")
        ).hexdigest()
        record = SPCollectionSeedRecipe(
            model=seed.model,
            solvent=seed.solvent,
            device=seed.device,
            dtype=source.computation_dtype,
            profile=profile.name,
            scalar_contract_id=str(profile.scalar_contract_id),
            provider_id=source.provider_id,
            model_provider_id=source.model_provider_id,
            model_profile_id=source.model_profile_id,
            model_configuration_sha256=source.model_configuration_sha256,
            checkpoint_sha256=source.checkpoint_sha256,
            continuum_lmax=source.continuum_lmax,
            continuum_n_lebedev=source.continuum_n_lebedev,
            continuum_dielectric=source.continuum_dielectric,
            continuum_eta=source.continuum_eta,
            continuum_max_dense_bytes=source.continuum_max_dense_bytes,
            continuum_solve_residual_tolerance=(
                source.continuum_solve_residual_tolerance
            ),
            continuum_topology_margin=source.continuum_topology_margin,
            continuum_settings_sha256=source.continuum_settings_sha256,
            cds_settings=source.cds_settings,
            cds_settings_sha256=source.cds_settings_sha256,
            source_configuration_epoch=source_epoch,
            adapter_production=source.adapter_production,
            adapter_sealed=source.adapter_sealed,
        )
        return cls(
            pes_factory,
            record,
            _token=_REGISTERED_COLLECTION_CALCULATOR_FACTORY_TOKEN,
        )

    def _child(self, atoms) -> PureMACEPolarTorchCalculator:
        from maple.solvation.experimental.mace_polar_torch import MACEPolarTorchPES

        pes = self._pes_factory.build(tuple(atoms.get_chemical_symbols()))
        child = PureMACEPolarTorchCalculator._from_registered_collection_pes(
            atoms=atoms,
            solvent=self.record.solvent,
            pes=pes,
            device=self.record.device,
            profile_spec=route2_smd_profile_spec(self.record.profile),
        )
        child_pes = child.pes
        if not isinstance(child_pes, MACEPolarTorchPES):
            raise RuntimeError("SP collection child has an invalid PES type.")
        if child_pes.model is not self._pes_factory.adapter:
            raise RuntimeError(
                "SP collection child did not retain the sealed adapter."
            )
        return child

    def _identity(
        self, atoms, child: PureMACEPolarTorchCalculator
    ) -> ExpectedChildIdentity:
        validated = child._validate_atoms(atoms)
        charge, multiplicity = model_charge_and_multiplicity(atoms)
        pes = child.pes
        from maple.solvation.experimental.mace_polar_torch import MACEPolarTorchPES
        from maple.solvation.continuum.torch_ddpcm import TorchDDPCM
        from maple.solvation.nonpolar.legacy_smd_cds import TorchLegacySMDCDS
        from maple.solvation.nonpolar.smooth_sm8_cds import TorchSmoothSM8CDS
        from maple.solvation.nonpolar.smooth_smd_cds import TorchSmoothSMDCDS

        if not isinstance(pes, MACEPolarTorchPES):
            raise RuntimeError("SP collection child has an invalid PES type.")
        # The registered PES already binds V4 to the legacy, V5 to the smooth
        # SMD and v5-sm8ols-a to the smooth SM8 CDS component; this check only
        # rejects foreign types.
        if not isinstance(pes.continuum, TorchDDPCM) or not isinstance(
            pes.solvent_term,
            (TorchLegacySMDCDS, TorchSmoothSMDCDS, TorchSmoothSM8CDS),
        ):
            raise RuntimeError("SP collection child components have invalid types.")
        return ExpectedChildIdentity._from_frame(
            self.record, atoms, charge, multiplicity,
            input_digest=validated[0],
            ddpcm_digest=pes.continuum.configuration_sha256(),
            cds_digest=pes.solvent_term.configuration_sha256(),
            pes_digest=validated[1],
        )

    def preflight(self, atoms) -> ExpectedChildIdentity:
        profile = route2_smd_profile_spec(self.record.profile)
        profile.validate_atoms(atoms)
        charge, multiplicity = model_charge_and_multiplicity(atoms)
        try:
            expected = self._pes_factory.expected_configuration(
                tuple(atoms.get_chemical_symbols())
            )
        except Exception as exc:
            from maple.function.dispatcher.sp.collection import (
                SPCollectionGlobalPreflightError,
            )
            message = str(exc)
            exc.__traceback__ = None
            exc.__cause__ = None
            exc.__context__ = None
            raise SPCollectionGlobalPreflightError(message) from None
        return ExpectedChildIdentity._from_frame(
            self.record, atoms, charge, multiplicity,
            input_digest=model_input_sha256(atoms),
            ddpcm_digest=expected.ddpcm_configuration_sha256,
            cds_digest=expected.cds_configuration_sha256,
            pes_digest=expected.pes_configuration_sha256,
        )

    def build(self, atoms) -> PureMACEPolarTorchCalculator:
        return self._child(atoms)

    def verify(
        self,
        atoms,
        child: PureMACEPolarTorchCalculator,
        expected: ExpectedChildIdentity,
    ) -> None:
        if self._identity(atoms, child) != expected:
            raise RuntimeError("SP collection child identity drifted from preflight.")


def is_pure_mace_polar_torch_calculator(calculator: object) -> bool:
    """Return whether *calculator* is the exact canonical v3 Torch facade."""

    candidate = calculator
    if type(candidate) is not PureMACEPolarTorchCalculator:
        return False
    spec = getattr(candidate, "profile_spec", None)
    if (
        not isinstance(spec, Route2SMDProfileSpec)
        or spec.name not in _TORCH_PROFILE_NAMES
    ):
        return False
    canonical = route2_smd_profile_spec(spec.name)
    expected_device = pure_macepolar_expected_device(canonical)
    return bool(
        spec is canonical
        and canonical.provider == "torch"
        and canonical.execution_route == candidate.workflow_kind
        and canonical.allowed_response_modes == ("frozen",)
        and (
            candidate.device == "cpu"
            if expected_device == "cpu"
            else candidate.device.startswith("cuda:")
        )
        and candidate.model == "macepolm"
        and canonical.supports_solvent(candidate.solvent)
        and getattr(candidate.pes, "scalar_contract_id", None)
        == canonical.scalar_contract_id
    )


__all__ = [
    "ExpectedChildIdentity",
    "PureMACEPolarTorchCalculator",
    "RegisteredSPCollectionCalculatorFactory",
    "SPCollectionSeedRecipe",
    "is_registered_sp_collection_authority",
    "is_pure_mace_polar_torch_calculator",
    "is_identified_hessian_evaluation",
]
