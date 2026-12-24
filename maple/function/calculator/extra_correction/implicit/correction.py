"""One composition boundary for MAPLE gas energies plus solvent corrections."""

from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from maple.function.read.charge_options import normalize_charge_options
from maple.function.read.filereader.mol2_reader import (
    MOL2_ATOM_ID_ARRAY,
    MOL2_IDENTITY_SHA256_KEY,
    mol2_identity_fields,
    mol2_identity_sha256,
)

from .charges import ChargeResult, prepare_charges
from .radii import GB_MODELS
from .result import SolvationDirectionalResult, SolvationResult
from .selector import (
    APBS_OPTIONS,
    OPENMM_OPTIONS,
    resolve_force_mode,
    resolve_implicit_provider,
)

# Compatibility patch target; the legacy implementation is imported only on demand.
OpenMMGB = None

_ATOM_IDENTITY_ARRAY = "_maple_implicit_atom_identity"

_COMMON_SOLVENT_KEYS = frozenset(
    {
        "method",
        "implicit",
        "provider",
        "model",
        "profile",
        "nonpolar",
        "experimental",
        "mode",
        "inner",
    }
)


def _validate_provider_identity(
    options: dict[str, Any], method: str, provider: str
) -> None:
    """Reject misleading labels/ignored options at the exported API boundary."""
    if str(options.get("implicit", "water")).lower() != "water":
        raise ValueError("Implicit-solvation providers support implicit=water only.")
    family = (method, provider)
    if family != ("gb", "openmm") and OPENMM_OPTIONS.intersection(options):
        raise ValueError("OpenMM execution options require method=gb, provider=openmm.")
    if family == ("gb", "torch"):
        extra = frozenset({'dtype'})
        if options.get('dtype', 'float64') not in {'float32', 'float64'}:
            raise ValueError('Independent OBC-II dtype must be float32 or float64.')
        model = "obc2"
        profile = "obc2-mbondi2"
        default_nonpolar, allowed_nonpolar = "ace", {"ace", "none"}
        if str(options.get("model", model)).lower() != model:
            raise ValueError("provider=torch requires model=obc2.")
    elif family == ("gb", "openmm"):
        extra = OPENMM_OPTIONS
        model = str(options.get("model", "obc2")).lower()
        if model not in GB_MODELS:
            raise ValueError(f"Unsupported OpenMM GB model: {model!r}.")
        profile = GB_MODELS[model]["profile"]
        default_nonpolar, allowed_nonpolar = "ace", {"ace", "lcpo", "none"}
    else:
        profiles = {
            ("gb", "ambertools"): (
                "chagb",
                "chagb-bondi-pbsa-inp2",
                "cavity-dispersion",
                {"executable", "timeout"},
            ),
            ("pb", "apbs"): ("lpb", "generic-mbondi2", "apbs", APBS_OPTIONS),
            ("pb", "ddx"): (
                "lpb",
                "ddlpb-union-mbondi2-v1",
                "none",
                {"solvent_kappa_inverse_angstrom"},
            ),
            ("pb", "amber-pbsa"): (
                "lpb",
                "abcg2-pbsa-2023",
                "amber-pbsa",
                {"executable", "timeout"},
            ),
        }
        if family not in profiles:
            raise ValueError(
                f"Unsupported implicit-{method.upper()} provider: {provider!r}."
            )
        model, profile, default_nonpolar, extra = profiles[family]
        if str(options.get("model", model)).lower() != model:
            raise ValueError(f"provider={provider} requires model={model}.")
        allowed_nonpolar = {default_nonpolar}
    conflicts = sorted(set(options) - (_COMMON_SOLVENT_KEYS | extra))
    if conflicts:
        raise ValueError(
            f"provider={provider} does not support options: {', '.join(conflicts)}."
        )
    if str(options.get("profile", profile)).lower() != profile:
        raise ValueError(
            f"provider={provider}, model={model} requires profile={profile}."
        )
    if str(options.get("nonpolar", default_nonpolar)).lower() not in allowed_nonpolar:
        raise ValueError(
            f"provider={provider}, model={model} requires nonpolar in {sorted(allowed_nonpolar)}."
        )


def _positive_finite(value: Any, *, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _task_contract(task_context: Any) -> tuple[str, str, Any]:
    if task_context is None:
        return "sp", "", None
    if isinstance(task_context, str):
        value = task_context.lower()
        if value in {"prfo", "dimer"}:
            return "ts", value, None
        return value, "", None
    if not isinstance(task_context, dict):
        raise TypeError("task_context must be a task name or mapping")
    task = str(task_context.get("task", "sp")).lower()
    method = str(task_context.get("method", "")).lower()
    if task in {"prfo", "dimer"}:
        task, method = "ts", task
    return task, method, task_context.get("delta")


def _validate_direct_contract(
    solvation_options: dict[str, Any],
    task_context: Any,
) -> tuple[str, str, str | None, str, str, Any]:
    """Pure compatibility validation run before charge/tool/audit side effects."""
    for key in ("method", "provider", "model", "profile", "implicit", "nonpolar"):
        if key in solvation_options and not isinstance(solvation_options[key], str):
            raise ValueError(f"Solvation {key} must be an explicit string selector.")
    if solvation_options.get("experimental") is not True:
        raise ValueError(
            "Implicit-solvation providers have not passed MAPLE's public scientific benchmark gate; "
            "set experimental=true explicitly."
        )
    method = str(solvation_options.get("method", "")).lower()
    if method not in {"gb", "pb"}:
        raise ValueError(f"Unsupported implicit-solvation method: {method!r}.")
    provider = resolve_implicit_provider(solvation_options)
    force_mode = resolve_force_mode(solvation_options, method, provider)
    _validate_provider_identity(solvation_options, method, provider)

    task, task_method, task_delta = _task_contract(task_context)
    return method, provider, force_mode, task, task_method, task_delta


def _topology_signature(fields: dict) -> str:
    return json.dumps(fields, sort_keys=True, separators=(",", ":"), default=str)


class ImplicitSolvationCorrection:
    """Prepare charge/provider state once and evaluate additive solvent terms."""

    def __init__(
        self,
        atoms,
        charge_options: dict[str, Any],
        solvation_options: dict[str, Any],
        *,
        output: str | os.PathLike[str] | None = None,
        model_device=None,
        task_context: Any = None,
    ):
        charge_options = normalize_charge_options(charge_options)
        solvation_options = dict(solvation_options)
        (
            method,
            provider_name,
            force_mode,
            self.task,
            self.task_method,
            self.task_delta,
        ) = _validate_direct_contract(
            solvation_options, task_context
        )
        if method == "gb" and provider_name == "torch":
            solvation_options.update(
                provider="torch",
                model="obc2",
                profile="obc2-mbondi2",
                nonpolar=str(solvation_options.get("nonpolar", "ace")).lower(),
            )
        elif method == "gb" and provider_name == "openmm":
            model = str(solvation_options.get("model", "obc2")).lower()
            solvation_options.update(
                provider="openmm",
                model=model,
                profile=GB_MODELS[model]["profile"],
                nonpolar=str(solvation_options.get("nonpolar", "ace")).lower(),
            )
        self.atoms = atoms
        mol2_metadata = atoms.info.get("mol2")
        mol2_atom_identity = atoms.arrays.get(MOL2_ATOM_ID_ARRAY)
        if isinstance(mol2_metadata, dict):
            if (
                mol2_metadata.get(MOL2_IDENTITY_SHA256_KEY)
                != mol2_identity_sha256(mol2_metadata)
            ):
                raise ValueError(
                    "MOL2 atom/type/substructure/topology metadata changed "
                    "after MOL2Reader; refusing implicit-solvation setup."
                )
            mol2_atom_ids = tuple(
                int(value) for value in mol2_metadata.get("atom_ids", [])
            )
            if (
                mol2_atom_identity is None
                or len(mol2_atom_ids) != len(atoms)
                or tuple(int(value) for value in mol2_atom_identity)
                != mol2_atom_ids
            ):
                raise ValueError(
                    "Current ASE atom order no longer matches the source MOL2 "
                    "atom IDs; reload the structure before preparing implicit "
                    "solvation."
                )
        atom_identity = atoms.arrays.get(_ATOM_IDENTITY_ARRAY)
        install_atom_identity = atom_identity is None
        if atom_identity is None:
            atom_identity = (
                np.asarray(mol2_atom_identity, dtype=np.int64)
                if mol2_atom_identity is not None
                else np.arange(len(atoms), dtype=np.int64)
            )
        else:
            atom_identity = np.asarray(atom_identity)
            if (
                atom_identity.shape != (len(atoms),)
                or not np.issubdtype(atom_identity.dtype, np.integer)
                or len(np.unique(atom_identity)) != len(atoms)
            ):
                raise ValueError(
                    "The reserved implicit-solvation atom identity array must "
                    "contain one unique integer token per atom."
                )
        self._frozen_atom_identity_np = np.array(
            atom_identity, dtype=np.int64, copy=True
        )
        self._frozen_atomic_numbers_np = np.array(
            atoms.numbers, dtype=np.int64, copy=True
        )
        self._frozen_charge = atoms.info.get("charge", None)
        self._frozen_mult = atoms.info.get("mult", None)
        self.charge_options = charge_options
        self.solvation_options = solvation_options
        if force_mode is not None:
            self.solvation_options["mode"] = force_mode
        self.force_mode = force_mode
        self.model_device = str(model_device) if model_device is not None else None
        self.provider: Any
        inner = self.solvation_options.get("inner")
        self.inner_mode = None if inner is None else str(inner).lower()
        if self.inner_mode is not None:
            if self.inner_mode != "prebuilt":
                raise ValueError(
                    "The explicit-inner/implicit-outer runtime supports "
                    "inner=prebuilt only."
                )
            if self.charge_options["source"] != "mol2":
                raise ValueError(
                    "inner=prebuilt requires fixed #charge(source=mol2) charges "
                    "with geometry=keep for the complete cluster."
                )
            metadata = atoms.info.get("mol2", {})
            if metadata.get("component_count", 1) < 2:
                raise ValueError(
                    "inner=prebuilt requires a MOL2 cluster with at least two "
                    "connected components."
                )
        if self.inner_mode == "prebuilt" and (
            provider_name != "openmm"
            or str(solvation_options.get("nonpolar", "ace")).lower() not in {"ace", "lcpo"}
        ):
            raise ValueError(
                "inner=prebuilt is validated only with OpenMM GB and "
                "nonpolar=ACE or LCPO."
            )
        kappa_key = "solvent_kappa_inverse_angstrom"
        if provider_name == "ddx":
            if kappa_key not in self.solvation_options:
                raise ValueError(f"ddX reference requires explicit {kappa_key}.")
            self.solvation_options.update(
                provider="ddx", model="lpb", profile="ddlpb-union-mbondi2-v1", nonpolar="none"
            )
        if provider_name == "amber-pbsa":
            raise NotImplementedError(
                "The amber-pbsa/abcg2-pbsa-2023 profile remains evidence-gated: the paper's "
                "optimized atom-type radii and nonpolar parameter artifact must be supplied and "
                "reviewed before MAPLE can execute it. Use "
                "provider=apbs,profile=generic-mbondi2,experimental=true now."
            )
        if provider_name == "ambertools":
            if (
                self.charge_options["source"] != "maple"
                or self.charge_options["method"] != "am1bcc"
                or self.charge_options["geometry"] != "keep"
            ):
                raise ValueError(
                    "The validated AmberTools CHA-GB profile requires fixed "
                    "#charge(source=maple,method=am1bcc,geometry=keep), "
                    "model=chagb, profile=chagb-bondi-pbsa-inp2, "
                    "nonpolar=cavity-dispersion, and no inner=prebuilt."
                )
        output_path = Path(output).resolve() if output else Path.cwd() / "maple.out"
        # Configuration rejection must not mutate the caller's Atoms. Install
        # the reserved identity only after all provider/charge/inner gates pass.
        self.audit_dir = output_path.with_suffix(output_path.suffix + ".implicit")
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.charge_result: ChargeResult = prepare_charges(
            atoms, self.charge_options, self.audit_dir
        )
        if self.charge_result.prepared_atoms is not None:
            prepared = self.charge_result.prepared_atoms
            provenance = self.charge_result.provenance
            with output_path.open("a", encoding="utf-8") as handle:
                handle.write("\nWARNING: " + provenance["preparation"]["warning"] + "\n")
                handle.write(
                    f"AmberTools {provenance['provider_version']}: {provenance['method']}, "
                    f"executable={provenance['executable']}, "
                    f"discovery={provenance['discovery']['selection']}\n"
                )
                handle.write(
                    "Source geometry SHA256: "
                    + provenance["preparation"]["source_geometry_sha256"] + "\n"
                )
                handle.write("Prepared charged MOL2: " + provenance["prepared_charged_mol2"] + "\n")
                handle.write("Prepared MOL2 SHA256: " + provenance["prepared_charged_mol2_sha256"] + "\n")
                handle.write("AmberTools preparation audit: " + str(self.audit_dir / "preparation.json") + "\n")
            atoms.info["mol2"] = deepcopy(prepared.info["mol2"])
            atoms.set_array(MOL2_ATOM_ID_ARRAY, prepared.arrays[MOL2_ATOM_ID_ARRAY].copy())
        if install_atom_identity:
            atoms.new_array(_ATOM_IDENTITY_ARRAY, atom_identity)
        metadata = atoms.info.get("mol2")
        self._frozen_topology = (
            deepcopy(mol2_identity_fields(metadata)) if isinstance(metadata, dict) else None
        )
        self._frozen_charges_np = np.asarray(self.charge_result.charges, dtype=np.float64)
        if (
            self.charge_result.provider_positions is not None
            and self.charge_options.get("geometry", "keep") == "provider"
        ):
            atoms.set_positions(self.charge_result.provider_positions)
        atoms.set_initial_charges(self.charge_result.charges)

        self.method = method
        self.mode = self.charge_options["mode"]
        charges = self.charge_result.charges
        if provider_name == "torch":
            from .independent_obc2 import IndependentOBC2

            self.provider = IndependentOBC2(
                atoms,
                charges,
                nonpolar=solvation_options.get("nonpolar", "ace"),
                device=model_device or "cpu",
                dtype=solvation_options.get("dtype"),
            )
        elif provider_name == "openmm":
            from .openmm_gb import DEFAULT_OPENMM_PLATFORM, OpenMMGB

            self.provider = OpenMMGB(
                atoms,
                charges,
                model=solvation_options.get("model", "obc2"),
                nonpolar=solvation_options.get("nonpolar", "ace"),
                platform=solvation_options.get(
                    "platform", DEFAULT_OPENMM_PLATFORM
                ),
                model_device=model_device,
                precision=solvation_options.get("precision"),
                device_index=solvation_options.get("device_index"),
                opencl_platform_index=solvation_options.get("opencl_platform_index"),
            )
        elif provider_name == "ambertools":
            from .amber_chagb import AmberToolsChaGB

            self.provider = AmberToolsChaGB(
                atoms,
                charges,
                model_device=model_device,
                executable=solvation_options.get("executable", "gbnsr6"),
                timeout=solvation_options.get("timeout", 3600.0),
                audit_dir=self.audit_dir,
            )
        elif provider_name == "ddx":
            from .ddx_lpb import DDXLPB

            self.provider = DDXLPB(
                atoms,
                charges,
                solvent_kappa_inverse_angstrom=self.solvation_options[kappa_key],
                audit_dir=self.audit_dir,
            )
        elif provider_name == "apbs":
            from .apbs_pb import APBSLPB

            self.provider = APBSLPB(
                atoms,
                charges,
                executable=solvation_options.get("executable", "apbs"),
                grid_spacing=solvation_options.get("grid_spacing", 0.33),
                grid_points=solvation_options.get("grid_points", 97),
                probe_radius=solvation_options.get("probe_radius", 1.4),
                surface_tension=solvation_options.get("surface_tension", 0.105),
                pressure=solvation_options.get("pressure", 0.0),
                timeout=solvation_options.get("timeout", 3600.0),
                audit_dir=self.audit_dir,
            )
        else:
            raise ValueError(f"Unsupported implicit provider: {provider_name!r}.")

        self.underlying_provider = self.provider
        self.supported_properties = set(self.provider.supported_properties)
        self.last_derivative_provenance: dict[str, Any] | None = None
        is_legacy_openmm_obc2 = (
            provider_name == "openmm"
            and getattr(self.underlying_provider, "obc2_parameters", None) is not None
            and getattr(self.underlying_provider, "platform", None) == "Reference"
            and str(getattr(self.underlying_provider, "_derivative_device", ""))
            .split(":", 1)[0]
            .lower()
            == "cpu"
            and self.inner_mode is None
        )
        self.analytic_task_derivatives_admitted = bool(is_legacy_openmm_obc2)
        self._write_audit_manifest()

    def _set_analytic_task_derivatives_admitted(self, admitted: bool) -> None:
        """Keep the live admission flag and its atomic audit record together."""
        self.analytic_task_derivatives_admitted = bool(admitted)
        try:
            self._write_audit_manifest()
        except Exception:
            self.analytic_task_derivatives_admitted = False
            raise

    def _write_audit_manifest(self) -> None:
        route_formula = (
            "E_solution(R) = E_MLIP,gas(R) + G_polar(R,q_fixed) + G_nonpolar(R)"
        )
        route = {
            "name": "Additive fixed-charge PB/GB implicit solvation",
            "role": "Baseline/Product Route",
            "formula": route_formula,
            "fixed_charge": True,
            "product_contract": True,
            "prohibited_terms": {
                "gas_phase_mm_energy": False,
                "retraining": False,
                "hydration_label_residual": False,
            },
        }
        if self.method == "pb" and self.solvation_options.get("provider") == "ddx":
            route.update(
                name="Fixed-charge numerical LPB reference",
                role="Reference",
                formula="E_solution(R) = E_MLIP,gas(R) + G_ddLPB,polar(R,q_fixed)",
                product_contract=False,
                nonpolar="none",
                absolute_solvation_free_energy_claim=False,
                independent_crosscheck_complete=False,
            )
        if self.inner_mode == "prebuilt":
            route.update(
                {
                    "composition_mode": "prebuilt-explicit-inner/implicit-outer",
                    "coordinate_scope": "entire-prebuilt-cluster",
                    "thermodynamic_quantity": (
                        "fixed-shell cluster-continuum configurational potential"
                    ),
                    "absolute_solvation_free_energy_claim": False,
                    "cluster_component_count": int(
                        self.atoms.info["mol2"]["component_count"]
                    ),
                    "terms_not_computed": [
                        "cluster_formation_or_occupancy_free_energy",
                        "standard_state_conversion",
                        "solvent_cluster_reference_free_energy",
                        "cluster_conformer_ensemble",
                    ],
                }
            )
        provider_provenance = getattr(self.provider, "provenance", None)
        is_openmm_provider = self.solvation_options.get("provider") == "openmm"
        has_analytic_backend = callable(
            getattr(self.underlying_provider, "derivative_backend", None)
        ) and self.inner_mode is None
        underlying_supported = sorted(
            set(getattr(self.underlying_provider, "supported_properties", ()))
        )
        manifest = {
            "schema_version": 1,
            "route": route,
            "charge": self.charge_result.provenance,
            "solvation": (
                provider_provenance()
                if callable(provider_provenance)
                else provider_provenance
            ),
            "charge_options": self.charge_options,
            "solvation_options": self.solvation_options,
            "energy_composition": route["formula"],
            "fixed_charge_lifecycle": "reference-geometry-once",
            "capabilities": {
                "wrapper_supported_properties": sorted(self.supported_properties),
                "underlying_supported_properties": underlying_supported,
                "testing_only": False,
                "native_force": "forces" in underlying_supported,
                "numerical_force": False,
                "analytic_solvent_hessian_available": bool(
                    has_analytic_backend
                ),
                "analytic_task_derivatives_admitted": (
                    self.analytic_task_derivatives_admitted
                ),
                "production_admitted": False,
                "accuracy_certified": False,
            },
            "execution": {
                "model_device": self.model_device,
                "solvent_platform": getattr(self.underlying_provider, "platform", "CPU"),
                "solver_scope": "OpenMM platform" if is_openmm_provider else "Torch/native external solver",
            },
        }
        destination = self.audit_dir / "manifest.json"
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(
                json.dumps(manifest, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def resolve_outer_curvature_step(
        self,
        *,
        task_delta: float | None = None,
        backend_hint: float | None = None,
        task: str | None = None,
    ) -> float:
        """Resolve and record the authoritative complete-force displacement."""
        selected_task = str(task or self.task or "").lower()
        if task_delta is not None:
            step = _positive_finite(task_delta, name="task-local delta")
            source = "task-local-delta"
        elif backend_hint is not None:
            step = _positive_finite(backend_hint, name="backend numerical derivative step")
            source = "backend-recommendation"
        else:
            step = 0.002
            source = "maple-default"
        self.last_outer_curvature_resolution = {
            "task": selected_task,
            "selected_step_angstrom": step,
            "selected_source": source,
            "task_delta_angstrom": task_delta,
            "backend_hint_angstrom": backend_hint,
        }
        return step

    @staticmethod
    def _detached_at_positions(atoms, positions: np.ndarray):
        detached = atoms.copy()
        detached.calc = None
        detached.set_constraint()
        detached.set_positions(np.asarray(positions, dtype=np.float64))
        return detached

    def validate_outer_displacements(self, atoms, displaced_pairs) -> list[dict[str, Any]]:
        """Run provider-aware outer-center preflight without scalar launches."""
        validate = getattr(self.underlying_provider, "validate_outer_displacements", None)
        if not callable(validate):
            return []
        center = self._detached_at_positions(atoms, atoms.get_positions())
        pairs = [
            (
                self._detached_at_positions(atoms, minus),
                self._detached_at_positions(atoms, plus),
            )
            for minus, plus in displaced_pairs
        ]
        records = validate(center, pairs)
        self.last_outer_displacement_preflight = records
        return records

    def preflight_cartesian_outer_displacements(
        self, atoms, step_angstrom: float
    ) -> list[dict[str, Any]]:
        step = _positive_finite(step_angstrom, name="outer curvature step")

        def pairs():
            positions = np.asarray(atoms.get_positions(), dtype=np.float64)
            for coordinate in range(positions.size):
                minus, plus = positions.copy(), positions.copy()
                minus.flat[coordinate] -= step
                plus.flat[coordinate] += step
                yield minus, plus

        return self.validate_outer_displacements(atoms, pairs())

    def preflight_directional_outer_displacements(
        self, atoms, direction: np.ndarray, step_angstrom: float
    ) -> list[dict[str, Any]]:
        step = _positive_finite(step_angstrom, name="outer curvature step")
        positions = np.asarray(atoms.get_positions(), dtype=np.float64)
        vector = np.asarray(direction, dtype=np.float64).reshape(positions.shape)
        if not np.isfinite(vector).all():
            raise ValueError("outer displacement direction must be finite")
        return self.validate_outer_displacements(
            atoms,
            [(positions - step * vector, positions + step * vector)],
        )

    def _validate_bound_atoms(self, atoms) -> None:
        """Enforce the one frozen charge/radius/topology/non-PBC lifecycle."""
        if bool(np.any(getattr(atoms, "pbc", False))):
            raise ValueError(
                "Implicit solvation is non-periodic only; refusing periodic Atoms."
            )

        current_atom_identity = atoms.arrays.get(_ATOM_IDENTITY_ARRAY)
        if (
            current_atom_identity is None
            or not np.array_equal(
                current_atom_identity, self._frozen_atom_identity_np
            )
            or not np.array_equal(atoms.numbers, self._frozen_atomic_numbers_np)
        ):
            raise ValueError(
                "Implicit solvation is bound to the frozen atom identity and "
                "order used to prepare charges, radii, and topology."
            )
        if self._frozen_topology is not None:
            metadata = atoms.info.get("mol2")
            fields = mol2_identity_fields(metadata) if isinstance(metadata, dict) else None
            if fields is None or (
                fields != self._frozen_topology
                and _topology_signature(fields) != _topology_signature(self._frozen_topology)
            ):
                raise ValueError(
                    "Implicit solvation is bound to the frozen MOL2 topology used "
                    "to prepare charges, radii, and connectivity."
                )
        frozen_charge = self._frozen_charge
        frozen_mult = self._frozen_mult
        if frozen_charge is not None and atoms.info.get("charge", frozen_charge) != frozen_charge:
            raise ValueError(
                "Implicit solvation is bound to the frozen charge used at setup."
            )
        if frozen_mult is not None and atoms.info.get("mult", frozen_mult) != frozen_mult:
            raise ValueError(
                "Implicit solvation is bound to the frozen multiplicity used at setup."
            )
        if atoms.has("initial_charges"):
            frozen_charges = self._frozen_charges_np
            current_charges = atoms.arrays.get("initial_charges")
            if (
                current_charges is None
                or current_charges.shape != frozen_charges.shape
                or not np.allclose(current_charges, frozen_charges, rtol=0.0, atol=1e-12)
            ):
                raise ValueError(
                    "Implicit solvation is bound to the frozen fixed charges prepared at setup."
                )

    def _analytic_derivative_backend(self):
        if self.inner_mode is not None:
            raise NotImplementedError(
                "Analytic OBC-II derivatives are admitted only for one solute; "
                "use the complete-force numerical Hessian for inner=prebuilt."
            )
        derivative_backend = getattr(self.underlying_provider, "derivative_backend", None)
        if not callable(derivative_backend):
            raise NotImplementedError(
                "The selected solvent provider has no admitted analytic derivative backend."
            )
        return derivative_backend()

    def _record_derivative_use(
        self,
        *,
        derivative: str,
        status: str,
        provenance: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        record = {
            "schema_version": 1,
            "derivative": derivative,
            "status": status,
            "runtime_provider": str(
                getattr(self.underlying_provider, "provenance", {})
                .get("runtime_provider", self.solvation_options.get("provider", "unknown"))
                if isinstance(getattr(self.underlying_provider, "provenance", {}), dict)
                else self.solvation_options.get("provider", "unknown")
            ),
            "runtime_platform": getattr(
                self.underlying_provider, "platform", "CPU"
            ),
            "derivative_provider": "torch-obc2",
            "model_device": self.model_device,
            "provenance": dict(provenance or {}),
            "error": None
            if error is None
            else {"type": type(error).__name__, "message": str(error)},
        }
        destination = self.audit_dir / "derivative-use.json"
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.tmp"
        )
        temporary.write_text(
            json.dumps(record, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        os.replace(temporary, destination)

    def get_hessian(self, atoms) -> np.ndarray:
        """Return the admitted Torch OBC-II/ACE Cartesian Hessian."""
        self._validate_bound_atoms(atoms)
        try:
            backend = self._analytic_derivative_backend()
            hessian = np.asarray(backend.hessian(atoms), dtype=np.float64)
            provenance = dict(backend.last_derivative_provenance or {})
            self.last_derivative_provenance = provenance
            self._record_derivative_use(
                derivative="hessian", status="success", provenance=provenance
            )
            return hessian
        except Exception as exc:
            self._record_derivative_use(
                derivative="hessian", status="rejected", error=exc
            )
            raise

    def get_directional_derivatives(
        self, atoms, direction: np.ndarray
    ) -> SolvationDirectionalResult:
        """Return solvent E/F/HVP from one admitted Torch scalar graph."""
        self._validate_bound_atoms(atoms)
        try:
            backend = self._analytic_derivative_backend()
            result = backend.directional_derivatives(atoms, direction)
            provenance = dict(result.provenance)
            self.last_derivative_provenance = provenance
            self._record_derivative_use(
                derivative="directional-hvp",
                status="success",
                provenance=provenance,
            )
            return result
        except Exception as exc:
            self._record_derivative_use(
                derivative="directional-hvp", status="rejected", error=exc
            )
            raise

    def get_hvp(self, atoms, direction: np.ndarray) -> np.ndarray:
        return self.get_directional_derivatives(
            atoms, direction
        ).hvp_hartree_per_angstrom2

    def evaluate_batch(
        self,
        atoms_list,
        *,
        need_forces: bool = False,
        calculator=None,
    ) -> list[SolvationResult]:
        """Evaluate many geometries of the bound solute, one result per member.

        A provider with a native batch (independent Torch OBC-II) evaluates the
        members together; every other provider, and the prebuilt explicit-inner
        composition, evaluates them one by one through ``evaluate``.
        """
        atoms_list = list(atoms_list)
        native = getattr(self.provider, "evaluate_batch", None)
        if self.inner_mode is not None or not callable(native):
            return [
                self.evaluate(atoms, need_forces=need_forces, calculator=calculator)
                for atoms in atoms_list
            ]
        for atoms in atoms_list:
            self._validate_bound_atoms(atoms)
        return native(atoms_list, need_forces=need_forces)

    def evaluate(
        self,
        atoms,
        *,
        need_forces: bool = False,
        calculator=None,
    ) -> SolvationResult:
        self._validate_bound_atoms(atoms)
        result = self.provider.evaluate(
            atoms, need_forces=need_forces, calculator=calculator
        )
        if self.inner_mode == "prebuilt":
            return SolvationResult(
                energy_hartree=result.energy_hartree,
                forces_hartree_per_angstrom=result.forces_hartree_per_angstrom,
                components_hartree=dict(result.components_hartree),
                provenance={
                    **result.provenance,
                    "composition_mode": "prebuilt-explicit-inner/implicit-outer",
                    "thermodynamic_quantity": (
                        "fixed-shell cluster-continuum configurational potential"
                    ),
                    "absolute_solvation_free_energy_claim": False,
                },
            )
        return result
