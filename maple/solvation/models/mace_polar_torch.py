"""Coordinate-connected zero-field MACE-POLAR Torch boundary.

This module is deliberately a narrow adapter around the release-bound legacy
model adapter.  It neither reimplements MACE inference nor changes the frozen
checkpoint, source basis, long-range evaluator, or zero-field semantics.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any
import warnings

import numpy as np

from maple.function.calculator.mace._macepol_calculator import MACEPolCalculator

_NEIGHBOR_CUTOFF_GUARD_ANGSTROM = 1.0e-8
_FP32_NEIGHBOR_CUTOFF_EPSILON_FACTOR = 100.0
# Pairs inside the neighbour-cutoff guard band.  ``reject`` (historical) fails
# the evaluation.  ``warn`` (pure-Torch V5) evaluates the FP32 mask, counts the
# pairs and emits a RuntimeWarning.  MACE-POLAR-1-M uses PolynomialCutoff p=5
# at r_max=6 A: the envelope u(d)=1-21d^5+35d^6-15d^7 has u=u'=u''=0 at d=1,
# so a pair within the 7.2e-5 A FP32 band adds about 35(7.2e-5/6)^3 = 6e-14 of
# its envelope and a negligible gradient/Hessian on either side of the mask.
# The guard rejected 0.1-7.5% of evaluations of 33-163 atom molecules.
_CUTOFF_GUARD_POLICIES = frozenset({"reject", "warn"})


def _neighbor_cutoff_policy(dtype: Any, cutoff_angstrom: float) -> dict[str, object]:
    """Resolve the coordinate precision and cutoff guard used by the graph."""

    torch = __import__("torch")
    if dtype is torch.float64:
        return {
            "coordinate_dtype": "float64",
            "guard_angstrom": _NEIGHBOR_CUTOFF_GUARD_ANGSTROM,
            "guard_rule": "fixed-1e-8-angstrom-float64-legacy",
        }
    if dtype is torch.float32:
        guard = max(
            _NEIGHBOR_CUTOFF_GUARD_ANGSTROM,
            _FP32_NEIGHBOR_CUTOFF_EPSILON_FACTOR
            * float(torch.finfo(dtype).eps)
            * max(1.0, cutoff_angstrom),
        )
        return {
            "coordinate_dtype": "float32",
            "guard_angstrom": guard,
            "guard_rule": "max(1e-8,100eps*max(1,cutoff))-angstrom-float32",
        }
    raise TypeError(
        "MACE-POLAR Torch graph supports only float32 or float64 calculator dtype."
    )


class _TorchModelOnlyMACEPolCalculator(MACEPolCalculator):
    """Versioned Torch live-coordinate boundary; legacy calculators are untouched."""

    def implicit_solv_init(self, implicit: str, solvent: str) -> None:
        del implicit, solvent
        self.solvent_correction = None

    def _batch_dict(
        self,
        atoms,
        *,
        positions_tensor: Any = None,
    ) -> dict[str, Any]:
        if positions_tensor is None:
            return super()._batch_dict(atoms)
        torch = __import__("torch")
        batch = self._mace._atoms_to_batch(self._atoms_for_mace(atoms))
        model_dtype = next(self.model.parameters()).dtype
        result = batch.to_dict()
        for key, value in tuple(result.items()):
            if torch.is_tensor(value) and torch.is_floating_point(value):
                result[key] = value.to(dtype=model_dtype)
        self._check_live_positions(
            positions_tensor, np.asarray(atoms.get_positions())
        )
        result["positions"] = positions_tensor
        return self._long_range_evaluator.prepare_batch(result, r_max=self.r_max)

    def _check_live_positions(self, positions_tensor: Any, reference: Any) -> None:
        """Require live coordinates that exactly equal the central geometry."""
        torch = __import__("torch")
        model_parameter = next(self.model.parameters())
        model_dtype = model_parameter.dtype
        model_device = model_parameter.device
        if not torch.is_tensor(positions_tensor):
            raise TypeError("positions_tensor must be a torch tensor.")
        if positions_tensor.shape != reference.shape:
            raise ValueError(
                "positions_tensor must have shape "
                f"{reference.shape}; received {tuple(positions_tensor.shape)}."
            )
        if positions_tensor.dtype != model_dtype:
            raise TypeError(
                "positions_tensor must use the model dtype "
                f"{model_dtype}; received {positions_tensor.dtype}."
            )
        if positions_tensor.device != model_device:
            raise ValueError(
                "positions_tensor must be on the model device "
                f"{model_device}; received {positions_tensor.device}."
            )
        if not bool(torch.isfinite(positions_tensor).all()):
            raise ValueError("positions_tensor must contain only finite values.")
        reference_positions = torch.as_tensor(
            reference, dtype=model_dtype, device=model_device
        )
        if not torch.equal(positions_tensor.detach(), reference_positions):
            raise ValueError(
                "positions_tensor must exactly represent the supplied central "
                "geometry; changed coordinates require rebuilding and certifying "
                "the MACE neighbor topology before analytic differentiation."
            )

    def zero_field_energy_source_torch(
        self, atoms, positions_tensor: Any
    ) -> tuple[Any, Any]:
        """Return the exact existing zero-field energy/source on a live R graph."""
        torch = __import__("torch")
        batch = self._batch_dict(atoms, positions_tensor=positions_tensor)
        output = self._model_forward(
            batch,
            compute_force=False,
            compute_stress=False,
            compute_hessian=False,
        )
        if not isinstance(output, dict):
            raise TypeError("MACE-POLAR zero-field forward must return a dictionary.")
        energy = output.get("energy")
        density = output.get("density_coefficients")
        if not torch.is_tensor(energy):
            raise RuntimeError(
                "MACE-POLAR zero-field forward returned no energy tensor."
            )
        energy = energy.sum()
        if (
            energy.ndim != 0
            or energy.dtype != self.dtype
            or (energy.device != positions_tensor.device)
        ):
            raise RuntimeError(
                "MACE-POLAR zero-field energy must be one scalar tensor on the "
                "configured device and dtype."
            )
        expected_density_shape = (len(atoms), 4)
        if (
            not torch.is_tensor(density)
            or density.shape != expected_density_shape
            or density.dtype != self.dtype
            or density.device != positions_tensor.device
        ):
            received = None if density is None else tuple(density.shape)
            raise RuntimeError(
                "MACE-POLAR zero-field raw density must have shape "
                f"{expected_density_shape} on the configured device and dtype; "
                f"received {received}."
            )
        if not bool(torch.isfinite(energy)) or not bool(torch.isfinite(density).all()):
            raise RuntimeError("MACE-POLAR zero-field energy/source is non-finite.")
        if positions_tensor.requires_grad and (
            not energy.requires_grad or not density.requires_grad
        ):
            raise RuntimeError(
                "MACE-POLAR zero-field energy/source is disconnected from the "
                "caller-owned coordinate graph."
            )
        return energy, density

    def zero_field_energy_source_torch_batch(
        self, atoms_list, positions_tensor: Any
    ) -> tuple[Any, Any]:
        """Return zero-field energies ``[B]`` and raw sources ``[B,N,4]``.

        ``positions_tensor`` holds ``B`` geometries ``(B,N,3)`` of one molecule.
        Each member's graph (with its own charge/spin) is built by the same
        upstream calls as ``MACECalculator._atoms_to_batch`` without compile
        padding; the ``B`` disjoint graphs are collated into one MACE batch, so
        one forward evaluates all members.  Only the molecular real-space
        long-range profile, which evaluates every graph separately, is
        supported.
        """
        torch = __import__("torch")
        from mace import data as mace_data
        from mace.tools import torch_geometric, torch_tools

        mace = self._mace
        if not self._long_range_evaluator.is_default or mace.use_compile:
            raise NotImplementedError(
                "Batched MACE-POLAR graphs require the uncompiled molecular "
                "real-space long-range profile."
            )
        members = list(atoms_list)
        if not members:
            raise ValueError("atoms_list must contain at least one structure.")
        self._check_live_positions(
            positions_tensor, np.stack([atoms.get_positions() for atoms in members])
        )
        mace.arrays_keys.update({mace.charges_key: "charges"})
        keys = mace_data.KeySpecification(
            info_keys=mace.info_keys, arrays_keys=mace.arrays_keys
        )
        graphs = []
        with torch_tools.default_dtype(mace.default_dtype):
            for atoms in members:
                config = mace_data.config_from_atoms(
                    self._atoms_for_mace(atoms),
                    key_specification=keys,
                    head_name=mace.head,
                )
                graphs.append(
                    mace_data.AtomicData.from_config(
                        config,
                        z_table=mace.z_table,
                        cutoff=mace.r_max,
                        heads=mace.available_heads,
                    )
                )
        model_dtype = next(self.model.parameters()).dtype
        batch = (
            torch_geometric.Batch.from_data_list(graphs).to(mace.device).to_dict()
        )
        for key, value in tuple(batch.items()):
            if torch.is_tensor(value) and torch.is_floating_point(value):
                batch[key] = value.to(dtype=model_dtype)
        batch["positions"] = positions_tensor.reshape(-1, 3)
        output = self._model_forward(
            self._long_range_evaluator.prepare_batch(batch, r_max=self.r_max),
            compute_force=False,
            compute_stress=False,
            compute_hessian=False,
        )
        if not isinstance(output, dict):
            raise TypeError("MACE-POLAR zero-field forward must return a dictionary.")
        energy = output.get("energy")
        density = output.get("density_coefficients")
        count, atom_count = positions_tensor.shape[:2]
        for name, value, shape in (
            ("energy", energy, (count,)),
            ("raw density", density, (count * atom_count, 4)),
        ):
            if (
                not torch.is_tensor(value)
                or value.shape != shape
                or value.dtype != self.dtype
                or value.device != positions_tensor.device
            ):
                raise RuntimeError(
                    f"MACE-POLAR batched zero-field {name} must have shape {shape} "
                    "on the configured device and dtype."
                )
            if not bool(torch.isfinite(value).all()):
                raise RuntimeError("MACE-POLAR zero-field energy/source is non-finite.")
            if positions_tensor.requires_grad and not value.requires_grad:
                raise RuntimeError(
                    "MACE-POLAR zero-field energy/source is disconnected from the "
                    "caller-owned coordinate graph."
                )
        return energy, density.reshape(count, atom_count, 4)


def _hash(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _implementation_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class MACEPolarTorchGraphAdapter:
    """Expose the official zero-field vacuum energy/source on one live graph."""

    __slots__ = (
        "_base",
        "_calculator",
        "_configuration_sha256",
        "_cutoff_guard",
        "_model_metadata",
        "_sealed",
        "device",
        "dtype",
        "provider_id",
        "model_profile_id",
        "provenance",
        "provenance_sha256",
        "domain",
        "release_contract",
    )

    def __init__(self, base: object, *, cutoff_guard: str = "reject") -> None:
        configuration = getattr(base, "configuration_sha256", None)
        calculator = getattr(base, "_calculator", None)
        if not callable(configuration):
            raise TypeError(
                "MACE-POLAR Torch graph requires a configured base adapter."
            )
        if not callable(getattr(calculator, "zero_field_energy_source_torch", None)):
            raise TypeError(
                "MACE-POLAR calculator lacks zero_field_energy_source_torch()."
            )
        domain = getattr(base, "domain", None)
        if not callable(getattr(domain, "validate_atoms", None)):
            raise TypeError("MACE-POLAR Torch graph requires the base model domain.")
        required_attributes = (
            "device",
            "dtype",
            "provider_id",
            "model_profile_id",
            "provenance",
            "provenance_sha256",
            "release_contract",
        )
        missing = [name for name in required_attributes if not hasattr(base, name)]
        if missing:
            raise TypeError(
                "MACE-POLAR Torch graph base adapter is missing: " + ", ".join(missing)
            )
        base_configuration = configuration()
        neighbor_cutoff_angstrom = float(getattr(calculator, "r_max", math.nan))
        if not math.isfinite(neighbor_cutoff_angstrom) or (
            neighbor_cutoff_angstrom <= 0.0
        ):
            raise ValueError(
                "MACE-POLAR Torch graph requires a finite positive model cutoff."
            )
        cutoff_policy = _neighbor_cutoff_policy(
            getattr(calculator, "dtype", None), neighbor_cutoff_angstrom
        )
        metadata = {
            "schema": "route2-mace-polar-zero-field-torch-graph-v1",
            "provider_id": base.provider_id,
            "model_profile_id": base.model_profile_id,
            "provenance_sha256": base.provenance_sha256,
            "base_configuration_sha256": base_configuration,
            "device": str(base.device),
            "dtype": str(base.dtype),
            "checkpoint_sha256": base.release_contract.checkpoint_sha256,
            "long_range_evaluator_profile": (
                base.release_contract.long_range_evaluator_profile
            ),
            "field_state": "frozen-zero-external-field",
            "source_basis": "raw-mace-polar-density-coefficients-[q,y,z,x]",
            "source_units": "checkpoint-native-physical-multipoles",
            "neighbor_topology_policy": (
                "all-nonself-pairs-fixed-mask-conservative-guard-v1"
            ),
            "neighbor_cutoff_angstrom": neighbor_cutoff_angstrom,
            "neighbor_coordinate_dtype": cutoff_policy["coordinate_dtype"],
            "neighbor_cutoff_guard_angstrom": cutoff_policy["guard_angstrom"],
            "neighbor_cutoff_guard_rule": cutoff_policy["guard_rule"],
        }
        if cutoff_guard not in _CUTOFF_GUARD_POLICIES:
            raise ValueError(
                f"cutoff_guard must be one of {sorted(_CUTOFF_GUARD_POLICIES)}."
            )
        if cutoff_guard != "reject":
            # Historical metadata keeps its exact key set.
            metadata["neighbor_cutoff_guard_action"] = (
                "warn-v1:evaluate-fp32-mask-c2-polynomial-envelope"
            )
        graph_configuration = _hash(
            {
                **metadata,
                "implementation_sha256": _implementation_sha256(),
            }
        )
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_calculator", calculator)
        object.__setattr__(self, "_cutoff_guard", cutoff_guard)
        object.__setattr__(self, "_configuration_sha256", graph_configuration)
        object.__setattr__(self, "_model_metadata", MappingProxyType(metadata))
        for name in required_attributes:
            object.__setattr__(self, name, getattr(base, name))
        object.__setattr__(self, "domain", domain)
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_sealed", False):
            raise AttributeError("MACEPolarTorchGraphAdapter is immutable.")
        object.__setattr__(self, name, value)

    @property
    def model_metadata(self) -> Mapping[str, object]:
        return self._model_metadata

    def metadata(self) -> dict[str, object]:
        return dict(self._model_metadata)

    def _current_configuration_sha256(self) -> str:
        metadata = dict(self._model_metadata)
        metadata["base_configuration_sha256"] = self._base.configuration_sha256()
        return _hash(
            {
                **metadata,
                "implementation_sha256": _implementation_sha256(),
            }
        )

    def configuration_sha256(self) -> str:
        current = self._current_configuration_sha256()
        if current != self._configuration_sha256:
            raise ValueError("MACE-POLAR zero-field Torch graph configuration drifted.")
        return current

    def topology_diagnostics(self, atoms: object) -> dict[str, object]:
        """Certify one conservative fixed MACE neighbor topology.

        The MACE cutoff polynomial may be smoother than this guard requires;
        this certificate intentionally makes no global regularity claim.  It
        only rejects central geometries at coincident-center singularities or
        too close to the discrete neighbor-list cutoff for a local Hessian.
        """

        self.configuration_sha256()
        return self._topology_diagnostics(atoms)

    def _topology_diagnostics(self, atoms: object) -> dict[str, object]:
        self.domain.validate_atoms(atoms)
        coordinate_dtype = np.dtype(
            str(self._model_metadata["neighbor_coordinate_dtype"])
        )
        # Match the coordinates consumed by the configured model before host
        # distance evaluation; otherwise an FP64 host check can certify a
        # geometry that rounds onto the cutoff in the FP32 graph.
        positions = np.asarray(atoms.get_positions(), dtype=coordinate_dtype)
        if positions.shape != (len(atoms), 3) or not np.all(np.isfinite(positions)):
            raise ValueError("MACE-POLAR topology positions must be finite (N,3).")
        cutoff = float(self._model_metadata["neighbor_cutoff_angstrom"])
        cutoff_guard = float(
            self._model_metadata["neighbor_cutoff_guard_angstrom"]
        )
        pairs: list[list[object]] = []
        distances: list[float] = []
        cutoff_distances: list[float] = []
        guarded_pairs = 0
        for first in range(len(atoms)):
            for second in range(first + 1, len(atoms)):
                distance = float(np.linalg.norm(positions[second] - positions[first]))
                if not math.isfinite(distance):
                    raise ValueError("MACE-POLAR pair distance is non-finite.")
                if distance == 0.0:
                    raise ValueError(
                        "MACE-POLAR analytic topology rejects coincident atom centers."
                    )
                cutoff_distance = abs(distance - cutoff)
                if cutoff_distance <= cutoff_guard:
                    if self._cutoff_guard == "reject":
                        raise ValueError(
                            "MACE-POLAR analytic topology is within the conservative "
                            "neighbor-cutoff guard."
                        )
                    guarded_pairs += 1
                inside = distance < cutoff
                pairs.append([first, second, inside])
                distances.append(distance)
                cutoff_distances.append(cutoff_distance)
        pair_mask_order_sha256 = _hash(
            {
                "schema": "route2-mace-polar-neighbor-pair-mask-order-v1",
                "atom_count": len(atoms),
                "cutoff_angstrom": cutoff,
                "ordered_pairs": pairs,
            }
        )
        result = {
            "schema": "route2-mace-polar-neighbor-topology-diagnostics-v1",
            "policy": self._model_metadata["neighbor_topology_policy"],
            "atom_count": len(atoms),
            "nonself_pair_count": len(pairs),
            "neighbor_pair_count": sum(bool(pair[2]) for pair in pairs),
            "cutoff_angstrom": cutoff,
            "coordinate_dtype": str(coordinate_dtype),
            "cutoff_guard_angstrom": cutoff_guard,
            "cutoff_guard_rule": self._model_metadata[
                "neighbor_cutoff_guard_rule"
            ],
            "minimum_pair_distance_angstrom": (min(distances) if distances else None),
            "minimum_cutoff_distance_angstrom": (
                min(cutoff_distances) if cutoff_distances else None
            ),
            "pair_mask_order_sha256": pair_mask_order_sha256,
            "locally_fixed_neighbor_mask": guarded_pairs == 0,
            "global_regularity_proved": False,
        }
        if self._cutoff_guard != "reject":
            result["cutoff_guard_pair_count"] = guarded_pairs
            if guarded_pairs:
                warnings.warn(
                    f"{guarded_pairs} MACE-POLAR pair(s) lie within the "
                    "neighbor-cutoff guard band; the FP32 mask was evaluated and "
                    "recorded, not rejected (C2 polynomial envelope).",
                    RuntimeWarning,
                    stacklevel=4,
                )
        return result

    def energy_source_torch(self, atoms: object, positions_angstrom):
        """Return scalar vacuum energy (eV) and raw ``(N,4)`` source tensor."""

        self.configuration_sha256()
        self.domain.validate_atoms(atoms)
        self.topology_diagnostics(atoms)
        return self._calculator.zero_field_energy_source_torch(
            atoms,
            positions_angstrom,
        )

    def energy_source_torch_batch(self, atoms_list, positions_angstrom):
        """Return vacuum energies ``[B]`` (eV) and raw ``(B,N,4)`` sources."""

        self.configuration_sha256()
        for atoms in atoms_list:
            self._topology_diagnostics(atoms)
        return self._calculator.zero_field_energy_source_torch_batch(
            atoms_list,
            positions_angstrom,
        )


__all__ = ["MACEPolarTorchGraphAdapter"]
