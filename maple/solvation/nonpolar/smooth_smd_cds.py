"""SMD-CDS with vectorized tensions and a smooth accessible surface.

The CDS free energy keeps the published SMD form and parameters
(Marenich, Cramer, Truhlar, J. Phys. Chem. B 113, 6378 (2009); the tables and
switching algebra are those of ``legacy_smd_cds``, translated from PySCF 2.13.1
``pyscf/lib/solvent/mnsol.F``):

    G_CDS = 0.001 kcal/mol * sum_k A_k (sigma_k + sigma^[M]),

with geometry-dependent atomic surface tensions ``sigma_k`` (cal mol^-1 A^-2)
built from the SMD cutoff switch ``T(r) = exp(w / (r - r0 - w))`` for
``r < r0 + w`` and zero otherwise.

Two deliberate differences from ``TorchLegacySMDCDS`` define this distinct
scalar identity:

1. ``A_k`` is the smooth Lebedev accessible area of ``smooth_sasa`` instead of
   the analytic DAREAL area.  It is C2 in all coordinates, so no topology
   branch is ever rejected; it differs from DAREAL by the finite switch width
   and the angular rule (grid ripple).
2. The tensions are evaluated as dense N x N tensor algebra.  The switch is
   exactly zero where ``w / (r - r0 - w) < -80`` (value below 2e-35 there);
   this replaces the legacy hard rejection of geometries within a rounding
   tolerance of the cutoff and keeps float32 derivatives finite.

Radii (Bondi/Mantina plus the 0.4 A SMD probe), parameter tables and the
legacy coordinate scaling are unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
import torch

from maple.function.route2_solvents import route2_solvent_spec
from maple.solvation.coupling.operator import source_files_sha256
from maple.solvation.nonpolar.legacy_smd_cds import (
    _ATOMIC_NUMBER,
    _BONDI_MANTINA,
    _COORDINATE_SCALE,
    _HARTREE_TO_EV,
    _LEGACY_HARTREE_TO_KCAL_MOL,
    _REFERENCE_DISTANCE,
    _SOURCE_SHA256,
    _parameter_tables,
)
from maple.solvation.surfaces.smooth_sasa import (
    SmoothSASAConfig,
    SmoothSASADiagnostics,
    lebedev_tensors,
    smooth_sasa_areas_torch,
)
from maple.solvation.surfaces.smooth_sasa_cuda import (
    cuda_smooth_sasa_available,
    smooth_atomic_tensions_cuda,
)

# exp(-80) ~ 1.8e-35: below this the cutoff switch is set exactly to zero.
_SWITCH_EXPONENT_FLOOR = -80.0


@dataclass(frozen=True)
class SmoothSMDCDSConfig:
    surface: SmoothSASAConfig = field(default_factory=SmoothSASAConfig)
    probe_radius_angstrom: float = 0.4
    implementation_version: str = "torch-smooth-smd-cds-v1"


@dataclass(frozen=True)
class SmoothSMDCDSDiagnostics:
    solvent: str
    icds: int
    surface: SmoothSASADiagnostics
    coordinate_scale: float
    switch_exponent_floor: float


@dataclass(frozen=True)
class SmoothSMDCDSState:
    energy_eV: torch.Tensor
    energy_hartree: torch.Tensor
    energy_kcal_mol: torch.Tensor
    atom_areas_angstrom2: torch.Tensor
    atom_tensions_cal_mol_angstrom2: torch.Tensor
    diagnostics: SmoothSMDCDSDiagnostics
    provenance: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))


def cutoff_switch(
    distance: torch.Tensor, reference: torch.Tensor, width: torch.Tensor
) -> torch.Tensor:
    """SMD switch ``exp(w / (r - r0 - w))`` for ``r0 > 0`` and ``r < r0 + w``.

    The active mask is taken from detached values and the denominator is
    replaced outside it, so neither branch can produce non-finite derivatives.
    """

    # Same two subtractions as the legacy kernel: (r - r0) - w.
    denominator = (distance - reference) - width
    with torch.no_grad():
        active = (reference > 0.0) & (
            denominator < width / _SWITCH_EXPONENT_FLOOR
        )
    safe = torch.where(active, denominator, -width.expand_as(denominator))
    return torch.where(
        active, torch.exp(width / safe), torch.zeros_like(denominator)
    )


class _TensionTables:
    """Element-pattern tables for one fixed ordered symbol tuple."""

    def __init__(
        self,
        symbols: tuple[str, ...],
        sigma: Mapping[int, float],
        hsigma: Mapping[int, float],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        n = len(symbols)
        z = [_ATOMIC_NUMBER[symbol] for symbol in symbols]
        cot_reference = np.zeros((n, n))
        cot_width = np.full((n, n), 0.30)
        for i, first in enumerate(symbols):
            for j, second in enumerate(symbols):
                if i == j:
                    continue
                if {first, second} == {"C", "O"}:
                    cot_reference[i, j], cot_width[i, j] = 1.33, 0.10
                else:
                    cot_reference[i, j] = _REFERENCE_DISTANCE.get((first, second), 0.0)
        # Carbon-environment switch used by the N tension: row j (a carbon),
        # column q, reference RKK(C, element_q), width 0.30, q != j.
        environment_reference = np.array(
            [[_REFERENCE_DISTANCE.get(("C", s), 0.0) for s in symbols]] * n
        )
        np.fill_diagonal(environment_reference, 0.0)
        not_self = ~np.eye(n, dtype=bool)
        is_ = {element: np.array([s == element for s in symbols]) for element in
               ("H", "C", "N", "O", "S", "P")}
        oxygen_coefficient = np.zeros((n, n))
        sulfur_coefficient = np.zeros((n, n))
        correction = {"C": 103, "N": 106, "S": 118, "P": 114}
        for j, other in enumerate(symbols):
            if other == "O":
                oxygen_coefficient[:, j] = sigma.get(104, 0.0)
            elif other in correction:
                oxygen_coefficient[:, j] = sigma.get(correction[other], 0.0)
            if other == "S":
                sulfur_coefficient[:, j] = sigma.get(107, 0.0)
            elif other == "P":
                sulfur_coefficient[:, j] = sigma.get(115, 0.0)
        # Self pairs never contribute (the legacy cot[i][i] is zero).
        oxygen_coefficient *= not_self
        sulfur_coefficient *= not_self

        def tensor(values, kind=dtype):
            return torch.as_tensor(np.asarray(values), dtype=kind, device=device)

        self.base = tensor([sigma.get(value, 0.0) for value in z])
        self.hydrogen_coefficient = tensor([hsigma.get(value, 0.0) for value in z])
        self.cot_reference = tensor(cot_reference)
        self.cot_width = tensor(cot_width)
        self.environment_reference = tensor(environment_reference)
        self.oxygen_coefficient = tensor(oxygen_coefficient)
        self.sulfur_coefficient = tensor(sulfur_coefficient)
        self.not_self = tensor(not_self.astype(float))
        self.diagonal_3d = torch.eye(n, dtype=torch.bool, device=device)[:, :, None]
        self.mask = {key: tensor(value.astype(float)) for key, value in is_.items()}
        elem_code = {"H": 1, "C": 2, "N": 3, "O": 4, "S": 5}
        self.elem_type_u8 = torch.tensor(
            [elem_code.get(s, 0) for s in symbols], dtype=torch.uint8, device=device
        )
        self.sigma = {key: float(sigma.get(key, 0.0)) for key in (101, 102, 105, 110, 111, 116)}
        self.constants = {
            "cc1": (1.84, 0.30),
            "cc2": (1.27, 0.07),
            "triple": (1.225, 0.065),
            "environment_width": 0.30,
        }
        self.constant_tensors = {
            "cc1": (tensor(1.84), tensor(0.30)),
            "cc2": (tensor(1.27), tensor(0.07)),
            "triple": (tensor(1.225), tensor(0.065)),
            "environment_width": tensor(0.30),
        }


def _smooth_atomic_tensions_torch(
    positions: torch.Tensor, tables: _TensionTables
) -> torch.Tensor:
    """Reference vectorized PyTorch SMD atomic surface tensions (cal mol^-1 A^-2)."""

    delta = positions[..., :, None, :] - positions[..., None, :, :]
    safe_delta = torch.where(tables.diagonal_3d, torch.ones_like(delta), delta)
    distance = torch.linalg.vector_norm(safe_delta, dim=-1)

    not_self = tables.not_self
    is_h, is_c, is_n, is_o, is_s = (tables.mask[key] for key in ("H", "C", "N", "O", "S"))
    cot = cutoff_switch(distance, tables.cot_reference, tables.cot_width)

    tension = tables.base.clone()
    tension = tension + is_h * (cot @ tables.hydrogen_coefficient)
    tension = tension + is_o * torch.sum(cot * tables.oxygen_coefficient, dim=-1)
    tension = tension + is_s * torch.sum(cot * tables.sulfur_coefficient, dim=-1)

    carbon_columns = is_c[None, :] * not_self
    r0_t, w_t = tables.constant_tensors["cc1"]
    cc1 = torch.sum(carbon_columns * cutoff_switch(distance, r0_t, w_t), dim=-1)
    r0_t, w_t = tables.constant_tensors["cc2"]
    cc2 = torch.sum(carbon_columns * cutoff_switch(distance, r0_t, w_t), dim=-1)
    cn = torch.sum(cot * is_n[None, :], dim=-1)
    tension = tension + is_c * (
        cc1 * tables.sigma[101] + cc2 * tables.sigma[102] + cn * cn * tables.sigma[110]
    )

    # Nitrogen: for each carbon j, the carbon environment excludes the nitrogen
    # itself, E_j - S[j, i]; the oxygen environment cannot contain the
    # nitrogen and is EO_j.
    environment = cutoff_switch(
        distance,
        tables.environment_reference,
        tables.constant_tensors["environment_width"],
    )
    total = torch.sum(environment, dim=-1)
    oxygen_total = torch.sum(environment * is_o[None, :], dim=-1)
    carbon_environment = total[..., None, :] - environment.transpose(-2, -1)
    rtkk = torch.sum(cot * is_c[None, :] * carbon_environment**2, dim=-1)
    carbonyl = torch.sum(cot * is_c[None, :] * oxygen_total[..., None, :], dim=-1)
    r0_t, w_t = tables.constant_tensors["triple"]
    triple = torch.sum(carbon_columns * cutoff_switch(distance, r0_t, w_t), dim=-1)
    with torch.no_grad():
        positive = rtkk > 0.0
    # Exact-zero branch as in the legacy kernel: x**1.3 has an undefined
    # second derivative at zero.
    safe_rtkk = torch.where(positive, rtkk, torch.ones_like(rtkk))
    rtkk_term = torch.where(positive, safe_rtkk**1.3, torch.zeros_like(rtkk))
    tension = tension + is_n * (
        rtkk_term * tables.sigma[105]
        + carbonyl * tables.sigma[111]
        + triple * tables.sigma[116]
    )
    return tension


def smooth_atomic_tensions(
    positions: torch.Tensor, tables: _TensionTables
) -> torch.Tensor:
    """Vectorized SMD atomic surface tensions (cal mol^-1 A^-2).

    ``positions`` is ``(N, 3)`` or a batch ``(B, N, 3)``; reductions use the
    last axis, so the unbatched case is the same arithmetic.
    """
    if positions.device.type == "cuda" and cuda_smooth_sasa_available(positions.device):
        return smooth_atomic_tensions_cuda(
            positions, tables, _smooth_atomic_tensions_torch
        )
    return _smooth_atomic_tensions_torch(positions, tables)


class TorchSmoothSMDCDS:
    """Coordinate-connected SMD-CDS on the smooth accessible surface."""

    def __init__(
        self,
        symbols: Sequence[str],
        solvent: str,
        device: str | torch.device = "cpu",
        *,
        dtype: torch.dtype = torch.float32,
        config: SmoothSMDCDSConfig | None = None,
    ) -> None:
        normalized = tuple(str(symbol) for symbol in symbols)
        unsupported = sorted(set(normalized).difference(_ATOMIC_NUMBER))
        if not normalized:
            raise ValueError("Smooth SMD CDS requires at least one atom.")
        if unsupported:
            raise ValueError(
                f"Unsupported smooth SMD CDS elements: {', '.join(unsupported)}."
            )
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("Smooth SMD CDS supports only torch.float32 and torch.float64.")
        self._symbols = normalized
        self._solvent_spec = route2_solvent_spec(solvent)
        self._device = torch.device(device)
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device {self._device} is unavailable.")
        if self._device.type == "cuda" and self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self._dtype = dtype
        self._config = SmoothSMDCDSConfig() if config is None else config
        if not isinstance(self._config, SmoothSMDCDSConfig):
            raise TypeError("config must be a SmoothSMDCDSConfig.")
        radii_values = [
            _BONDI_MANTINA[symbol] + self._config.probe_radius_angstrom
            for symbol in normalized
        ]
        self._radii = torch.tensor(
            radii_values,
            dtype=dtype,
            device=self._device,
        )
        self._radii_tuple = tuple(float(value) for value in radii_values)
        self._sigma, self._hsigma, self._cssigma, self._icds = _parameter_tables(
            self._solvent_spec.name
        )
        self._tables = _TensionTables(
            normalized, self._sigma, self._hsigma, dtype=dtype, device=self._device
        )
        self._grid_tensors = lebedev_tensors(
            self._config.surface, dtype=dtype, device=self._device
        )
        module_path = Path(__file__).resolve()
        self._source_files_sha256 = source_files_sha256(
            {
                "maple.solvation._native_cuda": module_path.parents[1] / "_native_cuda.py",
                "maple.solvation.nonpolar.smooth_smd_cds": module_path,
                "maple.solvation.nonpolar.legacy_smd_cds": module_path.parent
                / "legacy_smd_cds.py",
                "maple.solvation.surfaces.smooth_sasa": module_path.parents[1]
                / "surfaces"
                / "smooth_sasa.py",
                "maple.solvation.surfaces.smooth_sasa_cuda": module_path.parents[1]
                / "surfaces"
                / "smooth_sasa_cuda.py",
                "maple.solvation.surfaces.smooth_sasa_cuda_kernels": module_path.parents[1]
                / "surfaces"
                / "smooth_sasa_cuda_kernels.cu",
                "maple.solvation.surfaces.smooth_sasa_triton": module_path.parents[1]
                / "surfaces"
                / "smooth_sasa_triton.py",
                "maple.solvation.surfaces.lebedev": module_path.parents[1]
                / "surfaces"
                / "lebedev.py",
                "maple.function.route2_solvents": module_path.parents[2]
                / "function"
                / "route2_solvents.py",
                "maple.function.smd_solvent_data": module_path.parents[2]
                / "function"
                / "smd_solvent_data.py",
            }
        )
        self._provenance = MappingProxyType(
            {
                "provider": "torch-smooth-smd-cds",
                "implementation_version": self._config.implementation_version,
                "scientific_model": (
                    "SMD-CDS parameters of PySCF-2.13.1 get_cds_legacy on a smooth "
                    "Lebedev accessible surface"
                ),
                "parameter_upstream": "pyscf/lib/solvent/mnsol.F",
                "upstream_license": "Apache-2.0",
                "upstream_sha256": _SOURCE_SHA256,
                "surface": self._config.surface.implementation_version,
                "solvent": self._solvent_spec.name,
                "descriptor_source": self._solvent_spec.descriptor_source,
                "dtype": str(self._dtype),
                "source_files_sha256": json.dumps(
                    self._source_files_sha256, separators=(",", ":")
                ),
            }
        )
        # All inputs to provenance_sha256 and configuration_sha256 are immutable
        # after __init__; precompute once to avoid per-step GPU->CPU syncs.
        self._provenance_sha256 = hashlib.sha256(
            json.dumps(dict(self._provenance), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        radii_cast = tuple(
            float(np.float32(v) if self._dtype is torch.float32 else np.float64(v))
            for v in self._radii_tuple
        )
        config_payload = {
            "symbols": self._symbols,
            "solvent": self._solvent_spec.name,
            "device": str(self._device),
            "dtype": str(self._dtype),
            "config": asdict(self._config),
            "radii_angstrom": radii_cast,
            "upstream_sha256": _SOURCE_SHA256,
            "source_files_sha256": self._source_files_sha256,
            "sigma": tuple(sorted((int(k), float(v)) for k, v in self._sigma.items())),
            "hsigma": tuple(sorted((int(k), float(v)) for k, v in self._hsigma.items())),
            "cssigma": float(self._cssigma),
            "icds": int(self._icds),
            "switch_exponent_floor": _SWITCH_EXPONENT_FLOOR,
        }
        self._configuration_sha256 = hashlib.sha256(
            json.dumps(config_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    @property
    def config(self) -> SmoothSMDCDSConfig:
        return self._config

    @property
    def provenance(self) -> Mapping[str, str]:
        return self._provenance

    @property
    def provenance_sha256(self) -> str:
        return self._provenance_sha256

    def configuration_sha256(self) -> str:
        return self._configuration_sha256

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    def evaluate_torch(self, positions_angstrom: torch.Tensor) -> SmoothSMDCDSState:
        if not isinstance(positions_angstrom, torch.Tensor):
            raise TypeError("Smooth SMD CDS positions must be a Torch tensor.")
        if positions_angstrom.dtype != self._dtype:
            raise TypeError(
                "Smooth SMD CDS positions must match the configured dtype "
                f"{self._dtype}; received {positions_angstrom.dtype}."
            )
        if positions_angstrom.device != self._device:
            raise ValueError(
                f"Positions are on {positions_angstrom.device}, expected {self._device}."
            )
        if positions_angstrom.shape != (len(self._symbols), 3):
            raise ValueError(
                f"Smooth SMD CDS positions must have shape {(len(self._symbols), 3)}."
            )
        if not bool(torch.isfinite(positions_angstrom).all()):
            raise ValueError("Smooth SMD CDS positions must be finite.")
        # Same legacy Angstrom -> Bohr -> TOANGS scaling as TorchLegacySMDCDS.
        legacy_positions = positions_angstrom * _COORDINATE_SCALE
        surface = smooth_sasa_areas_torch(
            legacy_positions,
            self._radii,
            self._config.surface,
            grid_tensors=self._grid_tensors,
        )
        tensions = smooth_atomic_tensions(legacy_positions, self._tables)
        energy_kcal = (
            torch.sum(surface.areas_angstrom2 * (tensions + self._cssigma)) * 0.001
        )
        energy_hartree = energy_kcal / _LEGACY_HARTREE_TO_KCAL_MOL
        energy_ev = energy_hartree * _HARTREE_TO_EV
        if not bool(torch.isfinite(energy_ev)):
            raise RuntimeError("Smooth SMD CDS produced a non-finite energy.")
        return SmoothSMDCDSState(
            energy_eV=energy_ev,
            energy_hartree=energy_hartree,
            energy_kcal_mol=energy_kcal,
            atom_areas_angstrom2=surface.areas_angstrom2,
            atom_tensions_cal_mol_angstrom2=tensions,
            diagnostics=SmoothSMDCDSDiagnostics(
                solvent=self._solvent_spec.name,
                icds=self._icds,
                surface=surface.diagnostics,
                coordinate_scale=_COORDINATE_SCALE,
                switch_exponent_floor=_SWITCH_EXPONENT_FLOOR,
            ),
            provenance=self._provenance,
        )

    def energy_torch(
        self, positions_angstrom: torch.Tensor
    ) -> torch.Tensor:
        if not isinstance(positions_angstrom, torch.Tensor):
            raise TypeError("Smooth SMD CDS positions must be a Torch tensor.")
        if positions_angstrom.dtype != self._dtype:
            raise TypeError(
                "Smooth SMD CDS positions must match the configured dtype "
                f"{self._dtype}; received {positions_angstrom.dtype}."
            )
        if positions_angstrom.device != self._device:
            raise ValueError(
                f"Positions are on {positions_angstrom.device}, expected {self._device}."
            )
        if positions_angstrom.shape != (len(self._symbols), 3):
            raise ValueError(
                f"Smooth SMD CDS positions must have shape {(len(self._symbols), 3)}."
            )
        if self._device.type != "cuda" or not cuda_smooth_sasa_available(self._device):
            if not bool(torch.isfinite(positions_angstrom).all()):
                raise ValueError("Smooth SMD CDS positions must be finite.")
        legacy_positions = positions_angstrom * _COORDINATE_SCALE
        areas = smooth_sasa_areas_torch(
            legacy_positions,
            self._radii,
            self._config.surface,
            grid_tensors=self._grid_tensors,
            compute_diagnostics=False,
            _validated_finite_positive=True,
        ).areas_angstrom2
        tensions = smooth_atomic_tensions(legacy_positions, self._tables)
        energy_kcal = torch.sum(areas * (tensions + self._cssigma)) * 0.001
        energy_ev = energy_kcal / _LEGACY_HARTREE_TO_KCAL_MOL * _HARTREE_TO_EV
        if not bool(torch.isfinite(energy_ev)):
            raise RuntimeError("Smooth SMD CDS produced a non-finite energy.")
        return energy_ev

    def energy_torch_batch(
        self, positions_angstrom: torch.Tensor
    ) -> torch.Tensor:
        """Energies (eV) of a batch ``(B, N, 3)`` of this molecule's geometries.

        Same scalar as :meth:`energy_torch` for every member: areas use the
        union neighbour table (exact), tensions reduce over the last axis.
        """

        if not isinstance(positions_angstrom, torch.Tensor):
            raise TypeError("Smooth SMD CDS positions must be a Torch tensor.")
        if positions_angstrom.dtype != self._dtype:
            raise TypeError(
                "Smooth SMD CDS positions must match the configured dtype "
                f"{self._dtype}; received {positions_angstrom.dtype}."
            )
        if positions_angstrom.device != self._device:
            raise ValueError(
                f"Positions are on {positions_angstrom.device}, expected {self._device}."
            )
        if positions_angstrom.ndim != 3 or positions_angstrom.shape[1:] != (
            len(self._symbols),
            3,
        ):
            raise ValueError(
                "Smooth SMD CDS batch positions must have shape "
                f"(B, {len(self._symbols)}, 3)."
            )
        if self._device.type != "cuda" or not cuda_smooth_sasa_available(self._device):
            if not bool(torch.isfinite(positions_angstrom).all()):
                raise ValueError("Smooth SMD CDS positions must be finite.")
        legacy_positions = positions_angstrom * _COORDINATE_SCALE
        areas = smooth_sasa_areas_torch(
            legacy_positions,
            self._radii,
            self._config.surface,
            grid_tensors=self._grid_tensors,
            compute_diagnostics=False,
            _validated_finite_positive=True,
        ).areas_angstrom2
        tensions = smooth_atomic_tensions(legacy_positions, self._tables)
        energy_kcal = torch.sum(areas * (tensions + self._cssigma), dim=-1) * 0.001
        energy_ev = energy_kcal / _LEGACY_HARTREE_TO_KCAL_MOL * _HARTREE_TO_EV
        if not bool(torch.isfinite(energy_ev).all()):
            raise RuntimeError("Smooth SMD CDS produced a non-finite energy.")
        return energy_ev


__all__ = [
    "SmoothSMDCDSConfig",
    "SmoothSMDCDSDiagnostics",
    "SmoothSMDCDSState",
    "TorchSmoothSMDCDS",
    "cutoff_switch",
    "smooth_atomic_tensions",
]
