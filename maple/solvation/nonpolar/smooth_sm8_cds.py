"""Exploratory SM8-form CDS (neutral Branch-A OLS candidate) on the smooth surface.

This is the nonpolar term of the exploratory candidate documented in
``docs/route2/CDS_FIRST_OLS_STATUS.md`` (aggregate evidence and coefficients:
``docs/route2/evidence/neutral-A-cds-first-ols-20261022.json``, status
``exploratory-candidate-not-adopted``).  It is not a production default and
carries no scientific admission.

Scalar (cal mol^-1 A^-2 tensions, A^2 areas):

    G_CDS = 0.001 kcal/mol * sum_k A_k(R) (sigma_k(R) + sigma^[M])

- ``sigma_k`` uses the SM6 coordination-switch functional forms that SM8 uses
  (Marenich, Olson, Kelly, Cramer, Truhlar, J. Chem. Theory Comput. 3, 2011
  (2007), DOI 10.1021/ct7001418, eqs. 5-10 and the Table 6 slots).  For the
  elements supported here these forms, the switch reference distances and
  widths are identical to those of ``legacy_smd_cds``/``smooth_smd_cds``, so the
  vectorized kernel ``smooth_atomic_tensions`` is reused unchanged; only the
  coefficient values differ.
- The coefficient values are the unweighted least-squares fit of 2026-10-22
  (1661 neutral MNSol development training records, target = experiment minus
  the fixed Branch-A ddPCM term).  Table 6 columns are (water, n, alpha, beta).
  Water uses column 0 and has no molecular term.  A nonaqueous solvent uses
  ``sigma = c_n n + c_alpha alpha_eff + c_beta beta_eff`` with the frozen
  descriptor scaling ``alpha_eff = 0.8 alpha``, ``beta_eff = 1.1 beta``, and
  ``sigma^[M] = g_gamma gamma + g_phi2 phi^2 + g_psi2 psi^2 + g_beta2 beta_eff^2``.
- ``A_k`` is the smooth Lebedev accessible area of ``smooth_sasa`` (the V5
  surface: Lebedev 2702, quintic width 0.3 A) with sphere radius
  ``0.95 * Bondi + 0.4 A`` (Branch A).  The fit itself used the analytic DAREAL
  area; on V5 the smooth surface replaces DAREAL exactly as it does for SMD-CDS.
- Coordinates are used in Angstrom without the legacy PySCF TOANGS/Bohr
  rescaling, as in the SM8 reference kernel the fit was scored with.

Domain: H, C, N, O, F, P, S, Cl, Br.  Iodine has no SM8 Table 6 entry and was
outside the fitted domain; it is rejected rather than given invented values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

import torch

from maple.function.route2_solvents import route2_solvent_spec
from maple.solvation.coupling.operator import source_files_sha256
from maple.solvation.nonpolar.legacy_smd_cds import (
    _BONDI_MANTINA,
    _HARTREE_TO_EV,
    _LEGACY_HARTREE_TO_KCAL_MOL as _HARTREE_TO_KCAL_MOL,
)
from maple.solvation.nonpolar.smooth_smd_cds import (
    _SWITCH_EXPONENT_FLOOR,
    _TensionTables,
    smooth_atomic_tensions,
)
from maple.solvation.surfaces.smooth_sasa import (
    SmoothSASAConfig,
    SmoothSASADiagnostics,
    lebedev_tensors,
    smooth_sasa_areas_torch,
)

SM8_OLS_A_PARAMETER_SET = "route2-neutral-A-sm8-table6-cds-first-ols-20261022"
# SHA-256 of the committed public evidence file the constants below were copied
# from (checked by the unit tests).
SM8_OLS_A_EVIDENCE_PATH = "docs/route2/evidence/neutral-A-cds-first-ols-20261022.json"
SM8_OLS_A_EVIDENCE_SHA256 = (
    "2e84245c9be329384941d6064788d85adbc836163a1c0d1c8324ce1da6470dd8"
)
_SM8_DOI = "10.1021/ct7001418"
# _HARTREE_TO_KCAL_MOL = 627.509451, the constant of the SM8 reference kernel
# used for scoring the fit (shared with legacy SMD-CDS).

_SUPPORTED_ELEMENTS = ("H", "C", "N", "O", "F", "P", "S", "Cl", "Br")
_ATOMIC_NUMBER = MappingProxyType(
    {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17, "Br": 35}
)

# Fitted Table 6 slots, columns (water, n, alpha, beta), cal mol^-1 A^-2.
# Slots without training coverage keep the published SM8 value (104 alpha/beta);
# structural zeros stay zero.  Copied verbatim from SM8_OLS_A_EVIDENCE_PATH.
_FITTED_TABLE6_COLUMNS = MappingProxyType(
    {
        1: (51.30165337129687, 28.269067160299116, 0.0, 0.0),
        6: (11.368553161854592, 31.98888833465071, 61.924607737950666, 41.61362928908235),
        7: (77.23693051847656, 49.62799736804964, -155.8114604516041, 0.0),
        8: (1.9206713962032609, -28.921977874100318, 89.401591741551, -103.21528553098895),
        9: (31.275829488050608, 0.0, 0.0, 0.0),
        14: (0.0, -128.09467956188075, 0.0, 0.0),
        15: (0.0, 0.0, 0.0, 0.0),
        16: (-28.86202717108497, -42.829881135555325, 0.0, 0.0),
        17: (0.0, -29.04213732383041, 0.0, 0.0),
        35: (-10.192222928447164, -32.836709234396764, 0.0, 0.0),
        101: (-17.32137059560405, -49.52115325691549, 0.0, -43.78390359512055),
        102: (0.0, 0.0, 0.0, 0.0),
        103: (-15.615214902234072, -9.864892601797829, 109.83469365815952, 60.73633486711218),
        104: (-7.333721481466625, 0.0, 122.12, -58.17),
        105: (-50.71271514571381, -1.0860233090977927, -70.45583707310465, 0.0),
        106: (63.193028670709154, 0.0, 0.0, 215.4207439745093),
        107: (0.0, 0.0, 0.0, 0.0),
        110: (0.0, -136.04074009696348, 592.5538530026317, -126.35408289907224),
        111: (-65.66714275195028, 0.0, -583.3673877380558, 0.0),
        114: (-25.32635947272132, 0.0, 229.13277237958582, 0.0),
        115: (0.0, 0.0, 0.0, 0.0),
        116: (-61.37256994876803, 0.0, 0.0, 98.0347674376932),
        117: (0.0, 0.0, 0.0, 0.0),
        118: (0.0, 0.0, 0.0, 0.0),
    }
)
# Hydrogen tension contributions H-X, same columns.
_FITTED_H_TABLE6_COLUMNS = MappingProxyType(
    {
        6: (-58.74721634281583, -69.71775333182417, 0.0, 0.0),
        7: (-165.35192457228973, -77.49840226042738, 0.0, 0.0),
        8: (-246.08497228280402, -74.07731969308261, 0.0, 0.0),
        16: (0.0, 0.0, 0.0, 0.0),
    }
)
# Molecular surface tension coefficients (signed; descriptor products above).
_FITTED_MOLECULAR_COEFFICIENTS = MappingProxyType(
    {
        "gamma": 0.22990390374024552,
        "phi2": -2.642469897270355,
        "psi2": -9.042332372065982,
        "beta2": 3.741796517522442,
    }
)


@dataclass(frozen=True)
class SmoothSM8CDSConfig:
    surface: SmoothSASAConfig = field(default_factory=SmoothSASAConfig)
    probe_radius_angstrom: float = 0.4
    # Branch A: sphere radius = vdw_radius_scale * Bondi + probe.
    vdw_radius_scale: float = 0.95
    # Frozen nonaqueous descriptor scaling of Branch A (no effect for water).
    alpha_scale: float = 0.8
    beta_scale: float = 1.1
    parameter_set: str = SM8_OLS_A_PARAMETER_SET
    implementation_version: str = "torch-smooth-sm8-ols-a-cds-v1"


@dataclass(frozen=True)
class SmoothSM8CDSDiagnostics:
    solvent: str
    parameter_set: str
    surface: SmoothSASADiagnostics
    molecular_surface_tension_cal_mol_angstrom2: float
    switch_exponent_floor: float


@dataclass(frozen=True)
class SmoothSM8CDSState:
    energy_eV: torch.Tensor
    energy_hartree: torch.Tensor
    energy_kcal_mol: torch.Tensor
    atom_areas_angstrom2: torch.Tensor
    atom_tensions_cal_mol_angstrom2: torch.Tensor
    diagnostics: SmoothSM8CDSDiagnostics
    provenance: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))


def sm8_ols_a_parameter_tables(
    solvent: object, *, alpha_scale: float = 0.8, beta_scale: float = 1.1
) -> tuple[Mapping[int, float], Mapping[int, float], float]:
    """Effective ``(sigma, hsigma, sigma^[M])`` of the fitted candidate.

    Water takes Table 6 column 0 and no molecular term.  Other solvents use the
    catalog descriptors with the frozen alpha/beta scaling; the oxygen Coulomb
    radius of the ddPCM term is unaffected by this scaling.
    """

    spec = route2_solvent_spec(solvent)
    if spec.name == "water":
        sigma = {key: columns[0] for key, columns in _FITTED_TABLE6_COLUMNS.items()}
        hsigma = {key: columns[0] for key, columns in _FITTED_H_TABLE6_COLUMNS.items()}
        return MappingProxyType(sigma), MappingProxyType(hsigma), 0.0
    d = spec.descriptors
    n = float(d.refractive_index)
    alpha = float(d.hydrogen_bond_acidity) * alpha_scale
    beta = float(d.hydrogen_bond_basicity) * beta_scale
    gamma = float(d.surface_tension)
    phi2 = float(d.aromatic_carbon_fraction) ** 2
    psi2 = float(d.electronegative_halogen_fraction) ** 2

    def effective(columns: tuple[float, float, float, float]) -> float:
        _, by_n, by_alpha, by_beta = columns
        return by_n * n + by_alpha * alpha + by_beta * beta

    sigma = {key: effective(columns) for key, columns in _FITTED_TABLE6_COLUMNS.items()}
    hsigma = {key: effective(columns) for key, columns in _FITTED_H_TABLE6_COLUMNS.items()}
    c = _FITTED_MOLECULAR_COEFFICIENTS
    molecular = (
        c["gamma"] * gamma + c["phi2"] * phi2 + c["psi2"] * psi2 + c["beta2"] * beta**2
    )
    return MappingProxyType(sigma), MappingProxyType(hsigma), molecular


class TorchSmoothSM8CDS:
    """Coordinate-connected fitted SM8-form CDS on the smooth accessible surface."""

    def __init__(
        self,
        symbols: Sequence[str],
        solvent: str,
        device: str | torch.device = "cpu",
        *,
        dtype: torch.dtype = torch.float32,
        config: SmoothSM8CDSConfig | None = None,
    ) -> None:
        normalized = tuple(str(symbol) for symbol in symbols)
        if not normalized:
            raise ValueError("Smooth SM8 CDS requires at least one atom.")
        unsupported = sorted(set(normalized).difference(_SUPPORTED_ELEMENTS))
        if unsupported:
            raise ValueError(
                "The fitted SM8-form CDS supports only "
                f"{', '.join(_SUPPORTED_ELEMENTS)}; unsupported: "
                f"{', '.join(unsupported)}.  Iodine has no SM8 Table 6 entry and "
                "was outside the fitted domain."
            )
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("Smooth SM8 CDS supports only torch.float32 and torch.float64.")
        self._symbols = normalized
        self._solvent_spec = route2_solvent_spec(solvent)
        self._device = torch.device(device)
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device {self._device} is unavailable.")
        if self._device.type == "cuda" and self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self._dtype = dtype
        self._config = SmoothSM8CDSConfig() if config is None else config
        if not isinstance(self._config, SmoothSM8CDSConfig):
            raise TypeError("config must be a SmoothSM8CDSConfig.")
        if self._config.parameter_set != SM8_OLS_A_PARAMETER_SET:
            raise ValueError(f"Unknown SM8 CDS parameter set {self._config.parameter_set!r}.")
        import numpy as np

        radii_values = [
            self._config.vdw_radius_scale * _BONDI_MANTINA[symbol]
            + self._config.probe_radius_angstrom
            for symbol in normalized
        ]
        self._radii = torch.tensor(
            radii_values,
            dtype=dtype,
            device=self._device,
        )
        self._radii_cast = tuple(
            float(np.float32(v) if dtype is torch.float32 else np.float64(v))
            for v in radii_values
        )
        self._sigma, self._hsigma, self._molecular = sm8_ols_a_parameter_tables(
            self._solvent_spec.name,
            alpha_scale=self._config.alpha_scale,
            beta_scale=self._config.beta_scale,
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
                "maple.solvation.nonpolar.smooth_sm8_cds": module_path,
                "maple.solvation.nonpolar.smooth_smd_cds": module_path.parent
                / "smooth_smd_cds.py",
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
                "provider": "torch-smooth-sm8-cds",
                "implementation_version": self._config.implementation_version,
                "scientific_model": (
                    "SM8 Table 6 functional form with the exploratory neutral "
                    "Branch-A OLS coefficients on a smooth Lebedev accessible surface"
                ),
                "parameter_set": self._config.parameter_set,
                "parameter_evidence": SM8_OLS_A_EVIDENCE_PATH,
                "parameter_evidence_sha256": SM8_OLS_A_EVIDENCE_SHA256,
                "functional_form_reference": _SM8_DOI,
                "status": "exploratory-candidate-not-adopted",
                "surface": self._config.surface.implementation_version,
                "solvent": self._solvent_spec.name,
                "descriptor_source": self._solvent_spec.descriptor_source,
                "dtype": str(self._dtype),
                "source_files_sha256": json.dumps(
                    self._source_files_sha256, separators=(",", ":")
                ),
            }
        )
        self._provenance_sha256 = hashlib.sha256(
            json.dumps(dict(self._provenance), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        config_payload = {
            "symbols": self._symbols,
            "solvent": self._solvent_spec.name,
            "device": str(self._device),
            "dtype": str(self._dtype),
            "config": asdict(self._config),
            "radii_angstrom": self._radii_cast,
            "parameter_evidence_sha256": SM8_OLS_A_EVIDENCE_SHA256,
            "source_files_sha256": self._source_files_sha256,
            "sigma": tuple(sorted((int(k), float(v)) for k, v in self._sigma.items())),
            "hsigma": tuple(sorted((int(k), float(v)) for k, v in self._hsigma.items())),
            "molecular_surface_tension": float(self._molecular),
            "switch_exponent_floor": _SWITCH_EXPONENT_FLOOR,
        }
        self._configuration_sha256 = hashlib.sha256(
            json.dumps(config_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    @property
    def config(self) -> SmoothSM8CDSConfig:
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

    def _check_positions(self, positions: torch.Tensor, shape: tuple[int, ...]) -> None:
        if not isinstance(positions, torch.Tensor):
            raise TypeError("Smooth SM8 CDS positions must be a Torch tensor.")
        if positions.dtype != self._dtype:
            raise TypeError(
                "Smooth SM8 CDS positions must match the configured dtype "
                f"{self._dtype}; received {positions.dtype}."
            )
        if positions.device != self._device:
            raise ValueError(f"Positions are on {positions.device}, expected {self._device}.")
        if tuple(positions.shape[-2:]) != shape or positions.ndim not in (2, 3):
            raise ValueError(
                f"Smooth SM8 CDS positions must have shape {shape} or (B, *{shape})."
            )
        if not bool(torch.isfinite(positions).all()):
            raise ValueError("Smooth SM8 CDS positions must be finite.")

    def evaluate_torch(self, positions_angstrom: torch.Tensor) -> SmoothSM8CDSState:
        self._check_positions(positions_angstrom, (len(self._symbols), 3))
        if positions_angstrom.ndim != 2:
            raise ValueError("evaluate_torch takes one geometry; use energy_torch_batch.")
        surface = smooth_sasa_areas_torch(
            positions_angstrom,
            self._radii,
            self._config.surface,
            grid_tensors=self._grid_tensors,
        )
        tensions = smooth_atomic_tensions(positions_angstrom, self._tables)
        energy_kcal = (
            torch.sum(surface.areas_angstrom2 * (tensions + self._molecular)) * 0.001
        )
        energy_hartree = energy_kcal / _HARTREE_TO_KCAL_MOL
        energy_ev = energy_hartree * _HARTREE_TO_EV
        if not bool(torch.isfinite(energy_ev)):
            raise RuntimeError("Smooth SM8 CDS produced a non-finite energy.")
        return SmoothSM8CDSState(
            energy_eV=energy_ev,
            energy_hartree=energy_hartree,
            energy_kcal_mol=energy_kcal,
            atom_areas_angstrom2=surface.areas_angstrom2,
            atom_tensions_cal_mol_angstrom2=tensions,
            diagnostics=SmoothSM8CDSDiagnostics(
                solvent=self._solvent_spec.name,
                parameter_set=self._config.parameter_set,
                surface=surface.diagnostics,
                molecular_surface_tension_cal_mol_angstrom2=float(self._molecular),
                switch_exponent_floor=_SWITCH_EXPONENT_FLOOR,
            ),
            provenance=self._provenance,
        )

    def energy_torch(
        self, positions_angstrom: torch.Tensor
    ) -> torch.Tensor:
        self._check_positions(positions_angstrom, (len(self._symbols), 3))
        if positions_angstrom.ndim != 2:
            raise ValueError("energy_torch takes one geometry; use energy_torch_batch.")
        areas = smooth_sasa_areas_torch(
            positions_angstrom,
            self._radii,
            self._config.surface,
            grid_tensors=self._grid_tensors,
            compute_diagnostics=False,
            _validated_finite_positive=True,
        ).areas_angstrom2
        tensions = smooth_atomic_tensions(positions_angstrom, self._tables)
        energy_kcal = torch.sum(areas * (tensions + self._molecular)) * 0.001
        energy_ev = energy_kcal / _HARTREE_TO_KCAL_MOL * _HARTREE_TO_EV
        if not bool(torch.isfinite(energy_ev)):
            raise RuntimeError("Smooth SM8 CDS produced a non-finite energy.")
        return energy_ev

    def energy_torch_batch(
        self, positions_angstrom: torch.Tensor
    ) -> torch.Tensor:
        """Energies (eV) of a batch ``(B, N, 3)`` of this molecule's geometries."""

        self._check_positions(positions_angstrom, (len(self._symbols), 3))
        if positions_angstrom.ndim != 3:
            raise ValueError("energy_torch_batch requires positions of shape (B, N, 3).")
        areas = smooth_sasa_areas_torch(
            positions_angstrom,
            self._radii,
            self._config.surface,
            grid_tensors=self._grid_tensors,
            compute_diagnostics=False,
            _validated_finite_positive=True,
        ).areas_angstrom2
        tensions = smooth_atomic_tensions(positions_angstrom, self._tables)
        energy_kcal = torch.sum(areas * (tensions + self._molecular), dim=-1) * 0.001
        energy_ev = energy_kcal / _HARTREE_TO_KCAL_MOL * _HARTREE_TO_EV
        if not bool(torch.isfinite(energy_ev).all()):
            raise RuntimeError("Smooth SM8 CDS produced a non-finite energy.")
        return energy_ev


__all__ = [
    "SM8_OLS_A_EVIDENCE_PATH",
    "SM8_OLS_A_EVIDENCE_SHA256",
    "SM8_OLS_A_PARAMETER_SET",
    "SmoothSM8CDSConfig",
    "SmoothSM8CDSDiagnostics",
    "SmoothSM8CDSState",
    "TorchSmoothSM8CDS",
    "sm8_ols_a_parameter_tables",
]
