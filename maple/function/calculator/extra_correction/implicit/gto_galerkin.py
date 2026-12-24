"""Atom-centred ``l<=1`` GTO basis used by live Route-2 couplings.

The basis maps normalized Gaussian monopole/dipole coefficients to the cavity
MEP.  Continuum response and energy pairing belong to the active coupling and
continuum modules; the retired fixed-cavity Galerkin experiment remains
available from Git history.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .electrostatic_pairing import MACE_POLAR_L1_PAIRING
from .gto_density import gaussian_multipole_potential

GTO_GALERKIN_LAYOUT = "atom-radial-raw-mace-l1-v1"


def _immutable_array(
    values: np.ndarray,
    *,
    name: str,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if (shape is not None and array.shape != shape) or not np.all(np.isfinite(array)):
        expected = "a finite array" if shape is None else f"shape {shape}"
        raise ValueError(f"{name} must be finite with {expected}.")
    result = np.array(array, dtype=float, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class AtomCenteredL1GTOBasis:
    """Normalized atom-centred Gaussian monopole/dipole basis."""

    sigmas_angstrom: tuple[float, ...]
    layout: str = GTO_GALERKIN_LAYOUT

    def __post_init__(self) -> None:
        sigmas = tuple(float(value) for value in self.sigmas_angstrom)
        if not sigmas or any(
            not math.isfinite(value) or value <= 0.0 for value in sigmas
        ):
            raise ValueError("GTO widths must be finite and positive.")
        if len(set(sigmas)) != len(sigmas):
            raise ValueError("GTO widths must be unique.")
        if self.layout != GTO_GALERKIN_LAYOUT:
            raise ValueError("Unsupported GTO Galerkin coefficient layout.")
        object.__setattr__(self, "sigmas_angstrom", sigmas)

    @property
    def radial_count(self) -> int:
        return len(self.sigmas_angstrom)

    def coefficient_shape(self, atom_count: int) -> tuple[int, int, int]:
        if isinstance(atom_count, bool) or int(atom_count) < 1:
            raise ValueError("GTO basis atom count must be positive.")
        return (int(atom_count), self.radial_count, 4)

    def validate_coefficients(
        self,
        values: np.ndarray,
        *,
        atom_count: int,
        name: str = "gto_coefficients",
    ) -> np.ndarray:
        return _immutable_array(
            values,
            name=name,
            shape=self.coefficient_shape(atom_count),
        )

    def flatten(
        self,
        values: np.ndarray,
        *,
        atom_count: int,
        name: str = "gto_coefficients",
    ) -> np.ndarray:
        coefficients = self.validate_coefficients(
            values,
            atom_count=atom_count,
            name=name,
        )
        return np.asarray(coefficients).reshape(-1).copy()

    def unflatten(
        self,
        values: np.ndarray,
        *,
        atom_count: int,
        name: str = "gto_dual",
    ) -> np.ndarray:
        vector = np.asarray(values, dtype=float)
        shape = self.coefficient_shape(atom_count)
        if vector.shape != (int(np.prod(shape)),) or not np.all(np.isfinite(vector)):
            raise ValueError(
                f"{name} must be finite with shape {(int(np.prod(shape)),)}."
            )
        return vector.reshape(shape).copy()

    def surface_operator(
        self,
        surface_points_bohr: np.ndarray,
        atom_positions_angstrom: np.ndarray,
    ) -> np.ndarray:
        """Return the dense source map ``S`` for one fixed geometry."""

        points = np.asarray(surface_points_bohr, dtype=float)
        positions = np.asarray(atom_positions_angstrom, dtype=float)
        if (
            points.ndim != 2
            or points.shape[0] == 0
            or points.shape[1] != 3
            or not np.all(np.isfinite(points))
        ):
            raise ValueError(
                "GTO Galerkin surface points must be finite with shape "
                "(n_surface, 3)."
            )
        if (
            positions.ndim != 2
            or positions.shape[0] == 0
            or positions.shape[1] != 3
            or not np.all(np.isfinite(positions))
        ):
            raise ValueError(
                "GTO Galerkin atom positions must be finite with shape " "(n_atoms, 3)."
            )

        shape = self.coefficient_shape(len(positions))
        operator = np.empty((len(points), int(np.prod(shape))), dtype=float)
        for atom_index, center in enumerate(positions):
            for radial_index, sigma in enumerate(self.sigmas_angstrom):
                for component in range(4):
                    unit = np.zeros((1, 4), dtype=float)
                    unit[0, component] = 1.0
                    column = np.ravel_multi_index(
                        (atom_index, radial_index, component),
                        shape,
                    )
                    operator[:, column] = gaussian_multipole_potential(
                        points,
                        center[None, :],
                        unit,
                        sigma_angstrom=sigma,
                    )
        operator.setflags(write=False)
        return operator

    def molecular_charge_dipole_constraints(
        self,
        atom_positions_angstrom: np.ndarray,
    ) -> np.ndarray:
        """Return ``A`` for exact total charge and Cartesian dipole moments."""

        positions = np.asarray(atom_positions_angstrom, dtype=float)
        if (
            positions.ndim != 2
            or positions.shape[0] == 0
            or positions.shape[1] != 3
            or not np.all(np.isfinite(positions))
        ):
            raise ValueError(
                "Constraint atom positions must be finite with shape " "(n_atoms, 3)."
            )
        shape = self.coefficient_shape(len(positions))
        constraints = np.zeros((4, int(np.prod(shape))), dtype=float)
        for atom_index, position in enumerate(positions):
            for radial_index in range(self.radial_count):
                monopole = np.ravel_multi_index(
                    (atom_index, radial_index, 0),
                    shape,
                )
                constraints[0, monopole] = 1.0
                constraints[1:, monopole] = position
                for cartesian_component, raw_component in enumerate(
                    MACE_POLAR_L1_PAIRING.density_to_field_indices[1:],
                    start=1,
                ):
                    constraints[
                        cartesian_component,
                        np.ravel_multi_index(
                            (atom_index, radial_index, raw_component),
                            shape,
                        ),
                    ] = 1.0
        constraints.setflags(write=False)
        return constraints
