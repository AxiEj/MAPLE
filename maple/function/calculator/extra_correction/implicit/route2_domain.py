"""Shared chemical-domain validation for Route-2 solvation providers."""

from __future__ import annotations

import numpy as np
from ase.data import covalent_radii

SUPPORTED_ELEMENTS = frozenset({"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"})
FORMALLY_CHARGED_TRIPOS_TYPES = frozenset({"n.4", "c.cat", "o.co2"})
MIN_MOLECULAR_MASS_DA = 16.0
MAX_MOLECULAR_MASS_DA = 500.0
CONNECTEDNESS_BOND_SCALE = 1.25


def _covalent_component_count(atoms) -> int:
    """Count components of the 1.25x covalent-radius bond graph.

    A k-d tree proposes the candidate pairs within the largest possible bond
    length (slightly widened); the unchanged criterion
    ``|r_i - r_j| <= 1.25 (R_i + R_j)`` then selects the bonds.  Memory grows
    with the number of near pairs, not with N^2.
    """

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    positions = np.asarray(atoms.get_positions(), dtype=float)
    radii = np.asarray(covalent_radii[np.asarray(atoms.numbers, dtype=int)], dtype=float)
    reach = CONNECTEDNESS_BOND_SCALE * 2.0 * float(radii.max())
    pairs = cKDTree(positions).query_pairs(
        reach * (1.0 + 1.0e-9) + 1.0e-12, output_type="ndarray"
    )
    first, second = pairs[:, 0], pairs[:, 1]
    distance = np.linalg.norm(positions[first] - positions[second], axis=-1)
    bonded = distance <= CONNECTEDNESS_BOND_SCALE * (radii[first] + radii[second])
    graph = csr_matrix(
        (np.ones(int(bonded.sum())), (first[bonded], second[bonded])),
        shape=(len(positions), len(positions)),
    )
    component_count, _ = connected_components(graph, directed=False)
    return int(component_count)


def validate_route2_domain(
    atoms,
    *,
    allow_charged: bool = False,
    max_molecular_mass_da: float | None = MAX_MOLECULAR_MASS_DA,
) -> None:
    """Validate one molecule; charged admission is explicit and profile-owned.

    Historical providers remain neutral-only. Torch V4 may admit integer
    molecular charges without weakening spin, geometry or numerical checks.
    ``max_molecular_mass_da`` is profile-owned as well: historical profiles keep
    the 500 Da bound; ``None`` (pure-Torch V5) removes the upper bound.
    """

    if type(allow_charged) is not bool:
        raise TypeError("allow_charged must be bool.")
    if max_molecular_mass_da is not None and not (
        np.isfinite(max_molecular_mass_da)
        and max_molecular_mass_da > MIN_MOLECULAR_MASS_DA
    ):
        raise ValueError("max_molecular_mass_da must be None or a finite bound.")

    if atoms is None or len(atoms) == 0:
        raise ValueError("Route 2 requires one non-empty molecule.")
    positions = np.asarray(atoms.get_positions(), dtype=float)
    if positions.shape != (len(atoms), 3) or not np.all(np.isfinite(positions)):
        raise ValueError("Route 2 coordinates must be finite.")
    symbols = tuple(atoms.get_chemical_symbols())
    unsupported = sorted(set(symbols).difference(SUPPORTED_ELEMENTS))
    if unsupported:
        raise ValueError(
            "Route 2 supports H/C/N/O/F/P/S/Cl/Br/I only; unsupported elements: "
            + ", ".join(unsupported)
            + "."
        )
    molecular_mass = float(np.sum(atoms.get_masses()))
    # Written so that a NaN or infinite mass is rejected, as before.
    within_bounds = (
        np.isfinite(molecular_mass)
        and molecular_mass >= MIN_MOLECULAR_MASS_DA
        and (max_molecular_mass_da is None or molecular_mass <= max_molecular_mass_da)
    )
    if not within_bounds:
        bound = (
            f"from 16 to {max_molecular_mass_da:g} Da"
            if max_molecular_mass_da is not None
            else "of at least 16 Da"
        )
        raise ValueError(
            f"Route 2 requires molecules {bound}; received {molecular_mass:.6f} Da."
        )
    if "charge" not in atoms.info or "mult" not in atoms.info:
        raise ValueError(
            "Route 2 requires explicit molecular charge and multiplicity "
            "metadata, including the integer charge and multiplicity."
        )
    from maple.solvation.models.base import model_charge_and_multiplicity

    charge, multiplicity = model_charge_and_multiplicity(atoms)
    if multiplicity != 1 or (not allow_charged and charge != 0):
        raise ValueError(
            (
                "Route 2 supports closed-shell molecules only "
                if allow_charged
                else "Route 2 v1 supports neutral closed-shell molecules only "
            )
            + f"(received charge={charge:g}, multiplicity={multiplicity})."
        )
    electron_count = int(np.sum(np.asarray(atoms.numbers, dtype=int))) - charge
    if electron_count < 0:
        raise ValueError("Route 2 molecular charge implies a negative electron count.")
    if electron_count % 2 != (multiplicity - 1) % 2:
        raise ValueError(
            "Route 2 electron-count parity is inconsistent with the declared "
            f"multiplicity={multiplicity}: the molecule has "
            f"{electron_count} electrons."
        )
    component_count = _covalent_component_count(atoms)
    if component_count != 1:
        raise ValueError(
            "Route 2 requires one connected molecule; the 1.25x covalent-"
            f"radius graph contains {component_count} components."
        )
    mol2 = atoms.info.get("mol2")
    if isinstance(mol2, dict):
        atom_types = {
            str(atom_type).strip().lower() for atom_type in mol2.get("atom_types", ())
        }
        charged_markers = sorted(atom_types.intersection(FORMALLY_CHARGED_TRIPOS_TYPES))
        if charged_markers and not allow_charged:
            raise ValueError(
                "Route 2 v1 excludes salts and zwitterions; the MOL2 uses "
                "formally charged Tripos atom type(s): "
                + ", ".join(charged_markers)
                + "."
            )
    if np.any(atoms.get_pbc()):
        raise ValueError("Route 2 SMD is non-periodic.")


__all__ = [
    "CONNECTEDNESS_BOND_SCALE",
    "FORMALLY_CHARGED_TRIPOS_TYPES",
    "MAX_MOLECULAR_MASS_DA",
    "MIN_MOLECULAR_MASS_DA",
    "SUPPORTED_ELEMENTS",
    "validate_route2_domain",
]
