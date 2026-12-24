"""Shared runner base and physical constants for Gaussian and ORCA QM reference jobs."""

from __future__ import annotations

import os
from typing import Iterable

from ase import Atoms

from .calculator import QMReferenceConfig, QMReferenceResult

BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_PER_BOHR2_TO_HARTREE_PER_ANG2 = 1.0 / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM)

_TASK_SUFFIX = {
    "opt_frequency": "optfreq",
    "constrained_opt": "constr_opt",
    "gradient": "force",
    "sp": "sp",
    "opt": "opt",
    "freq": "freq",
}


class QMReferenceRunnerBase:
    """Shared task dispatch wrapper for GaussianReferenceRunner and ORCAReferenceRunner."""

    def __init__(self, config: QMReferenceConfig):
        self.config = config

    def _charge_mult(self, atoms: Atoms, charge: int | None, multiplicity: int | None) -> tuple[int, int]:
        resolved_charge = int(atoms.info.get("charge", 0) if charge is None else charge)
        resolved_mult = int(atoms.info.get("mult", 1) if multiplicity is None else multiplicity)
        return resolved_charge, resolved_mult

    def optimize(
        self, atoms: Atoms, prefix: str, *, charge: int | None = None, multiplicity: int | None = None,
        frozen_indices: Iterable[int] | None = None, wfn_path: str | os.PathLike[str] | None = None,
    ) -> QMReferenceResult:
        return self._run(atoms, prefix, task="opt", charge=charge, multiplicity=multiplicity,
                         frozen_indices=frozen_indices, wfn_path=wfn_path)

    def opt_frequency(
        self, atoms: Atoms, prefix: str, *, charge: int | None = None, multiplicity: int | None = None,
        frozen_indices: Iterable[int] | None = None, wfn_path: str | os.PathLike[str] | None = None,
    ) -> QMReferenceResult:
        return self._run(atoms, prefix, task="opt_frequency", charge=charge, multiplicity=multiplicity,
                         frozen_indices=frozen_indices, wfn_path=wfn_path, expect_hessian=True)

    def constrained_torsion_opt(
        self, atoms: Atoms, prefix: str, *, torsion: tuple[int, int, int, int], torsion_angle_deg: float,
        charge: int | None = None, multiplicity: int | None = None, wfn_path: str | os.PathLike[str] | None = None,
    ) -> QMReferenceResult:
        return self._run(atoms, prefix, task="constrained_opt", charge=charge, multiplicity=multiplicity,
                         torsion=torsion, torsion_angle_deg=torsion_angle_deg, wfn_path=wfn_path)

    def single_point(
        self, atoms: Atoms, prefix: str, *, charge: int | None = None, multiplicity: int | None = None,
        wfn_path: str | os.PathLike[str] | None = None,
    ) -> QMReferenceResult:
        return self._run(atoms, prefix, task="sp", charge=charge, multiplicity=multiplicity, wfn_path=wfn_path)

    def frequency(
        self, atoms: Atoms, prefix: str, *, charge: int | None = None, multiplicity: int | None = None,
        wfn_path: str | os.PathLike[str] | None = None,
    ) -> QMReferenceResult:
        return self._run(atoms, prefix, task="freq", charge=charge, multiplicity=multiplicity,
                         wfn_path=wfn_path, expect_hessian=True)
