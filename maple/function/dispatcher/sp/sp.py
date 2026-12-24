from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from ase import Atoms

from ..jobABC import JobABC
from maple.function.timer import timer
from maple.function.calculator._batch import (
    calculate_batch, energy_forces_single, _apply_constraints,
)

@dataclass
class SPParams:
    """Parameters for Single Point calculation."""
    verbose: int = 0  # 0=coordinates+energy+charge/mult, 1=+gradients
    batch_size: int | None = None

class SinglePoint(JobABC):

    def __init__(self, output: str, atoms: Atoms | list[Atoms],
                 paras: dict | None = None):
        super().__init__(output)
        self.atoms = atoms
        self.results: dict[str, float | NDArray[np.float64] | list[NDArray[np.float64] | None]]
        self.is_trajectory = isinstance(atoms, list)

        # Initialize params
        self.params = self._init_params(SPParams, paras or {}, ("sp", "SP"))
        self.verbose = self.params.verbose

    def run(self):
        if self.is_trajectory:
            self._run_trajectory()
        else:
            self._run_single()

    def _run_single(self):
        """Original single-point calculation logic."""
        if isinstance(self.atoms, list):
            raise TypeError("Expected a single structure.")
        with timer("Single Point Energy Calculation"):
            forces = None
            if self.verbose >= 1:
                energy, forces = energy_forces_single(self.atoms.calc, self.atoms, force_consistent=False)
            else:
                energy = self.atoms.get_potential_energy()
            self.results = {'energy': energy}
            if forces is not None:
                self.results['forces'] = forces
            self.log_info(self._single_energy_lines(energy, forces))

    def _single_energy_lines(self, energy: float, forces=None) -> list:
        """Return single-structure SP result lines for the selected verbosity."""
        if isinstance(self.atoms, list):
            raise TypeError("Expected a single structure.")
        lines = ["\n"]
        lines.extend(self._charge_mult_lines(self.atoms))
        lines.append(f"Energy: {energy:.10f} Hartree\n")
        if self.verbose >= 1:
            lines.extend(self._gradient_lines(self.atoms, forces))
        return lines

    def _charge_mult_lines(self, atoms: Atoms) -> list:
        """Return charge and multiplicity metadata lines for SP output."""
        charge = atoms.info.get('charge', 0)
        mult = atoms.info.get('mult', 1)
        return [f"Charge: {charge}, Multiplicity: {mult}\n"]

    def _gradient_lines(self, atoms: Atoms, forces) -> list:
        """Return per-atom energy gradients for detailed SP output."""
        gradients = -forces
        symbols = atoms.get_chemical_symbols()
        lines = [
            "\nGradients (Hartree/Angstrom):\n",
            "  Gradient = -Force\n",
            "  Atom  El"
            "        Gx              Gy              Gz\n",
        ]
        for i, (sym, gradient) in enumerate(zip(symbols, gradients), start=1):
            lines.append(
                f"  {i:<4} {sym:<2}"
                f" {gradient[0]:>15.8f} {gradient[1]:>15.8f} {gradient[2]:>15.8f}\n"
            )
        return lines

    def _trajectory_frame_lines(self, idx: int, atoms_frame: Atoms, energy_hartree: float, forces=None) -> list:
        """Return trajectory-frame SP result lines for the selected verbosity."""
        lines = [
            f"\n{('Frame ' + str(idx)):=^80}\n",
        ]
        lines.extend(self._charge_mult_lines(atoms_frame))
        lines.extend([
            f"Energy: {energy_hartree:.10f} Hartree\n\n",
            "Coordinates (Angstrom):\n",
        ])
        symbols = atoms_frame.get_chemical_symbols()
        positions = atoms_frame.get_positions()
        for i, (sym, pos) in enumerate(zip(symbols, positions), start=1):
            lines.append(f"  {i:<4} {sym:<2} {pos[0]:>15.8f} {pos[1]:>15.8f} {pos[2]:>15.8f}\n")
        if self.verbose >= 1:
            lines.extend(self._gradient_lines(atoms_frame, forces))
        lines.append("=" * 80 + "\n")
        return lines

    def _run_trajectory(self):
        """Evaluate structures together and retain the original output order."""
        with timer("Single Point Energy Calculation (Trajectory)"):
            frames = self.atoms
            if not isinstance(frames, list):
                raise TypeError("Trajectory SP requires a list of Atoms frames.")
            n_frames = len(frames)
            self.log_info([f"\nProcessing {n_frames} structures from trajectory...\n"])
            self.log_info(["=" * 80 + "\n"])

            if not frames:
                raise ValueError("Trajectory SP requires at least one frame.")
            groups: dict[int, list[int]] = {}
            for index, frame in enumerate(frames):
                if frame.calc is None:
                    raise ValueError(f"Trajectory frame {index + 1} has no calculator.")
                groups.setdefault(id(frame.calc), []).append(index)

            need_forces = self.verbose >= 1
            properties = ['energy', 'forces'] if need_forces else ['energy']
            energies_hartree = np.empty(n_frames, dtype=np.float64)
            forces_hartree: list[NDArray[np.float64] | None] = [None for _ in frames]
            for indices in groups.values():
                selected = [frames[i] for i in indices]
                batch = calculate_batch(
                    selected[0].calc, selected, properties, batch_size=self.params.batch_size,
                )
                energies = np.asarray(batch["energy"], dtype=np.float64)
                if energies.shape != (len(indices),) or not np.isfinite(energies).all():
                    raise RuntimeError("Trajectory batch must return one finite energy per frame.")
                energies_hartree[indices] = energies
                if need_forces:
                    if len(batch["forces"]) != len(indices):
                        raise RuntimeError("Trajectory batch must return one force array per frame.")
                    for i, value in zip(indices, batch["forces"], strict=True):
                        force = np.asarray(value, dtype=np.float64)
                        if force.shape != (len(frames[i]), 3) or not np.isfinite(force).all():
                            raise RuntimeError(f"Trajectory batch returned invalid forces for frame {i + 1}.")
                        forces_hartree[i] = force

            for i, frame in enumerate(frames):
                energy, force = _apply_constraints(frame, float(energies_hartree[i]), forces_hartree[i])
                energies_hartree[i] = energy
                forces_hartree[i] = force
                self.log_info(self._trajectory_frame_lines(i + 1, frame, energy, force))

            self.results = {"energy": energies_hartree}
            if need_forces:
                self.results["forces"] = forces_hartree

            # Summary (always shown)
            self.log_info([f"\n{' SUMMARY ':=^80}\n"])
            self.log_info([f"Total frames processed: {n_frames}\n"])
            minimum_energy = float(energies_hartree.min())
            maximum_energy = float(energies_hartree.max())
            self.log_info([f"Energy range: {minimum_energy:.10f} to {maximum_energy:.10f} Hartree\n"])
            energy_span = maximum_energy - minimum_energy
            self.log_info([f"Energy span: {energy_span:.10f} Hartree ({energy_span * 627.509:.4f} kcal/mol)\n"])
            self.log_info(["=" * 80 + "\n"])
