from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np
from ase import Atoms

from maple.function.timer import timer
from maple.function.calculator._batch import (
    calculate_batch, _apply_constraints,
)

from ..jobABC import JobABC

if TYPE_CHECKING:
    from .collection import SPCollectionOutcome
    from .result import SPBatchResult, SPFrameContext, SPFrameResult


@dataclass
class SPParams:
    """Parameters for Single Point calculation."""

    verbose: int = 0  # 0=coordinates+energy+charge/mult, 1=+gradients
    mode: str = "single"

    batch_size: Optional[int] = None

class SinglePoint(JobABC):
    def __init__(
        self,
        output: str,
        atoms: Atoms | list[Atoms],
        paras: dict | None = None,
        collection_context: object | None = None,
    ):
        super().__init__(output)
        self.atoms = atoms
        self.is_trajectory = isinstance(atoms, list)

        # Initialize params
        self.params = self._init_params(SPParams, paras, ("sp", "SP"))
        self.verbose = self.params.verbose
        self._collection_context = collection_context

    def run(self) -> SPBatchResult | SPFrameResult | SPCollectionOutcome | None:
        if self.params.mode == "collection":
            from .collection import _CollectionRuntimeContext, run_sp_collection

            if type(self._collection_context) is not _CollectionRuntimeContext:
                raise ValueError(
                    "SP mode=collection requires the Engine-owned runtime context."
                )
            return run_sp_collection(self._collection_context, self)

        from ..pure_nonmd_status import is_pure_torch_v4
        from .result import (
            normalize_v4_sp_request,
            preflight_same_identity_frames,
            sp_request_frames,
        )

        frames = sp_request_frames(self.atoms)
        v4_flags = [is_pure_torch_v4(frame) for frame in frames]
        if any(v4_flags) and not all(v4_flags):
            raise ValueError(
                "V4 multi-frame SP requires every frame to use the same "
                "canonical V4 identity."
            )
        if v4_flags and all(v4_flags):
            request = normalize_v4_sp_request(
                self.atoms, {"mode": self.params.mode}
            )
            contexts = preflight_same_identity_frames(request.frames)
            if request.returns_batch:
                return self._run_trajectory(contexts, frames=request.frames)
            return self._run_single(contexts[0], atoms=request.frames[0])
        return self._run_legacy()

    def _run_legacy(
        self, contexts: tuple[SPFrameContext, ...] | None = None
    ) -> SPBatchResult | SPFrameResult | None:
        if self.is_trajectory:
            return self._run_trajectory(contexts)
        else:
            return self._run_single(None if contexts is None else contexts[0])

    def _run_single(
        self,
        context: SPFrameContext | None = None,
        *,
        atoms: Atoms | None = None,
    ) -> SPFrameResult | None:
        """Original single-point calculation logic."""
        if atoms is None:
            if not isinstance(self.atoms, Atoms):
                raise ValueError("Single-point mode=single requires one Atoms object.")
            target = self.atoms
        else:
            target = atoms
        with timer("Single Point Energy Calculation"):
            if context is not None:
                from .result import require_unchanged_frame_context

                require_unchanged_frame_context(target, context)
            energy, forces = self._evaluate_structure(target, context=context)
            self.results = {'energy': energy}
            if forces is not None:
                self.results['forces'] = forces
            result = None
            if context is not None:
                from .result import (
                    capture_raw_frame_result,
                    require_unchanged_frame_context,
                )

                require_unchanged_frame_context(target, context)
                result = capture_raw_frame_result(
                    target, context, forces_requested=self.verbose >= 1
                )
            self.log_info(
                self._single_energy_lines(
                    energy, forces=forces, atoms=target
                )
            )
            return result

    def _native_batch_frames(self, frames, contexts):
        """Raw Hartree (energy, forces) of all frames from one native batch.

        Only a calculator that evaluates several structures natively (V5:
        ``native_batch``) and is shared by every frame is batched; otherwise
        ``None`` keeps the per-frame path with its frame-by-frame guards.
        Every frame identity is checked before the batch and, by the caller,
        after it.
        """
        from .result import require_unchanged_frame_context

        calculator = frames[0].calc
        if not getattr(calculator, "native_batch", False) or any(
            frame.calc is not calculator for frame in frames
        ):
            return None
        for frame, context in zip(frames, contexts):
            require_unchanged_frame_context(frame, context)
        properties = ['energy', 'forces'] if self.verbose >= 1 else ['energy']
        batch = calculate_batch(calculator, list(frames), properties,
                                batch_size=self.params.batch_size)
        return [
            (batch['energy'][index],
             batch['forces'][index] if self.verbose >= 1 else None)
            for index in range(len(frames))
        ]

    def _evaluate_structure(
        self,
        atoms: Atoms,
        *,
        context: SPFrameContext | None = None,
    ) -> tuple[float, np.ndarray | None]:
        """Evaluate exactly the property set needed by the selected output.

        ASE force calculations conventionally populate energy and forces in
        one calculator call.  Requesting forces first therefore avoids an
        energy-only Route-2 solve followed by a second force-capable solve.
        """

        forces = None
        if self.verbose >= 1:
            forces = np.asarray(atoms.get_forces(), dtype=float)
            if context is not None:
                from .result import require_unchanged_frame_context

                require_unchanged_frame_context(atoms, context)
        energy = float(atoms.get_potential_energy())
        return energy, forces

    def _single_energy_lines(
        self,
        energy: float,
        *,
        forces: np.ndarray | None = None,
        atoms: Atoms | None = None,
    ) -> list[str]:
        """Return single-structure SP result lines for the selected verbosity."""
        if atoms is None:
            if not isinstance(self.atoms, Atoms):
                raise ValueError("Single-point mode=single requires one Atoms object.")
            target = self.atoms
        else:
            target = atoms
        lines = ["\n"]
        if self.params.mode != "collection":  # member_outputs already wrote this header
            lines.extend(self._charge_mult_lines(target))
        lines.append(f"Energy: {energy:.10f} Hartree\n")
        lines.extend(self._solvation_lines(target))
        if self.verbose >= 1:
            lines.extend(self._gradient_lines(target, forces=forces))
        return lines

    @staticmethod
    def _solvation_lines(atoms: Atoms) -> list[str]:
        results = getattr(getattr(atoms, "calc", None), "results", {})
        solvation = results.get("solvation") if isinstance(results, dict) else None
        if not isinstance(solvation, dict):
            return []
        gas = solvation.get("gas_energy_hartree")
        delta = solvation.get(
            "delta_g_solv_hartree", solvation.get("energy_hartree")
        )
        combined = solvation.get("combined_energy_hartree")
        if gas is None or delta is None or combined is None:
            return []
        provenance = solvation.get("provenance", {})
        standard_state = provenance.get("standard_state", "provider-defined")
        return [
            f"Gas-phase MLIP energy: {float(gas):.10f} Hartree\n",
            (
                "Solvation free-energy correction (Delta G_solv, "
                f"{standard_state}): {float(delta):.10f} Hartree\n"
            ),
            (
                "Combined E_MLIP(gas)+Delta G_solv: "
                f"{float(combined):.10f} Hartree\n"
            ),
            (
                "ASE free_energy is the combined electronic-plus-solvation "
                "value, not a thermochemical Gibbs free energy.\n"
            ),
        ]

    def _charge_mult_lines(self, atoms: Atoms) -> list[str]:
        """Return charge and multiplicity metadata lines for SP output."""
        charge = atoms.info.get("charge", 0)
        mult = atoms.info.get("mult", 1)
        return [f"Charge: {charge}, Multiplicity: {mult}\n"]

    def _gradient_lines(
        self,
        atoms: Atoms,
        *,
        forces: np.ndarray | None = None,
    ) -> list[str]:
        """Return per-atom energy gradients for detailed SP output."""
        evaluated_forces = (
            np.asarray(atoms.get_forces(), dtype=float)
            if forces is None
            else np.asarray(forces, dtype=float)
        )
        if evaluated_forces.shape != (len(atoms), 3):
            raise ValueError("Single-point forces must have shape (n_atoms, 3).")
        gradients = -evaluated_forces
        symbols = atoms.get_chemical_symbols()
        lines = [
            "\nGradients (Hartree/Angstrom):\n",
            "  Gradient = -Force\n",
            "  Atom  El        Gx              Gy              Gz\n",
        ]
        for i, (sym, gradient) in enumerate(zip(symbols, gradients), start=1):
            lines.append(
                f"  {i:<4} {sym:<2}"
                f" {gradient[0]:>15.8f} {gradient[1]:>15.8f} {gradient[2]:>15.8f}\n"
            )
        return lines

    def _trajectory_frame_lines(
        self,
        idx: int,
        atoms_frame: Atoms,
        energy_hartree: float,
        *,
        forces: np.ndarray | None = None,
    ) -> list[str]:
        """Return trajectory-frame SP result lines for the selected verbosity."""
        lines = [
            f"\n{('Frame ' + str(idx)):=^80}\n",
        ]
        lines.extend(self._charge_mult_lines(atoms_frame))
        lines.extend(
            [
                f"Energy: {energy_hartree:.10f} Hartree\n\n",
                "Coordinates (Angstrom):\n",
            ]
        )
        symbols = atoms_frame.get_chemical_symbols()
        positions = atoms_frame.get_positions()
        for i, (sym, pos) in enumerate(zip(symbols, positions), start=1):
            lines.append(
                f"  {i:<4} {sym:<2} {pos[0]:>15.8f} "
                f"{pos[1]:>15.8f} {pos[2]:>15.8f}\n"
            )
        if self.verbose >= 1:
            lines.extend(self._gradient_lines(atoms_frame, forces=forces))
        lines.append("=" * 80 + "\n")
        return lines

    def _run_trajectory(
        self,
        contexts: tuple[SPFrameContext, ...] | None = None,
        *,
        frames: tuple[Atoms, ...] | None = None,
    ) -> SPBatchResult | None:
        """Process multiple structures sequentially."""
        if frames is None:
            if not isinstance(self.atoms, list):
                raise ValueError("Legacy trajectory execution requires a frame list.")
            targets = tuple(self.atoms)
        else:
            targets = frames
        with timer("Single Point Energy Calculation (Trajectory)"):
            n_frames = len(targets)
            self.log_info(
                [f"\nProcessing {n_frames} structures from trajectory...\n"]
            )
            self.log_info(["=" * 80 + "\n"])

            frame_results = []
            if contexts is None:
                properties = ['energy', 'forces'] if self.verbose >= 1 else ['energy']
                # Evaluate frames together per shared calculator; frames with
                # different calculators are never evaluated by another's model.
                from collections import OrderedDict

                groups = OrderedDict()
                for index, frame in enumerate(targets):
                    groups.setdefault(id(frame.calc), []).append(index)
                energies_hartree = np.zeros(len(targets))
                result = {'energy': energies_hartree}
                if self.verbose >= 1:
                    result['forces'] = [None] * len(targets)
                for indices in groups.values():
                    members = [targets[i] for i in indices]
                    batch = calculate_batch(members[0].calc, members, properties,
                                            batch_size=self.params.batch_size)
                    for slot, index in enumerate(indices):
                        energies_hartree[index] = batch['energy'][slot]
                        if self.verbose >= 1:
                            result['forces'][index] = batch['forces'][slot]

                for idx, atoms_frame in enumerate(targets, start=1):
                    forces = result['forces'][idx - 1] if self.verbose >= 1 else None
                    energy_hartree, forces = _apply_constraints(
                        atoms_frame, float(energies_hartree[idx - 1]), forces)
                    energies_hartree[idx - 1] = energy_hartree
                    if forces is not None:
                        result['forces'][idx - 1] = forces
                    self.log_info(self._trajectory_frame_lines(idx, atoms_frame, energy_hartree, forces=forces))

                self.results = result
            else:
                from .result import (
                    capture_raw_frame_result,
                    frame_result_from_values,
                    require_unchanged_frame_context,
                )

                raw = self._native_batch_frames(targets, contexts)
                energies_hartree = []

                for frame_index, atoms_frame in enumerate(targets):
                    idx = frame_index + 1
                    require_unchanged_frame_context(atoms_frame, contexts[frame_index])
                    if raw is None:
                        energy_hartree, forces = self._evaluate_structure(
                            atoms_frame, context=contexts[frame_index]
                        )
                        require_unchanged_frame_context(
                            atoms_frame, contexts[frame_index]
                        )
                        frame_results.append(
                            capture_raw_frame_result(
                                atoms_frame,
                                contexts[frame_index],
                                forces_requested=self.verbose >= 1,
                            )
                        )
                    else:
                        raw_energy, raw_forces = raw[frame_index]
                        frame_results.append(
                            frame_result_from_values(
                                atoms_frame,
                                contexts[frame_index],
                                raw_energy,
                                raw_forces,
                                forces_requested=self.verbose >= 1,
                            )
                        )
                        energy_hartree, forces = _apply_constraints(
                            atoms_frame, float(raw_energy), raw_forces
                        )
                    energies_hartree.append(energy_hartree)

                    self.log_info(
                        self._trajectory_frame_lines(
                            idx,
                            atoms_frame,
                            energy_hartree,
                            forces=forces,
                        )
                    )

            # Summary (always shown)
            self.log_info([f"\n{' SUMMARY ':=^80}\n"])
            self.log_info([f"Total frames processed: {n_frames}\n"])
            self.log_info(
                [
                    (
                        "Energy range: "
                        f"{min(energies_hartree):.10f} to "
                        f"{max(energies_hartree):.10f} Hartree\n"
                    )
                ]
            )
            energy_span = max(energies_hartree) - min(energies_hartree)
            self.log_info(
                [
                    (
                        f"Energy span: {energy_span:.10f} Hartree "
                        f"({energy_span * 627.509:.4f} kcal/mol)\n"
                    )
                ]
            )
            self.log_info(["=" * 80 + "\n"])
            if contexts is not None:
                from .result import SPBatchResult

                return SPBatchResult(tuple(frame_results))
            return None
