"""Serial heterogeneous Route-2 V4 single-point collections."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import traceback
from typing import Any, Literal, Mapping

import numpy as np

from maple.function.calculator._batch import _oom
from maple.solvation.models.base import model_charge_and_multiplicity

TerminalState = Literal[
    "success", "rejected_preflight", "runtime_failed", "not_attempted"
]


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _write_all(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("Owned collection descriptor made no write progress.")
        view = view[written:]


def _clear_exception_tracebacks(error: BaseException) -> None:
    """Remove traceback frames so typed collection failures retain no child."""

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        next_error = current.__cause__ or current.__context__
        current.__traceback__ = None
        current.__cause__ = None
        current.__context__ = None
        current = next_error


def _diagnostic_float(value: float) -> float | dict[str, str]:
    number = float(value)
    if np.isfinite(number):
        return number
    if np.isnan(number):
        return {"nonfinite": "nan"}
    return {"nonfinite": "+inf" if number > 0 else "-inf"}


def _safe_label(path: str, ordinal: int) -> str:
    stem = Path(path).name or f"source-{ordinal:06d}"
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return label or f"source-{ordinal:06d}"


@dataclass(frozen=True, slots=True)
class SourceEncounter:
    kind: str
    supplied_path: str
    output_safe_label: str
    encounter_ordinal: int
    data: bytes
    sha256: str
    frame_boundaries: tuple[tuple[int, int], ...]

    @classmethod
    def from_bytes(
        cls,
        *,
        kind: str,
        path: str | os.PathLike[str],
        encounter_ordinal: int,
        data: bytes,
        frame_boundaries: tuple[tuple[int, int], ...] = (),
    ) -> "SourceEncounter":
        supplied = os.fspath(path)
        exact = bytes(data)
        return cls(
            kind=str(kind).lower(),
            supplied_path=supplied,
            output_safe_label=_safe_label(supplied, encounter_ordinal),
            encounter_ordinal=int(encounter_ordinal),
            data=exact,
            sha256=hashlib.sha256(exact).hexdigest(),
            frame_boundaries=tuple(
                (int(start), int(stop)) for start, stop in frame_boundaries
            ),
        )

    def to_record(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "supplied_path": self.supplied_path,
            "output_safe_label": self.output_safe_label,
            "encounter_ordinal": self.encounter_ordinal,
            "sha256": self.sha256,
            "byte_count": len(self.data),
            "frame_boundaries": [list(item) for item in self.frame_boundaries],
        }


@dataclass(frozen=True, slots=True)
class FrameSnapshot:
    flattened_ordinal: int
    source_encounter_ordinal: int
    local_boundary: tuple[int, int]
    symbols: tuple[str, ...]
    positions_angstrom: tuple[tuple[float, float, float], ...]
    masses_amu: tuple[float, ...]
    charge: int
    multiplicity: int

    @classmethod
    def capture(
        cls,
        atoms: Any,
        *,
        flattened_ordinal: int,
        source_encounter_ordinal: int,
        local_boundary: tuple[int, int],
    ) -> "FrameSnapshot":
        charge, multiplicity = model_charge_and_multiplicity(atoms)
        positions = np.asarray(atoms.get_positions(), dtype=np.float64)
        return cls(
            flattened_ordinal=int(flattened_ordinal),
            source_encounter_ordinal=int(source_encounter_ordinal),
            local_boundary=(int(local_boundary[0]), int(local_boundary[1])),
            symbols=tuple(atoms.get_chemical_symbols()),
            positions_angstrom=tuple(
                (float(row[0]), float(row[1]), float(row[2]))
                for row in positions
            ),
            masses_amu=tuple(float(value) for value in atoms.get_masses()),
            charge=charge,
            multiplicity=multiplicity,
        )

    def geometry_record(self) -> dict[str, object]:
        return {
            "symbols": list(self.symbols),
            "positions_angstrom": [
                [_diagnostic_float(value) for value in row]
                for row in self.positions_angstrom
            ],
        }

    def to_record(self, source: SourceEncounter) -> dict[str, object]:
        return {
            "frame_id": f"frame-{self.flattened_ordinal:06d}",
            "flattened_ordinal": self.flattened_ordinal,
            "source_encounter_ordinal": self.source_encounter_ordinal,
            "source_kind": source.kind,
            "source_sha256": source.sha256,
            "local_boundary": list(self.local_boundary),
            "input_geometry": self.geometry_record(),
            "masses_amu": [
                _diagnostic_float(value) for value in self.masses_amu
            ],
            "charge": self.charge,
            "multiplicity": self.multiplicity,
        }


@dataclass(frozen=True, slots=True)
class CollectionSpec:
    encounters: tuple[SourceEncounter, ...]
    frames: tuple[FrameSnapshot, ...]
    output_label: str
    output_path: str
    invariant_values: tuple[tuple[str, str], ...]
    manifest_bytes: bytes
    manifest_sha256: str

    @classmethod
    def create(
        cls,
        *,
        encounters: tuple[SourceEncounter, ...],
        live_frames: tuple[Any, ...],
        frame_sources: tuple[tuple[int, tuple[int, int]], ...],
        output_label: str,
        output_path: str | None = None,
        invariant_values: Mapping[str, object],
    ) -> "CollectionSpec":
        if not live_frames:
            raise ValueError("SP collection requires at least one frame.")
        if len(live_frames) != len(frame_sources):
            raise ValueError("Every collection frame requires one source boundary.")
        if tuple(item.encounter_ordinal for item in encounters) != tuple(
            range(len(encounters))
        ):
            raise ValueError("Collection source ordinals must be contiguous.")
        # Group once, in input order. Multiple frames may share a source
        # and a header-only source may have no frame boundaries at all.
        boundaries = defaultdict(list)
        for source, boundary in frame_sources:
            boundaries[source].append(boundary)
        encounters = tuple(
            replace(item, frame_boundaries=tuple(boundaries[item.encounter_ordinal]))
            for item in encounters
        )
        snapshots = tuple(
            FrameSnapshot.capture(
                atoms,
                flattened_ordinal=index,
                source_encounter_ordinal=source,
                local_boundary=boundary,
            )
            for index, (atoms, (source, boundary)) in enumerate(
                zip(live_frames, frame_sources)
            )
        )
        for frame in snapshots:
            if frame.source_encounter_ordinal >= len(encounters):
                raise ValueError("Collection frame references an unknown source.")
        output = os.fspath(output_label)
        resolved_output = os.path.abspath(output_path or output_label)
        invariant = tuple(
            sorted((str(key), str(value)) for key, value in invariant_values.items())
        )
        manifest = {
            "schema": "maple-route2-sp-collection-input-v2",
            "sources": [item.to_record() for item in encounters],
            "frames": [
                frame.to_record(encounters[frame.source_encounter_ordinal])
                for frame in snapshots
            ],
            "output_label": output,
            "output_path": resolved_output,
            "invariant_values": dict(invariant),
        }
        payload = _canonical_bytes(manifest)
        return cls(
            encounters=encounters,
            frames=snapshots,
            output_label=output,
            output_path=resolved_output,
            invariant_values=invariant,
            manifest_bytes=payload,
            manifest_sha256=hashlib.sha256(payload).hexdigest(),
        )

    def manifest_record(self) -> dict[str, object]:
        value = json.loads(self.manifest_bytes)
        if not isinstance(value, dict):
            raise RuntimeError("Collection manifest is not a JSON object.")
        return value


class SPCollectionOutputOwner:
    """One job log and one numbered MAPLE output per input structure."""

    def __init__(self, log_fd: int, log_path: str, headers: dict[str, os.stat_result]):
        self._log_fd = log_fd
        self._log_path = log_path
        self.paths = list(headers)
        self.headers = headers

    @classmethod
    def reserve(cls, spec: CollectionSpec, frames) -> "SPCollectionOutputOwner":
        from ..optimization.algorithm._common import member_output_paths, member_outputs

        # Check the entire set before creating files. Exclusive creation also
        # rejects a new collision between the check and writing the headers.
        paths = member_output_paths(spec.output_path, len(spec.frames))
        sources = {os.path.abspath(item.supplied_path) for item in spec.encounters}
        for path in [spec.output_path, *paths]:
            if path in sources:
                raise ValueError(f"Collection output aliases an input source: {path}")
            if os.path.lexists(path):
                raise FileExistsError(f"Collection output already exists: {path}")
        fd = os.open(spec.output_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            headers: dict[str, os.stat_result] = {}
            member_outputs(spec.output_path, frames, (), exclusive_headers=headers)
            return cls(fd, spec.output_path, headers)
        except BaseException:
            os.close(fd)
            raise

    def write_log(self, text: str) -> None:
        _write_all(self._log_fd, text.encode("utf-8"))

    def write_member(
        self,
        index: int,
        state: TerminalState,
        *,
        lines: list[str] | None = None,
        error: BaseException | None = None,
    ) -> None:
        path = self.paths[index]
        # Keep one member open at a time. Never append to a file that
        # replaced or modified our reserved header during model evaluation.
        with open(path, "r+", encoding="utf-8") as handle:
            header = self.headers[path]
            current = os.fstat(handle.fileno())
            if (
                not os.path.samestat(header, current)
                or header.st_size != current.st_size
                or header.st_mtime_ns != current.st_mtime_ns
            ):
                raise OSError(f"Member output changed during calculation: {path}")
            handle.seek(0, os.SEEK_END)
            if lines is not None:
                handle.writelines(lines)
            handle.write(f"Status: {state}\n")
            if error is not None:
                handle.write(f"ERROR: {type(error).__name__}: {error}\n")
                traceback.print_exception(type(error), error, error.__traceback__, file=handle)

    def close(self) -> None:
        if self._log_fd >= 0:
            fd, self._log_fd = self._log_fd, -1
            try:
                if not os.path.samefile(fd, self._log_path):
                    raise OSError(f"Collection log was replaced: {self._log_path}")
            finally:
                os.close(fd)


class _CollectionRuntimeContext:
    """Single-owner mutable context. This object is never serialized or hashed."""

    __slots__ = (
        "command_control", "spec", "frames", "output_owner", "authority",
        "states", "forwards", "first_error",
    )

    def __init__(
        self,
        *,
        command_control: object,
        spec: CollectionSpec,
        frames: tuple[Any, ...],
        output_owner: SPCollectionOutputOwner,
    ) -> None:
        self.command_control = command_control
        self.spec = spec
        self.frames = frames
        self.output_owner = output_owner
        self.authority: object | None = None
        # Keep the original member numbers even when the first frame is invalid.
        self.states: list[TerminalState] = ["not_attempted"] * len(frames)
        self.forwards = 0
        self.first_error: str | None = None


@dataclass(frozen=True, slots=True)
class SPCollectionOutcome:
    total: int
    success: int
    rejected_preflight: int
    runtime_failed: int
    not_attempted: int
    model_forward_count: int
    input_manifest_sha256: str
    terminal_states: tuple[TerminalState, ...]
    task_success: bool
    termination_reason: str

    def __post_init__(self) -> None:
        if (
            self.success + self.rejected_preflight + self.runtime_failed
            + self.not_attempted != self.total
        ):
            raise ValueError("SP collection terminal counts must partition total.")
        if len(self.terminal_states) != self.total:
            raise ValueError("SP collection requires one terminal state per frame.")
        if self.task_success and not (
            self.success == self.total
            and self.model_forward_count == self.total
        ):
            raise ValueError("SP collection success invariants are incomplete.")

    @property
    def counts(self) -> tuple[int, int, int, int, int]:
        return (
            self.total, self.success, self.rejected_preflight,
            self.runtime_failed, self.not_attempted,
        )


class SPCollectionFailure(RuntimeError):
    def __init__(self, message: str, outcome: SPCollectionOutcome):
        super().__init__(message)
        self.outcome = outcome


class SPCollectionGlobalPreflightError(RuntimeError):
    """Registered factory or invariant identity failed for the whole request."""


def _assert_frame_matches(spec: CollectionSpec, index: int, atoms: Any) -> None:
    expected = spec.frames[index]
    current = FrameSnapshot.capture(
        atoms,
        flattened_ordinal=index,
        source_encounter_ordinal=expected.source_encounter_ordinal,
        local_boundary=expected.local_boundary,
    )
    if current != expected:
        raise RuntimeError(f"SP collection frame {index} changed after preflight.")


def _finish(
    runtime: _CollectionRuntimeContext,
    *,
    reason: str,
    global_error: BaseException | None = None,
    write_error: Exception | None = None,
) -> SPCollectionOutcome:
    """Finish unattempted members after a global failure, then close the job log."""
    owner = runtime.output_owner
    states = runtime.states
    for index, state in enumerate(states):
        if state == "not_attempted":
            try:
                owner.write_member(index, state)
            except Exception as error:
                write_error = write_error or error
    try:
        for index, state in enumerate(states):
            owner.write_log(f"Member {index + 1}: {state}; output: {owner.paths[index]}\n")
        for error in (global_error, write_error):
            if error is not None:
                owner.write_log(f"ERROR: {type(error).__name__}: {error}\n")
    except Exception as error:
        write_error = write_error or error
    finally:
        try:
            owner.close()
        except OSError as error:
            write_error = write_error or error

    outcome = SPCollectionOutcome(
        total=len(states),
        success=states.count("success"),
        rejected_preflight=states.count("rejected_preflight"),
        runtime_failed=states.count("runtime_failed"),
        not_attempted=states.count("not_attempted"),
        model_forward_count=runtime.forwards,
        input_manifest_sha256=runtime.spec.manifest_sha256,
        terminal_states=tuple(states),
        task_success=write_error is None and reason == "collection_completed",
        termination_reason=reason if write_error is None else "persistence_failure",
    )
    if write_error is not None:
        raise SPCollectionFailure(
            f"SP collection output failed: {write_error}", outcome
        ) from write_error
    return outcome


def fail_sp_collection_before_evaluation(
    runtime: _CollectionRuntimeContext,
    error: BaseException,
    *,
    reason: str = "global_construction_failure",
) -> SPCollectionFailure:
    outcome = _finish(runtime, reason=reason, global_error=error)
    _clear_exception_tracebacks(error)
    return SPCollectionFailure(f"SP collection failed: {error}", outcome)


def _record_member(
    runtime: _CollectionRuntimeContext,
    index: int,
    state: TerminalState,
    *,
    lines: list[str] | None = None,
    error: Exception | None = None,
) -> None:
    """Write diagnostics immediately so failed calculators can be released."""
    try:
        runtime.output_owner.write_member(index, state, lines=lines, error=error)
    except Exception as write_error:
        runtime.states[index] = "runtime_failed"
        _finish(runtime, reason="persistence_failure", write_error=write_error)
        raise
    runtime.states[index] = state
    if error is not None:
        if runtime.first_error is None:
            runtime.first_error = f"member {index + 1}: {error}"
        _clear_exception_tracebacks(error)


def _complete(runtime: _CollectionRuntimeContext) -> SPCollectionOutcome:
    if runtime.first_error is None:
        return _finish(runtime, reason="collection_completed")
    outcome = _finish(runtime, reason="member_failures")
    raise SPCollectionFailure(
        f"SP collection: {outcome.success}/{outcome.total} succeeded; "
        f"first failure at {runtime.first_error}", outcome
    )


def _preflight_failure(
    runtime: _CollectionRuntimeContext, index: int, error: Exception
) -> None:
    if isinstance(error, SPCollectionGlobalPreflightError) or _oom(error):
        raise fail_sp_collection_before_evaluation(
            runtime, error, reason="global_preflight_failure"
        ) from None
    _record_member(runtime, index, "rejected_preflight", error=error)


def preflight_sp_collection_frames_before_seed(
    runtime: _CollectionRuntimeContext,
) -> None:
    """Reject every frame-domain error before any model or seed construction."""

    from maple.function.route2_smd_profiles import route2_smd_profile_spec

    params = getattr(runtime.command_control, "params", None)
    if not isinstance(params, Mapping):
        raise TypeError("Collection command control has no parameter mapping.")
    solv = params.get("solv")
    if not isinstance(solv, Mapping) or not isinstance(solv.get("profile"), str):
        raise ValueError("Collection profile identity is unavailable.")
    profile = route2_smd_profile_spec(solv["profile"])
    for index, atoms in enumerate(runtime.frames):
        try:
            _assert_frame_matches(runtime.spec, index, atoms)
            profile.validate_atoms(atoms)
        except Exception as error:
            _preflight_failure(runtime, index, error)
    if "not_attempted" not in runtime.states:
        _complete(runtime)


def run_sp_collection(runtime: _CollectionRuntimeContext, single_point: Any):
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        ExpectedChildIdentity,
        is_registered_sp_collection_authority,
    )

    authority = runtime.authority
    if not is_registered_sp_collection_authority(authority):
        raise fail_sp_collection_before_evaluation(
            runtime, TypeError("SP collection authority is not registered.")
        )
    identities: dict[int, ExpectedChildIdentity] = {}
    for index, atoms in enumerate(runtime.frames):
        if runtime.states[index] == "rejected_preflight":
            continue
        try:
            _assert_frame_matches(runtime.spec, index, atoms)
            identity = authority.preflight(atoms)
            if identity is None:
                raise RuntimeError("SP collection expected identity is unavailable.")
            identities[index] = identity
        except Exception as error:
            _preflight_failure(runtime, index, error)

    for index, expected in identities.items():
        atoms = runtime.frames[index]
        original = atoms.calc
        child = None
        try:
            _assert_frame_matches(runtime.spec, index, atoms)
            try:
                child = authority.build(atoms)
            except Exception as error:
                if _oom(error) or isinstance(error, SPCollectionGlobalPreflightError):
                    raise
                _record_member(runtime, index, "runtime_failed", error=error)
                continue
            authority.verify(atoms, child, expected)
            atoms.calc = child
            runtime.forwards += 1
            try:
                energy, forces = single_point._evaluate_structure(atoms)
            except Exception as error:
                if _oom(error) or isinstance(error, SPCollectionGlobalPreflightError):
                    raise
                _record_member(runtime, index, "runtime_failed", error=error)
                continue
            if forces is None:
                raise RuntimeError("SP collection requires same-call forces.")
            results = dict(child.results)
            if "energy" not in results or "forces" not in results:
                raise RuntimeError(
                    "SP collection canonical finalizer did not publish both E and F."
                )
            authority.verify(atoms, child, expected)
            _assert_frame_matches(runtime.spec, index, atoms)
            raw_energy = float(results["energy"])
            raw_forces = np.asarray(results["forces"], dtype=float)
            if (
                not np.isfinite(raw_energy)
                or raw_forces.shape != (len(atoms), 3)
                or not np.isfinite(raw_forces).all()
                or not np.isfinite(energy)
                or not np.isfinite(forces).all()
            ):
                _record_member(
                    runtime, index, "runtime_failed",
                    error=RuntimeError("SP collection child returned invalid E/F."),
                )
                continue
            # Validate raw results above, but print the same constraint-adjusted
            # Hartree and Hartree/Angstrom values as an ordinary single point.
            lines = single_point._single_energy_lines(energy, forces=forces, atoms=atoms)
        except SPCollectionFailure:
            raise
        except Exception as error:
            # Identity drift, a broken finalizer or resource exhaustion makes
            # it unsafe to trust further evaluations from the shared model.
            _record_member(runtime, index, "runtime_failed", error=error)
            outcome = _finish(runtime, reason="runtime_failure", global_error=error)
            raise SPCollectionFailure(
                f"SP collection stopped at member {index + 1}: {error}", outcome
            ) from None
        finally:
            atoms.calc = original
            child = None
        _record_member(runtime, index, "success", lines=lines)
    return _complete(runtime)


__all__ = [
    "CollectionSpec",
    "FrameSnapshot",
    "SourceEncounter",
    "SPCollectionFailure",
    "SPCollectionGlobalPreflightError",
    "SPCollectionOutcome",
    "SPCollectionOutputOwner",
    "fail_sp_collection_before_evaluation",
    "preflight_sp_collection_frames_before_seed",
    "run_sp_collection",
]
