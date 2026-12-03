"""Serial heterogeneous Route-2 V4 single-point collections."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import TYPE_CHECKING, Any, Literal, Mapping

import numpy as np

from maple.solvation.models.base import model_charge_and_multiplicity

if TYPE_CHECKING:
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        ExpectedChildIdentity,
    )


TerminalState = Literal[
    "success", "rejected_preflight", "runtime_failed", "not_attempted"
]
_MAX_ARTIFACT_READBACK_BYTES = 128 * 1024 * 1024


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


def _readback_owned(path: str, device: int, inode: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        identity = os.fstat(descriptor)
        if not stat.S_ISREG(identity.st_mode):
            raise RuntimeError("Collection artifact readback is not a regular file.")
        if (identity.st_dev, identity.st_ino) != (device, inode):
            raise RuntimeError("Collection artifact inode changed before readback.")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_ARTIFACT_READBACK_BYTES:
                raise RuntimeError("Collection artifact exceeds readback limit.")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(descriptor)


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
    frames_label: str
    status_label: str
    output_path: str
    frames_path: str
    status_path: str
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
        encounter_boundaries = {
            ordinal: tuple(
                boundary
                for source, boundary in frame_sources
                if source == ordinal
            )
            for ordinal in range(len(encounters))
        }
        encounters = tuple(
            replace(
                encounter,
                frame_boundaries=encounter_boundaries[encounter.encounter_ordinal],
            )
            for encounter in encounters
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
        output, frames_label, status_label = collection_output_labels(output_label)
        resolved_output, resolved_frames, resolved_status = collection_output_labels(
            os.path.abspath(output_path or output_label)
        )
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
            "output_labels": {
                "log": output,
                "frames": frames_label,
                "status": status_label,
            },
            "resolved_output_paths": {
                "log": resolved_output,
                "frames": resolved_frames,
                "status": resolved_status,
            },
            "invariant_values": dict(invariant),
        }
        payload = _canonical_bytes(manifest)
        return cls(
            encounters=encounters,
            frames=snapshots,
            output_label=output,
            frames_label=frames_label,
            status_label=status_label,
            output_path=resolved_output,
            frames_path=resolved_frames,
            status_path=resolved_status,
            invariant_values=invariant,
            manifest_bytes=payload,
            manifest_sha256=hashlib.sha256(payload).hexdigest(),
        )

    def manifest_record(self) -> dict[str, object]:
        value = json.loads(self.manifest_bytes)
        if not isinstance(value, dict):
            raise RuntimeError("Collection manifest is not a JSON object.")
        return value


def collection_output_labels(output_label: str) -> tuple[str, str, str]:
    supplied = os.fspath(output_label)
    path = Path(supplied)
    stem = path.with_suffix("") if path.suffix else path
    return (
        supplied,
        os.fspath(stem.with_name(stem.name + "_sp_frames.jsonl")),
        os.fspath(stem.with_name(stem.name + "_status.json")),
    )


@dataclass(frozen=True, slots=True)
class SPCollectionReceipt:
    artifact: str
    path: str
    device: int
    inode: int
    sha256: str
    byte_count: int
    record_count: int
    record_count_semantics: str

    def verify(self) -> None:
        data = _readback_owned(self.path, self.device, self.inode)
        if (
            hashlib.sha256(data).hexdigest() != self.sha256
            or len(data) != self.byte_count
        ):
            raise RuntimeError("SP collection artifact receipt verification failed.")

    def to_record(self) -> dict[str, object]:
        return {
            "artifact": self.artifact,
            "path": self.path,
            "device": self.device,
            "inode": self.inode,
            "sha256": self.sha256,
            "byte_count": self.byte_count,
            "record_count": self.record_count,
            "record_count_semantics": self.record_count_semantics,
        }


@dataclass(frozen=True, slots=True)
class PersistenceIssue:
    sequence: int
    artifact: str
    operation: str
    error_type: str
    message: str

    def to_record(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "artifact": self.artifact,
            "operation": self.operation,
            "error_type": self.error_type,
            "message": self.message,
        }


class ArtifactPersistenceError(RuntimeError):
    def __init__(self, artifact: str, operation: str, error: BaseException):
        super().__init__(str(error))
        self.artifact = artifact
        self.operation = operation
        self.error_type = type(error).__name__


class SPCollectionOutputOwner:
    __slots__ = (
        "log_path", "frames_path", "status_path", "_log_fd", "_frames_fd",
        "_status_fd", "_expected_inodes", "_hashes", "_byte_counts",
        "_record_counts",
    )

    def __init__(self, paths: tuple[str, str, str], descriptors: tuple[int, int, int]):
        self.log_path, self.frames_path, self.status_path = paths
        self._log_fd, self._frames_fd, self._status_fd = descriptors
        self._expected_inodes = {}
        for name, descriptor in zip(("log", "frames", "status"), descriptors):
            stat = os.fstat(descriptor)
            self._expected_inodes[name] = (stat.st_dev, stat.st_ino)
        self._hashes = {name: hashlib.sha256() for name in ("log", "frames", "status")}
        self._byte_counts = {name: 0 for name in ("log", "frames", "status")}
        self._record_counts = {name: 0 for name in ("log", "frames", "status")}

    @classmethod
    def reserve(
        cls, spec: CollectionSpec
    ) -> "SPCollectionOutputOwner":
        destinations = (spec.output_path, spec.frames_path, spec.status_path)
        canonical = tuple(os.path.abspath(path) for path in destinations)
        if len(set(canonical)) != 3:
            raise ValueError("Collection output paths must be distinct.")
        protected = {
            os.path.abspath(item.supplied_path) for item in spec.encounters
        }
        aliases = sorted(set(canonical).intersection(protected))
        if aliases:
            raise ValueError(
                "Collection outputs cannot alias input sources: " + ", ".join(aliases)
            )
        descriptors: list[int] = []
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            for destination in destinations:
                descriptors.append(os.open(destination, flags, 0o600))
        except BaseException:
            for descriptor in descriptors:
                os.close(descriptor)
            raise
        if len(descriptors) != 3:
            raise RuntimeError("Collection output reservation is incomplete.")
        return cls(
            destinations,
            (descriptors[0], descriptors[1], descriptors[2]),
        )

    def write_log(self, text: str) -> None:
        if self._log_fd < 0:
            raise RuntimeError("Collection log descriptor is closed.")
        data = text.encode("utf-8")
        self._operation("log", "write", _write_all, self._log_fd, data)
        self._track("log", data)

    def write_record(self, record: Mapping[str, object]) -> None:
        if self._frames_fd < 0:
            raise RuntimeError("Collection JSONL descriptor is closed.")
        data = _canonical_bytes(dict(record)) + b"\n"
        _write_all(self._frames_fd, data)
        self._track("frames", data, record=True)
        self._operation("frames", "stream_fsync", os.fsync, self._frames_fd)

    def _track(self, artifact: str, data: bytes, *, record: bool = False) -> None:
        self._hashes[artifact].update(data)
        self._byte_counts[artifact] += len(data)
        if record:
            self._record_counts[artifact] += 1

    def _consume(self, name: str) -> int:
        attribute = f"_{name}_fd"
        descriptor = getattr(self, attribute)
        if descriptor < 0:
            raise RuntimeError(f"Collection {name} descriptor is consumed.")
        setattr(self, attribute, -1)
        return descriptor

    @staticmethod
    def _operation(artifact: str, operation: str, function, *args):
        try:
            return function(*args)
        except ArtifactPersistenceError:
            raise
        except Exception as error:
            raise ArtifactPersistenceError(artifact, operation, error) from None

    def _receipt(
        self, artifact: str, path: str, data: bytes, record_count: int,
        record_count_semantics: str,
    ) -> SPCollectionReceipt:
        expected = self._expected_inodes[artifact]
        receipt = SPCollectionReceipt(
            artifact=artifact,
            path=path,
            device=expected[0],
            inode=expected[1],
            sha256=self._hashes[artifact].hexdigest(),
            byte_count=len(data),
            record_count=record_count,
            record_count_semantics=record_count_semantics,
        )
        if (
            hashlib.sha256(data).hexdigest() != receipt.sha256
            or len(data) != self._byte_counts[artifact]
        ):
            raise ArtifactPersistenceError(
                artifact, "content_verify",
                RuntimeError(f"Collection {artifact} content readback mismatch."),
            )
        self._operation(artifact, "receipt_verify", receipt.verify)
        return receipt

    def finalize_frames(self, expected_records: int) -> SPCollectionReceipt:
        self._operation("frames", "fsync", os.fsync, self._frames_fd)
        descriptor = self._consume("frames")
        self._operation("frames", "close", os.close, descriptor)
        data = self._operation(
            "frames", "readback", _readback_owned, self.frames_path,
            *self._expected_inodes["frames"],
        )
        lines = data.splitlines(keepends=True)
        for line in lines:
            self._operation("frames", "parse", json.loads, line)
        if len(lines) != expected_records:
            raise ArtifactPersistenceError(
                "frames", "record_count_verify",
                RuntimeError("Collection JSONL terminal row count is incomplete."),
            )
        if self._record_counts["frames"] != expected_records:
            raise ArtifactPersistenceError(
                "frames", "record_count_verify",
                RuntimeError("Collection JSONL streamed record count is incomplete."),
            )
        return self._receipt(
            "frames", self.frames_path, data, len(lines), "jsonl_terminal_rows"
        )

    def finalize_log(self, record: Mapping[str, object]) -> SPCollectionReceipt:
        payload = (
            b"\nSP collection artifact record\n"
            + _canonical_bytes(dict(record))
            + b"\n"
        )
        self._operation("log", "write", _write_all, self._log_fd, payload)
        self._track("log", payload, record=True)
        self._operation("log", "fsync", os.fsync, self._log_fd)
        descriptor = self._consume("log")
        self._operation("log", "close", os.close, descriptor)
        data = self._operation(
            "log", "readback", _readback_owned, self.log_path,
            *self._expected_inodes["log"],
        )
        if not data.endswith(payload):
            raise ArtifactPersistenceError(
                "log", "content_verify",
                RuntimeError("Collection log record readback mismatch."),
            )
        self._operation("log", "parse", json.loads, payload.splitlines()[-1])
        return self._receipt(
            "log", self.log_path, data, 1, "appended_artifact_records"
        )

    def finalize_status(self, record: Mapping[str, object]) -> SPCollectionReceipt:
        payload = _canonical_bytes(dict(record)) + b"\n"
        self._operation("status", "write", _write_all, self._status_fd, payload)
        self._track("status", payload, record=True)
        self._operation("status", "fsync", os.fsync, self._status_fd)
        descriptor = self._consume("status")
        self._operation("status", "close", os.close, descriptor)
        data = self._operation(
            "status", "readback", _readback_owned, self.status_path,
            *self._expected_inodes["status"],
        )
        parsed = self._operation("status", "parse", json.loads, data)
        if not isinstance(parsed, dict) or parsed != dict(record):
            raise ArtifactPersistenceError(
                "status", "content_verify",
                RuntimeError("Collection status readback does not match publication."),
            )
        return self._receipt("status", self.status_path, data, 1, "json_documents")

    def cleanup(self) -> tuple[PersistenceIssue, ...]:
        issues: list[PersistenceIssue] = []
        for name in ("frames", "log", "status"):
            attribute = f"_{name}_fd"
            descriptor = getattr(self, attribute)
            if descriptor >= 0:
                setattr(self, attribute, -1)
                try:
                    os.close(descriptor)
                except Exception as error:
                    issues.append(PersistenceIssue(
                        sequence=len(issues), artifact=name, operation="cleanup_close",
                        error_type=type(error).__name__, message=str(error),
                    ))
        return tuple(issues)

    def close(self) -> None:
        issues = self.cleanup()
        if issues:
            raise OSError(issues[0].message)


class _CollectionRuntimeContext:
    """Single-owner mutable context. This object is never serialized or hashed."""

    __slots__ = (
        "command_control", "spec", "frames", "output_owner", "authority",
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
    frame_receipt: SPCollectionReceipt | None
    log_receipt: SPCollectionReceipt | None
    status_receipt: SPCollectionReceipt | None
    persistence_issues: tuple[PersistenceIssue, ...] = ()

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
            and self.frame_receipt is not None
            and self.log_receipt is not None
            and self.status_receipt is not None
            and not self.persistence_issues
        ):
            raise ValueError("SP collection success invariants are incomplete.")

    @property
    def counts(self) -> tuple[int, int, int, int, int]:
        return (
            self.total, self.success, self.rejected_preflight,
            self.runtime_failed, self.not_attempted,
        )

    def _common_record(self) -> dict[str, object]:
        return {
            "workflow": "sp",
            "method": "collection",
            "termination_reason": self.termination_reason,
            "input_manifest_sha256": self.input_manifest_sha256,
            "model_forward_count": self.model_forward_count,
            "terminal_states": list(self.terminal_states),
            "counts": {
                "total": self.total, "success": self.success,
                "rejected_preflight": self.rejected_preflight,
                "runtime_failed": self.runtime_failed,
                "not_attempted": self.not_attempted,
            },
            "receipts": {
                "frames": None if self.frame_receipt is None else self.frame_receipt.to_record(),
                "log": None if self.log_receipt is None else self.log_receipt.to_record(),
                "status": None if self.status_receipt is None else self.status_receipt.to_record(),
            },
            "persistence_issues": [
                issue.to_record() for issue in self.persistence_issues
            ],
        }

    def to_status_record(self) -> dict[str, object]:
        return {
            "schema": "maple-route2-sp-collection-artifact-v3",
            "artifact_record_only": True,
            "completion_authority": (
                "successful_api_outcome_or_observed_cli_exit_code_0"
            ),
            **self._common_record(),
        }

    def to_api_record(self) -> dict[str, object]:
        return {
            "schema": "maple-route2-sp-collection-api-outcome-v3",
            "workflow": "sp",
            "method": "collection",
            "completed": self.task_success,
            "task_success": self.task_success,
            **self._common_record(),
        }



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


def _terminal_record(
    spec: CollectionSpec,
    index: int,
    state: TerminalState,
    *,
    identity: ExpectedChildIdentity | None = None,
    energy: float | None = None,
    forces: np.ndarray | None = None,
    error: BaseException | None = None,
) -> dict[str, object]:
    snapshot = spec.frames[index]
    source = spec.encounters[snapshot.source_encounter_ordinal]
    record = snapshot.to_record(source)
    record.update(
        {
            "schema": "maple-route2-sp-collection-frame-v2",
            "state": state,
            "input_manifest_sha256": spec.manifest_sha256,
        }
    )
    if identity is not None:
        record["expected_child_identity"] = identity.to_record()
    if state == "success":
        if energy is None or forces is None:
            raise ValueError("Successful collection rows require E and F.")
        record["energy_eV"] = float(energy)
        record["forces_eV_per_A"] = np.asarray(
            forces, dtype=np.float64
        ).tolist()
    if error is not None:
        record["error"] = {
            "type": type(error).__name__, "message": str(error)
        }
    return record


def _outcome(
    runtime: _CollectionRuntimeContext,
    states: list[TerminalState],
    *,
    forwards: int,
    reason: str,
    persistence_error: BaseException | None = None,
) -> SPCollectionOutcome:
    owner = runtime.output_owner
    counts = {name: states.count(name) for name in (
        "success", "rejected_preflight", "runtime_failed", "not_attempted"
    )}
    issues: list[PersistenceIssue] = []
    if persistence_error is not None:
        if isinstance(persistence_error, ArtifactPersistenceError):
            issues.append(PersistenceIssue(
                0, persistence_error.artifact, persistence_error.operation,
                persistence_error.error_type, str(persistence_error),
            ))
        else:
            issues.append(PersistenceIssue(
                0, "frames", "stream_write", type(persistence_error).__name__,
                str(persistence_error),
            ))
    frame_receipt = None
    log_receipt = None
    status_receipt = None

    def add_issue(error: BaseException) -> None:
        if isinstance(error, ArtifactPersistenceError):
            artifact, operation, error_type = (
                error.artifact, error.operation, error.error_type
            )
        else:
            artifact, operation, error_type = (
                "unknown", "finalize", type(error).__name__
            )
        issues.append(PersistenceIssue(
            len(issues), artifact, operation, error_type, str(error)
        ))

    def build_outcome(*, task_success: bool) -> SPCollectionOutcome:
        return SPCollectionOutcome(
            total=len(states), success=counts["success"],
            rejected_preflight=counts["rejected_preflight"],
            runtime_failed=counts["runtime_failed"],
            not_attempted=counts["not_attempted"],
            model_forward_count=forwards,
            input_manifest_sha256=runtime.spec.manifest_sha256,
            terminal_states=tuple(states), task_success=task_success,
            termination_reason=(reason if not issues else "persistence_failure"),
            frame_receipt=frame_receipt, log_receipt=log_receipt,
            status_receipt=status_receipt,
            persistence_issues=tuple(issues),
        )

    if not issues:
        try:
            frame_receipt = owner.finalize_frames(len(states))
        except Exception as error:
            add_issue(error)
    if not issues:
        try:
            log_receipt = owner.finalize_log(
                build_outcome(task_success=False).to_status_record()
            )
        except Exception as error:
            add_issue(error)
    if not issues:
        try:
            status_receipt = owner.finalize_status(
                build_outcome(task_success=False).to_status_record()
            )
        except Exception as error:
            add_issue(error)
    for cleanup_issue in owner.cleanup():
        issues.append(PersistenceIssue(
            len(issues), cleanup_issue.artifact, cleanup_issue.operation,
            cleanup_issue.error_type, cleanup_issue.message,
        ))
    success = bool(
        not issues
        and all(state == "success" for state in states)
        and forwards == len(states)
        and frame_receipt is not None
        and log_receipt is not None
        and status_receipt is not None
    )
    return build_outcome(task_success=success)


def fail_sp_collection_before_evaluation(
    runtime: _CollectionRuntimeContext, error: BaseException
) -> SPCollectionFailure:
    states: list[TerminalState] = []
    persistence_error = None
    for index in range(len(runtime.frames)):
        states.append("not_attempted")
        if persistence_error is None:
            try:
                runtime.output_owner.write_record(
                    _terminal_record(
                        runtime.spec, index, "not_attempted",
                        error=error if index == 0 else None,
                    )
                )
            except BaseException as write_error:
                persistence_error = write_error
    outcome = _outcome(
        runtime, states, forwards=0, reason="global_construction_failure",
        persistence_error=(
            error if isinstance(error, ArtifactPersistenceError)
            else persistence_error
        ),
    )
    _clear_exception_tracebacks(error)
    return SPCollectionFailure("SP collection construction failed.", outcome)


def preflight_sp_collection_frames_before_seed(
    runtime: _CollectionRuntimeContext,
) -> None:
    """Reject every frame-domain error before any model or seed construction."""

    from maple.function.calculator.extra_correction.implicit.route2_domain import (
        validate_route2_domain,
    )
    from maple.function.route2_smd_profiles import (
        pure_macepolar_allows_charged,
        route2_max_molecular_mass_da,
        route2_smd_profile_spec,
    )

    params = getattr(runtime.command_control, "params", None)
    if not isinstance(params, Mapping):
        raise TypeError("Collection command control has no parameter mapping.")
    solv = params.get("solv")
    if not isinstance(solv, Mapping) or not isinstance(solv.get("profile"), str):
        raise ValueError("Collection profile identity is unavailable.")
    profile = route2_smd_profile_spec(solv["profile"])
    errors: list[Exception | None] = []
    for index, atoms in enumerate(runtime.frames):
        try:
            _assert_frame_matches(runtime.spec, index, atoms)
            validate_route2_domain(
                atoms,
                allow_charged=pure_macepolar_allows_charged(profile),
                max_molecular_mass_da=route2_max_molecular_mass_da(profile),
            )
            errors.append(None)
        except Exception as error:
            errors.append(error)
    if not any(error is not None for error in errors):
        return

    states: list[TerminalState] = []
    persistence_error = None
    for index, error in enumerate(errors):
        state: TerminalState = (
            "rejected_preflight" if error is not None else "not_attempted"
        )
        states.append(state)
        if persistence_error is None:
            try:
                runtime.output_owner.write_record(
                    _terminal_record(
                        runtime.spec,
                        index,
                        state,
                        error=error,
                    )
                )
            except Exception as write_error:
                persistence_error = write_error
    outcome = _outcome(
        runtime,
        states,
        forwards=0,
        reason="preflight_rejected",
        persistence_error=persistence_error,
    )
    for error in errors:
        if error is not None:
            _clear_exception_tracebacks(error)
    raise SPCollectionFailure("SP collection preflight rejected.", outcome)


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
    identities: list[ExpectedChildIdentity | None] = []
    errors: list[BaseException | None] = []
    for index, atoms in enumerate(runtime.frames):
        try:
            _assert_frame_matches(runtime.spec, index, atoms)
            identities.append(authority.preflight(atoms))
            errors.append(None)
        except BaseException as error:
            identities.append(None)
            errors.append(error)
            if isinstance(error, SPCollectionGlobalPreflightError):
                break
    global_error = next(
        (
            error for error in errors
            if isinstance(error, SPCollectionGlobalPreflightError)
        ),
        None,
    )
    if global_error is not None:
        states = ["not_attempted"] * len(runtime.frames)
        persistence_error = None
        for index in range(len(runtime.frames)):
            if persistence_error is None:
                try:
                    runtime.output_owner.write_record(
                        _terminal_record(
                            runtime.spec,
                            index,
                            "not_attempted",
                            error=global_error if index == 0 else None,
                        )
                    )
                except BaseException as write_error:
                    persistence_error = write_error
        outcome = _outcome(
            runtime,
            states,
            forwards=0,
            reason="global_preflight_failure",
            persistence_error=persistence_error,
        )
        _clear_exception_tracebacks(global_error)
        raise SPCollectionFailure(
            "SP collection global preflight failed.", outcome
        ) from None
    if any(error is not None for error in errors):
        states: list[TerminalState] = []
        persistence_error = None
        for index, error in enumerate(errors):
            state: TerminalState = (
                "rejected_preflight" if error is not None else "not_attempted"
            )
            states.append(state)
            if persistence_error is None:
                try:
                    runtime.output_owner.write_record(
                        _terminal_record(
                            runtime.spec, index, state,
                            identity=identities[index], error=error,
                        )
                    )
                except BaseException as write_error:
                    persistence_error = write_error
        outcome = _outcome(
            runtime, states, forwards=0, reason="preflight_rejected",
            persistence_error=persistence_error,
        )
        raise SPCollectionFailure("SP collection preflight rejected.", outcome)

    states = []
    forwards = 0
    persistence_error = None
    for index, atoms in enumerate(runtime.frames):
        original = atoms.calc
        child = None
        expected = identities[index]
        try:
            if expected is None:
                raise RuntimeError("SP collection expected identity is unavailable.")
            _assert_frame_matches(runtime.spec, index, atoms)
            child = authority.build(atoms)
            authority.verify(atoms, child, expected)
            atoms.calc = child
            forwards += 1
            energy, forces = single_point._evaluate_structure(atoms)
            if forces is None:
                raise RuntimeError("SP collection requires same-call forces.")
            results = dict(child.results)
            if "energy" not in results or "forces" not in results:
                raise RuntimeError(
                    "SP collection canonical finalizer did not publish both E and F."
                )
            # Calculator results are Hartree; collection rows are eV.
            from maple.function.calculator.calculator_base import EV2HARTREE

            captured_energy = float(results["energy"]) / EV2HARTREE
            captured_forces = np.array(results["forces"], copy=True) / EV2HARTREE
            authority.verify(atoms, child, expected)
            _assert_frame_matches(runtime.spec, index, atoms)
            if (
                not np.isfinite(captured_energy)
                or captured_forces.shape != (len(atoms), 3)
                or not np.isfinite(captured_forces).all()
            ):
                raise RuntimeError("SP collection child returned invalid E/F.")
            record = _terminal_record(
                runtime.spec, index, "success", identity=expected,
                energy=captured_energy, forces=captured_forces,
            )
            states.append("success")
            try:
                runtime.output_owner.write_record(record)
            except BaseException as write_error:
                persistence_error = write_error
                for suffix in range(index + 1, len(runtime.frames)):
                    states.append("not_attempted")
                outcome = _outcome(
                    runtime,
                    states,
                    forwards=forwards,
                    reason="persistence_failure",
                    persistence_error=persistence_error,
                )
                _clear_exception_tracebacks(write_error)
                raise SPCollectionFailure(
                    "SP collection persistence failed.", outcome
                ) from None
        except SPCollectionFailure:
            raise
        except BaseException as error:
            if len(states) == index:
                states.append("runtime_failed")
                if persistence_error is None:
                    try:
                        runtime.output_owner.write_record(
                            _terminal_record(
                                runtime.spec, index, "runtime_failed",
                                identity=expected, error=error,
                            )
                        )
                    except BaseException as write_error:
                        persistence_error = write_error
            for suffix in range(index + 1, len(runtime.frames)):
                states.append("not_attempted")
                if persistence_error is None:
                    try:
                        runtime.output_owner.write_record(
                            _terminal_record(
                                runtime.spec, suffix, "not_attempted",
                                identity=identities[suffix],
                            )
                        )
                    except BaseException as write_error:
                        persistence_error = write_error
            outcome = _outcome(
                runtime, states, forwards=forwards, reason="runtime_failure",
                persistence_error=persistence_error,
            )
            _clear_exception_tracebacks(error)
            raise SPCollectionFailure(
                "SP collection runtime failed.", outcome
            ) from None
        finally:
            atoms.calc = original
            child = None
    outcome = _outcome(
        runtime, states, forwards=forwards, reason="collection_completed",
        persistence_error=persistence_error,
    )
    if not outcome.task_success:
        raise SPCollectionFailure("SP collection persistence failed.", outcome)
    return outcome


__all__ = [
    "CollectionSpec",
    "FrameSnapshot",
    "PersistenceIssue",
    "SourceEncounter",
    "SPCollectionFailure",
    "SPCollectionGlobalPreflightError",
    "SPCollectionOutcome",
    "SPCollectionOutputOwner",
    "SPCollectionReceipt",
    "collection_output_labels",
    "fail_sp_collection_before_evaluation",
    "preflight_sp_collection_frames_before_seed",
    "run_sp_collection",
]
