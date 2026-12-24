"""AmberTools CHA-GB plus cavity/dispersion as an energy-only correction."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from maple.function.read.filereader.mol2_reader import (
    MOL2_IDENTITY_SHA256_KEY,
    mol2_identity_sha256,
)

from . import _topology_native
from ._cha_native import NativeBinding, requested_device
from .common import KJ_PER_MOL_PER_HARTREE, audit_path
from .common import file_sha256 as _sha256_file
from .result import SolvationResult

KCAL_PER_MOL_PER_HARTREE = KJ_PER_MOL_PER_HARTREE / 4.184
_GBNSR6_PATTERN = re.compile(
    r"EGB\s*=\s*([-+0-9.Ee]+).*?ESURF\s*=\s*([-+0-9.Ee]+)",
    re.DOTALL,
)
_PBSA_PATTERN = re.compile(r"ECAVITY\s*=\s*([-+0-9.Ee]+)\s+EDISPER\s*=\s*([-+0-9.Ee]+)")
_GBNSR6_LOCK = threading.Lock()
# Coordinate batches overlap PBSA and file I/O with the serialized GBNSR6 calls.
# GBNSR6 itself never runs concurrently (see _serialized_gbnsr6), so more
# workers than this give no further overlap.
DEFAULT_CHAGB_BATCH_WORKERS = 4

_POLAR_PARAMETERS = {
    "epsin": 1.0,
    "epsout": 78.5,
    "istrng_molar": 0.0,
    "dprob_angstrom": 1.4,
    "space_angstrom": 0.3,
    "arcres_angstrom": 0.2,
    "alpb": 1,
    "chagb": 1,
    "radiopt": 0,
    "roh_angstrom": 0.586,
    "tau": 1.47,
    "rbornstat": 0,
}
_NONPOLAR_PARAMETERS = {
    "inp": 2,
    "istrng_millimolar": 0.0,
    "fillratio": 1.5,
    "saopt": 1,
    "decompopt": 2,
    "use_rmin": 1,
    "sprob_angstrom": 0.557,
    "vprob_angstrom": 1.3,
    "rhow_effect": 1.129,
    "use_sav": 1,
    "cavity_surften": 0.0378,
    "cavity_offset_kcal_mol": -0.5692,
}
_POLAR_PARAMETER_SOURCES = {
    "epsin": "MAPLE frozen AmberTools-26 GBNSR6 input; dielectric convention",
    "epsout": "MAPLE frozen AmberTools-26 GBNSR6 input; aqueous dielectric",
    "istrng_molar": "MAPLE frozen AmberTools-26 GBNSR6 input; zero-salt endpoint",
    "dprob_angstrom": "MAPLE frozen AmberTools-26 GBNSR6 input",
    "space_angstrom": "MAPLE frozen numerical GBNSR6 profile",
    "arcres_angstrom": "MAPLE frozen numerical GBNSR6 profile",
    "alpb": "AmberTools-26 GBNSR6 input switch; runtime provider source",
    "chagb": "Mukhopadhyay et al. 2014, DOI:10.1021/ct4010917",
    "radiopt": "MAPLE frozen Bondi-radius GBNSR6 profile",
    "roh_angstrom": "Mukhopadhyay et al. 2014, DOI:10.1021/ct4010917",
    "tau": "Mukhopadhyay et al. 2014, DOI:10.1021/ct4010917",
    "rbornstat": "MAPLE frozen AmberTools-26 output-control setting",
}
_NONPOLAR_PARAMETER_SOURCES = {
    name: (
        "MAPLE frozen AmberTools-26 PBSA inp=2 cavity-dispersion input; "
        "provider-backed endpoint validated without reimplementing PBSA"
    )
    for name in _NONPOLAR_PARAMETERS
}


def _stat_identity(path: Path) -> tuple[int, int, int, int, int]:
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def parse_gbnsr6_components(text: str) -> dict[str, float]:
    """Read the final CHA-GB polar and surface-tension energy block."""
    matches = _GBNSR6_PATTERN.findall(text)
    if not matches:
        raise ValueError("GBNSR6 output does not contain final EGB/ESURF components.")
    polar, surface = (float(value) for value in matches[-1])
    if not math.isfinite(polar) or not math.isfinite(surface):
        raise ValueError("GBNSR6 returned a non-finite energy component.")
    return {"polar": polar, "surface_tension": surface}


def parse_pbsa_components(text: str) -> dict[str, float]:
    """Read the final PBSA cavity and dispersion energy block."""
    matches = _PBSA_PATTERN.findall(text)
    if not matches:
        raise ValueError(
            "PBSA output does not contain final ECAVITY/EDISPER components."
        )
    cavity, dispersion = (float(value) for value in matches[-1])
    if not math.isfinite(cavity) or not math.isfinite(dispersion):
        raise ValueError("PBSA returned a non-finite energy component.")
    return {"cavity": cavity, "dispersion": dispersion}


def require_no_frcmod_nonbonded_overrides(text: str) -> None:
    """Reject atom types outside the locked GAFF/GAFF2 nonbonded table."""
    lines = text.splitlines()
    try:
        start = next(
            index for index, line in enumerate(lines) if line.strip() == "NONBON"
        )
    except StopIteration as exc:
        raise ValueError("parmchk2 frcmod does not contain a NONBON section.") from exc
    overrides = [line for line in lines[start + 1 :] if line.strip()]
    if overrides:
        raise ValueError(
            "Input MOL2 atom types require non-GAFF/GAFF2 nonbonded overrides: "
            + "; ".join(overrides)
        )


def render_typed_mol2(
    source_text: str,
    positions_angstrom,
    charges_e,
) -> str:
    """Preserve input atom types/connectivity while replacing geometry/charges."""
    positions = np.asarray(positions_angstrom, dtype=np.float64)
    charges = np.asarray(charges_e, dtype=np.float64)
    if (
        positions.ndim != 2
        or positions.shape[1:] != (3,)
        or charges.shape != (positions.shape[0],)
        or not np.isfinite(positions).all()
        or not np.isfinite(charges).all()
    ):
        raise ValueError(
            "CHA-GB requires finite Nx3 coordinates and one finite fixed charge per atom."
        )
    output: list[str] = []
    section = ""
    atom_index = 0
    molecule_nonempty_index = 0
    for line in source_text.splitlines():
        if line.startswith("@<TRIPOS>"):
            section = line[9:].strip().upper()
            molecule_nonempty_index = 0
            output.append(line)
            continue
        if section == "MOLECULE" and line.strip():
            if molecule_nonempty_index == 3:
                output.append("USER_CHARGES")
            else:
                output.append(line)
            molecule_nonempty_index += 1
            continue
        if section == "ATOM" and line.strip():
            fields = line.split()
            if len(fields) < 6:
                raise ValueError("Malformed MOL2 ATOM row.")
            if atom_index >= len(charges):
                raise ValueError(
                    "MOL2 contains more atoms than the fixed-charge vector."
                )
            if len(fields) == 6:
                fields.extend(("1", "MOL"))
            elif len(fields) == 7:
                fields.append("MOL")
            fields[2:5] = [f"{coordinate:.10f}" for coordinate in positions[atom_index]]
            if len(fields) == 8:
                fields.append(f"{charges[atom_index]:.12f}")
            else:
                fields[8] = f"{charges[atom_index]:.12f}"
            output.append(" ".join(fields))
            atom_index += 1
            continue
        output.append(line)
    if atom_index != len(charges):
        raise ValueError(
            f"MOL2/charge length mismatch: {atom_index} atoms, {len(charges)} charges."
        )
    return "\n".join(output) + "\n"


def _ambertools_version(executable: Path) -> str:
    conda_meta = executable.parent.parent / "conda-meta"
    if conda_meta.is_dir():
        for path in sorted(conda_meta.glob("ambertools-*.json")):
            try:
                metadata = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if str(metadata.get("name", "")).lower() == "ambertools" and metadata.get(
                "version"
            ):
                return str(metadata["version"])
    return "unknown-external"


def _resolve_bundle(executable: str, *, native_topology: bool) -> dict[str, Path]:
    siblings = ("pbsa",) if native_topology else ("pbsa", "parmchk2", "tleap")
    required = ", ".join(("gbnsr6", *siblings))
    resolved = shutil.which(executable)
    if resolved is None:
        raise ImportError(
            f"AmberTools CHA-GB requires {required} from "
            f"one installation; {executable!r} was not found."
        )
    resolved_path = Path(os.path.abspath(resolved))
    gbnsr6 = resolved_path.resolve()
    directory = resolved_path.parent
    bundle = {"gbnsr6": gbnsr6}
    for name in siblings:
        candidate = directory / name
        if not candidate.is_file():
            raise ImportError(
                f"AmberTools CHA-GB requires {required} "
                f"from one installation; missing {candidate}."
            )
        bundle[name] = candidate.resolve()
    return bundle


def _run(
    command: list[str],
    *,
    cwd: Path,
    timeout: float,
    label: str,
    audit_dir: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        check=False,
    )
    stdout_path = cwd / f"{label}.stdout.log"
    stderr_path = cwd / f"{label}.stderr.log"
    command_path = cwd / f"{label}.command.json"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    command_path.write_text(
        json.dumps(
            {
                "label": label,
                "command": command,
                "returncode": completed.returncode,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    if audit_dir is not None:
        audit_dir.mkdir(parents=True, exist_ok=True)
        for source in (stdout_path, stderr_path, command_path):
            shutil.copy2(source, audit_dir / source.name)
    if completed.returncode:
        detail = (completed.stderr or completed.stdout)[-1000:].strip()
        raise RuntimeError(
            f"AmberTools {label} exited with code {completed.returncode}: {detail}"
        )
    return completed


def _canonical_json_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _write_amber_inpcrd(path: Path, positions_angstrom: np.ndarray) -> None:
    """Write coordinate-only Amber ASCII input with the standard 12.7f layout."""
    positions = np.asarray(positions_angstrom, dtype=np.float64)
    if (
        positions.ndim != 2
        or positions.shape[1:] != (3,)
        or not np.isfinite(positions).all()
    ):
        raise ValueError(
            "CHA-GB coordinate-only evaluation requires a finite (N, 3) "
            "coordinate array."
        )
    values = positions.reshape(-1)
    lines = ["MAPLE Route-1 CHA-GB coordinate evaluation", f"{len(positions):6d}"]
    for start in range(0, len(values), 6):
        lines.append("".join(f"{value:12.7f}" for value in values[start : start + 6]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class _PreparedTopology:
    """Immutable AmberTools topology files for one typed, fixed-charge molecule."""

    directory: Path
    mol2: Path
    frcmod: Path
    leap_input: Path
    prmtop: Path
    initial_inpcrd: Path
    native: NativeBinding | None = None


class AmberToolsChaGB:
    """Locked CHA-GB EGB plus PBSA ECAVITY+EDISPER, without MM gas energy."""

    supported_properties = frozenset({"energy"})

    def __init__(
        self,
        atoms,
        charges,
        *,
        executable: str = "gbnsr6",
        timeout: float = 3600.0,
        audit_dir: str | os.PathLike[str] | None = None,
        model_device=None,
    ):
        self._native_device = requested_device(model_device)
        metadata = atoms.info.get("mol2")
        if not metadata:
            raise ValueError("AmberTools CHA-GB requires a typed MOL2 input.")
        if metadata.get(MOL2_IDENTITY_SHA256_KEY) != mol2_identity_sha256(
            metadata
        ):
            raise ValueError(
                "MOL2 atom/type/substructure/topology metadata changed after "
                "MOL2Reader; refusing unsafe CHA-GB preparation."
            )
        source_path = Path(metadata["path"]).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        source_bytes = source_path.read_bytes()
        source_sha256 = hashlib.sha256(source_bytes).hexdigest()
        if source_sha256 != metadata.get("source_sha256"):
            raise ValueError(
                "The source MOL2 changed after MOL2Reader froze its atom types "
                "and topology; refusing unsafe CHA-GB preparation."
            )
        self.source_path = source_path
        self.source_text = source_bytes.decode("utf-8", errors="replace")
        self.source_sha256 = source_sha256
        self.symbols = list(atoms.get_chemical_symbols())
        self._numbers = tuple(map(int, atoms.get_atomic_numbers()))
        self.atom_types = list(metadata.get("atom_types") or [])
        if len(self.atom_types) != len(atoms):
            raise ValueError("MOL2 atom-type metadata does not match the atom count.")
        self.charges = np.asarray(charges, dtype=np.float64).copy()
        if self.charges.shape != (len(atoms),) or not np.isfinite(self.charges).all():
            raise ValueError("AmberTools CHA-GB requires one finite charge per atom.")
        if self._native_device is not None:
            if (
                atoms.info.get("charge") != 0
                or atoms.info.get("mult") != 1
                or metadata.get("component_count") != 1
                or abs(float(self.charges.sum())) > 1.0e-7
            ):
                raise ValueError("Native CHA requires one neutral closed-shell solute.")
            self.charges.setflags(write=False)
        self._topology_reference_positions = np.asarray(
            atoms.get_positions(), dtype=np.float64
        ).copy()
        if (
            self._topology_reference_positions.shape != (len(atoms), 3)
            or not np.isfinite(self._topology_reference_positions).all()
        ):
            raise ValueError(
                "AmberTools CHA-GB requires finite initial coordinates for "
                "topology preparation."
            )
        self.timeout = float(timeout)
        if self.timeout <= 0:
            raise ValueError("AmberTools CHA-GB timeout must be positive.")
        self._executable_request = executable
        self._generator = _topology_native.resolve_topology()
        using_v2 = self._generator is not None
        self._generator_sha256 = _topology_native.TOPOLOGY_SHA256 if using_v2 else None
        self.executables = (
            {} if using_v2 and self._native_device is not None
            else _resolve_bundle(executable, native_topology=using_v2)
        )
        self.audit_dir = Path(audit_dir).resolve() if audit_dir is not None else None
        self.gbnsr6_lock_path = (
            None if not self.executables else Path(tempfile.gettempdir())
            / f"maple-gbnsr6-{_sha256_file(self.executables['gbnsr6'])[:16]}.lock"
        )
        self._provenance = {
            "provider": "ambertools",
            "provider_version": (
                _ambertools_version(self.executables["gbnsr6"]) if self.executables else "private-native"
            ),
            "topology_generator": _topology_native.PROVIDER if using_v2 else "ambertools",
            "topology_generator_sha256": self._generator_sha256,
            "method": "gb",
            "model": "chagb",
            "profile": "chagb-bondi-pbsa-inp2",
            "nonpolar": "cavity-dispersion",
            "radii": "bondi",
            "topology_force_field": "gaff2",
            "topology_atom_types": "preserved-from-input-mol2",
            "input_atom_types": self.atom_types,
            "input_mol2": str(self.source_path),
            "input_mol2_sha256": self.source_sha256,
            "polar_component": "gbnsr6:EGB",
            "nonpolar_components": ["pbsa:ECAVITY", "pbsa:EDISPER"],
            "polar_parameters": dict(_POLAR_PARAMETERS),
            "nonpolar_parameters": dict(_NONPOLAR_PARAMETERS),
            "parameter_source_ledger": {
                "polar": dict(_POLAR_PARAMETER_SOURCES),
                "nonpolar": dict(_NONPOLAR_PARAMETER_SOURCES),
            },
            "gas_phase_mm_energy_used": False,
            "bonded_mm_energy_used": False,
            "provider_substitution": False,
            "supported_properties": ["energy"],
            "execution_control": {
                "gbnsr6_in_process_serialization": True,
                "gbnsr6_posix_interprocess_serialization": os.name == "posix",
                "reason": (
                    "AmberTools 26 GBNSR6 allocator failures were observed under "
                    "concurrent independent processes; identical serial runs passed."
                ),
            },
            "executables": {
                name: {
                    "path": str(path),
                    "sha256": _sha256_file(path),
                }
                for name, path in sorted(self.executables.items())
            },
            "citations": [
                (
                    "Mukhopadhyay et al., Introducing Charge Hydration "
                    "Asymmetry into the Generalized Born Model, JCTC 2014, "
                    "DOI:10.1021/ct4010917"
                ),
                (
                    "Aguilar and Onufriev, Efficient Computation of the Total "
                    "Solvation Energy of Small Molecules via the R6 "
                    "Generalized Born Model, JCTC 2012, "
                    "DOI:10.1021/ct200786m"
                ),
                "Tan, Tan, and Luo, JPCB 2007, DOI:10.1021/jp073399n",
            ],
        }
        if self._native_device is not None:
            backend = "native-cpp-cpu" if self._native_device == "cpu" else "native-cpp-cuda"
            self._provenance.update(
                execution_backend=backend,
                execution_device=self._native_device,
                platform=self._native_device,
                preparation_provider=self._provenance["topology_generator"],
                runtime_provider="maple-cha-native",
                polar_component="native:EGB",
                nonpolar_components=["native:ECAVITY", "native:EDISPER"],
                execution_control={"native_single_point": True, "energy_subprocesses": False},
            )
        self._charge_vector_sha256 = _canonical_json_sha256(self.charges.tolist())
        self._atom_type_vector_sha256 = _canonical_json_sha256(self.atom_types)
        self._topology_reference_coordinate_sha256 = _canonical_json_sha256(
            self._topology_reference_positions.tolist()
        )
        self._solvation_profile_sha256 = _canonical_json_sha256(
            {
                "profile": self._provenance["profile"],
                "radii": self._provenance["radii"],
                "polar_parameters": _POLAR_PARAMETERS,
                "nonpolar_parameters": _NONPOLAR_PARAMETERS,
            }
        )
        self._executable_bundle_sha256 = _canonical_json_sha256(
            self._provenance["executables"]
        )
        self._topology_cache_fingerprint = _canonical_json_sha256(
            {
                "source_mol2_sha256": self.source_sha256,
                "charge_vector_sha256": self._charge_vector_sha256,
                "atom_type_vector_sha256": self._atom_type_vector_sha256,
                "topology_reference_coordinate_sha256": (
                    self._topology_reference_coordinate_sha256
                ),
                "solvation_profile_sha256": self._solvation_profile_sha256,
                "executable_bundle_sha256": self._executable_bundle_sha256,
                "topology_generator_sha256": self._generator_sha256,
            }
        )
        self._prepared_directory = None
        self._prepared_topology: _PreparedTopology | None = None
        self._preparation_commands: list[dict[str, object]] = []
        self._preparation_lock = threading.Lock()
        self._executable_stats = {
            name: _stat_identity(path)
            for name, path in self.executables.items()
        }

    @property
    def provenance(self) -> dict[str, object]:
        return dict(self._provenance)

    def _verify_executable_bundle_identity(self) -> dict[str, dict[str, str]]:
        if self._generator is not None and self._generator.identity() != self._generator_sha256:
            raise RuntimeError("Topology runtime changed after provider construction.")
        if not self.executables:
            return {}
        resolved = shutil.which(self._executable_request)
        if resolved is None:
            raise RuntimeError(
                "AmberTools executable bundle drifted after provider construction: "
                f"{self._executable_request!r} is no longer resolvable."
            )
        resolved_path = Path(os.path.abspath(resolved))
        current_gbnsr6 = resolved_path.resolve()
        expected_gbnsr6 = self.executables["gbnsr6"]
        if current_gbnsr6 != expected_gbnsr6:
            raise RuntimeError(
                "AmberTools gbnsr6 path drifted after provider construction: "
                f"expected {expected_gbnsr6}, resolved {current_gbnsr6}."
            )

        verified: dict[str, dict[str, str]] = {}
        directory = resolved_path.parent
        recorded = self._provenance["executables"]
        for name in self.executables:
            candidate = (
                current_gbnsr6
                if name == "gbnsr6"
                else (directory / name).resolve()
            )
            expected_path = self.executables[name]
            if not candidate.is_file() or candidate != expected_path:
                raise RuntimeError(
                    "AmberTools executable path drifted after provider construction: "
                    f"{name} expected {expected_path}, resolved {candidate}."
                )
            expected_sha256 = recorded[name]["sha256"]
            cached_stat = getattr(self, "_executable_stats", {}).get(name)
            if cached_stat is not None and _stat_identity(candidate) == cached_stat:
                observed_sha256 = expected_sha256
            else:
                observed_sha256 = _sha256_file(candidate)
            if observed_sha256 != expected_sha256:
                raise RuntimeError(
                    "AmberTools executable content drifted after provider construction: "
                    f"{name} expected SHA256 {expected_sha256}, got {observed_sha256}."
                )
            verified[name] = {
                "path": str(candidate),
                "sha256": observed_sha256,
            }
        return verified

    @staticmethod
    def _gbnsr6_input() -> str:
        polar = _POLAR_PARAMETERS
        return (
            "MAPLE Route-1 AM1-BCC CHA-GB polar correction\n"
            "&cntrl\n"
            "  inp=1,\n"
            "/\n"
            "&gb\n"
            f"  epsin={polar['epsin']}, epsout={polar['epsout']}, "
            f"istrng={polar['istrng_molar']},\n"
            f"  dprob={polar['dprob_angstrom']}, space={polar['space_angstrom']}, "
            f"arcres={polar['arcres_angstrom']},\n"
            f"  alpb={polar['alpb']}, chagb={polar['chagb']}, "
            f"radiopt={polar['radiopt']},\n"
            f"  ROH={polar['roh_angstrom']}, tau={polar['tau']}, "
            f"rbornstat={polar['rbornstat']},\n"
            "  cavity_surften=0.005,\n"
            "/\n"
        )

    @staticmethod
    def _pbsa_input() -> str:
        model = _NONPOLAR_PARAMETERS
        return (
            "MAPLE Route-1 PBSA cavity/dispersion correction\n"
            "&cntrl\n"
            f"  inp={model['inp']},\n"
            "/\n"
            "&pb\n"
            f"  npbverb=1, istrng={model['istrng_millimolar']}, "
            f"fillratio={model['fillratio']}, saopt={model['saopt']},\n"
            f"  decompopt={model['decompopt']}, use_rmin={model['use_rmin']}, "
            f"sprob={model['sprob_angstrom']}, vprob={model['vprob_angstrom']},\n"
            f"  rhow_effect={model['rhow_effect']}, use_sav={model['use_sav']},\n"
            f"  cavity_surften={model['cavity_surften']}, "
            f"cavity_offset={model['cavity_offset_kcal_mol']},\n"
            "/\n"
        )

    def _prepared_topology_provenance(
        self,
        prepared: _PreparedTopology,
        *,
        cache_hit: bool,
    ) -> dict[str, object]:
        return {
            "cache_scope": "provider-instance",
            "topology_generator_sha256": self._generator_sha256,
            "cache_hit": cache_hit,
            "source_mol2_sha256": self.source_sha256,
            "charge_vector_sha256": self._charge_vector_sha256,
            "atom_type_vector_sha256": self._atom_type_vector_sha256,
            "topology_reference_coordinate_sha256": (
                self._topology_reference_coordinate_sha256
            ),
            "solvation_profile_sha256": self._solvation_profile_sha256,
            "executable_bundle_sha256": self._executable_bundle_sha256,
            "topology_cache_fingerprint": self._topology_cache_fingerprint,
            "prepared_mol2_sha256": _sha256_file(prepared.mol2),
            "frcmod_sha256": _sha256_file(prepared.frcmod),
            "topology_sha256": _sha256_file(prepared.prmtop),
            "initial_inpcrd_sha256": _sha256_file(prepared.initial_inpcrd),
        }

    @staticmethod
    def _write_leap_recipe(work: Path) -> None:
        leap_input = work / "tleap.in"
        leap_input.write_text(
            "source leaprc.gaff2\n"
            "set default PBradii bondi\n"
            "MOL = loadmol2 molecule.mol2\n"
            "loadamberparams molecule.frcmod\n"
            "saveamberparm MOL molecule.prmtop molecule.inpcrd\n"
            "quit\n",
            encoding="utf-8",
        )

    def _build_ambertools_files(self, work, commands, audit_dir):
        mol2 = work / "molecule.mol2"
        frcmod = work / "molecule.frcmod"
        leap_input = work / "tleap.in"
        command = [
            str(self.executables["parmchk2"]),
            "-i",
            mol2.name,
            "-f",
            "mol2",
            "-o",
            frcmod.name,
            # AT26 can misparse the non-NUL-terminated name and load GAFF1.
            # Its numeric selector compares the original argument directly.
            "-s",
            "2",
        ]
        completed = _run(
            command,
            cwd=work,
            timeout=self.timeout,
            label="parmchk2",
            audit_dir=audit_dir,
        )
        commands.append(
            {
                "label": "parmchk2",
                "command": command,
                "returncode": completed.returncode,
            }
        )
        require_no_frcmod_nonbonded_overrides(
            frcmod.read_text(encoding="utf-8")
        )
        commands.append(
            {
                "label": "executable-identity-after-parmchk2",
                "executables": self._verify_executable_bundle_identity(),
            }
        )

        self._write_leap_recipe(work)
        command = [str(self.executables["tleap"]), "-f", leap_input.name]
        completed = _run(
            command,
            cwd=work,
            timeout=self.timeout,
            label="tleap",
            audit_dir=audit_dir,
        )
        commands.append(
            {
                "label": "tleap",
                "command": command,
                "returncode": completed.returncode,
            }
        )
        commands.append(
            {
                "label": "executable-identity-after-tleap",
                "executables": self._verify_executable_bundle_identity(),
            }
        )

    def _build_native_files(
        self, generator: _topology_native.TopologyProvider, payload: bytes,
        work: Path, commands: list[dict[str, object]], audit_dir: Path | None,
    ) -> None:
        try:
            receipt = generator.build(payload, work, timeout=self.timeout)
            _topology_native.verify_receipt(generator, receipt, payload)
            if receipt.get("profile") != "gaff2-bondi" or receipt.get("external_commands") != []:
                raise RuntimeError("Native topology did not use the required GAFF2/Bondi profile.")
            if (work / "molecule.mol2").read_bytes() != payload:
                raise RuntimeError("Native topology modified its input MOL2.")
            require_no_frcmod_nonbonded_overrides((work / "molecule.frcmod").read_text())
            self._write_leap_recipe(work)
            commands.append({"label": "native-gaff2-bondi", "reference_recipe": "tleap.in", **receipt})
            self._verify_executable_bundle_identity()
        finally:
            if audit_dir is not None:
                audit_dir.mkdir(parents=True, exist_ok=True)
                for label in ("parmchk2", "tleap"):
                    for suffix in (".stdout.log", ".stderr.log", ".command.json"):
                        path = work / (label + suffix)
                        if path.is_file():
                            shutil.copy2(path, audit_dir / path.name)

    def _prepare_topology(
        self, *, audit_dir: Path | None = None
    ) -> tuple[_PreparedTopology, bool]:
        with self._preparation_lock:
            identity_before = self._verify_executable_bundle_identity()
            if self._prepared_topology is not None:
                return self._prepared_topology, True
            temporary = tempfile.TemporaryDirectory(prefix="maple-chagb-prepared-")
            work = Path(temporary.name)
            commands: list[dict[str, object]] = [
                {
                    "label": "executable-identity-before-topology-preparation",
                    "executables": identity_before,
                }
            ]
            try:
                mol2 = work / "molecule.mol2"
                payload = render_typed_mol2(
                    self.source_text, self._topology_reference_positions, self.charges,
                ).encode("utf-8")
                frcmod = work / "molecule.frcmod"
                leap_input = work / "tleap.in"
                if self._generator is None:
                    mol2.write_bytes(payload)
                    self._build_ambertools_files(work, commands, audit_dir)
                else:
                    self._build_native_files(self._generator, payload, work, commands, audit_dir)
                prmtop = work / "molecule.prmtop"
                initial_inpcrd = work / "molecule.inpcrd"
                for path in (prmtop, initial_inpcrd):
                    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                        raise RuntimeError(f"Missing or invalid topology file: {path.name}")
                native = None
                if self._native_device is not None:
                    native = NativeBinding.prepare(
                        prmtop, self.charges, self._numbers, self._native_device,
                        self._solvation_profile_sha256,
                    )
            except Exception:
                temporary.cleanup()
                raise
            prepared = _PreparedTopology(
                directory=work,
                mol2=mol2,
                frcmod=frcmod,
                leap_input=leap_input,
                prmtop=prmtop,
                initial_inpcrd=initial_inpcrd,
                native=native,
            )
            self._prepared_directory = temporary
            self._prepared_topology = prepared
            self._preparation_commands = commands
            return prepared, False

    def prepare_topology(self) -> dict[str, object]:
        """Prepare one immutable GAFF2/Bondi topology for coordinate-only calls."""
        prepared, cache_hit = self._prepare_topology(audit_dir=self.audit_dir)
        return self._prepared_topology_provenance(prepared, cache_hit=cache_hit)

    def close(self) -> None:
        """Release the provider-instance prepared topology cache immediately."""
        with self._preparation_lock:
            temporary = self._prepared_directory
            self._prepared_directory = None
            self._prepared_topology = None
            self._preparation_commands = []
        if temporary is not None:
            temporary.cleanup()

    def _write_audit(
        self,
        *,
        prepared: _PreparedTopology,
        work: Path,
        commands: list[dict[str, object]],
        result: SolvationResult,
        audit_dir: Path | None,
    ) -> None:
        if audit_dir is None:
            return
        audit_dir.mkdir(parents=True, exist_ok=True)
        for directory, names in (
            (
                prepared.directory,
                (
                    "molecule.mol2",
                    "molecule.frcmod",
                    "molecule.prmtop",
                    "molecule.inpcrd",
                    "parmchk2.command.json",
                    "tleap.command.json",
                    "tleap.in",
                    "leap.log",
                    "parmchk2.stdout.log",
                    "parmchk2.stderr.log",
                    "tleap.stdout.log",
                    "tleap.stderr.log",
                ),
            ),
            (
                work,
                (
                    "coordinates.inpcrd",
                    "gbnsr6.in",
                    "gbnsr6.out",
                    "pbsa.in",
                    "pbsa.out",
                    "gbnsr6.stdout.log",
                    "gbnsr6.stderr.log",
                    "pbsa.stdout.log",
                    "pbsa.stderr.log",
                ),
            ),
        ):
            for name in names:
                source = directory / name
                if source.is_file():
                    shutil.copy2(source, audit_dir / name)
        (audit_dir / "amber-chagb.commands.json").write_text(
            json.dumps(
                self._preparation_commands + commands,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (audit_dir / "amber-chagb.result.json").write_text(
            json.dumps(
                {
                    "energy_hartree": result.energy_hartree,
                    "components_hartree": result.components_hartree,
                    "provenance": result.provenance,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    @contextmanager
    def _serialized_gbnsr6(self):
        with _GBNSR6_LOCK:
            if os.name != "posix":
                yield
                return
            import fcntl

            if self.gbnsr6_lock_path is None:
                raise RuntimeError("No external GBNSR6 configured.")
            with self.gbnsr6_lock_path.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _validated_coordinates(self, positions_angstrom) -> np.ndarray:
        positions = np.asarray(positions_angstrom, dtype=np.float64)
        if (
            positions.shape != (len(self.symbols), 3)
            or not np.isfinite(positions).all()
        ):
            raise ValueError(
                "CHA-GB coordinate-only evaluation requires a finite (N, 3) "
                "coordinate array matching the prepared molecule."
            )
        return positions

    def evaluate_coordinates(
        self, positions_angstrom, *, audit_context=None
    ) -> SolvationResult:
        """Evaluate fixed topology/charges at one finite coordinate array."""
        positions = self._validated_coordinates(positions_angstrom)
        audit_dir = audit_path(audit_context, self.audit_dir)
        prepared, cache_hit = self._prepare_topology(audit_dir=audit_dir)
        with tempfile.TemporaryDirectory(prefix="maple-chagb-coordinate-") as temporary:
            work = Path(temporary)
            result, commands = self._evaluate_in_work_directory(
                positions, work, prepared, cache_hit, run_audit_dir=audit_dir
            )
            self._write_audit(
                prepared=prepared,
                work=work,
                commands=commands,
                result=result,
                audit_dir=audit_dir,
            )
            return result

    def _evaluate_in_work_directory(
        self,
        positions: np.ndarray,
        work: Path,
        prepared: _PreparedTopology,
        cache_hit: bool,
        *,
        run_audit_dir: Path | None,
    ) -> tuple[SolvationResult, list[dict[str, object]]]:
        """Score a serialized geometry using exactly one selected energy backend."""
        commands: list[dict[str, object]] = []
        coordinate_path = work / "coordinates.inpcrd"
        _write_amber_inpcrd(coordinate_path, positions)
        if prepared.native is not None:
            polar, cavity, dispersion, metadata = prepared.native.evaluate(
                coordinate_path, _sha256_file(prepared.prmtop)
            )
            return self._result(
                prepared, coordinate_path, cache_hit, polar, cavity, dispersion, metadata,
            ), commands
        # Amber's Fortran command-line buffers truncate long absolute paths.
        # Keep the prepared bytes immutable and pass only a local basename.
        topology_path = work / "molecule.prmtop"
        shutil.copyfile(prepared.prmtop, topology_path)
        gb_input = work / "gbnsr6.in"
        gb_output = work / "gbnsr6.out"
        gb_input.write_text(self._gbnsr6_input(), encoding="utf-8")
        command = [
            str(self.executables["gbnsr6"]),
            "-O",
            "-i",
            gb_input.name,
            "-o",
            gb_output.name,
            "-p",
            topology_path.name,
            "-c",
            coordinate_path.name,
        ]
        identity_before_gbnsr6 = self._verify_executable_bundle_identity()
        with self._serialized_gbnsr6():
            completed = _run(
                command,
                cwd=work,
                timeout=self.timeout,
                label="gbnsr6",
                audit_dir=run_audit_dir,
            )
        commands.append(
            {
                "label": "gbnsr6",
                "command": command,
                "returncode": completed.returncode,
            }
        )
        identity_after_gbnsr6 = self._verify_executable_bundle_identity()
        polar = parse_gbnsr6_components(gb_output.read_text(encoding="utf-8"))["polar"]

        pb_input = work / "pbsa.in"
        pb_output = work / "pbsa.out"
        pb_input.write_text(self._pbsa_input(), encoding="utf-8")
        command = [
            str(self.executables["pbsa"]),
            "-O",
            "-i",
            pb_input.name,
            "-o",
            pb_output.name,
            "-p",
            topology_path.name,
            "-c",
            coordinate_path.name,
        ]
        identity_before_pbsa = self._verify_executable_bundle_identity()
        completed = _run(
            command,
            cwd=work,
            timeout=self.timeout,
            label="pbsa",
            audit_dir=run_audit_dir,
        )
        commands.append(
            {
                "label": "pbsa",
                "command": command,
                "returncode": completed.returncode,
            }
        )
        identity_after_pbsa = self._verify_executable_bundle_identity()
        nonpolar = parse_pbsa_components(pb_output.read_text(encoding="utf-8"))
        cavity = nonpolar["cavity"]
        dispersion = nonpolar["dispersion"]
        checks = {
            "before_gbnsr6": identity_before_gbnsr6,
            "after_gbnsr6": identity_after_gbnsr6,
            "before_pbsa": identity_before_pbsa,
            "after_pbsa": identity_after_pbsa,
        }
        return self._result(
            prepared, coordinate_path, cache_hit, polar, cavity, dispersion,
            {"executable_identity_checks": checks},
        ), commands

    def _result(
        self, prepared: _PreparedTopology, coordinate_path: Path, cache_hit: bool,
        polar: float, cavity: float, dispersion: float, metadata: dict,
    ) -> SolvationResult:
        total = polar + cavity + dispersion
        provenance = {
            **self.provenance,
            **metadata,
            "generated_mol2_sha256": _sha256_file(prepared.mol2),
            "prepared_topology": self._prepared_topology_provenance(
                prepared,
                cache_hit=cache_hit,
            ),
            "coordinate_input": {
                "format": "amber-inpcrd",
                "sha256": _sha256_file(coordinate_path),
            },
            "reported_formula": "EGB + ECAVITY + EDISPER",
        }
        return SolvationResult(
            energy_hartree=total / KCAL_PER_MOL_PER_HARTREE,
            components_hartree={
                "polar": polar / KCAL_PER_MOL_PER_HARTREE,
                "nonpolar": (cavity + dispersion) / KCAL_PER_MOL_PER_HARTREE,
                "cavity": cavity / KCAL_PER_MOL_PER_HARTREE,
                "dispersion": dispersion / KCAL_PER_MOL_PER_HARTREE,
            },
            provenance=provenance,
        )

    @staticmethod
    def _copy_run_logs(work: Path, audit_dir: Path | None) -> None:
        """Copy the logs ``_run`` copies when it is given the audit directory."""
        if audit_dir is None:
            return
        audit_dir.mkdir(parents=True, exist_ok=True)
        for label in ("gbnsr6", "pbsa"):
            for suffix in (".stdout.log", ".stderr.log", ".command.json"):
                source = work / f"{label}{suffix}"
                if source.is_file():
                    shutil.copy2(source, audit_dir / source.name)

    def evaluate_coordinate_batch(
        self, positions_angstrom, *, audit_contexts=None, max_workers=None
    ) -> list[SolvationResult]:
        """Score conformers/poses with one prepared topology, several at a time.

        Up to ``max_workers`` (default ``DEFAULT_CHAGB_BATCH_WORKERS``) members
        run concurrently; GBNSR6 stays serialized and PBSA overlaps with it.
        Audit records are written in member order, so a shared audit directory
        ends exactly as after a serial loop. The first failing member (lowest
        index) raises. The caller stops submitting work on observing failure.
        Already submitted members can finish, but later audits are not
        published. ``max_workers=1`` is the serial loop.
        """
        positions = np.asarray(positions_angstrom, dtype=np.float64)
        if (
            positions.ndim != 3
            or positions.shape[0] == 0
            or positions.shape[1:] != (len(self.symbols), 3)
            or not np.isfinite(positions).all()
        ):
            raise ValueError(
                "CHA-GB coordinate batches require a non-empty finite "
                "(B, N, 3) array matching the prepared molecule."
            )
        if audit_contexts is None:
            audit_contexts = [None] * len(positions)
        else:
            audit_contexts = list(audit_contexts)
            if len(audit_contexts) != len(positions):
                raise ValueError(
                    "CHA-GB coordinate batch requires one audit context per geometry."
                )
        if max_workers is None:
            max_workers = DEFAULT_CHAGB_BATCH_WORKERS
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("CHA-GB batch max_workers must be a positive integer.")
        workers = min(max_workers, len(positions))
        if workers == 1:
            return [
                self.evaluate_coordinates(item, audit_context=context)
                for item, context in zip(positions, audit_contexts)
            ]

        audit_dirs = [audit_path(context, self.audit_dir) for context in audit_contexts]
        prepared, first_cache_hit = self._prepare_topology(audit_dir=audit_dirs[0])
        # Workers write only to their own directory. The caller publishes
        # the completed prefix in order and keeps at most one window in flight.
        pending = deque()
        results = []
        failed = threading.Event()

        def score(index, work):
            try:
                return self._evaluate_in_work_directory(
                    positions[index], work, prepared,
                    first_cache_hit if index == 0 else True, run_audit_dir=None,
                )
            except BaseException:
                failed.set()
                raise

        def publish_next():
            index, temporary, future = pending.popleft()
            with temporary as directory:
                work = Path(directory)
                audit = audit_dirs[index]
                try:
                    result, commands = future.result()
                except BaseException as failure:
                    try:
                        self._copy_run_logs(work, audit)
                    except OSError as log_error:
                        raise failure from log_error
                    raise
                self._copy_run_logs(work, audit)
                self._write_audit(
                    prepared=prepared, work=work, commands=commands,
                    result=result, audit_dir=audit,
                )
                results.append(result)

        try:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="maple-chagb") as pool:
                for index in range(len(positions)):
                    if len(pending) == workers:
                        publish_next()
                    if failed.is_set():
                        break
                    try:
                        temporary = tempfile.TemporaryDirectory(prefix="maple-chagb-coordinate-")
                    except OSError:
                        # An earlier evaluation failure must take precedence.
                        while pending:
                            publish_next()
                        raise
                    try:
                        future = pool.submit(score, index, Path(temporary.name))
                    except BaseException:
                        temporary.cleanup()
                        raise
                    pending.append((index, temporary, future))
                while pending:
                    publish_next()
        finally:
            # The executor has joined all writers, including members after a failure.
            for _, temporary, _ in pending:
                temporary.cleanup()
        return results

    def evaluate_batch(self, atoms_list, need_forces: bool = False) -> list[SolvationResult]:
        """Energy-only batch over geometries of the prepared molecule."""
        if need_forces:
            raise NotImplementedError(
                "AmberTools CHA-GB/cavity-dispersion is SP-energy-only; "
                "no energy-consistent solvent forces are available."
            )
        atoms_list = list(atoms_list)
        for atoms in atoms_list:
            if list(atoms.get_chemical_symbols()) != self.symbols:
                raise ValueError("CHA-GB atom count/order changed after provider setup.")
        return self.evaluate_coordinate_batch(
            np.stack([atoms.get_positions() for atoms in atoms_list])
        )

    def evaluate(
        self,
        atoms,
        need_forces: bool = False,
        calculator=None,
        audit_context=None,
    ) -> SolvationResult:
        if need_forces:
            raise NotImplementedError(
                "AmberTools CHA-GB/cavity-dispersion is SP-energy-only; "
                "no energy-consistent solvent forces are available."
            )
        if list(atoms.get_chemical_symbols()) != self.symbols:
            raise ValueError("CHA-GB atom count/order changed after provider setup.")
        return self.evaluate_coordinates(
            atoms.get_positions(), audit_context=audit_context
        )
