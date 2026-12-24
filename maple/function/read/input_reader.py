"""MAPLE input file parser: settings (#), molecular coordinates/references, and post-processing."""
import hashlib
import os
import re
from pathlib import Path
from typing import Any, List, Union
import numpy as np
import torch
from ase import Atoms

from maple.function.device import resolve_torch_device
from maple.function.dispatcher.md.logger import _backup_file
from maple.function.timer import timer
from maple.function.utility import Molecules
from .command_control import CommandControl
from .filereader import MOL2Reader, PostReader, XYZReader, XYZTrajReader
from .header.header import print_banner

_ATOM_LINE_RE = re.compile(
    r"^\s*([A-Za-z][a-z]?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:\s+[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?){0,3}\s*$"
)
_CHARGE_MULT_RE = re.compile(r"^\s*([+-]?\d+)\s+(\d+)\s*$")


def _is_file_ref(s: str) -> bool:
    u = s.upper()
    return u.startswith(("XYZ ", "XYZTRAJ ", "MOL2 "))


def _read_single_implicit_xyz(file_path: str, *, charge, mult, base_dir: str) -> Atoms:
    """Strict single-frame non-periodic XYZ reader for implicit-solvation Cartesian preparation."""
    from .filereader.xyz_reader import _case_insensitive_lookup

    path = Path(file_path).expanduser()
    if not path.is_absolute():
        path = Path(base_dir) / path
    path = Path(_case_insensitive_lookup(str(path))).resolve()
    source = path.read_bytes()
    lines = source.decode("utf-8").splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    try:
        count = int(lines[0].strip())
    except (ValueError, IndexError) as exc:
        raise ValueError("Implicit preparation requires a single standard XYZ frame with an atom count.") from exc
    rows = [line.split() for line in lines[2:] if line.strip()]
    if count <= 0 or len(lines) < 2 or len(rows) != count:
        raise ValueError("Implicit preparation requires a single XYZ frame with an exact atom count.")
    if any(len(row) != 4 for row in rows):
        raise ValueError("Implicit XYZ requires exactly four columns per atom in a single frame.")
    try:
        expected = Atoms([row[0] for row in rows], positions=[[float(x) for x in row[1:]] for row in rows])
    except (KeyError, ValueError) as exc:
        raise ValueError("Invalid element or coordinate in the single implicit XYZ frame.") from exc

    atoms = XYZReader(str(path), charge=charge, mult=mult)
    pbc = re.search(r"\bpbc\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\n]*))", lines[1], re.IGNORECASE)
    pbc_tokens = next((g for g in pbc.groups() if g is not None), "").split() if pbc else []
    periodic_comment = bool(pbc) and (len(pbc_tokens) != 3 or any(t.upper() not in {"F", "FALSE", "0"} for t in pbc_tokens))
    if np.any(atoms.pbc) or periodic_comment:
        raise ValueError("Implicit Cartesian input is non-periodic; remove periodic XYZ metadata.")
    if (
        not np.isfinite(expected.positions).all()
        or not np.array_equal(atoms.numbers, expected.numbers)
        or not np.array_equal(atoms.positions, expected.positions)
    ):
        raise ValueError("The single implicit XYZ frame must preserve all source atoms and finite coordinates.")
    atoms.info["_maple_cartesian_source"] = {
        "kind": "XYZ", "path": str(path), "sha256": hashlib.sha256(source).hexdigest(),
    }
    return atoms


class InputReader:
    def __init__(self):
        self.input: str = None
        self.output: str = None
        self.error: bool = False
        self.device: torch.device = None
        self.model: int = None
        self.jobtype: int = None
        self.d4: bool = False
        self.scan = False

    def __call__(self, input_file_name: str, output_file_name: str = None) -> Union[Atoms, Molecules]:
        try:
            if not isinstance(input_file_name, str):
                raise TypeError("The input_file_name should be a string.")
            self.input = os.path.abspath(input_file_name)
            if output_file_name is not None:
                if not isinstance(output_file_name, str):
                    raise TypeError("The output_file_name should be a string.")
                self.output = os.path.abspath(output_file_name)
            else:
                self.output = os.path.abspath(os.path.splitext(self.input)[0] + ".out")

            _backup_file(Path(self.output))
            print_banner(self.output)

            with open(self.input, "r") as f:
                raw_lines = f.readlines()

            def is_scan_postproc(s: str) -> bool:
                toks = s.split()
                if not toks or toks[0].upper() != "S" or len(toks) not in (5, 6, 7):
                    return False
                try:
                    for idx, tok in enumerate(toks[1:], 1):
                        (float if idx == len(toks) - 2 else int)(tok)
                except ValueError:
                    return False
                return True

            settings, i, n = [], 0, len(raw_lines)
            while i < n:
                line = raw_lines[i].rstrip("\n")
                if not line.strip():
                    i += 1; continue
                if line.lstrip().startswith("#"):
                    settings.append(line); i += 1; continue
                break
            while i < n and not raw_lines[i].strip():
                i += 1

            is_scan_input = any(ln.lstrip().lower().startswith("#scan") for ln in settings)
            molecules, seen_mol, after_blank = [], False, False
            while i < n:
                line = raw_lines[i].rstrip("\n")
                s = line.strip()
                if not s:
                    molecules.append(line)
                    if seen_mol:
                        after_blank = True
                    i += 1; continue
                valid_inline = _ATOM_LINE_RE.match(s) is not None and len(s.split()) in (4, 7)
                if is_scan_input and seen_mol and is_scan_postproc(s) and (after_blank or not valid_inline):
                    break
                if s == "&" or _is_file_ref(s) or _CHARGE_MULT_RE.match(s) or _ATOM_LINE_RE.match(s):
                    molecules.append(s)
                    seen_mol, after_blank = True, False
                    i += 1; continue
                break

            post_processing = [raw_lines[k].strip() for k in range(i, n) if raw_lines[k].strip()]
            if not settings:
                raise ValueError("Cannot find the settings block.")
            if not molecules:
                raise ValueError("Cannot find the coordinate block.")
        except (AssertionError, TypeError, ValueError) as e:
            self.log_error(str(e))
            raise

        with timer("Settings Parsing"):
            self.settings_command(settings)
        with timer("Coordinate Section Parsing"):
            atoms_or_list = self.element_and_coordinates(molecules)

        implicit_opts = self.command_control.params.get("solv", {})
        if isinstance(implicit_opts, dict) and implicit_opts.get("implicit") is not None:
            if isinstance(atoms_or_list, list):
                raise ValueError("Implicit solvation currently accepts exactly one molecule.")
            charge_opts = self.command_control.params.get("charge", {})
            if "mol2" not in atoms_or_list.info and charge_opts.get("source") == "native":
                raise ValueError("#charge(source=native) requires a GAFF-typed MOL2 input.")
            if "mol2" not in atoms_or_list.info and charge_opts.get("source") == "mol2":
                raise ValueError("#charge(source=mol2) requires a MOL2 coordinate source with explicit charges; it is never replaced by inferred charges.")
            if "charge" not in atoms_or_list.info or "mult" not in atoms_or_list.info:
                raise ValueError("Implicit solvation requires an explicit '0 1' charge/multiplicity line immediately before the coordinate source.")
            if atoms_or_list.info["charge"] != 0 or atoms_or_list.info["mult"] != 1:
                raise ValueError("The first implicit-solvation domain is neutral closed-shell molecules with charge/multiplicity '0 1'.")
            if np.any(atoms_or_list.pbc):
                raise ValueError("Implicit-solvent input is non-periodic; remove #pbc or periodic XYZ metadata.")
            if "mol2" not in atoms_or_list.info:
                if charge_opts.get("geometry", "keep") != "keep":
                    raise ValueError("Cartesian implicit-solvent preparation requires geometry=keep.")
                atoms_or_list.info.setdefault("_maple_cartesian_source", {
                    "kind": "inline", "path": self.input,
                    "sha256": hashlib.sha256(Path(self.input).read_bytes()).hexdigest(),
                })
            if implicit_opts.get("inner") == "prebuilt" and atoms_or_list.info.get("mol2", {}).get("component_count", 1) < 2:
                raise ValueError("inner=prebuilt requires a MOL2 cluster with at least two connected components.")
            atoms_or_list.info["_maple_charge_options"] = dict(charge_opts)
            atoms_or_list.info["_maple_solvation_options"] = dict(implicit_opts)
            atoms_or_list.info["_maple_output"] = self.output

        with timer("Post-Processing Expansion"):
            if post_processing:
                expanded = self.expand_post_processing(post_processing)
                if isinstance(atoms_or_list, list):
                    atoms_or_list = [
                        (self.log_info([f"\nApplying post-processing to group {idx}...\n"]) or self.post_processing_command(expanded, at))
                        for idx, at in enumerate(atoms_or_list, start=1)
                    ]
                else:
                    atoms_or_list = self.post_processing_command(expanded, atoms_or_list)

        return Molecules(atoms_or_list) if isinstance(atoms_or_list, list) else atoms_or_list

    def expand_post_processing(self, post_processing: List[str]) -> List[str]:
        expanded, info = [], []
        for line in post_processing:
            s = line.strip()
            if not s:
                continue
            if s.upper().startswith("POST "):
                parts = s.split(maxsplit=1)
                if len(parts) != 2:
                    raise ValueError(f"Invalid POST reference line: '{line}'")
                file_path = parts[1]
                info += [f"\nLoading post-processing commands from: {file_path}\n", "-" * 70 + "\n"]
                try:
                    cmds = PostReader(file_path)
                    expanded.extend(cmds)
                    info.append(f"Loaded {len(cmds)} commands from {os.path.basename(file_path)}\n")
                except Exception as e:
                    raise ValueError(f"Failed to read POST file '{file_path}': {e}")
            else:
                expanded.append(s)
        if info:
            self.log_info(info)
        return expanded

    def log_error(self, error_message: str) -> None:
        if not self.output:
            return
        line = f"ERROR: {error_message}\n"
        try:
            if os.path.exists(self.output):
                with open(self.output, "r", encoding="utf-8", errors="replace") as f:
                    if line in f.read():
                        return
            with open(self.output, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            return

    def log_info(self, info_message: list) -> None:
        with open(self.output, "a") as f:
            for info in info_message:
                f.write(f"{info}")

    @staticmethod
    def _resolve_device(device_name: Any) -> torch.device:
        return resolve_torch_device(device_name)

    def settings_command(self, settings: list):
        try:
            cc = CommandControl.from_settings(settings, output_path=self.output)
            self.command_control = cc
            params = cc.as_dict()
            model_val = params.get("model")
            model_options = dict(params.get("model_options", {}))
            if isinstance(model_val, dict):
                self.model = model_val.get("name", "").lower()
                model_options.update({k: v for k, v in model_val.items() if k != "name"})
            else:
                self.model = model_val.lower() if model_val else None
            self.model_options = self.model_params = model_options
            self.device = self._resolve_device(params.get("device"))
            self.d4 = params.get("d4", False)
            self.jobtype = params.get("task")
            self.pbc = params.get("pbc", None)
            self.log_info([cc.summary()])
        except ValueError as e:
            self.log_error(str(e))
            raise

    def _apply_pbc(self, atoms: Atoms) -> None:
        if self.pbc is not None:
            from ase.cell import Cell
            atoms.set_pbc([True, True, True])
            atoms.set_cell(Cell.fromcellpar(self.pbc))

    @staticmethod
    def _append_coords_log(info: list, atoms: Atoms) -> None:
        info.append("-" * 20 + "\n")
        for i, (e, (x, y, z)) in enumerate(zip(atoms.get_chemical_symbols(), atoms.get_positions()), start=1):
            info.append(f"{i:<4} {e:<2} {x:>20.6f} {y:>20.6f} {z:>20.6f}\n")

    def element_and_coordinates(self, molecules: List[str]) -> Union[Atoms, List[Atoms]]:
        info = [f'\n{"Coordinates".center(70)}\n', "*" * 70 + "\n"]
        blocks: List[List[str]] = []
        cur: List[str] = []
        try:
            for raw in molecules:
                s = raw.strip()
                if s in ("", "&"):
                    if cur:
                        blocks.append(cur); cur = []
                else:
                    cur.append(s)
            if cur:
                blocks.append(cur)
            if not blocks:
                raise ValueError("No coordinate groups found in the input.")

            atoms_list: List[Atoms] = []
            group_counter = 0
            input_dir = os.path.dirname(self.input)
            solv_opts = self.command_control.params.get("solv", {})
            charge_opts = self.command_control.params.get("charge", {})
            implicit = isinstance(solv_opts, dict) and solv_opts.get("implicit") is not None

            for block in blocks:
                tokens = [b.strip() for b in block if b.strip()]
                if not tokens:
                    continue
                block_charge = block_mult = None
                m_cm = _CHARGE_MULT_RE.match(tokens[0])
                if m_cm:
                    block_charge, block_mult = int(m_cm.group(1)), int(m_cm.group(2))
                    if block_mult < 1:
                        raise ValueError(f"Invalid multiplicity: {block_mult}. Must be >= 1")
                    tokens = tokens[1:]
                if not tokens:
                    raise ValueError("A charge/multiplicity line must be followed by coordinates or a file reference.")

                all_ref = all(_is_file_ref(t) for t in tokens)
                any_ref = any(_is_file_ref(t) for t in tokens)
                if any_ref and not all_ref:
                    raise ValueError(
                        "Mixed inline coordinates and an external structure reference in the same group. "
                        "Please separate them with a blank line or '&'."
                    )

                if all_ref:
                    for ref_line in tokens:
                        parts = ref_line.split(maxsplit=1)
                        if len(parts) != 2:
                            raise ValueError(f"Invalid XYZ reference line: '{ref_line}'")
                        kw, file_path = parts[0].upper(), parts[1]
                        if implicit and (block_charge is None or block_mult is None):
                            raise ValueError("Implicit solvation requires an explicit '0 1' line before the coordinate reference.")
                        if kw == "XYZTRAJ":
                            if implicit:
                                raise ValueError("Implicit preparation accepts a single XYZ frame, not XYZTRAJ.")
                            mol_obj = XYZTrajReader(file_path, charge=block_charge, mult=block_mult, base_dir=input_dir)
                            for tr_at in mol_obj.multiatoms:
                                self._apply_pbc(tr_at)
                            atoms_list.extend(mol_obj.multiatoms)
                            group_counter += len(mol_obj.multiatoms)
                            info.append(f"\nLoaded {len(mol_obj.multiatoms)} frames from trajectory: {file_path}\n")
                            if self.pbc is not None:
                                info.append(f"PBC applied to trajectory: cell = [{self.pbc[0]:.3f}, {self.pbc[1]:.3f}, {self.pbc[2]:.3f}] Angstrom\n")
                            info.append("-" * 20 + "\n")
                        elif kw == "XYZ":
                            reader = _read_single_implicit_xyz if implicit else XYZReader
                            atoms = reader(file_path, charge=block_charge, mult=block_mult, base_dir=input_dir)
                            self._apply_pbc(atoms)
                            atoms_list.append(atoms)
                            group_counter += 1
                            info.append(f"\nGroup {group_counter} (from file: {file_path})\n")
                            self._append_coords_log(info, atoms)
                        elif kw == "MOL2":
                            atoms = MOL2Reader(
                                file_path, charge=block_charge, mult=block_mult, base_dir=input_dir,
                                validate_charge=(charge_opts.get("source") == "mol2"),
                                allow_disconnected=(isinstance(solv_opts, dict) and solv_opts.get("inner") == "prebuilt"),
                            )
                            if self.pbc is not None:
                                raise ValueError("MOL2 implicit-solvent input is non-periodic; remove #pbc.")
                            atoms_list.append(atoms)
                            group_counter += 1
                            info.append(f"\nGroup {group_counter} (MOL2: {file_path})\n")
                            if block_charge is not None:
                                info.append(f"Charge: {block_charge}, Multiplicity: {block_mult}\n")
                            self._append_coords_log(info, atoms)
                    continue

                elements, coords = [], []
                inline_vel = False
                for line in tokens:
                    m = _ATOM_LINE_RE.match(line)
                    if not m:
                        raise ValueError(f"Invalid element or coordinate line: '{line}'")
                    parts = line.split()
                    if len(parts) not in (4, 7):
                        raise ValueError(
                            "Inline atomic lines must be either 'Elem x y z' or 'Elem x y z vx vy vz'. "
                            f"Offending line: '{line}'"
                        )
                    inline_vel = inline_vel or (len(parts) == 7)
                    elements.append(m.group(1))
                    coords.append((float(m.group(2)), float(m.group(3)), float(m.group(4))))

                atoms = Atoms(symbols=elements, positions=np.array(coords, dtype=np.float64))
                if block_charge is not None:
                    atoms.info["charge"] = block_charge
                if block_mult is not None:
                    atoms.info["mult"] = block_mult
                    atoms.info["spin"] = (block_mult - 1) / 2
                self._apply_pbc(atoms)
                atoms_list.append(atoms)
                group_counter += 1
                info.append(f"\nGroup {group_counter} (inline)\n")
                if block_charge is not None and block_mult is not None:
                    info.append(f"Charge: {block_charge}, Multiplicity: {block_mult}\n")
                if inline_vel:
                    info += [
                        "WARNING: Detected inline/XYZ velocity columns (Elem x y z vx vy vz). "
                        "These velocities are ignored and will not be used as formal runtime state input.\n",
                        "WARNING: MD will regenerate velocities at runtime. "
                        "To restore velocities/state, use RST via load_state/restart + rst_file.\n",
                    ]
                self._append_coords_log(info, atoms)

            self.log_info(info)
            return atoms_list[0] if len(atoms_list) == 1 else atoms_list
        except (ValueError, TypeError) as e:
            self.log_info(info)
            self.log_error(str(e))
            raise

    def post_processing_command(self, post_processing: list, atoms: Union[Atoms, List[Atoms]]) -> Union[Atoms, List[Atoms]]:
        if isinstance(atoms, list):
            return [
                (self.log_info([f"\nProcessing post-processing commands for group {idx}...\n"]) or self.post_processing_command(post_processing, at))
                for idx, at in enumerate(atoms, start=1)
            ]

        from ase.constraints import FixAtoms, FixInternals
        counts = {"fixed_atoms": 0, "fixed_bonds": 0, "fixed_angles": 0, "fixed_dihedrals": 0, "scans": 0}
        info, constraints = [], []
        n_atoms = len(atoms)

        def _parse_indices(tokens: list, expected: int, cmd: str, line: str) -> List[int]:
            if len(tokens) != expected + 1:
                raise ValueError(f"{cmd} command requires {expected} {'index' if expected == 1 else 'indices'}: {line.strip()}")
            idxs = [int(t) for t in tokens[1:]]
            for idx in idxs:
                if idx < 1 or idx > n_atoms:
                    raise ValueError(f"Atom index {idx} out of range for {cmd} command.")
            return [idx - 1 for idx in idxs]

        try:
            for line in post_processing:
                tokens = line.strip().split()
                if not tokens:
                    continue
                cmd = tokens[0].upper()
                if cmd == "C":
                    constraints.append(FixAtoms(indices=_parse_indices(tokens, 1, "C", line)))
                    counts["fixed_atoms"] += 1
                elif cmd == "B":
                    i1, i2 = _parse_indices(tokens, 2, "B", line)
                    constraints.append(FixInternals(bonds=[[atoms.get_distance(i1, i2), [i1, i2]]]))
                    counts["fixed_bonds"] += 1
                elif cmd == "A":
                    i1, i2, i3 = _parse_indices(tokens, 3, "A", line)
                    constraints.append(FixInternals(angles_deg=[[atoms.get_angle(i1, i2, i3), [i1, i2, i3]]]))
                    counts["fixed_angles"] += 1
                elif cmd == "D":
                    i1, i2, i3, i4 = _parse_indices(tokens, 4, "D", line)
                    constraints.append(FixInternals(dihedrals_deg=[[atoms.get_dihedral(i1, i2, i3, i4), [i1, i2, i3, i4]]]))
                    counts["fixed_dihedrals"] += 1
                elif cmd == "S":
                    if self.jobtype != "scan":
                        raise ValueError("Scan command is only available for jobtype='scan'.")
                    try:
                        params = [(float if idx == len(tokens) - 2 else int)(x) for idx, x in enumerate(tokens[1:], 1)]
                    except ValueError:
                        raise ValueError(f"Invalid numeric parameter in scan command: {line.strip()}")
                    if any(val <= 0 for val in params[:-2]):
                        raise ValueError(f"Atom indices must be positive in scan command: {line.strip()}")
                    if not hasattr(self, "scan_constraints"):
                        self.scan_constraints = []
                    self.scan_constraints.append(params)
                    counts["scans"] += 1
                else:
                    raise ValueError(f"Invalid post-processing command: {line.strip()}")

            info += ["\n" + "=" * 70 + "\n", "Constraints and Restraints Summary".center(70) + "\n", "=" * 70 + "\n"]
            for key, label in (
                ("fixed_atoms", "Fixed atoms:"), ("fixed_bonds", "Fixed bonds:"),
                ("fixed_angles", "Fixed angles:"), ("fixed_dihedrals", "Fixed dihedrals:"),
                ("scans", "Scan coordinates:"),
            ):
                if counts[key] > 0:
                    info.append(f"{label:<18}{counts[key]}\n")
            if sum(counts.values()) == 0:
                info.append("No constraints applied.\n")
            info.append("=" * 70 + "\n")
            if constraints:
                atoms.set_constraint(constraints)
            self.log_info(info)
            return atoms
        except ValueError as e:
            self.log_info(info)
            self.log_error(str(e))
            raise
        except Exception as e:
            self.log_error(f"Unexpected error during post-processing: {str(e)}")
            raise
