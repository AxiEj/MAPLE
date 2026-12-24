import os
import re
from pathlib import Path
from typing import List, Union

from ase import Atoms
from ase.cell import Cell
import numpy as np
import torch

from .command_control import CommandControl
from .filereader import PDBReader, PostReader, XYZReader, XYZTrajReader
from .header.header import print_banner
from maple.function.device import canonical_device_name, checked_cuda_name
from maple.function.dispatcher.md.logger import _backup_file
from maple.function.timer import timer
from maple.function.utility import Molecules

_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_ATOM_LINE_RE = re.compile(rf"^\s*([A-Za-z][a-z]?)\s+({_NUM})\s+({_NUM})\s+({_NUM})(?:\s+{_NUM}){{0,3}}\s*$")
_CHARGE_MULT_RE = re.compile(r"^\s*([+-]?\d+)\s+(\d+)\s*$")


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

            def is_scan_post(s: str) -> bool:
                tok = s.split()
                if not tok or tok[0].upper() != "S" or len(tok) not in (5, 6, 7):
                    return False
                try:
                    for idx, t in enumerate(tok[1:], 1):
                        (float if idx == len(tok) - 2 else int)(t)
                except ValueError:
                    return False
                return True

            def is_coord_like(s: str) -> bool:
                up = s.upper()
                return (s in ("", "&") or up.startswith(("XYZ ", "XYZTRAJ "))
                        or (bool(s.split(maxsplit=1)) and s.split(maxsplit=1)[0].upper() == "PDB")
                        or _CHARGE_MULT_RE.match(s) is not None or _ATOM_LINE_RE.match(s) is not None)

            settings, molecules, post_processing = [], [], []
            i, n = 0, len(raw_lines)
            while i < n:
                line = raw_lines[i].rstrip("\n")
                if not line.strip():
                    i += 1; continue
                if line.lstrip().startswith("#"):
                    settings.append(line); i += 1; continue
                break
            while i < n and not raw_lines[i].strip():
                i += 1
            is_scan_in = any(ln.lstrip().lower().startswith("#scan") for ln in settings)
            seen_mol = after_blank = False
            while i < n:
                line = raw_lines[i].rstrip("\n")
                s = line.strip()
                if not s:
                    molecules.append(line)
                    if seen_mol:
                        after_blank = True
                    i += 1; continue
                if (is_scan_in and seen_mol and is_scan_post(s)
                        and (after_blank or not (_ATOM_LINE_RE.match(s) and len(s.split()) in (4, 7)))):
                    break
                if is_coord_like(s):
                    molecules.append(s); seen_mol = True; after_blank = False; i += 1; continue
                break
            while i < n:
                s = raw_lines[i].rstrip("\n").strip()
                if s:
                    post_processing.append(s)
                i += 1

            if not self.input:
                raise ValueError("Unrecognized input file.")
            if not self.output:
                raise ValueError("Unrecognized output file.")
            if not settings:
                raise ValueError("Cannot find the settings block.")
            if not molecules:
                raise ValueError("Cannot find the coordinate block.")
        except (AssertionError, TypeError, ValueError) as e:
            self.log_error(str(e)); raise

        with timer("Settings Parsing"):
            self.settings_command(settings)
        with timer("Coordinate Section Parsing"):
            atoms_or_list = self.element_and_coordinates(molecules)
        with timer("Post-Processing Expansion"):
            if post_processing:
                expanded = self.expand_post_processing(post_processing)
                if isinstance(atoms_or_list, list):
                    out = []
                    for idx, at in enumerate(atoms_or_list, start=1):
                        self.log_info([f"\nApplying post-processing to group {idx}...\n"])
                        out.append(self.post_processing_command(expanded, at))
                    atoms_or_list = out
                else:
                    atoms_or_list = self.post_processing_command(expanded, atoms_or_list)

        if isinstance(atoms_or_list, list):
            offset, groups = 0, []
            for sz in self._input_group_sizes:
                groups.append(atoms_or_list[offset:offset + sz]); offset += sz
            return Molecules(atoms_or_list, input_groups=groups)
        return atoms_or_list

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
                fp = parts[1]
                info.extend([f"\nLoading post-processing commands from: {fp}\n", "-" * 70 + "\n"])
                try:
                    cmds = PostReader(fp)
                    expanded.extend(cmds)
                    info.append(f"Loaded {len(cmds)} commands from {os.path.basename(fp)}\n")
                except Exception as e:
                    raise ValueError(f"Failed to read POST file '{fp}': {e}")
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
            f.writelines(f"{info}" for info in info_message)

    def settings_command(self, settings: list):
        try:
            cc = CommandControl.from_settings(settings, output_path=self.output)
            self.command_control = cc
            params = cc.as_dict()
            mv, mo = params.get("model"), dict(params.get("model_options", {}))
            if isinstance(mv, dict):
                self.model = mv.get("name", "").lower()
                mo.update({k: v for k, v in mv.items() if k != "name"})
            else:
                self.model = mv.lower() if mv else None
            self.model_options = self.model_params = mo

            dev_str = canonical_device_name(params.get("device", "cpu"), gpuid=params.get("gpuid"))
            if dev_str.startswith("cuda:"):
                if torch.cuda.is_available():
                    self.device = torch.device(checked_cuda_name(dev_str))
                else:
                    self.log_info(["\nWARNING: CUDA is not available. Falling back to CPU.\n"])
                    self.device = torch.device("cpu")
            elif dev_str == "mps":
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self.device = torch.device("mps")
                else:
                    self.log_info(["\nWARNING: MPS is not available. Falling back to CPU.\n"])
                    self.device = torch.device("cpu")
            else:
                try:
                    self.device = torch.device(dev_str)
                except Exception:
                    self.log_info(["\nWARNING: Unrecognized device. Falling back to CPU.\n"])
                    self.device = torch.device("cpu")

            self.d4 = params.get("d4", False)
            self.jobtype = params.get("task")
            self.pbc = params.get("pbc", None)
            self.log_info([cc.summary()])
        except ValueError as e:
            self.log_error(str(e)); raise

    def _apply_pbc(self, atoms: Atoms) -> None:
        if self.pbc is not None:
            atoms.set_pbc([True, True, True])
            atoms.set_cell(Cell.fromcellpar(self.pbc))

    @staticmethod
    def _fmt_coords(info: list, atoms: Atoms) -> None:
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
            self._input_group_sizes: List[int] = []
            group_counter = 0
            input_dir = os.path.dirname(self.input)

            for block in blocks:
                tokens = [b.strip() for b in block if b.strip()]
                if not tokens:
                    continue
                all_xyz = all(t.upper().startswith(("XYZ ", "XYZTRAJ ")) for t in tokens)
                any_xyz = any(t.upper().startswith(("XYZ ", "XYZTRAJ ")) for t in tokens)
                all_pdb = all(t.upper().startswith("PDB ") for t in tokens)
                any_pdb = any(t.upper().startswith("PDB ") for t in tokens)

                if self.jobtype == "parmfit" and all_pdb:
                    if len(blocks) != 1 or len(tokens) != 1:
                        raise ValueError("parmfit requires exactly one PDB file reference block: PDB <path>.")
                    parts = tokens[0].split(maxsplit=1)
                    if len(parts) != 2:
                        raise ValueError(f"Invalid PDB reference line: '{tokens[0]}'")
                    resolved = PDBReader.resolve_path(parts[1], base_dir=input_dir)
                    self.command_control.params["pdb"] = resolved
                    atoms_list.append(Atoms("H", positions=np.zeros((1, 3), dtype=np.float64)))
                    self._input_group_sizes.append(1); group_counter += 1
                    info.extend([f"\nGroup {group_counter} (PDB File)\n", f"Resolved PDB: {resolved}\n",
                                 "PDB coordinates are parsed by the parmfit route at runtime.\n", "-" * 20 + "\n"])
                    continue

                if all_pdb:
                    for pl in tokens:
                        parts = pl.split(maxsplit=1)
                        if len(parts) != 2:
                            raise ValueError(f"Invalid PDB reference line: '{pl}'")
                        fp = parts[1]
                        obj = PDBReader(fp, base_dir=input_dir)
                        frames = obj.multiatoms if isinstance(obj, Molecules) else [obj]
                        for fa in frames:
                            self._apply_pbc(fa)
                        atoms_list.extend(frames)
                        self._input_group_sizes.append(len(frames)); group_counter += len(frames)
                        info.append(f"\nLoaded {len(frames)} frames from PDB: {fp}\n" if isinstance(obj, Molecules)
                                    else f"\nGroup {group_counter} (from PDB: {fp})\n")
                        if self.pbc is not None:
                            info.append(f"PBC applied to PDB coordinates: cell = [{self.pbc[0]:.3f}, {self.pbc[1]:.3f}, {self.pbc[2]:.3f}] Angstrom\n")
                        info.append("-" * 20 + "\n")
                        for fi, fa in enumerate(frames, start=1):
                            if len(frames) > 1:
                                info.append(f"Frame {fi}\n")
                            self._fmt_coords(info, fa)
                    continue

                if any_pdb:
                    raise ValueError("Mixed PDB file references and other coordinate inputs in the same group. Please separate them with a blank line or '&'.")

                if all_xyz:
                    for xl in tokens:
                        parts = xl.split(maxsplit=1)
                        if len(parts) != 2:
                            raise ValueError(f"Invalid XYZ reference line: '{xl}'")
                        kw, fp = parts[0].upper(), parts[1]
                        if kw == "XYZTRAJ":
                            mobj = XYZTrajReader(fp, base_dir=input_dir)
                            for ta in mobj.multiatoms:
                                self._apply_pbc(ta)
                            atoms_list.extend(mobj.multiatoms)
                            self._input_group_sizes.append(len(mobj.multiatoms)); group_counter += len(mobj.multiatoms)
                            info.append(f"\nLoaded {len(mobj.multiatoms)} frames from trajectory: {fp}\n")
                            if self.pbc is not None:
                                info.append(f"PBC applied to trajectory: cell = [{self.pbc[0]:.3f}, {self.pbc[1]:.3f}, {self.pbc[2]:.3f}] Angstrom\n")
                            info.append("-" * 20 + "\n")
                        elif kw == "XYZ":
                            res = XYZReader(fp, base_dir=input_dir)
                            xa_list = res if isinstance(res, list) else [res]
                            self._input_group_sizes.append(len(xa_list))
                            for at in xa_list:
                                self._apply_pbc(at); atoms_list.append(at); group_counter += 1
                                info.extend([f"\nGroup {group_counter} (from file: {fp})\n", "-" * 20 + "\n"])
                                self._fmt_coords(info, at)
                    continue

                if any_xyz:
                    raise ValueError("Mixed inline coordinates and 'XYZ <path>' in the same group. Please separate them with a blank line or '&'.")

                charge = mult = None
                if tokens:
                    cm = _CHARGE_MULT_RE.match(tokens[0])
                    if cm:
                        charge, mult = int(cm.group(1)), int(cm.group(2))
                        tokens = tokens[1:]
                        if mult < 1:
                            raise ValueError(f"Invalid multiplicity: {mult}. Must be >= 1")

                elements, coords, vel_warn = [], [], False
                for line in tokens:
                    m = _ATOM_LINE_RE.match(line)
                    if not m:
                        raise ValueError(f"Invalid element or coordinate line: '{line}'")
                    parts = line.split()
                    if len(parts) not in (4, 7):
                        raise ValueError(f"Inline atomic lines must be either 'Elem x y z' or 'Elem x y z vx vy vz'. Offending line: '{line}'")
                    if len(parts) == 7:
                        vel_warn = True
                    elements.append(m.group(1))
                    coords.append((float(m.group(2)), float(m.group(3)), float(m.group(4))))

                atoms = Atoms(symbols=elements, positions=np.array(coords, dtype=np.float64))
                if charge is not None:
                    atoms.info["charge"] = charge
                if mult is not None:
                    atoms.info["mult"], atoms.info["spin"] = mult, (mult - 1) / 2
                self._apply_pbc(atoms)
                atoms_list.append(atoms); self._input_group_sizes.append(1); group_counter += 1
                info.append(f"\nGroup {group_counter} (inline)\n")
                if charge is not None and mult is not None:
                    info.append(f"Charge: {charge}, Multiplicity: {mult}\n")
                if vel_warn:
                    info.extend([
                        "WARNING: Detected inline/XYZ velocity columns (Elem x y z vx vy vz). These velocities are ignored and will not be used as formal runtime state input.\n",
                        "WARNING: MD will regenerate velocities at runtime. To restore velocities/state, use RST via load_state/restart + rst_file.\n",
                    ])
                info.append("-" * 20 + "\n")
                self._fmt_coords(info, atoms)

            self.log_info(info)
            return atoms_list[0] if len(atoms_list) == 1 else atoms_list
        except (ValueError, TypeError) as e:
            self.log_info(info); self.log_error(str(e)); raise

    def post_processing_command(self, post_processing: list, atoms: Union[Atoms, List[Atoms]]) -> Union[Atoms, List[Atoms]]:
        if isinstance(atoms, list):
            out = []
            for idx, at in enumerate(atoms, start=1):
                self.log_info([f"\nProcessing post-processing commands for group {idx}...\n"])
                out.append(self.post_processing_command(post_processing, at))
            return out

        from ase.constraints import FixAtoms, FixInternals
        counts = {"fixed_atoms": 0, "fixed_bonds": 0, "fixed_angles": 0, "fixed_dihedrals": 0, "scans": 0}
        info, constraints = [], []
        try:
            for line in post_processing:
                tok = line.strip().split()
                if not tok:
                    continue
                cmd = tok[0].upper()
                if cmd not in ("C", "B", "A", "D", "S"):
                    raise ValueError(f"Invalid post-processing command: {line.strip()}")
                if cmd in ("C", "B", "A", "D"):
                    arity = {"C": 1, "B": 2, "A": 3, "D": 4}[cmd]
                    if len(tok) != arity + 1:
                        unit = "index" if arity == 1 else "indices"
                        raise ValueError(f"{cmd} command requires {arity} {unit}: {line.strip()}")
                    idxs = [int(x) for x in tok[1:]]
                    for idx in idxs:
                        if idx < 1 or idx > len(atoms):
                            msg = (f"Atom index out of range for B command: {line.strip()}" if cmd == "B"
                                   else f"Atom index {idx} out of range for {cmd} command.")
                            raise ValueError(msg)
                    z = [i - 1 for i in idxs]
                    if cmd == "C":
                        constraints.append(FixAtoms(indices=z)); counts["fixed_atoms"] += 1
                    elif cmd == "B":
                        constraints.append(FixInternals(bonds=[[atoms.get_distance(*z), z]])); counts["fixed_bonds"] += 1
                    elif cmd == "A":
                        constraints.append(FixInternals(angles_deg=[[atoms.get_angle(*z), z]])); counts["fixed_angles"] += 1
                    else:
                        constraints.append(FixInternals(dihedrals_deg=[[atoms.get_dihedral(*z), z]])); counts["fixed_dihedrals"] += 1
                else:
                    if self.jobtype != "scan":
                        raise ValueError("Scan command is only available for jobtype='scan'.")
                    try:
                        p = [int(x) if i != len(tok) - 2 else float(x) for i, x in enumerate(tok[1:], 1)]
                    except ValueError:
                        raise ValueError(f"Invalid numeric parameter in scan command: {line.strip()}")
                    if any(v <= 0 for v in p[:-2]):
                        raise ValueError(f"Atom indices must be positive in scan command: {line.strip()}")
                    if not hasattr(self, "scan_constraints"):
                        self.scan_constraints = []
                    self.scan_constraints.append(p); counts["scans"] += 1

            info.extend(["\n" + "=" * 70 + "\n", "Constraints and Restraints Summary".center(70) + "\n", "=" * 70 + "\n"])
            for k, lbl in (("fixed_atoms", "Fixed atoms:     "), ("fixed_bonds", "Fixed bonds:     "),
                           ("fixed_angles", "Fixed angles:    "), ("fixed_dihedrals", "Fixed dihedrals: "),
                           ("scans", "Scan coordinates:")):
                if counts[k] > 0:
                    info.append(f"{lbl} {counts[k]}\n")
            if sum(counts.values()) == 0:
                info.append("No constraints applied.\n")
            info.append("=" * 70 + "\n")
            if constraints:
                atoms.set_constraint(constraints)
            self.log_info(info)
            return atoms
        except ValueError as e:
            self.log_info(info); self.log_error(str(e)); raise
        except Exception as e:
            self.log_error(f"Unexpected error during post-processing: {str(e)}"); raise
