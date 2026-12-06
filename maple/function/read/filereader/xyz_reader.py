import os
import re
from typing import List, Optional, Tuple, Union

from ase import Atoms
from ase.io.extxyz import parse_properties
import numpy as np

_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_COORD_RE = re.compile(rf"^\s*([A-Za-z][a-z]?)\s+({_NUM})\s+({_NUM})\s+({_NUM})")
_CELL_RE = re.compile(rf"\bCell\s*=\s*" + r"\s+".join(f"({_NUM})" for _ in range(6)))


def _parse_pbc_tokens(pbc_str: str, strict: bool = True) -> Optional[List[bool]]:
    tok = pbc_str.upper().split()
    if len(tok) != 3 or (strict and any(t not in ("T", "TRUE", "1", "F", "FALSE", "0") for t in tok)):
        if strict:
            raise ValueError("PBC must contain three boolean values")
        return None
    return [t in ("T", "TRUE", "1") for t in tok]


def _parse_cell_and_pbc(comment_line: str, strict: bool = True) -> Tuple[Optional[np.ndarray], Optional[List[bool]]]:
    lat_m = re.search(r'\b[Ll]attice\s*=\s*"([^"]*)"' if strict else r'[Ll]attice\s*=\s*"([^"]+)"', comment_line)
    pbc_m = re.search(
        r'\b[Pp][Bb][Cc]\s*=\s*(?:"([^"]*)"|(\S+\s+\S+\s+\S+))' if strict
        else r'[Pp][Bb][Cc]\s*=\s*(?:"([^"]+)"|([^\s][^\r\n]*?))(?=\s{2,}\S+\s*=|\s*$)',
        comment_line,
    )
    explicit_pbc = None
    if pbc_m:
        raw = pbc_m.group(1) if pbc_m.group(1) is not None else pbc_m.group(2)
        explicit_pbc = _parse_pbc_tokens((raw or "").strip(), strict=strict)
    elif strict and re.search(r"\b[Pp][Bb][Cc]\s*=", comment_line):
        raise ValueError("Invalid PBC field")

    if lat_m:
        try:
            vals = [float(v) for v in lat_m.group(1).split()]
            if len(vals) != 9 or not np.isfinite(vals).all():
                raise ValueError("Lattice must contain nine finite values")
            return np.array(vals, dtype=np.float64).reshape(3, 3), explicit_pbc or [True, True, True]
        except (ValueError, IndexError):
            if strict:
                raise
    elif strict and re.search(r"\b[Ll]attice\s*=", comment_line):
        raise ValueError("Lattice must be a quoted list of nine values")

    cm = _CELL_RE.search(comment_line)
    if cm:
        try:
            cp = [float(cm.group(i)) for i in range(1, 7)]
            if strict and (any(x <= 0 for x in cp[:3]) or any(a <= 0 or a >= 180 for a in cp[3:])):
                raise ValueError("Cell must contain positive lengths and angles between 0 and 180 degrees")
            try:
                cell = Atoms(cell=cp, pbc=True).cell.array.copy()
            except AssertionError as e:
                raise ValueError("Cell lengths and angles do not define a valid cell") from e
            if strict and not np.isfinite(cell).all():
                raise ValueError("Cell must contain valid lengths and angles")
            return cell, explicit_pbc or [True, True, True]
        except ValueError:
            if strict:
                raise
    elif strict and re.search(r"\bCell\s*=", comment_line):
        raise ValueError("Cell must contain three lengths and three angles")

    return None, (explicit_pbc if strict else None)


def _parse_charge_and_mult(comment_line: str) -> Tuple[float, int]:
    cm = re.search(r'\b(?:charge|total_charge)\s*=\s*(?:"([^"]*)"|(\S*))', comment_line, re.IGNORECASE)
    mm = re.search(r'\b(?:mult|multiplicity)\s*=\s*(?:"([^"]*)"|(\S*))', comment_line, re.IGNORECASE)
    charge = float(cm.group(1) if cm.group(1) is not None else cm.group(2)) if cm else 0.0
    mult = float(mm.group(1) if mm.group(1) is not None else mm.group(2)) if mm else 1.0
    if not np.isfinite(charge):
        raise ValueError("Charge must be finite")
    if not np.isfinite(mult) or mult < 1 or not mult.is_integer():
        raise ValueError("Multiplicity must be a positive integer")
    return charge, int(mult)


def _parse_properties(comment_line: str):
    pm = re.search(r'\bProperties\s*=\s*(?:"([^"]*)"|(\S*))', comment_line)
    if not pm:
        return None
    fields = (pm.group(1) if pm.group(1) is not None else pm.group(2)).split(":")
    if len(fields) % 3 or not fields[0]:
        raise ValueError("Properties requires name:type:column-count entries")
    names = fields[::3]
    if len(set(names)) != len(names) or any(int(w) < 1 for w in fields[2::3]):
        raise ValueError("Properties requires unique names and positive column counts")
    props, names, dtype, conv = parse_properties(":".join(fields))
    if props.get("pos") != ("positions", 3):
        raise ValueError("Properties must declare pos with three columns")
    if props.get("species") != ("symbols", 1) and props.get("Z") != ("numbers", 1):
        raise ValueError("Properties must declare species or Z with one column")
    return props, names, dtype, conv


def _case_insensitive_lookup(path: str) -> str:
    d, fname = os.path.split(path)
    if not d or not os.path.isdir(d):
        return path
    exact = os.path.join(d, fname)
    if os.path.exists(exact):
        return exact
    target = fname.lower()
    for cand in os.listdir(d):
        if cand.lower() == target:
            return os.path.join(d, cand)
    return path


def _parse_charge_mult(input_str: str, keyword: str = "XYZ") -> Tuple[Optional[str], Optional[int], Optional[int]]:
    parts = input_str.strip().split()
    if not parts:
        raise ValueError("Empty input string")
    if parts[0].upper() == keyword:
        parts = parts[1:]
    if not parts:
        raise ValueError("No file path provided")
    file_path, numbers = None, []
    for part in parts:
        try:
            numbers.append(int(part))
        except ValueError:
            if file_path is None:
                file_path = part
            else:
                raise ValueError(f"Multiple file paths found: {file_path} and {part}")
    if file_path is None:
        raise ValueError("No file path found in input")
    if len(numbers) == 1:
        raise ValueError("Both charge and multiplicity must be provided together")
    if len(numbers) > 2:
        raise ValueError(f"Too many numeric arguments: {numbers}")
    charge, mult = numbers if len(numbers) == 2 else (None, None)
    return file_path, charge, mult


def _resolve_xyz_path(file_path: str, base_dir: Optional[str], label: str) -> str:
    if not os.path.isabs(file_path):
        file_path = os.path.join(base_dir, file_path) if base_dir is not None else os.path.abspath(file_path)
    resolved = _case_insensitive_lookup(file_path)
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"{label} not found: {file_path}")
    return resolved


class XYZReader:
    """Read one or more complete XYZ/EXTXYZ structures in file order."""

    def __new__(cls, file_path: str, charge: Optional[int] = None, mult: Optional[int] = None,
                base_dir: Optional[str] = None) -> Union[Atoms, List[Atoms]]:
        if charge is None and mult is None:
            file_path, charge, mult = _parse_charge_mult(file_path, "XYZ")
        resolved = _resolve_xyz_path(file_path, base_dir, "XYZ file")
        with open(resolved, "r", encoding="utf-8", errors="ignore") as f:
            lines = [ln.rstrip("\r\n") for ln in f.readlines()]

        atoms_list: List[Atoms] = []
        idx = 0
        while idx < len(lines):
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            if idx >= len(lines):
                break
            try:
                natoms = int(lines[idx].strip()); idx += 1
                if natoms < 1 or idx >= len(lines):
                    raise ValueError("Expected a positive atom count and a comment line")
                comment = lines[idx]; idx += 1
                f_chg, f_mul = _parse_charge_and_mult(comment)
                cell, pbc = _parse_cell_and_pbc(comment, strict=True)
                props = _parse_properties(comment)
                elements, coords, coord_lines, read = [], [], [], 0
                while idx < len(lines) and read < natoms:
                    ln = lines[idx]; idx += 1
                    if not ln.strip():
                        continue
                    if props is None:
                        m = _COORD_RE.match(ln)
                        if not m:
                            raise ValueError(f"Invalid atom record: {ln}")
                        elements.append(m.group(1))
                        coords.append([float(m.group(i)) for i in range(2, 5)])
                    else:
                        _, _, _, convs = props
                        vals = ln.split()
                        if len(vals) != len(convs):
                            raise ValueError("Atom record does not match Properties column count")
                        row = tuple(c(v) for c, v in zip(convs, vals))
                        if any(v is None for v in row):
                            raise ValueError("Invalid logical Properties value")
                        coord_lines.append(row)
                    read += 1
                if read != natoms:
                    raise ValueError(f"Expected {natoms} atoms, found {read}")
                if props is None:
                    atoms = Atoms(symbols=elements, positions=np.array(coords, dtype=np.float64))
                else:
                    pmap, names, dtype, _ = props
                    data = np.array(coord_lines, dtype=dtype)
                    arrs = {pmap[n][0]: (data[n] if pmap[n][1] == 1 else np.column_stack([data[n + str(i)] for i in range(pmap[n][1])])) for n in names}
                    syms, nums, pos = arrs.pop("symbols", None), arrs.pop("numbers", None), arrs.pop("positions")
                    atoms = Atoms(numbers=nums, positions=pos) if nums is not None else Atoms(symbols=syms, positions=pos)
                    for name, vals in arrs.items():
                        atoms.new_array(name, vals)
                if not np.isfinite(atoms.positions).all():
                    raise ValueError("Coordinates must be finite")
                if cell is not None:
                    atoms.set_cell(cell)
                if pbc is not None:
                    atoms.set_pbc(pbc)
                fc = float(f_chg if charge is None else charge)
                fm = float(f_mul if mult is None else mult)
                if not np.isfinite(fc):
                    raise ValueError("Charge must be finite")
                if not np.isfinite(fm) or fm < 1 or not fm.is_integer():
                    raise ValueError("Multiplicity must be a positive integer")
                atoms.info["charge"], atoms.info["mult"], atoms.info["spin"] = fc, int(fm), (fm - 1) / 2
                atoms_list.append(atoms)
            except (ValueError, TypeError, KeyError) as e:
                raise ValueError(f"XYZ structure {len(atoms_list) + 1} in {resolved}: {e}") from e

        if not atoms_list:
            raise ValueError(f"Empty XYZ file: {resolved}")
        return atoms_list[0] if len(atoms_list) == 1 else atoms_list
