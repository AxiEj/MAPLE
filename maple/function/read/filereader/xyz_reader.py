# xyz_reader.py
import os
import re
from typing import List, Optional, Tuple
import numpy as np
from ase import Atoms

_COORD_RE = re.compile(
    r'^\s*([A-Za-z][a-z]?)\s+'
    r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+'
    r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+'
    r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
)
_CELL_RE = re.compile(
    r'\bCell\s*=\s*' + r'\s+'.join([r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'] * 6)
)


def _parse_pbc_tokens(pbc_str: str) -> Optional[List[bool]]:
    tokens = pbc_str.upper().split()
    return [t in ("T", "TRUE", "1") for t in tokens] if len(tokens) == 3 else None


def _parse_cell_and_pbc(comment_line: str) -> Tuple[Optional[np.ndarray], Optional[List[bool]]]:
    """Extract cell and PBC metadata from extXYZ or MAPLE XYZ comment lines."""
    lattice_match = re.search(r'[Ll]attice\s*=\s*"([^"]+)"', comment_line)
    pbc_match = re.search(r'[Pp][Bb][Cc]\s*=\s*(?:"([^"]+)"|([^\s][^\r\n]*?))(?=\s{2,}\S+\s*=|\s*$)', comment_line)
    explicit_pbc = (
        _parse_pbc_tokens((pbc_match.group(1) or pbc_match.group(2) or "").strip())
        if pbc_match else None
    )
    if lattice_match:
        try:
            vals = [float(v) for v in lattice_match.group(1).split()]
            if len(vals) == 9:
                return np.array(vals, dtype=np.float64).reshape(3, 3), explicit_pbc or [True, True, True]
        except (ValueError, IndexError):
            pass
    cell_match = _CELL_RE.search(comment_line)
    if cell_match:
        try:
            cellpar = [float(cell_match.group(i)) for i in range(1, 7)]
            return Atoms(cell=cellpar, pbc=True).cell.array.copy(), explicit_pbc or [True, True, True]
        except ValueError:
            pass
    return None, None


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
    """Parse path, charge, and multiplicity from an XYZ/XYZTRAJ reference string."""
    parts = input_str.strip().split()
    if not parts:
        raise ValueError("Empty input string")
    if parts[0].upper() == keyword:
        parts = parts[1:]
    if not parts:
        raise ValueError("No file path provided")
    file_path = None
    numbers: List[int] = []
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
    if len(numbers) == 2:
        return file_path, numbers[0], numbers[1]
    if len(numbers) == 1:
        raise ValueError("Both charge and multiplicity must be provided together")
    if len(numbers) > 2:
        raise ValueError(f"Too many numeric arguments: {numbers}")
    return file_path, None, None


def _resolve_xyz_path(file_path: str, base_dir: Optional[str], label: str) -> str:
    if not os.path.isabs(file_path):
        file_path = os.path.join(base_dir, file_path) if base_dir is not None else os.path.abspath(file_path)
    resolved = _case_insensitive_lookup(file_path)
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"{label} not found: {file_path}")
    return resolved


def _apply_xyz_metadata(atoms: Atoms, cell, pbc, charge: Optional[int], mult: Optional[int]) -> Atoms:
    if cell is not None:
        atoms.set_cell(cell)
        atoms.set_pbc(pbc if pbc is not None else True)
    if charge is not None:
        atoms.info["charge"] = charge
    if mult is not None:
        if mult < 1:
            raise ValueError(f"Invalid multiplicity: {mult}. Must be >= 1")
        atoms.info["mult"] = mult
        atoms.info["spin"] = (mult - 1) / 2
    return atoms


class XYZReader:
    """Lenient XYZ file reader with optional charge/multiplicity and extXYZ cell metadata."""

    def __new__(cls, file_path: str, charge: Optional[int] = None, mult: Optional[int] = None, base_dir: Optional[str] = None) -> Atoms:
        if charge is None and mult is None:
            file_path, charge, mult = _parse_charge_mult(file_path, keyword="XYZ")
        resolved = _resolve_xyz_path(file_path, base_dir, "XYZ file")
        with open(resolved, "r", encoding="utf-8", errors="ignore") as f:
            lines = [ln.rstrip("\r\n") for ln in f.readlines()]

        idx = 0
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        if idx >= len(lines):
            raise ValueError(f"Empty XYZ file: {resolved}")

        natoms_declared = None
        try:
            natoms_declared = int(lines[idx].strip())
            idx += 1
        except Exception:
            pass
        comment_line = lines[idx] if idx < len(lines) else None
        if idx < len(lines) and natoms_declared is not None:
            idx += 1

        elements: List[str] = []
        coords: List[List[float]] = []
        for ln in lines[idx:]:
            if not ln.strip():
                continue
            m = _COORD_RE.match(ln)
            if m:
                elements.append(m.group(1))
                coords.append([float(m.group(2)), float(m.group(3)), float(m.group(4))])
        if not elements:
            raise ValueError(f"No valid XYZ coordinate lines found in: {resolved}")

        atoms = Atoms(symbols=elements, positions=np.array(coords, dtype=np.float64))
        cell, pbc = _parse_cell_and_pbc(comment_line) if comment_line else (None, None)
        return _apply_xyz_metadata(atoms, cell, pbc, charge, mult)
