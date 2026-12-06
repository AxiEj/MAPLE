import os
from typing import List

from .xyz_reader import _case_insensitive_lookup

_ARITY = {"C": (1, "index"), "B": (2, "indices"), "A": (3, "indices"), "D": (4, "indices")}


class PostReader:
    """Post-processing command reader (C, B, A, D, S) from external files."""

    def __new__(cls, file_path: str) -> List[str]:
        if not os.path.isabs(file_path):
            raise ValueError(f"PostReader requires an absolute path. Got: {file_path}")
        resolved = cls._resolve_file_path(file_path)
        if not resolved:
            raise ValueError(f"PostReader: file not found: {file_path}")
        try:
            with open(resolved, "r", encoding="utf-8") as f:
                lines = f.readlines()
        except Exception as e:
            raise ValueError(f"PostReader: failed to read {resolved}: {e}")

        commands = []
        for lnum, line in enumerate(lines, start=1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            tok = s.split()
            cmd = tok[0].upper()
            if cmd not in {"C", "B", "A", "D", "S"}:
                raise ValueError(f"PostReader: invalid command '{cmd}' at line {lnum} in {resolved}")
            if cmd in _ARITY:
                req, unit = _ARITY[cmd]
                if len(tok) != req + 1:
                    raise ValueError(f"PostReader: {cmd} command requires {req} {unit} at line {lnum}: {s}")
            elif len(tok) < 4:
                raise ValueError(f"PostReader: S command requires at least 3 parameters at line {lnum}: {s}")
            try:
                if cmd == "S":
                    for idx, t in enumerate(tok[1:], 1):
                        (float if idx == len(tok) - 2 else int)(t)
                else:
                    for t in tok[1:]:
                        int(t)
            except ValueError:
                raise ValueError(f"PostReader: invalid numeric parameter at line {lnum}: {s}")
            commands.append(s)
        if not commands:
            raise ValueError(f"PostReader: no valid commands found in {resolved}")
        return commands

    @staticmethod
    def _resolve_file_path(file_path: str) -> str:
        cand = _case_insensitive_lookup(file_path)
        return cand if os.path.isfile(cand) else None
