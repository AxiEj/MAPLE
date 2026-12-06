"""GROMACS-style MDP file parser for MAPLE MD parameters."""
import os


def parse_mdp(path: str) -> dict:
    actual = path
    if not os.path.exists(path):
        mdp_path = path if path.endswith(".mdp") else f"{path}.mdp"
        if os.path.exists(mdp_path):
            actual = mdp_path
        else:
            raise FileNotFoundError(f"MDP file not found: {path} (also tried {mdp_path})")
    result = {}
    with open(actual) as f:
        for lineno, raw in enumerate(f, 1):
            for c in (";", "#"):
                idx = raw.find(c)
                if idx != -1:
                    raw = raw[:idx]
            line = raw.strip()
            if not line:
                continue
            if "=" not in line:
                raise ValueError(f"{path}:{lineno}: expected 'key = value', got: {line!r}")
            key, _, val = line.partition("=")
            key, val = key.strip().lower(), val.strip()
            if not key:
                raise ValueError(f"{path}:{lineno}: empty key in MDP entry")
            if not val:
                raise ValueError(f"{path}:{lineno}: empty value for key '{key}'")
            result[key] = _coerce(val)
    return result


def _coerce(val: str):
    low = val.lower()
    if low in ("yes", "true"):
        return True
    if low in ("no", "false"):
        return False
    for cast in (int, float):
        try:
            return cast(val)
        except ValueError:
            pass
    return val
