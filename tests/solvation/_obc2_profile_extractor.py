"""Developer-only extraction of the frozen upstream OpenMM profile."""
import hashlib
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from maple.function.calculator.extra_correction.implicit.common import (
    canonical_json_bytes,
)
from maple.function.calculator.extra_correction.implicit.obc2_profile import (
    OBC2_CANONICAL_PAYLOAD_SHA256,
    OBC2_FORMULA_MANIFEST_ID,
    OPENMM_CUSTOMGBFORCES_SHA256,
    load_obc2_profile_manifest,
)


def extract_openmm_obc2_profile(source_path: str | Path) -> dict[str, Any]:
    """Developer-only extraction from the frozen upstream audit source.

    The extractor imports no OpenMM code.  It independently parses the bounded
    source ranges and returns the same canonical rule payload used at runtime.
    It never rewrites accepted package data.
    """
    path = Path(source_path)
    source_bytes = path.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    if source_sha != OPENMM_CUSTOMGBFORCES_SHA256:
        raise ValueError(
            "Frozen OpenMM customgbforces.py SHA256 mismatch during profile extraction."
        )
    text = source_bytes.decode("utf-8")
    lines = text.splitlines(keepends=True)
    manifest = load_obc2_profile_manifest()
    source_ranges = manifest["upstream"]["source_ranges"]
    for name, record in source_ranges.items():
        start = int(record["start_line"])
        end = int(record["end_line"])
        digest = hashlib.sha256("".join(lines[start - 1 : end]).encode("utf-8")).hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"Frozen OpenMM source range {name!r} changed.")

    radii_block = "".join(lines[300:334])
    screen_block = "".join(lines[394:410])
    energy_block = "".join(lines[351:392])
    particle_block = "".join(lines[427:450])
    obc2_block = "".join(lines[650:690])
    if (
        "strip_unit(params[self.RADIUS_ARG_POSITION], u.nanometer) - self.OFFSET"
        not in particle_block
        or "params[self.SCREEN_POSITION] *= params[self.RADIUS_ARG_POSITION]"
        not in particle_block
    ):
        raise ValueError("Frozen OpenMM particle radius/screen transformation changed.")

    element_names = {
        "carbon": 6,
        "nitrogen": 7,
        "oxygen": 8,
        "fluorine": 9,
        "silicon": 14,
        "phosphorus": 15,
        "sulfur": 16,
        "chlorine": 17,
    }
    radii: dict[str, float] = {}
    for name, number in element_names.items():
        if name == "carbon":
            value = _extract_float(
                radii_block,
                r"elif\s+element\s+is\s+E\.carbon:\s*radii\[i\]\s*=\s*([0-9.]+)",
                "mbondi2 carbon radius",
            )
        else:
            value = _extract_float(
                radii_block,
                rf"E\.{name}:\s*([0-9.]+)",
                f"mbondi2 {name} radius",
            )
        radii[str(number)] = value
    screens: dict[str, float] = {}
    screen_elements = {
        "hydrogen": 1,
        "carbon": 6,
        "nitrogen": 7,
        "oxygen": 8,
        "fluorine": 9,
        "phosphorus": 15,
        "sulfur": 16,
    }
    for name, number in screen_elements.items():
        screens[str(number)] = _extract_float(
            screen_block,
            rf"E\.{name}\s*:\s*\(\s*([-0-9.]+)",
            f"normal {name} screen factor",
        )
    if "_SCREEN_PARAMETERS[E.deuterium] = _SCREEN_PARAMETERS[E.hydrogen]" not in screen_block:
        raise ValueError("Frozen OpenMM deuterium screen alias changed.")

    payload = {
        "schema_version": 1,
        "formula_source_profile": OBC2_FORMULA_MANIFEST_ID,
        "radius_profile": "obc2-mbondi2",
        "offset_nm": _extract_float(
            text, r"OFFSET\s*=\s*([0-9.]+)", "OBC radius offset"
        ),
        "solute_dielectric": _extract_float(
            obc2_block, r"soluteDielectric=([0-9.]+)", "OBC-II solute dielectric"
        ),
        "solvent_dielectric": _extract_float(
            obc2_block, r"solventDielectric=([0-9.]+)", "OBC-II solvent dielectric"
        ),
        "salt_kappa_inverse_nm": _extract_float(
            obc2_block, r"kappa=([0-9.]+)\):", "OBC-II kappa"
        ),
        "obc2_coefficients": {
            "alpha": 1.0,
            "beta": _extract_float(
                obc2_block, r"tanh\(psi-([0-9.]+)\*psi\^2", "OBC-II beta"
            ),
            "gamma": _extract_float(
                obc2_block, r"\+([0-9.]+)\*psi\^3", "OBC-II gamma"
            ),
        },
        "coulomb_kj_mol_nm_e2": _extract_float(
            energy_block, r"-0\.5\*([0-9.]+)\*", "OBC Coulomb constant"
        ),
        "ace_kj_mol_nm2": _extract_float(
            energy_block, r'addEnergyTerm\("([0-9.]+)\*\(radius', "ACE constant"
        ),
        "hydrogen_radii_angstrom": {
            "bonded_to_nitrogen": _extract_float(
                radii_block,
                r"bondeds\[0\]\.element\s+is\s+E\.nitrogen:\s*radii\[i\]\s*=\s*([0-9.]+)",
                "nitrogen-bound hydrogen radius",
            ),
            "otherwise": _extract_float(
                radii_block, r"else:\s*radii\[i\]\s*=\s*([0-9.]+)", "other hydrogen radius"
            ),
        },
        "radii_angstrom_by_atomic_number": radii,
        "default_radius_angstrom": _extract_float(
            radii_block, r"default_radius\s*=\s*([0-9.]+)", "default mbondi2 radius"
        ),
        "screen_factors_by_atomic_number": screens,
        "default_screen_factor": _extract_float(
            screen_block, r"None\s*:\s*\(\s*([-0-9.]+)", "default normal screen factor"
        ),
    }
    observed_payload_sha = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    if observed_payload_sha != OBC2_CANONICAL_PAYLOAD_SHA256:
        raise ValueError("Extracted OpenMM OBC-II canonical payload SHA256 mismatch.")
    return {
        "source_sha256": source_sha,
        "source_ranges": deepcopy(source_ranges),
        "canonical_payload": payload,
        "canonical_payload_sha256": observed_payload_sha,
    }


def _extract_float(text: str, pattern: str, label: str) -> float:
    match = re.search(pattern, text, flags=re.MULTILINE)
    if match is None or match.lastindex is None:
        raise ValueError(f"Could not extract {label} from frozen OpenMM source.")
    return float(match.group(1))
