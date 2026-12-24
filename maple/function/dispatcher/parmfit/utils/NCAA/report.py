"""Usage: format NCAA workflow status lines and the NCAA result summary."""

from __future__ import annotations

from .._report_common import (
    TLeapSummary,
    _artifact_files,
    _deduped,
    _duration,
    _footer,
    _next_step_lines,
    _parse_tleap_summary,
    _pro_ff_label,
    _relative_path,
    _safe_get,
    _summary_header,
    _timing_lines_from,
    _tleap_output_path,
    _tleap_status_lines,
    _warning_lines,
    format_pdb_read_diagnostics,
)
from .artifacts import AtomTypeRow, NCAAArtifacts
from .config import NCAAAbinitioConfig
from .models import NCAAIdentity

_NCAA_TIMING_MAP = {
    "model preparation/reference optimization": "model preparation + reference",
    "charge fitting": "charge fitting",
    "AmberTools template build": "AmberTools template build",
    "mSeminario setup/Hessian": "Hessian + mSeminario",
    "Seminario setup/Hessian": "Hessian + Seminario",
    "TorsionFit": "TorsionFit",
    "final export": "final export",
    "tleap validation": "tleap validation",
}


def format_ncaa_start_lines(*, config: NCAAAbinitioConfig, identity: NCAAIdentity) -> list[str]:
    lines = [
        f"  NCAA target selector: {config.target}\n",
        f"  residue name: {config.rn}\n",
        f"  chirality: {identity.chirality}\n",
        f"  net charge / spin multiplicity: {config.res_charge} {config.res_spin_multi}\n",
        f"  protein ff: {config.pro_ff}\n",
        f"  bonded refinement: {config.bonded}\n",
        f"  charge fitting: {config.charge_fit.method}\n",
    ]
    if config.charge_fit.method == "resp":
        lines.append(f"  charge level: {config.charge_fit.level}\n")
    return lines


def format_ncaa_final_lines(
    *,
    artifacts: NCAAArtifacts,
    atom_type_rows: list[AtomTypeRow] | None = None,
    stage_timings: list[tuple[str, float]] | None = None,
) -> list[str]:
    del artifacts, atom_type_rows, stage_timings
    return ["  [NCAA] route completed; final summary follows.\n"]


def _timing_label(label: str) -> str:
    return _NCAA_TIMING_MAP.get(str(label), str(label))


def _display_timings(result) -> list[tuple[str, float]]:
    raw = [(str(label), float(seconds)) for label, seconds in getattr(result, "stage_timings", []) or []]
    combined: dict[str, float] = {}
    for label, seconds in raw:
        display = _timing_label(label)
        combined[display] = max(combined.get(display, 0.0), float(seconds))
    return sorted(combined.items(), key=lambda item: item[1], reverse=True)


def _timing_lines(result) -> list[str]:
    return _timing_lines_from(_display_timings(result))


def _ncaa_pro_ff_note_lines(config) -> list[str]:
    if getattr(config, "pro_ff", "ff14SB") != "ff19SB":
        return []
    return [
        "\nff19SB note:\n",
        "  NCAA boundary exact terms follow ff19SB atom types.\n",
        "  CMAP terms are not generated for the NCAA residue; inspect tleap output before production MD.\n",
    ]


def format_ncaa_summary(*, target_label: str, config, result) -> list[str]:
    files = _artifact_files(result)
    identity = getattr(result, "identity", None)
    charge_result = getattr(result, "charge_result", None)
    refined_prepin = _safe_get(files, "refined_prepin")
    refined_frcmod = _safe_get(files, "refined_frcmod")
    charge_method = getattr(charge_result, "method", "unknown")
    charge_detail = str(getattr(charge_result, "detail", "") or "")
    if charge_method in {"model", "antechamber"} and charge_detail:
        charge_method = f"{charge_method} ({charge_detail})"

    lines = _summary_header("PARMFIT NCAA RESULT")
    lines.extend([
        "Route: NCAA\n",
        f"Target: {target_label}\n",
        f"Residue name: {getattr(config, 'rn', 'unknown')}\n",
        f"Chirality: {getattr(identity, 'chirality', 'unknown')}\n",
        f"Protein ff: {_pro_ff_label(config)}\n",
        f"Res charge/spin-multi: {getattr(config, 'res_charge', 'unknown')} {getattr(config, 'res_spin_multi', 'unknown')}\n",
        f"Charge fitting: {charge_method}\n",
        *([f"Charge level: {charge_detail}\n"] if getattr(charge_result, "method", None) == "resp" else []),
        f"Target charge: {getattr(charge_result, 'target_charge', 'unknown')}\n",
        f"Actual charge: {float(getattr(charge_result, 'actual_charge', float('nan'))):.8f}\n",
        f"Charge MOL2: {_relative_path(getattr(charge_result, 'work_mol2', 'not written'))}\n",
        "\nMain products:\n",
        f"  refined prepin: {_relative_path(refined_prepin)}\n",
        f"  refined frcmod: {_relative_path(refined_frcmod)}\n",
        f"  tleap PDB:      {_relative_path(_safe_get(files, 'tleap_pdb'))}\n",
        f"  tleap input:    {_relative_path(_safe_get(files, 'tleap_input'))}\n",
    ])
    lines.extend(_timing_lines(result))
    lines.extend(_next_step_lines(files))
    lines.extend(_tleap_status_lines(_parse_tleap_summary(_tleap_output_path(files))))
    lines.extend(_ncaa_pro_ff_note_lines(config))
    lines.extend(_warning_lines([]))
    lines.extend(_footer())
    return lines
