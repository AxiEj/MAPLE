"""Usage: format MetalAA workflow status lines and the MetalAA result summary."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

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
    format_pdb_read_diagnostics as _format_pdb_read_diagnostics,
)
from ..structure import get_resid_label
from .artifacts import MetalArtifacts, MetalAtomTypeRow
from .config import MetalAbinitioConfig

_METAL_TIMING_MAP = {
    "RESP fitting": "RESP fitting",
    "Hessian/mSeminario/frcmod export": "Hessian + mSeminario",
    "Hessian/Seminario/frcmod export": "Hessian + Seminario",
    "model optimization": "model optimization",
    "site export": "site export",
    "tleap validation": "tleap validation",
}


def format_metal_start_lines(config: MetalAbinitioConfig, *, large_charge: int, large_mult: int) -> list[str]:
    return [
        f"  ion_resids: {config.ion_resids}\n",
        f"  add_resid: {config.add_resid}\n",
        f"  cluster_cutoff: {config.cluster_cutoff:.2f} A\n",
        f"  donor_cutoff: {config.donor_cutoff:.2f} A\n",
        f"  water ff: {config.wat_ff}\n",
        f"  protein ff: {config.pro_ff}\n",
        f"  ion ff: {config.ion_ff}\n",
        f"  ion_charges: {config.ion_charges}\n",
        f"  ion_mults: {config.ion_mults}\n",
        f"  ncaa_resids: {config.ncaa_resids}\n",
        f"  large model charge/mult: {large_charge} {large_mult}\n",
        f"  chgmod: {config.resp.chgmod}\n",
        f"  fixchg_resids: {config.resp.fixchg_resids}\n",
        f"  QM method: {config.resp.qm.theory}/{config.resp.qm.basis}\n",
    ]


def format_metal_final_lines(
    *,
    artifacts: MetalArtifacts,
    atom_type_rows: list[MetalAtomTypeRow] | None = None,
    ion_frcmods: list[str] | None = None,
    metal_formal_charge: int | None = None,
    metal_fitted_charge: float | None = None,
    bonded_warning: Optional[str] = None,
    external_residues: list[str] | None = None,
    stage_timings: list[tuple[str, float]] | None = None,
) -> list[str]:
    del artifacts, atom_type_rows, ion_frcmods, metal_formal_charge
    del metal_fitted_charge, bonded_warning, external_residues, stage_timings
    return ["  [MetalAA] route completed; final summary follows.\n"]


def format_pdb_read_diagnostics(
    diagnostics,
    *,
    target_label: str | None = None,
    target_charge: tuple[str, int] | None = None,
) -> list[str]:
    return _format_pdb_read_diagnostics(
        diagnostics, target_label=target_label, target_charge=target_charge, suggest_lig_resids=True,
    )


def _labels(residues: Iterable[dict] | None) -> str:
    labels = [get_resid_label(residue) for residue in residues or []]
    return ", ".join(labels) if labels else "none"


def _path_list(values: Iterable[str] | None) -> str:
    items = [_relative_path(value) for value in values or [] if str(value).strip()]
    return ", ".join(items) if items else "none"


def _timing_label(label: str) -> str:
    return _METAL_TIMING_MAP.get(str(label), str(label))


def _display_timings(result) -> list[tuple[str, float]]:
    raw = [(str(label), float(seconds)) for label, seconds in getattr(result, "stage_timings", []) or []]
    suppressed = {"large RESP", "Hessian evaluation"}
    combined: dict[str, float] = {}
    for label, seconds in raw:
        if label not in suppressed:
            display = _timing_label(label)
            combined[display] = max(combined.get(display, 0.0), float(seconds))
    return sorted(combined.items(), key=lambda item: item[1], reverse=True)


def _timing_lines(result) -> list[str]:
    return _timing_lines_from(_display_timings(result))


def _metal_warnings(result) -> list[str]:
    selection = getattr(result, "selection", None)
    site_model = getattr(result, "site_model", {}) or {}
    warnings: list[str] = []
    warnings.extend(getattr(selection, "warnings", []) or [])
    warnings.extend(site_model.get("warnings", []) if isinstance(site_model, dict) else [])
    bonded_warning = getattr(result, "bonded_warning", None)
    if bonded_warning:
        warnings.append(str(bonded_warning))
    return warnings


def _atom_type_lines(rows) -> list[str]:
    items = list(rows or [])
    if not items:
        return []
    lines = ["\nRenamed atom types:\n", "  residue      atom  old   new   charge\n"]
    for row in items:
        lines.append(f"  {row.residue:<12s} {row.atom_name:<5s} {row.old_type:<5s} {row.new_type:<5s} {row.charge: .6f}\n")
    return lines


def format_metal_summary(*, target_label: str, config, result) -> list[str]:
    files = _artifact_files(result)
    artifacts = getattr(result, "artifacts", None)
    selection = getattr(result, "selection", None)
    large_model = getattr(result, "large_model", {}) or {}
    site_typing = getattr(result, "site_typing", None)
    mol2_files = getattr(artifacts, "mol2_files", {}) if artifacts is not None else {}

    lines = _summary_header("PARMFIT METALAA RESULT")
    lines.extend([
        "Route: MetalAA\n",
        f"Target: {target_label}\n",
        f"Protein ff: {_pro_ff_label(config)}\n",
        f"Ions charge: {getattr(config, 'ion_charges', 'unknown')}\n",
        f"Large model charge/mult: {large_model.get('charge', 'unknown')} {large_model.get('mult', 'unknown')}\n",
        f"Core residues: {_labels(getattr(selection, 'core_residues', []))}\n",
        "\nMain products:\n",
        f"  final frcmod: {_relative_path(_safe_get(files, 'frcmod'))}\n",
        f"  tleap input: {_relative_path(_safe_get(files, 'tleap_input'))}\n",
        f"  tleap PDB:   {_relative_path(_safe_get(files, 'tleap_pdb'))}\n",
        f"  mol2 files:  {_path_list(mol2_files.values() if isinstance(mol2_files, dict) else [])}\n",
    ])
    lines.extend(_atom_type_lines(getattr(site_typing, "atom_type_rows", [])))
    lines.extend(_timing_lines(result))
    lines.extend(_next_step_lines(files))
    lines.extend(_tleap_status_lines(_parse_tleap_summary(_tleap_output_path(files))))
    lines.extend(_warning_lines(_metal_warnings(result)))
    lines.extend(_footer())
    return lines
