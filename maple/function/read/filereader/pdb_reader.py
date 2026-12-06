"""PDB file block reader and parser."""
from __future__ import annotations

import os
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Optional

from ase import Atoms
import numpy as np

from maple.function.utility import Molecules
from .xyz_reader import _case_insensitive_lookup

_PDB_ATOM_RECORDS = {"ATOM", "HETATM", "HEATOM"}
_TWO_LETTER = {"CL", "BR", "NA", "MG", "ZN", "FE", "MN", "CO", "NI", "CU", "CA", "SE"}


def _parse_charge_mult(input_str: str) -> tuple[str, Optional[int], Optional[int]]:
    parts = str(input_str).strip().split()
    if parts and parts[0].upper() == "PDB":
        parts = parts[1:]
    if not parts:
        raise ValueError("PDB file reference requires a path.")
    if len(parts) == 1:
        return parts[0], None, None
    if len(parts) == 3:
        try:
            return parts[2], int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError("PDB charge/multiplicity syntax is: PDB <charge> <mult> <path>.") from exc
    raise ValueError("PDB file reference syntax is: PDB <path> or PDB <charge> <mult> <path>.")


def _resolve_pdb_path(file_path: str, base_dir: Optional[str] = None) -> str:
    path, _, _ = _parse_charge_mult(file_path)
    resolved = path if os.path.isabs(path) else os.path.join(base_dir if base_dir is not None else os.getcwd(), path)
    resolved = _case_insensitive_lookup(os.path.abspath(resolved))
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"PDB file not found: {file_path}")
    return resolved


def _infer_pdb_element(atom_name: str, element_field: str = "", *, record: str = "", resname: str = "") -> str:
    fld = element_field.strip()
    if fld:
        return fld[:2].strip().capitalize()
    raw = atom_name[:4].ljust(4)
    letters = "".join(ch for ch in raw.strip() if ch.isalpha())
    if not letters:
        return "X"
    tok = letters.upper()
    is_het = record.upper() in {"HETATM", "HEATOM"}
    if is_het and tok[:2] == resname.strip().upper()[:2] and tok[:2] in _TWO_LETTER:
        return tok[:2].capitalize()
    if is_het and raw[0].isalpha() and len(tok) >= 2 and tok[:2] in _TWO_LETTER:
        return letters[:2].capitalize()
    return tok[0]


def _pdb_atoms_to_ase(atoms: list[dict], template_lines: list[str]) -> Atoms:
    if not atoms:
        raise ValueError("PDB model contains no ATOM/HETATM coordinate records.")
    ase_atoms = Atoms(symbols=[a["element"] for a in atoms],
                      positions=np.asarray([a["xyz"] for a in atoms], dtype=np.float64))
    ase_atoms.info["pdb_template"] = list(template_lines)
    return ase_atoms


def _apply_charge_mult(atoms: Atoms, charge: Optional[int], mult: Optional[int]) -> None:
    if charge is not None:
        atoms.info["charge"] = charge
    if mult is not None:
        atoms.info["mult"], atoms.info["spin"] = mult, (mult - 1) / 2


class PDBReader:
    """Read a PDB file reference as coordinate-only ASE Atoms or Molecules."""

    resolve_path = staticmethod(_resolve_pdb_path)

    def __new__(cls, file_path: str, base_dir: Optional[str] = None):
        _, charge, mult = _parse_charge_mult(file_path)
        resolved = cls.resolve_path(file_path, base_dir=base_dir)
        frames = cls._read_coordinate_frames(resolved)
        if not frames:
            raise ValueError(f"No valid PDB coordinate records found in file: {resolved}")
        for at in frames:
            _apply_charge_mult(at, charge, mult)
        return frames[0] if len(frames) == 1 else Molecules(frames)

    @staticmethod
    def _read_coordinate_frames(path: str) -> list[Atoms]:
        frames, cur_atoms, cur_tpl = [], [], []
        saw_model = in_model = False

        def finish():
            nonlocal cur_atoms, cur_tpl
            if cur_atoms:
                frames.append(_pdb_atoms_to_ase(cur_atoms, cur_tpl))
                cur_atoms, cur_tpl = [], []

        with open(path, "r", encoding="utf-8", errors="replace") as h:
            for raw in h:
                line = raw.rstrip("\r\n").ljust(80)
                rec = line[:6].strip().upper()
                if rec == "MODEL":
                    saw_model = in_model = True; cur_atoms, cur_tpl = [], []; continue
                if rec == "ENDMDL":
                    finish(); in_model = False; continue
                if rec == "END":
                    break
                if saw_model and not in_model:
                    continue
                if rec == "TER":
                    if cur_atoms:
                        cur_tpl.append(line)
                    continue
                if rec not in _PDB_ATOM_RECORDS:
                    continue
                alt = line[16].strip()
                if alt and alt != "A":
                    continue
                cur_tpl.append(line)
                cur_atoms.append({"element": _infer_pdb_element(line[12:16], line[76:78], record=rec, resname=line[17:20]),
                                  "xyz": parse_pdb_coord(line)})
        if not saw_model or in_model:
            finish()
        return frames


def _format_pdb_atom_line(line: str, xyz: np.ndarray) -> str:
    p = line.rstrip("\r\n").ljust(80)
    return f"{p[:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{p[54:]}"


def _pdb_frame_lines(atoms: Atoms, template_lines: list[str]) -> list[str]:
    pos = np.asarray(atoms.get_positions(), dtype=float)
    n_tpl = sum(1 for ln in template_lines if ln[:6].strip().upper() in _PDB_ATOM_RECORDS)
    if n_tpl != len(atoms):
        raise ValueError(f"PDB template atom count ({n_tpl}) does not match atom count ({len(atoms)}).")
    lines, idx = [], 0
    for raw in template_lines:
        ln = raw.rstrip("\r\n").ljust(80)
        rec = ln[:6].strip().upper()
        if rec in _PDB_ATOM_RECORDS:
            lines.append(_format_pdb_atom_line(ln, pos[idx])); idx += 1
        elif rec == "TER":
            lines.append(ln)
    return lines


def write_pdb(path: str, atoms: Atoms, template_lines: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as h:
        h.writelines(ln.rstrip("\r\n") + "\n" for ln in _pdb_frame_lines(atoms, template_lines))
        h.write("END\n")


def write_pdb_model(handle, atoms: Atoms, template_lines: list[str], *, model_index: int = 1, remark: Optional[str] = None) -> None:
    handle.write(f"MODEL     {model_index:4d}\n")
    if remark:
        handle.write(f"REMARK   {remark}\n")
    handle.writelines(ln.rstrip("\r\n") + "\n" for ln in _pdb_frame_lines(atoms, template_lines))
    handle.write("ENDMDL\n")


def write_pdb_trajectory(path: str, atoms_list: list[Atoms], energies: Optional[list[float]] = None,
                         mode: str = "w", start_index: int = 0) -> None:
    if not atoms_list:
        open(path, mode, encoding="utf-8").close(); return
    base_tpl = atoms_list[0].info.get("pdb_template")
    with open(path, mode, encoding="utf-8") as h:
        for i, at in enumerate(atoms_list):
            tpl = at.info.get("pdb_template") or base_tpl
            if not tpl:
                raise ValueError("PDB trajectory output requires atoms.info['pdb_template'].")
            rem = f"Energy = {energies[i]:.10f}" if energies is not None else None
            write_pdb_model(h, at, tpl, model_index=start_index + i + 1, remark=rem)


def _parse_conect_line(line: str) -> tuple[Optional[int], list[int]]:
    s = [int(line[i:i + 5]) for i in range(6, len(line), 5) if line[i:i + 5].strip()]
    return (s[0], s[1:]) if s else (None, [])


def parse_pdb_coord(line: str) -> tuple[float, float, float]:
    p = line.rstrip("\r\n").ljust(80)
    return float(p[30:38]), float(p[38:46]), float(p[46:54])


def _parse_link_line(line: str) -> Optional[dict]:
    a1, a2 = line[12:16].strip(), line[42:46].strip()
    if not a1 or not a2:
        return None
    return {
        "left": {"chain": line[21].strip() or "_", "resseq": int(line[22:26]), "icode": line[26].strip(), "resname": line[17:20].strip(), "atom": a1},
        "right": {"chain": line[51].strip() or "_", "resseq": int(line[52:56]), "icode": line[56].strip(), "resname": line[47:50].strip(), "atom": a2},
    }


@dataclass(frozen=True)
class PDBReadDiagnostics:
    matched: int = 0
    backbone_only: int = 0
    unmatched: int = 0
    warnings: tuple[str, ...] = field(default_factory=tuple)
    backbone_only_residues: tuple[str, ...] = field(default_factory=tuple)
    not_matched_residues: tuple[str, ...] = field(default_factory=tuple)
    renamed_residues: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PDBReadResult:
    structure: dict
    diagnostics: PDBReadDiagnostics


def _read_pdb_records(path: str, keep_altloc: str = "A", model: Optional[int] = None,
                      altloc_selectors: list[str] | None = None) -> dict:
    from maple.function.dispatcher.parmfit.utils import structure as su
    residues_by_key: OrderedDict[tuple[str, int, str], dict] = OrderedDict()
    conect: dict[int, set[int]] = defaultdict(set)
    raw_links: list[dict] = []
    raw_s2a: dict[int, list[dict]] = defaultdict(list)
    cur_model, target_model, saw_model, in_model = 1, model, False, False
    req_alt = [s for t in altloc_selectors or () if (s := su.parse_selector(t))["altloc"]]

    with open(path, "r", encoding="utf-8", errors="replace") as h:
        for raw in h:
            line = raw.rstrip("\r\n").ljust(80)
            rec = line[:6].strip().upper()
            if rec == "MODEL":
                saw_model = in_model = True
                mf = line[10:14].strip()
                cur_model = int(mf) if mf else cur_model
                if target_model is None:
                    target_model = cur_model
                continue
            if rec == "ENDMDL":
                in_model = False; continue
            if rec == "LINK":
                if not in_model or cur_model == target_model:
                    if (p := _parse_link_line(line)) is not None:
                        raw_links.append(p)
                continue
            if rec == "CONECT":
                if not in_model or cur_model == target_model:
                    root, nbrs = _parse_conect_line(line)
                    if root is not None:
                        for nb in nbrs:
                            conect[root].add(nb); conect[nb].add(root)
                continue
            if target_model is None:
                target_model = 1
            if (saw_model and cur_model != target_model) or rec not in _PDB_ATOM_RECORDS:
                continue
            key = (line[21].strip() or "_", int(line[22:26]), line[26].strip())
            res = residues_by_key.get(key)
            if res is None:
                rn = line[17:20].strip()
                res = {"chain": key[0], "resseq": key[1], "icode": key[2], "resname": rn, "source_resname": rn,
                       "atoms": [], "_altloc_sites": defaultdict(list), "_index": len(residues_by_key)}
                residues_by_key[key] = res
            raw_an, occ = line[12:16], line[54:60].strip()
            res["_altloc_sites"][raw_an].append({
                "serial": 0, "_pdb_serial": int(line[6:11]), "name": raw_an.strip(), "source_name": raw_an.strip(),
                "element": _infer_pdb_element(raw_an, line[76:78], record=rec, resname=line[17:20]).upper(),
                "xyz": np.array(parse_pdb_coord(line), dtype=float),
                "record": "HETATM" if rec == "HEATOM" else rec,
                "altloc": line[16].strip().upper(), "occ": float(occ) if occ else 1.0,
            })

    residues, s2r, s2a, next_s = [], {}, {}, 1
    for res in residues_by_key.values():
        requested = {s["altloc"] for s in req_alt if s["resseq"] == res["resseq"]
                     and (s.get("chain") is None or s["chain"] == res["chain"])
                     and (s.get("resname") is None or s["resname"] == res["source_resname"].upper())}
        if len(requested) > 1:
            raise ValueError(f"Conflicting altloc selectors for {res['chain']}{res['resseq']}.")
        avail = {a["altloc"] for cs in res["_altloc_sites"].values() for a in cs if a["altloc"]}
        if requested:
            sel = requested.pop()
            if sel not in avail:
                raise ValueError(f"Requested altloc {sel} was not found for {res['chain']}{res['resseq']}:{res['source_resname']}.")
        elif keep_altloc.upper() in avail:
            sel = keep_altloc.upper()
        elif avail:
            occ_sum = {lb: sum(a["occ"] for cs in res["_altloc_sites"].values() for a in cs if a["altloc"] == lb) for lb in avail}
            sel = max(sorted(avail), key=occ_sum.get)
        else:
            sel = ""
        sel_atoms = []
        for cs in res.pop("_altloc_sites").values():
            comp = [a for a in cs if a["altloc"] == sel] or [a for a in cs if not a["altloc"]]
            if comp:
                sel_atoms.append(max(comp, key=lambda a: a["occ"]))
        res["atoms"], res["selected_altloc"] = sel_atoms, sel
        for a in sel_atoms:
            a["serial"] = next_s
            raw_s2a[a["_pdb_serial"]].append(a)
            s2r[next_s], s2a[next_s] = res, a
            next_s += 1
        res["coords"] = np.asarray([a["xyz"] for a in sel_atoms], dtype=float)
        residues.append(res)

    explicit: set[tuple[int, int]] = set()
    for root, nbrs in conect.items():
        la = raw_s2a.get(root, ())
        if len(la) == 1:
            for nb in nbrs:
                ra = raw_s2a.get(nb, ())
                if len(ra) == 1:
                    explicit.add(su._bond_pair(la[0]["serial"], ra[0]["serial"]))
    for lk in raw_links:
        lsel = {"chain": lk["left"]["chain"], "resseq": lk["left"]["resseq"], "_icode": lk["left"]["icode"]}
        rsel = {"chain": lk["right"]["chain"], "resseq": lk["right"]["resseq"], "_icode": lk["right"]["icode"]}
        lr = next((r for r in residues if su.match_resid(r, lsel)), None)
        rr = next((r for r in residues if su.match_resid(r, rsel)), None)
        if lr and rr:
            la, ra = su.search_atom(lr, lk["left"]["atom"]), su.search_atom(rr, lk["right"]["atom"])
            if la and ra:
                explicit.add(su._bond_pair(la["serial"], ra["serial"]))

    for a in s2a.values():
        a.pop("_pdb_serial", None)
    return {
        "path": path, "residues": residues, "serial_to_residue": s2r, "serial_to_atom": s2a,
        "pdb_serial_to_serial": {ps: ats[0]["serial"] for ps, ats in raw_s2a.items() if len(ats) == 1},
        "explicit_pairs": explicit,
    }


def _candidate_pairs(structure: dict) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    from scipy.spatial import cKDTree
    from maple.function.dispatcher.parmfit.utils.structure import ION_ELEMENTS, METAL_SITE_DONOR_ELEMENTS, covalent_cutoff
    atoms = list(structure["serial_to_atom"].values())
    if len(atoms) < 2:
        return set(structure["explicit_pairs"]), set()
    tree = cKDTree(np.asarray([a["xyz"] for a in atoms], dtype=float))
    cov, coord = set(), set()
    for li, ri in tree.query_pairs(4.0):
        l, r = atoms[li], atoms[ri]
        d = float(np.linalg.norm(l["xyz"] - r["xyz"]))
        lm, rm = l["element"] in ION_ELEMENTS, r["element"] in ION_ELEMENTS
        pair = tuple(sorted((l["serial"], r["serial"])))
        if lm != rm:
            if (r if lm else l)["element"] in METAL_SITE_DONOR_ELEMENTS and d <= 4.0:
                coord.add(pair)
        elif not lm and d <= covalent_cutoff(l, r):
            cov.add(pair)
    for pair in structure["explicit_pairs"]:
        l, r = structure["serial_to_atom"][pair[0]], structure["serial_to_atom"][pair[1]]
        (coord if (l["element"] in ION_ELEMENTS) != (r["element"] in ION_ELEMENTS) else cov).add(pair)
    return cov, coord


def _polymer_connection(residue: dict, serial: int) -> str | None:
    ca = residue.get("connect_atoms", ())
    if ca:
        return "head" if serial == ca[0] else ("tail" if len(ca) >= 2 and serial == ca[1] else None)
    atom = next(a for a in residue["atoms"] if a["serial"] == serial)
    if residue.get("kind") == "protein":
        return {"N": "head", "C": "tail"}.get(atom.get("role", atom["name"]))
    return None


def _cross_residue_bond_allowed(structure: dict, pair: tuple[int, int]) -> bool:
    la, ra = structure["serial_to_atom"][pair[0]], structure["serial_to_atom"][pair[1]]
    lr, rr = structure["serial_to_residue"][pair[0]], structure["serial_to_residue"][pair[1]]
    if la["element"] == ra["element"] == "S":
        return (lr.get("kind") == rr.get("kind") == "protein" and la.get("role", la["name"]) == "SG"
                and ra.get("role", ra["name"]) == "SG" and float(np.linalg.norm(la["xyz"] - ra["xyz"])) <= 2.3)
    kind = lr.get("kind")
    if kind != rr.get("kind") or kind not in {"protein", "nucleic"} or lr["chain"] != rr["chain"]:
        return False
    lo, hi = sorted((int(lr["_index"]), int(rr["_index"])))
    if any(r.get("kind") == kind and r["chain"] == lr["chain"] and lo < int(r["_index"]) < hi for r in structure["residues"]):
        return False
    if {_polymer_connection(lr, pair[0]), _polymer_connection(rr, pair[1])} != {"head", "tail"}:
        return False
    return True if kind != "protein" else float(np.linalg.norm(la["xyz"] - ra["xyz"])) <= 1.65


def read_pdb_result(path: str, keep_altloc: str = "A", model: Optional[int] = None, *,
                    pro_ff: str = "ff14SB", altloc_selectors: list[str] | None = None) -> PDBReadResult:
    from maple.function.dispatcher.parmfit.utils.amber_templates import EXPLICIT_STATE_NAMES, load_amber_template_registry
    from maple.function.dispatcher.parmfit.utils.residue_matcher import apply_template_match, match_peptide_backbone, match_residue_template
    from maple.function.dispatcher.parmfit.utils.structure import classify_kind, get_resid_label

    structure = _read_pdb_records(path, keep_altloc=keep_altloc, model=model, altloc_selectors=altloc_selectors)
    cand, coord = _candidate_pairs(structure)
    reg = load_amber_template_registry(pro_ff)
    s2a, s2r = structure["serial_to_atom"], structure["serial_to_residue"]
    disulf = {s for p in cand if s2a[p[0]]["element"] == s2a[p[1]]["element"] == "S"
              and s2r[p[0]] is not s2r[p[1]] and float(np.linalg.norm(s2a[p[0]]["xyz"] - s2a[p[1]]["xyz"])) <= 2.3 for s in p}

    bonds, pending = set(), []
    matched = bb_only = unmatched = 0
    warns, bb_lbl, unm_lbl, ren_lbl = [], [], [], []
    for res in structure["residues"]:
        ik = classify_kind(res)
        if ik in {"water", "ion"}:
            res["kind"] = ik
            if ik == "water":
                res["net_charge"] = 0
            sers = {a["serial"] for a in res["atoms"]}
            bonds.update(p for p in cand if p[0] in sers and p[1] in sers)
            continue
        m = match_residue_template(res, cand, reg, disulfide_serials=disulf)
        if m is not None:
            bonds.update(apply_template_match(res, m)); matched += 1
            src = str(res.get("source_resname", res["resname"])).strip().upper()
            if src in EXPLICIT_STATE_NAMES and src != res["resname"].strip().upper():
                ren_lbl.append(f"{get_resid_label(res)} ({src}->{res['resname']})")
        else:
            pending.append(res)

    for res in pending:
        ri, ch = int(res["_index"]), res["chain"]
        same = [o for o in structure["residues"] if o.get("kind") not in {"water", "ion"} and o["chain"] == ch]
        prev = max((o for o in same if int(o["_index"]) < ri), key=lambda o: int(o["_index"]), default=None)
        nxt = min((o for o in same if int(o["_index"]) > ri), key=lambda o: int(o["_index"]), default=None)
        ts = {a["serial"] for a in res["atoms"]}
        prev_c = {a["serial"] for a in prev["atoms"] if a["element"] == "C" and any(tuple(sorted((a["serial"], s))) in cand for s in ts)} if prev else set()
        nxt_n = {a["serial"] for a in nxt["atoms"] if a["element"] == "N" and any(tuple(sorted((a["serial"], s))) in cand for s in ts)} if nxt else set()
        if match_peptide_backbone(res, cand, previous_carbons=prev_c, next_nitrogens=nxt_n):
            res["kind"], res["net_charge"] = "protein", 0
            bb_only += 1; bb_lbl.append(get_resid_label(res))
            warns.append(f"{res['chain']}{res['resseq']}:{res['resname']} matched peptide backbone only; net charge defaults to 0.")
        else:
            res["kind"] = classify_kind(res); unmatched += 1; unm_lbl.append(get_resid_label(res))
        bonds.update(p for p in cand if p[0] in ts and p[1] in ts)

    bonds.update(p for p in cand if s2r[p[0]] is not s2r[p[1]] and _cross_residue_bond_allowed(structure, p))
    bonds.update(p for p in structure["explicit_pairs"] if p not in coord)
    structure.update(bond_pairs=bonds, coordination_pairs=coord, coordination_cutoff=4.0)
    return PDBReadResult(structure=structure, diagnostics=PDBReadDiagnostics(
        matched=matched, backbone_only=bb_only, unmatched=unmatched, warnings=tuple(warns),
        backbone_only_residues=tuple(bb_lbl), not_matched_residues=tuple(unm_lbl), renamed_residues=tuple(ren_lbl),
    ))


def read_pdb(path: str, keep_altloc: str = "A", model: Optional[int] = None, *,
             pro_ff: str = "ff14SB", altloc_selectors: list[str] | None = None) -> dict:
    return read_pdb_result(path, keep_altloc=keep_altloc, model=model, pro_ff=pro_ff, altloc_selectors=altloc_selectors).structure
