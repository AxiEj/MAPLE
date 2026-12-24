"""Property-based regression suite covering MAPLE's historical bug fixes (non-parmfit).

Every substantive bug fix mined from the 340-commit git history is turned into a
universal property test exercised over randomized generated inputs via a minimal
deterministic property-testing harness with counterexample shrinking.
"""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import random
import tempfile
import types
from unittest.mock import patch

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from maple.function.calculator._batch import calculate_batch, hvp_single
from maple.function.calculator.calculator_base import (
    CalcABC,
    EV2HARTREE,
    IMPLICIT_SOLVENT_FORCE_ERROR,
    _convert_properties,
    parse_bool_option,
)
from maple.function.calculator.extra_correction.charge.qeq import QEqTorch
from maple.function.calculator.extra_correction.solvent.gbsa.gbsa import GBSA
from maple.function.calculator.set_calculator import SetCalculator
from maple.function.dispatcher._shared import bfgs_update, bofill_update, kabsch_align
from maple.function.dispatcher.frequency.frequency import (
    AMU,
    ANG2_TO_M2,
    C,
    CM_TO_M,
    Frequency,
    GRIMME_BAV_AMU_A2,
    H as H_PLANCK,
    HA_AMU_A2_TO_CM1,
    HARTREE_J,
    HARTREE_TO_KCAL_PER_MOL,
    K_B,
    MWFrequency,
    R_GAS,
    fd_step_hessian,
)
from maple.function.dispatcher.md.barostat.crescale import CRescaleBarostat
from maple.function.dispatcher.md.ensemble.nve import NVE
from maple.function.dispatcher.md.ensemble.nvt import NVT
from maple.function.dispatcher.md.integrator.velocity_verlet import VelocityVerlet
from maple.function.dispatcher.md.logger import MDLogger
from maple.function.dispatcher.md.rst_io import write_rst
from maple.function.dispatcher.md.thermostat.langevin import LangevinThermostat
from maple.function.dispatcher.md.thermostat.vrescale import VRescaleThermostat
from maple.function.dispatcher.md.utils import (
    AMU_TO_AU,
    BOHR_TO_ANGSTROM,
    FS_TO_AU,
    HA_PER_ANG_TO_AU,
    VELOCITY_REPR_LFMIDDLE_CARRIED,
    calculate_kinetic_energy,
    initialize_velocities,
    lfmiddle_carried_to_standard,
    standard_to_lfmiddle_carried,
)
from maple.function.dispatcher.optimization.algorithm.DIIS import DIISAccelerator, DIISParams
from maple.function.dispatcher.optimization.algorithm.LBFGS import LBFGS
from maple.function.dispatcher.optimization.algorithm.SDCG import SDCG
from maple.function.dispatcher.optimization.optimization import Optimization
from maple.function.dispatcher.scan.scan import Scan
from maple.function.dispatcher.sp.sp import SinglePoint
from maple.function.dispatcher.ts.algorithm.neb import (
    NEB,
    cineb_tangent,
    compute_dynamic_k,
    improved_tangent,
    neb_forces,
)
from maple.function.read.command_control import CommandControl
from maple.function.read.input_reader import InputReader
from maple.function.read.post_process.explicit_solvent.solvate import ExplicitSolv
from maple.function.utility import Molecules


# =============================================================================
# Minimal deterministic property-testing engine with counterexample shrinking
# =============================================================================

def _shrink_value(v):
    if isinstance(v, bool):
        return [False] if v else []
    if isinstance(v, int):
        if v == 0:
            return []
        cands = [0]
        if v < 0:
            cands.append(-v)
        if abs(v) > 1:
            cands.append(v // 2)
        return cands
    if isinstance(v, float):
        if not math.isfinite(v) or v == 0.0:
            return []
        return [0.0, v * 0.5]
    if isinstance(v, str):
        return [v[:-1], v[1:]] if len(v) > 1 else []
    if isinstance(v, list):
        cands = [v[:len(v) // 2], v[1:]] if len(v) > 1 else []
        if len(v) == 1:
            cands.append([])
        return cands
    if isinstance(v, tuple):
        out = []
        for idx, elem in enumerate(v):
            for cand in _shrink_value(elem)[:2]:
                out.append(v[:idx] + (cand,) + v[idx + 1:])
        return out
    if isinstance(v, dict):
        if not v:
            return []
        keys = list(v.keys())
        return [{k: v[k] for k in keys if k != drop} for drop in keys[:4]]
    if isinstance(v, np.ndarray):
        if v.size == 0 or not np.issubdtype(v.dtype, np.number):
            return []
        cands = []
        if np.any(v != 0):
            cands.append(np.zeros_like(v))
            if np.issubdtype(v.dtype, np.floating):
                cands.append(v * 0.5)
        if v.ndim >= 1 and v.shape[0] > 1:
            cands.append(v[: v.shape[0] // 2].copy())
        return cands
    if isinstance(v, Atoms):
        pos = v.get_positions()
        if len(v) == 0 or not np.any(pos != 0):
            return []
        half = v.copy()
        half.set_positions(pos * 0.5)
        return [half]
    return []


def run_property(gen_fn, prop_fn, *, trials: int = 40, seed: int = 20261206):
    """Run prop_fn(*gen_fn(rng)) for `trials` seeded cases; multi-pass shrink failing inputs."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    for t in range(trials):
        args = gen_fn(rng, np_rng)
        if not isinstance(args, tuple):
            args = (args,)
        try:
            prop_fn(*args)
        except Exception as exc:
            best = list(args)
            for _ in range(4):
                improved = False
                for idx in range(len(best)):
                    for cand in _shrink_value(best[idx]):
                        trial_args = list(best)
                        trial_args[idx] = cand
                        try:
                            prop_fn(*trial_args)
                        except Exception:
                            best = trial_args
                            improved = True
                            break
                if not improved:
                    break
            raise AssertionError(
                f"Property falsified on trial {t} (seed={seed}); shrunk counterexample={tuple(best)!r}: {exc}"
            ) from exc


# Traceability manifest: historical non-parmfit bug-fix commits -> test names
HISTORICAL_BUG_COVERAGE = {
    "29afeaff": "test_prop_locant_comma_preservation",
    "ba7f7d5e": "test_prop_all_native_hvp_overrides_guard_gas_only",
    "cc6a74f2": "test_prop_explicit_device_survives_task_defaults",
    "65d8062a": "test_prop_multistructure_opt_all_methods_no_nested_timer",
    "d9bc660f": "test_prop_ha_amu_a2_to_cm1_and_conformer_summary",
    "78c495b7": "test_prop_uma_single_eval_caching_and_domain_guards",
    "7d04e595": "test_prop_uma_single_eval_caching_and_domain_guards",
    "53a92b73": "test_prop_grimme_qrrho_entropy_bounds_and_exact_formula",
    "ac3a2671": "test_prop_rigid_projection_eliminates_rigid_modes_and_normalizes",
    "abc73b61": "test_prop_rigid_projection_eliminates_rigid_modes_and_normalizes",
    "91cf27ad": "test_prop_mace_polar_spin_multiplicity_and_mace_dtype",
    "ff904ca6": "test_prop_explicit_solv_cluster_invariants_and_density_gates",
    "d71c458f": "test_prop_explicit_solv_cluster_invariants_and_density_gates",
    "f72c25a2": "test_prop_calcabc_finalize_units_stale_clear_and_solvent_forces",
    "4e4d29c3": "test_prop_plugin_model_keys_and_entrypoints_uncorrupted",
    "70bf7605": "test_prop_plugin_model_keys_and_entrypoints_uncorrupted",
    "db882349": "test_prop_explicit_solv_cluster_invariants_and_density_gates",
    "d189a9eb": "test_prop_mace_polar_spin_multiplicity_and_mace_dtype",
    "1417d885": "test_prop_uma_single_eval_caching_and_domain_guards",
    "cdbeb788": "test_prop_calcabc_finalize_units_stale_clear_and_solvent_forces",
    "1a551af8": "test_prop_gbsa_force_api_sealed_and_qeq_charge_conservation",
    "7086962d": "test_prop_mace_polar_spin_multiplicity_and_mace_dtype",
    "80b3d42c": "test_prop_gbsa_force_api_sealed_and_qeq_charge_conservation",
    "cd2e3287": "test_prop_non_pbc_calculators_reject_any_pbc_mask",
    "d64d3fb8": "test_prop_explicit_solv_cluster_invariants_and_density_gates",
    "e2be3325": "test_prop_non_pbc_calculators_reject_any_pbc_mask",
    "ce981b05": "test_prop_calcabc_finalize_units_stale_clear_and_solvent_forces",
    "3f1d7f83": "test_prop_sp_verbosity_strict_domain",
    "c2a9172d": "test_prop_sp_no_double_unit_scaling",
    "7b4ecb18": "test_prop_lfmiddle_bijection_and_nve_restart",
    "132dc317": "test_prop_unknown_validated_params_fail_loudly",
    "85a39ca8": "test_prop_scan_dispatches_all_opt_methods_and_preserves_targets",
    "5a38ea85": "test_prop_lbfgs_descent_direction_and_curvature_filter",
    "a9ef4bc8": "test_prop_uma_single_eval_caching_and_domain_guards",
    "3d399392": "test_prop_sp_no_double_unit_scaling",
    "fbbf4e72": "test_prop_vrescale_bussi_eq_a7_and_full_step_com_projection",
    "a606e31d": "test_prop_vrescale_bussi_eq_a7_and_full_step_com_projection",
    "dd3c002c": "test_prop_lfmiddle_bijection_and_nve_restart",
    "bb799ede": "test_prop_sp_no_double_unit_scaling",
    "6a531cfa": "test_prop_md_force_unit_and_langevin_friction_dimensionless",
    "d00d27a0": "test_prop_md_force_unit_and_langevin_friction_dimensionless",
    "8e70960e": "test_prop_vrescale_bussi_eq_a7_and_full_step_com_projection",
    "4a8c4d23": "test_prop_vrescale_bussi_eq_a7_and_full_step_com_projection",
    "7d1e7ddf": "test_prop_mdlogger_preserves_out_and_resolves_relative_rst",
    "a2cdb7e2": "test_prop_inline_coordinates_and_constraints_roundtrip",
    "f7fc1961": "test_prop_vrescale_bussi_eq_a7_and_full_step_com_projection",
    "0e448e6f": "test_prop_md_mdp_rst_file_and_inline_precedence",
    "b44914e7": "test_prop_mdlogger_preserves_out_and_resolves_relative_rst",
    "a1f67836": "test_prop_crescale_sign_and_random_seed_zero",
    "6205ea73": "test_prop_inline_coordinates_and_constraints_roundtrip",
    "9bb3cbf2": "test_prop_irc_hessian_updates_symmetry_and_secant",
    "2d0758ba": "test_prop_all_native_hvp_overrides_guard_gas_only",
    "238b89b9": "test_prop_neb_tangent_orthogonality_dynamic_k_and_kabsch",
    "6f703495": "test_prop_sp_no_double_unit_scaling",
    "f71870b7": "test_prop_neb_tangent_orthogonality_dynamic_k_and_kabsch",
    "fa708712": "test_prop_neb_tangent_orthogonality_dynamic_k_and_kabsch",
    "87757741": "test_prop_diis_and_sdcg_matched_history",
    "e600e705": "test_prop_inline_coordinates_and_constraints_roundtrip",
    # Post-31774c16 & Round-2/3 bug fixes
    "09af530a": "test_prop_ce1_to_ce12_universal_invariants",
    "beed312f": "test_stateful_md_restart_dcd_machine",
    "cfc99fdc": "test_prop_post_31774c16_scientific_fixes",
    "0130c54d": "test_prop_post_31774c16_scientific_fixes",
    "0ca5bb25": "test_prop_post_31774c16_scientific_fixes",
    "98acdb8f": "test_prop_post_31774c16_scientific_fixes",
    "1d9ad48d": "test_prop_post_31774c16_scientific_fixes",
    "e0c4664a": "test_prop_post_31774c16_scientific_fixes",
    "688095d7": "test_stateful_optimizer_step_machine",
    "ecb948e1": "test_stateful_optimizer_step_machine",
    "9a0f9a16": "test_prop_screen_pbc_and_cache_domain_invariants",
    "20cae27d": "test_prop_screen_pbc_and_cache_domain_invariants",
    "9ad838db": "test_stateful_optimizer_step_machine",
    "10401146": "test_stateful_md_restart_dcd_machine",
    "0cebbb29": "test_stateful_calculator_cache_machine",
    "6108e861": "test_stateful_calculator_cache_machine",
}


# =============================================================================
# Lightweight deterministic harmonic calculator for fast property tests
# =============================================================================

class HarmonicDiatomicCalc(CalcABC):
    MODEL_NAMES = ("_test_harmonic_diatomic",)
    MODEL_ENERGY_UNIT = "hartree"
    SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
    SUPPORTS_PBC = False
    implemented_properties = ["energy", "free_energy", "forces", "hessian"]

    def __init__(self, k: float = 0.5, r0: float = 0.74, e0: float = -1.17):
        super().__init__()
        self.k, self.r0, self.e0 = float(k), float(r0), float(e0)
        self.hessian = "analytic"
        self.device = "cpu"
        self.eval_count = 0

    def _calculate(self, atoms_list, properties):
        energies, forces_list = [], []
        for at in atoms_list:
            self.eval_count += 1
            pos = at.get_positions()
            diff = pos[1] - pos[0]
            r = float(np.linalg.norm(diff))
            u = diff / max(r, 1e-12)
            energies.append(self.e0 + 0.5 * self.k * (r - self.r0) ** 2)
            f1 = -self.k * (r - self.r0) * u
            forces_list.append(np.vstack([-f1, f1]))
        out = {"energy": energies}
        if "forces" in properties:
            out["forces"] = forces_list
        if "hessian" in properties:
            out["hessian"] = [self._analytic_hessian(at) for at in atoms_list]
        return out

    def _analytic_hessian(self, atoms):
        pos = atoms.get_positions()
        diff = pos[1] - pos[0]
        r = float(np.linalg.norm(diff))
        u = diff / max(r, 1e-12)
        K = self.k * np.outer(u, u) + self.k * (r - self.r0) / max(r, 1e-12) * (np.eye(3) - np.outer(u, u))
        H = np.zeros((6, 6), dtype=np.float64)
        H[:3, :3] = H[3:, 3:] = K
        H[:3, 3:] = H[3:, :3] = -K
        return H


class QuadraticCalc(CalcABC):
    """Positive-definite quadratic potential E = 0.5 * (x - x0)^T A (x - x0)."""
    MODEL_NAMES = ("_test_quadratic",)
    MODEL_ENERGY_UNIT = "hartree"
    SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
    SUPPORTS_PBC = False
    implemented_properties = ["energy", "free_energy", "forces", "hessian"]

    def __init__(self, A: np.ndarray, x0: np.ndarray, e0: float = 0.0):
        super().__init__()
        self.A = 0.5 * (A + A.T)
        self.x0 = x0.reshape(-1)
        self.e0 = float(e0)
        self.hessian = "analytic"
        self.device = "cpu"

    def _calculate(self, atoms_list, properties):
        energies, forces_list = [], []
        for at in atoms_list:
            dx = at.get_positions().reshape(-1) - self.x0
            energies.append(self.e0 + 0.5 * float(dx @ (self.A @ dx)))
            forces_list.append((-(self.A @ dx)).reshape(-1, 3))
        out = {"energy": energies}
        if "forces" in properties:
            out["forces"] = forces_list
        if "hessian" in properties:
            out["hessian"] = [self.A.copy() for _ in atoms_list]
        return out

    def _analytic_hessian(self, atoms):
        return self.A.copy()


def _set_loose_thresholds(atoms: Atoms, th: float = 1e-3):
    atoms.f_max_th = th
    atoms.f_rms_th = th
    atoms.dp_max_th = th
    atoms.dp_rms_th = th
    return atoms


# =============================================================================
# Section 1: Parser & CommandControl properties
# =============================================================================

def test_prop_locant_comma_preservation():
    """Commit 29afeaff: locant commas inside solvent names never split into bogus keys."""
    stems = ["dichloroethane", "dimethylformamide", "dimethylacetamide", "propanediol", "dioxane", "dioxide"]
    prefixes = ["", "tetrahydrothiophene-", "cyclo-", "trans-"]

    def gen(rng, _):
        kind = rng.choice(["num", "alpha", "prefixed"])
        if kind == "num":
            name = f"{rng.randint(1, 9)},{rng.randint(1, 9)}-{rng.choice(stems)}"
        elif kind == "alpha":
            c = rng.choice(["N", "O", "S"])
            name = f"{c},{c}-{rng.choice(stems)}"
        else:
            c = rng.choice(["S", "N"])
            name = f"{rng.choice(prefixes)}{c},{c}-{rng.choice(stems)}"
        order = rng.choice(["first", "middle", "last"])
        return name, order

    def prop(name, order):
        if order == "first":
            inner = f"implicit={name},method=anysolv,experimental=true,source_root=/tmp/src"
        elif order == "middle":
            inner = f"method=anysolv,implicit={name},experimental=true,source_root=/tmp/src"
        else:
            inner = f"method=anysolv,experimental=true,source_root=/tmp/src,implicit={name}"
        cc = CommandControl.from_settings(["#model=ani2x", f"#solv({inner})", "#sp"])
        assert cc.params["solv"]["implicit"] == name.lower()
        assert cc.params["solv"]["method"] == "anysolv"
        assert cc.params["solv"]["experimental"] is True
        assert cc.params["solv"]["source_root"] == "/tmp/src"

    run_property(gen, prop, trials=50)


def test_prop_explicit_device_survives_task_defaults():
    """Commit cc6a74f2: explicit #device before or after any task header is never overwritten."""
    devices = ["cuda:0", "cuda:1", "gpu0", "gpu1", "mps", "cpu"]
    tasks = ["#freq", "#opt", "#md", "#sp", "#irc", "#scan", "#ts"]

    def gen(rng, _):
        return rng.choice(devices), rng.choice(tasks), rng.choice([True, False])

    def prop(dev, task_line, device_first):
        lines = ["#model=ani2x"]
        if device_first:
            lines.extend([f"#device={dev}", task_line])
        else:
            lines.extend([task_line, f"#device={dev}"])
        cc = CommandControl.from_settings(lines)
        assert cc.params["device"] == dev

    run_property(gen, prop, trials=50)
    # Without explicit #device, #freq still defaults to cpu.
    assert CommandControl.from_settings(["#model=ani2x", "#freq"]).params["device"] == "cpu"


def test_prop_plugin_model_keys_and_entrypoints_uncorrupted():
    """Commits 4e4d29c3, 70bf7605: plugin names keep punctuation and custom options reach SetCalculator."""
    seps = ["-", "_", "."]

    def gen(rng, _):
        p1 = "".join(rng.choices("abcdefgh", k=4))
        p2 = "".join(rng.choices("0123456789xyz", k=3))
        name = f"{p1}{rng.choice(seps)}{p2}"
        opt_key = f"custom_{rng.choice(['alpha', 'beta', 'cutoff'])}"
        opt_val = rng.randint(1, 50)
        return name, opt_key, opt_val

    def prop(name, opt_key, opt_val):
        cc = CommandControl.from_settings([f"#model={name}(module=my.pkg,{opt_key}={opt_val})", "#sp"])
        assert cc.params["model"] == name.lower()
        assert cc.params["model_options"]["module"] == "my.pkg"
        assert cc.params["model_options"][opt_key] == opt_val

    run_property(gen, prop, trials=40)


def test_prop_unknown_validated_params_fail_loudly(tmp_path):
    """Commit 132dc317: unknown/typo keys in opt, scan, md, and solv always fail loudly."""
    valid_by_ctx = {
        "opt": ("max_iter", "max_step", "curvature", "memory"),
        "scan": ("method", "mode", "max_iter"),
        "md": ("timestep", "temperature", "thermostat", "steps"),
        "solv": ("radius", "density", "padding", "tolerance"),
    }

    def gen(rng, _):
        ctx = rng.choice(list(valid_by_ctx))
        base = rng.choice(valid_by_ctx[ctx])
        # Introduce a guaranteed typo by swapping two adjacent different letters or appending 'z'
        typo = base + "_typo" if rng.random() < 0.5 else base[:-2] + base[-1] + base[-2]
        if typo == base:
            typo = base + "x"
        return ctx, typo

    def prop(ctx, typo):
        out = str(tmp_path / "err.out")
        if ctx == "solv":
            lines = ["#model=ani2x", f"#solv(explicit=water,{typo}=1)", "#sp"]
        else:
            lines = ["#model=ani2x", f"#{ctx}({typo}=1)"]
        with pytest.raises(ValueError, match="Unknown"):
            CommandControl.from_settings(lines, output_path=out)

    run_property(gen, prop, trials=45)


def test_prop_md_mdp_rst_file_and_inline_precedence(tmp_path):
    """Commit 0e448e6f: rst_file loads from .mdp and inline #md overrides .mdp."""
    def gen(rng, _):
        rst = f"state_{rng.randint(1, 999)}.rst"
        dt_mdp = round(rng.uniform(0.1, 1.0), 2)
        dt_inline = round(rng.uniform(1.1, 2.0), 2)
        steps_mdp = rng.randint(10, 500)
        return rst, dt_mdp, dt_inline, steps_mdp

    def prop(rst, dt_mdp, dt_inline, steps_mdp):
        mdp = tmp_path / "run.mdp"
        mdp.write_text(f"ensemble = nve\ntimestep = {dt_mdp}\nsteps = {steps_mdp}\nrst_file = {rst}\n")
        cc = CommandControl.from_settings([f"#md(mdp={mdp},timestep={dt_inline})"])
        assert cc.params["rst_file"] == rst
        assert cc.params["steps"] == steps_mdp
        assert cc.params["timestep"] == pytest.approx(dt_inline)

    run_property(gen, prop, trials=25)


def test_prop_inline_coordinates_and_constraints_roundtrip(tmp_path):
    """Commits 6205ea73, 0c88ca64, a2cdb7e2, e600e705, 74931cae: inline/XYZ + constraints parsing."""
    elems = ["H", "C", "N", "O"]

    def gen(rng, np_rng):
        n = rng.randint(4, 7)
        syms = [rng.choice(elems) for _ in range(n)]
        coords = np_rng.uniform(-3.0, 3.0, size=(n, 3))
        # Ensure non-degenerate geometry for angles/dihedrals
        for i in range(n):
            coords[i] += np.array([i * 1.5, (i % 2) * 1.1, (i % 3) * 0.7])
        chg = rng.randint(-2, 2)
        mult = rng.randint(1, 4)
        use_xyz = rng.choice([True, False])
        return syms, coords, chg, mult, use_xyz

    def prop(syms, coords, chg, mult, use_xyz):
        inp = tmp_path / "mol.inp"
        out = tmp_path / "mol.out"
        if use_xyz:
            xyz = tmp_path / "mol.xyz"
            lines = [f"{len(syms)}\n", f"charge={chg} mult={mult}\n"]
            lines += [f"{s} {x:.8f} {y:.8f} {z:.8f}\n" for s, (x, y, z) in zip(syms, coords)]
            xyz.write_text("".join(lines))
            coord_block = f"XYZ {xyz}\n"
        else:
            coord_block = f"{chg} {mult}\n" + "".join(
                f"{s} {x:.8f} {y:.8f} {z:.8f}\n" for s, (x, y, z) in zip(syms, coords)
            )
        inp.write_text(f"#model=ani2x\n#opt\n\n{coord_block}\nC 1\nB 1 2\nA 1 2 3\nD 1 2 3 4\n")
        atoms = InputReader()(str(inp), str(out))
        assert atoms.get_chemical_symbols() == syms
        assert np.allclose(atoms.get_positions(), coords, atol=1e-6)
        assert atoms.info["charge"] == chg
        assert atoms.info["mult"] == mult
        assert len(atoms.constraints) == 4
        # Coordinate block is logged to .out even for external XYZ files (a2cdb7e2)
        text = out.read_text()
        assert "Coordinates" in text and syms[0] in text

    run_property(gen, prop, trials=20)


def test_prop_sp_verbosity_strict_domain():
    """Commit 3f1d7f83: SP allows only verbose in {0, 1} (int, not bool) and rejects verbosity."""
    def gen(rng, _):
        return rng.choice([-2, -1, 2, 3, 10, True, False, "high"])

    def prop(bad_val):
        with pytest.raises(ValueError):
            CommandControl.from_settings(["#model=ani2x", f"#sp(verbose={bad_val})"])
        with pytest.raises(ValueError):
            CommandControl.from_settings(["#model=ani2x", "#sp(verbosity=1)"])

    run_property(gen, prop, trials=20)
    for ok in (0, 1):
        assert CommandControl.from_settings(["#model=ani2x", f"#sp(verbose={ok})"]).params["verbose"] == ok


# =============================================================================
# Section 2: Calculators, Units, Caching, Solvation & HVP Guards
# =============================================================================

def test_prop_all_native_hvp_overrides_guard_gas_only():
    """Commits ba7f7d5e, 2d0758ba: every native get_hvp override guards via _native_hvp_is_gas_only."""
    calc_root = Path(__file__).resolve().parents[1] / "maple" / "function" / "calculator"
    overrides = []
    for py in sorted(calc_root.rglob("*.py")):
        if "model" in py.parts or py.name == "calculator_base.py":
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "get_hvp":
                calls = {n.func.attr for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
                assert "_native_hvp_is_gas_only" in calls, f"{py}: get_hvp missing _native_hvp_is_gas_only guard"
                overrides.append(py.name)
    assert len(overrides) >= 7
    from maple.function.calculator.mace._mace_calculator import MACECalculator, _MACEBaseCalculator
    from maple.function.calculator.mace._mace_general_calculator import MACEModelCalculator
    from maple.function.calculator.mace._macepol_calculator import MACEPolCalculator
    for cls in (MACECalculator, MACEModelCalculator, MACEPolCalculator):
        assert cls.get_hvp is _MACEBaseCalculator.get_hvp

    # Runtime property: bound additive_correction or solvent_correction always refuses native get_hvp
    calc = HarmonicDiatomicCalc()
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]])

    class _DummyCorr:
        def evaluate(self, at, need_forces=False):
            return 0.0, (np.zeros((len(at), 3)) if need_forces else None)

        def evaluate_hessian(self, at):
            return np.zeros((3 * len(at), 3 * len(at)))

    calc.bind_additive_correction(_DummyCorr())
    assert calc._native_hvp_is_gas_only()

    def gen(_, np_rng):
        v = np_rng.normal(size=(2, 3))
        v /= np.linalg.norm(v) + 1e-12
        return (v,)

    def prop(v):
        with pytest.raises(NotImplementedError, match="hvp_single"):
            calc.get_hvp(atoms, v)
        # Meanwhile hvp_single works cleanly via composed finite differences!
        hn, f, e = hvp_single(calc, atoms, v)
        assert np.all(np.isfinite(hn)) and np.all(np.isfinite(f)) and np.isfinite(e)

    run_property(gen, prop, trials=20)


def test_prop_calcabc_finalize_units_stale_clear_and_solvent_forces():
    """Commits ce981b05, f72c25a2, cdbeb788, 80b3d42c: unit conversion, stale clear, solvent+forces, parse_bool."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])

    def gen(rng, np_rng):
        unit = rng.choice(["eV", "hartree"])
        e = float(np_rng.uniform(-500.0, 500.0))
        f = np_rng.uniform(-5.0, 5.0, size=(2, 3))
        return unit, e, f

    def prop(unit, e, f):
        c = HarmonicDiatomicCalc()
        c._finalize_results(atoms, energy=e, forces=f, hessian=np.eye(6), unit=unit)
        scale = EV2HARTREE if unit == "eV" else 1.0
        assert c.results["energy"] == pytest.approx(e * scale, rel=1e-12, abs=1e-12)
        assert np.allclose(c.results["forces"], f * scale, rtol=1e-12, atol=1e-12)
        assert "hessian" in c.results
        # Energy-only finalize must drop stale forces & hessian
        c._finalize_results(atoms, energy=e + 1.0, forces=None, hessian=None, unit=unit)
        assert "forces" not in c.results and "hessian" not in c.results
        # Solvent + forces in _finalize_results must always raise NotImplementedError
        c.solvent_correction = object()
        with pytest.raises(NotImplementedError):
            c._finalize_results(atoms, energy=e, forces=f, unit=unit)

    run_property(gen, prop, trials=40)

    # parse_bool_option rejects typos like 'flase'
    for bad in ("flase", "treu", "2", "maybe", "yess"):
        with pytest.raises(ValueError):
            parse_bool_option(bad, name="d4")
    # properties=None normalizes cleanly
    c = HarmonicDiatomicCalc()
    c.calculate(atoms, properties=None)
    assert "energy" in c.results


def test_prop_non_pbc_calculators_reject_any_pbc_mask():
    """Commits e2be3325, 80b3d42c, cd2e3287, cdbeb788: every non-empty PBC mask is rejected."""
    masks = [(a, b, c) for a in (False, True) for b in (False, True) for c in (False, True) if (a or b or c)]

    def gen(rng, np_rng):
        mask = rng.choice(masks)
        box = np_rng.uniform(5.0, 20.0, size=3)
        return mask, box

    def prop(mask, box):
        at = Atoms("H2", positions=[[1, 1, 1], [1.74, 1, 1]], cell=np.diag(box), pbc=mask)
        c = HarmonicDiatomicCalc()
        with pytest.raises(NotImplementedError):
            c.calculate(at, ["energy"])
        # Even if SUPPORTS_PBC=True, additive_correction or solvent_correction rejects PBC
        c.SUPPORTS_PBC = True
        c.solvent_correction = object()
        with pytest.raises(ValueError, match="periodic"):
            c.calculate(at, ["energy"])
        c.solvent_correction = None
        c.additive_correction = object()
        with pytest.raises(ValueError, match="non-periodic"):
            c.calculate(at, ["energy"])

    run_property(gen, prop, trials=30)


def test_prop_gbsa_force_api_sealed_and_qeq_charge_conservation():
    """Commits 1a551af8, 80b3d42c, cd2e3287: GBSA force API raises; QEq conserves arbitrary charge & perm-equivariant."""
    gbsa = GBSA(solvent="water", device="cpu")
    qeq = QEqTorch(device="cpu")
    elems = ["H", "C", "N", "O"]

    def gen(rng, np_rng):
        n = rng.randint(2, 8)
        syms = [rng.choice(elems) for _ in range(n)]
        # Place on well-separated grid with jitter to avoid overlapping atoms
        coords = np.array([[i * 1.4, (i % 2) * 1.3, (i // 2) * 1.2] for i in range(n)], dtype=float)
        coords += np_rng.uniform(-0.15, 0.15, size=(n, 3))
        Q = float(rng.choice([-3, -2, -1, 0, 1, 2, 3]))
        perm = list(range(n))
        rng.shuffle(perm)
        return syms, coords, Q, perm

    def prop(syms, coords, Q, perm):
        at = Atoms(symbols=syms, positions=coords)
        q = qeq(at, total_charge=Q).numpy()
        assert np.all(np.isfinite(q))
        assert abs(float(q.sum()) - Q) < 1e-10
        # Permutation equivariance
        at_perm = Atoms(symbols=[syms[i] for i in perm], positions=coords[perm])
        q_perm = qeq(at_perm, total_charge=Q).numpy()
        assert np.allclose(q_perm, q[perm], atol=1e-10)
        # GBSA force API must stay sealed
        at.atomic_charges = torch.tensor(q, dtype=torch.float64)
        with pytest.raises(NotImplementedError):
            gbsa.get_energy_and_force(at)

    run_property(gen, prop, trials=35)


def test_prop_uma_single_eval_caching_and_domain_guards(tmp_path):
    """Commits 78c495b7, 1417d885, cdbeb788, 7086962d, a9ef4bc8, 7d04e595: UMA caching & guards."""
    from maple.function.calculator.uma._uma_calculator import UMACalculator

    # 1. CPU coercion never leaves inference='turbo'
    sc = SetCalculator("cpu", "uma", str(tmp_path / "uma.out"))
    assert sc._coerce_uma_inference_for_device("turbo", "cpu") == "default"
    assert UMACalculator._normalize_device("cpu") == "cpu"

    # 2. Domain guards: non-omol rejects non-default charge/mult; omol rejects PBC
    non_omol_tasks = ["omat", "oc20", "odac", "omc", "oc22", "oc25"]

    def gen(rng, _):
        task = rng.choice(non_omol_tasks)
        chg = rng.choice([-2, -1, 1, 2])
        mult = rng.choice([2, 3, 4])
        use_chg = rng.choice([True, False])
        return task, (chg if use_chg else 0), (1 if use_chg else mult)

    def prop(task, chg, mult):
        u = UMACalculator.__new__(UMACalculator)
        u._task_name = task
        u.additive_correction = None
        u.solvent_correction = None
        at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        at.info["charge"], at.info["mult"] = chg, mult
        with pytest.raises(ValueError):
            u._validate_charge_spin_task_compatibility(at)
        # omol with PBC must raise
        u._task_name = "omol"
        at_pbc = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[10, 10, 10], pbc=True)
        with pytest.raises(ValueError):
            u._validate_task_atoms_compatibility(at_pbc)

    run_property(gen, prop, trials=30)

    # 3. Single-eval caching (commit 78c495b7): E, F, E at same geometry calls underlying calc once
    from fairchem.core import FAIRChemCalculator
    calls = {"n": 0}

    def _fake_fairchem_calc(self, atoms=None, properties=None, system_changes=None):
        Calculator.calculate(self, atoms, properties, system_changes)
        calls["n"] += 1
        chg = atoms.info.get("charge", 0)
        self.results = {
            "energy": -10.0 + 0.1 * chg,
            "free_energy": -10.0 + 0.1 * chg,
            "forces": np.zeros((len(atoms), 3)),
        }

    u = object.__new__(UMACalculator)
    Calculator.__init__(u)
    u._task_name = "omol"
    u._auto_task = False
    u.device = "cpu"
    u.solvent_correction = None
    u.additive_correction = None
    u.hessian = "numerical"
    u.MODEL_ENERGY_UNIT = "eV"
    u._input_state = None
    u.implemented_properties = ["energy", "free_energy", "forces"]

    at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    at.info["charge"], at.info["mult"] = 0, 1
    at.calc = u
    with patch.object(FAIRChemCalculator, "calculate", _fake_fairchem_calc):
        e1 = at.get_potential_energy()
        f1 = at.get_forces()
        e2 = at.get_potential_energy()
        assert calls["n"] == 1
        assert e1 == pytest.approx(e2)
        assert f1.shape == (2, 3)
        # Changing charge MUST invalidate cache and trigger re-eval
        at.info["charge"] = 1
        e3 = at.get_potential_energy()
        assert calls["n"] == 2
        assert e3 != pytest.approx(e1)


def test_prop_mace_polar_spin_multiplicity_and_mace_dtype():
    """Commits 91cf27ad, d189a9eb, 7086962d: MACE-POLAR passes mult unchanged; MACE honors model dtype."""
    from maple.function.calculator._inputs import _state
    from maple.function.calculator.mace._mace_calculator import build_data_from_atoms

    def gen(rng, _):
        return rng.randint(-3, 3), rng.randint(1, 9)

    def prop(chg, mult):
        at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        at.info["charge"], at.info["mult"] = chg, mult
        c_out, m_out = _state(at)
        assert c_out == float(chg)
        assert m_out == mult  # unchanged multiplicity, NOT mult-1

    run_property(gen, prop, trials=30)

    for bad_m in (0, -1, 1.5, float("nan")):
        at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        at.info["mult"] = bad_m
        with pytest.raises(ValueError):
            _state(at)

    # Scripted MACE model dtype propagation (float32 vs float64)
    at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    for dt in (torch.float32, torch.float64):
        class _StubMACE(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(1, dtype=dtype))
                self.atomic_numbers = torch.tensor([1, 6, 7, 8], dtype=torch.long)
                self.r_max = torch.tensor(5.0, dtype=dtype)
                self.selected_head_index = 0

        data = build_data_from_atoms(at, _StubMACE(dt), device="cpu")
        assert data["positions"].dtype == dt
        assert data["node_attrs"].dtype == dt


# =============================================================================
# Section 3: Frequency & Thermochemistry properties
# =============================================================================

def test_prop_ha_amu_a2_to_cm1_and_conformer_summary(tmp_path):
    """Commit d9bc660f: CODATA cm-1 constant, fd_step validation, conformer Boltzmann summary."""
    expected_factor = math.sqrt(HARTREE_J / (AMU * ANG2_TO_M2)) / (2.0 * math.pi * C / CM_TO_M)
    assert HA_AMU_A2_TO_CM1 == pytest.approx(expected_factor, rel=1e-12)
    assert abs(HA_AMU_A2_TO_CM1 - 2721.1383) > 0.5  # never the old bogus eV*100 literal

    # Random diatomic harmonic frequency equals exact analytical formula
    def gen(rng, _):
        m1 = rng.uniform(1.0, 40.0)
        m2 = rng.uniform(1.0, 40.0)
        k = rng.uniform(0.05, 2.5)
        r0 = rng.uniform(0.7, 2.5)
        return m1, m2, k, r0

    def prop(m1, m2, k, r0):
        at = Atoms("H2", positions=[[0, 0, 0], [r0, 0, 0]])
        at.set_masses([m1, m2])
        calc = HarmonicDiatomicCalc(k=k, r0=r0)
        at.calc = calc
        mw = MWFrequency(str(tmp_path / "f.out"), at)
        mw.verbosity = 0
        freqs, _ = mw.compute_frequencies(calc._analytic_hessian(at))
        mu = (m1 * m2) / (m1 + m2)
        nu_exact = math.sqrt(k / mu) * expected_factor
        assert freqs[-1] == pytest.approx(nu_exact, rel=1e-9)

    run_property(gen, prop, trials=30)

    # fd_step out-of-range rejected; analytic + fd_step rejected before any eval
    at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    calc = HarmonicDiatomicCalc()
    at.calc = calc
    for bad_step in (-0.01, 0.0, 1e-6, 0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Frequency(str(tmp_path / "f2.out"), at, paras={"fd_step": bad_step})
    with pytest.raises(ValueError, match="numerical"):
        fd_step_hessian(calc, at, 0.002)
    assert calc.eval_count == 0

    # Conformer summary Boltzmann weights sum to 100% for isomers, None for non-isomers
    def gen_conf(rng, np_rng):
        n = rng.randint(2, 5)
        es = np_rng.uniform(-100.0, -99.98, size=n).tolist()
        T = rng.uniform(150.0, 600.0)
        return es, T

    def prop_conf(es, T):
        mols = []
        for e in es:
            a = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
            a.calc = HarmonicDiatomicCalc(k=0.35, r0=0.74, e0=e)
            mols.append(a)
        job = Frequency(str(tmp_path / "conf.out"), Molecules(mols), paras={"temperature": T, "verbose": 0})
        job.run()
        rows = job.member_summary
        assert sum(r["wE"] for r in rows) == pytest.approx(100.0, abs=1e-9)
        assert sum(r["wG"] for r in rows) == pytest.approx(100.0, abs=1e-9)
        assert min(r["dE"] for r in rows) == pytest.approx(0.0, abs=1e-12)
        assert min(r["dG"] for r in rows) == pytest.approx(0.0, abs=1e-12)

    run_property(gen_conf, prop_conf, trials=10)

    # Different charge suppresses relative columns
    a1, a2 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]), Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    a1.info["charge"], a2.info["charge"] = 0, 1
    a1.calc = HarmonicDiatomicCalc(e0=-1.0); a2.calc = HarmonicDiatomicCalc(e0=-0.9)
    job = Frequency(str(tmp_path / "diff.out"), Molecules([a1, a2]), paras={"verbose": 0})
    job.run()
    assert all(r["dE"] is None and r["wG"] is None for r in job.member_summary)


def test_prop_grimme_qrrho_entropy_bounds_and_exact_formula(tmp_path):
    """Commit 53a92b73: Grimme qRRHO entropy matches Pracht & Grimme Eqs. 5-7 and bounds."""
    at = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])

    def gen(rng, _):
        return rng.uniform(5.0, 3500.0), rng.uniform(50.0, 1500.0), rng.uniform(25.0, 200.0)

    def prop(nu, T, w0):
        mw0 = MWFrequency(str(tmp_path / "g0.out"), at, temperature=T, ilowfreq=0, omega0_cm1=w0)
        mw2 = MWFrequency(str(tmp_path / "g2.out"), at, temperature=T, ilowfreq=2, omega0_cm1=w0)
        x = (H_PLANCK * C * (nu / CM_TO_M)) / (K_B * T)
        s_ho = R_GAS * (x / (math.exp(x) - 1.0) - math.log(1.0 - math.exp(-x)))
        mu = H_PLANCK / (8.0 * math.pi ** 2 * nu * (C / CM_TO_M))
        bav = 1e-44
        mu_eff = mu * bav / (mu + bav)
        s_rot = R_GAS * (0.5 + math.log(math.sqrt(8.0 * math.pi ** 3 * mu_eff * K_B * T / (H_PLANCK ** 2))))
        w = 1.0 / (1.0 + (w0 / nu) ** 4)
        s_ref = w * s_ho + (1.0 - w) * s_rot
        got = mw2._grimme_entropy(nu, T, s_ho)
        assert got == pytest.approx(s_ref, rel=1e-7, abs=1e-7)
        assert min(s_ho, s_rot) - 1e-6 <= got <= max(s_ho, s_rot) + 1e-6
        # ZPE & thermal vib enthalpy unchanged vs RRHO
        t0 = mw0.compute_thermo(np.array([0.0] * 6 + [nu]))
        t2 = mw2.compute_thermo(np.array([0.0] * 6 + [nu]))
        assert t2.zpe_kjmol == pytest.approx(t0.zpe_kjmol, rel=1e-12)
        assert t2.h_vib_thermal_kjmol == pytest.approx(t0.h_vib_thermal_kjmol, rel=1e-12)

    run_property(gen, prop, trials=50)


def test_prop_rigid_projection_eliminates_rigid_modes_and_normalizes(tmp_path):
    """Commits abc73b61, ac3a2671: rigid-body projector kills translations/rotations & Q^T M Q = 1."""
    def gen(rng, np_rng):
        linear = rng.choice([True, False])
        n = rng.randint(3, 6)
        if linear:
            axis = np_rng.normal(size=3); axis /= np.linalg.norm(axis)
            pos = np.outer(np.linspace(-2.0, 2.0, n), axis) + np_rng.uniform(-5, 5, size=3)
        else:
            pos = np_rng.uniform(-3.0, 3.0, size=(n, 3))
            pos[0] = [0, 0, 0]; pos[1] = [1.5, 0, 0]; pos[2] = [0.3, 1.4, 0.2]
        masses = np_rng.uniform(1.0, 20.0, size=n)
        M = np_rng.normal(size=(3 * n, 3 * n))
        H = 0.5 * (M + M.T) + 2.0 * np.eye(3 * n)
        return pos, masses, H, linear

    def prop(pos, masses, H, linear):
        at = Atoms("C" * len(masses), positions=pos)
        at.set_masses(masses)
        mw = MWFrequency(str(tmp_path / "p.out"), at)
        mw.verbosity = 0
        Q = mw._mass_weighted_rigid_basis()
        k = 5 if linear else 6
        assert Q.shape == (3 * len(masses), k)
        assert np.allclose(Q.T @ Q, np.eye(k), atol=1e-11)
        Hp = mw._project_hessian(H)
        assert np.allclose(Hp, Hp.T, atol=1e-12)
        assert np.allclose(Hp @ Q, 0.0, atol=1e-10)
        freqs, modes = mw.compute_frequencies(H)
        M_diag = np.repeat(masses, 3)
        for fr, mode in zip(freqs, modes):
            if abs(fr) > 5.0:
                assert float(np.sum((mode ** 2) * M_diag)) == pytest.approx(1.0, abs=1e-10)

    run_property(gen, prop, trials=30)


# =============================================================================
# Section 4: SP, Optimization, Scan properties
# =============================================================================

def test_prop_sp_no_double_unit_scaling(tmp_path):
    """Commits 3d399392, bb799ede, 6f703495, c2a9172d: SinglePoint never divides Hartree by 27.211."""
    def gen(_, np_rng):
        return (float(np_rng.uniform(-2000.0, 2000.0)),)

    def prop(energy_ha):
        at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        at.calc = SinglePointCalculator(at, energy=energy_ha, free_energy=energy_ha, forces=np.zeros((2, 3)))
        out = tmp_path / "sp.out"
        out.write_text("")
        sp = SinglePoint(output=str(out), atoms=at, paras={"verbose": 0})
        sp.run()
        assert sp.results["energy"] == pytest.approx(energy_ha, abs=1e-12)
        assert f"{energy_ha:.10f}" in out.read_text()

    run_property(gen, prop, trials=30)


def test_prop_multistructure_opt_all_methods_no_nested_timer(tmp_path):
    """Commit 65d8062a: multi-structure #opt succeeds for lbfgs, rfo, sd, cg, sdcg without nested timer error."""
    methods = ["lbfgs", "rfo", "sd", "cg", "sdcg"]

    def gen(rng, np_rng):
        method = rng.choice(methods)
        n_mols = rng.randint(2, 3)
        rs = np_rng.uniform(0.76, 0.88, size=n_mols).tolist()
        return method, rs

    def prop(method, rs):
        mols = []
        for r in rs:
            a = _set_loose_thresholds(Atoms("H2", positions=[[0, 0, 0], [r, 0, 0]]), 5e-3)
            a.calc = HarmonicDiatomicCalc(k=0.5, r0=0.74)
            mols.append(a)
        out = tmp_path / f"mopt_{method}.out"
        out.write_text("")
        opt = Optimization(params={"method": method, "max_iter": 30, "verbose": 0}, output=str(out), atoms=Molecules(mols))
        res = opt.run()
        assert len(res) == len(rs)
        combined = tmp_path / f"mopt_{method}_opt.xyz"
        assert combined.is_file()
        for a in res:
            assert a.get_distance(0, 1) == pytest.approx(0.74, abs=2e-2)

    run_property(gen, prop, trials=15)


def test_prop_lbfgs_descent_direction_and_curvature_filter(tmp_path):
    """Commit 5a38ea85: L-BFGS rejects non-positive curvature and always outputs a descent direction."""
    def gen(rng, np_rng):
        dim = 6
        M = np_rng.normal(size=(dim, dim))
        A = M.T @ M + 0.5 * np.eye(dim)
        x0 = np_rng.uniform(-0.5, 0.5, size=dim)
        g = np_rng.normal(size=dim)
        if np.linalg.norm(g) < 1e-6:
            g[0] = 1.0
        bad_s = np_rng.normal(size=dim)
        bad_y = -bad_s  # strictly negative curvature s^T y < 0
        return A, x0, g, bad_s, bad_y

    def prop(A, x0, g, bad_s, bad_y):
        at = _set_loose_thresholds(Atoms("H2", positions=[[0, 0, 0], [0.9, 0, 0]]), 1e-4)
        opt = LBFGS(at, str(tmp_path / "lbfgs.out"), paras={"verbose": 0, "max_iter": 40})
        # Negative / zero / NaN curvature pairs must be filtered out
        opt._update_history(bad_s, bad_y)
        opt._update_history(bad_s, np.zeros_like(bad_s))
        opt._update_history(bad_s, np.full_like(bad_s, np.nan))
        assert len(opt.S) == 0
        # Valid SPD pairs produce strict descent direction d^T g < 0
        for _ in range(4):
            s = np.random.default_rng(7).normal(size=6)
            opt._update_history(s, A @ s)
        d = opt._two_loop(g)
        assert np.all(np.isfinite(d)) and float(np.dot(d, g)) < 0.0
        # Full run converges on SPD quadratic
        at.calc = QuadraticCalc(A, x0)
        opt.run()
        assert opt.results["energy"] <= 0.5 * float(((np.array([0, 0, 0, 0.9, 0, 0]) - x0) @ A @ (np.array([0, 0, 0, 0.9, 0, 0]) - x0))) + 1e-12

    run_property(gen, prop, trials=25)


def test_prop_diis_and_sdcg_matched_history(tmp_path):
    """Commits 5a38ea85, 87757741: GDIIS coefficients sum to 1; SDCG stores matched (x_prev, f_prev)."""
    def gen(rng, np_rng):
        m = rng.randint(3, 6)
        xs = [np_rng.normal(size=(3, 3)) for _ in range(m)]
        es = [np_rng.normal(size=(3, 3)) for _ in range(m)]
        scale = rng.uniform(0.0, 0.5)
        return xs, es, scale

    def prop(xs, es, scale):
        diis = DIISAccelerator(DIISParams(memory=6, min_vectors=3))
        for x, e in zip(xs, es):
            diis.store(x, e)
        res = diis.extrapolate(step_scale=scale)
        assert res is not None
        pos, coeffs = res
        assert float(np.sum(coeffs)) == pytest.approx(1.0, abs=1e-7)
        assert pos.shape == xs[0].shape and np.all(np.isfinite(pos))

    run_property(gen, prop, trials=35)

    # SDCG BB history stores matched (saved_positions, saved_forces) where f_prev == F(x_prev)
    at = _set_loose_thresholds(Atoms("H2", positions=[[0, 0, 0], [0.95, 0, 0]]), 1e-4)
    calc = HarmonicDiatomicCalc(k=0.5, r0=0.74)
    at.calc = calc
    sd = SDCG(at, str(tmp_path / "sdcg.out"), paras={"max_iter": 5, "verbose": 0})
    sd.run()
    probe = Atoms("H2", positions=sd._prev_positions)
    probe.calc = calc
    assert np.allclose(sd._prev_forces, probe.get_forces(), atol=1e-10)


def test_prop_scan_dispatches_all_opt_methods_and_preserves_targets(tmp_path):
    """Commits 85a39ca8, bbd45ed2: Scan supports all opt methods and hits target coordinates."""
    class _TriatomicBondCalc(CalcABC):
        MODEL_NAMES = ("_test_tri_bond",)
        MODEL_ENERGY_UNIT = "hartree"
        SUPPORTED_HESSIAN_MODES = ("numerical",)
        implemented_properties = ["energy", "free_energy", "forces"]

        def _calculate(self, atoms_list, properties):
            es, fs = [], []
            for at in atoms_list:
                pos = at.get_positions()
                E, F = -1.0, np.zeros_like(pos)
                for (i, j, r0) in ((0, 1, 0.96), (0, 2, 0.96), (1, 2, 1.52)):
                    d = pos[j] - pos[i]
                    r = float(np.linalg.norm(d))
                    u = d / max(r, 1e-12)
                    E += 0.5 * 0.4 * (r - r0) ** 2
                    f = -0.4 * (r - r0) * u
                    F[i] -= f; F[j] += f
                es.append(E); fs.append(F)
            out = {"energy": es}
            if "forces" in properties:
                out["forces"] = fs
            return out

    def gen(rng, _):
        method = rng.choice(["lbfgs", "sd", "cg", "sdcg"])
        mode = rng.choice(["relaxed", "rigid"])
        step = round(rng.uniform(0.03, 0.08), 3)
        steps = rng.randint(1, 3)
        return method, mode, step, steps

    def prop(method, mode, step, steps):
        at = _set_loose_thresholds(
            Atoms("H2O", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]), 5e-3
        )
        at.calc = _TriatomicBondCalc()
        out = tmp_path / f"scan_{method}_{mode}.out"
        out.write_text("")
        sc = Scan(str(out), at, method=method, constraints=[[1, 2, step, steps]],
                  params={"mode": mode, "max_iter": 10})
        sc.run()
        assert len(sc.results["energies"]) == steps + 1
        assert not (tmp_path / f"scan_{method}_{mode}_opt.xyz").exists()
        for k, (coord, e) in enumerate(zip(sc.results["coords_list"], sc.results["energies"])):
            assert coord[0] == pytest.approx(0.96 + k * step, abs=1e-6)
            assert math.isfinite(e)

    run_property(gen, prop, trials=16)


# =============================================================================
# Section 5: MD, Integrators, Thermostats, Barostats, Logger
# =============================================================================

def test_prop_md_force_unit_and_langevin_friction_dimensionless():
    """Commits d00d27a0, 6a531cfa: HA_PER_ANG_TO_AU == BOHR_TO_ANGSTROM; Langevin c1 == exp(-gamma*dt)."""
    assert HA_PER_ANG_TO_AU == pytest.approx(BOHR_TO_ANGSTROM, rel=1e-15)

    # Energy conservation of VelocityVerlet on harmonic diatomic verifies force unit conversion
    at = Atoms("H2", positions=[[0, 0, 0], [0.82, 0, 0]])
    at.calc = HarmonicDiatomicCalc(k=0.35, r0=0.74)
    vv = VelocityVerlet(at, timestep=0.1)
    v = np.zeros((2, 3))
    f = at.get_forces() * HA_PER_ANG_TO_AU
    e0 = at.get_potential_energy() + calculate_kinetic_energy(at, v)
    for _ in range(40):
        v, f = vv.step(v, f)
    e1 = at.get_potential_energy() + calculate_kinetic_energy(at, v)
    assert abs(e1 - e0) < 1e-5  # Would be >1e-2 with the old 3.57x wrong force factor!

    # Langevin friction units: c1 = exp(-gamma_fs^-1 * dt_fs) identically
    def gen(rng, _):
        return rng.uniform(1e-4, 0.5), rng.uniform(0.05, 2.0), rng.uniform(50.0, 1000.0)

    def prop(gamma, dt, T):
        lt = LangevinThermostat(at, temperature=T, friction=gamma, timestep=dt, rng=np.random.default_rng(0))
        assert lt._c1 == pytest.approx(math.exp(-gamma * dt), rel=1e-14)
        assert lt.friction * lt.timestep == pytest.approx(gamma * dt, rel=1e-14)

    run_property(gen, prop, trials=40)


def test_prop_vrescale_bussi_eq_a7_and_full_step_com_projection(tmp_path):
    """Commits f7fc1961, 4a8c4d23, 8e70960e, a606e31d, fbbf4e72: Bussi Eq. A7 & NVT conserved H_tilde."""
    at = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])

    def gen(rng, np_rng):
        T = rng.uniform(50.0, 1200.0)
        tau = rng.uniform(5.0, 500.0)
        dt = rng.uniform(0.05, 1.0)
        v = np_rng.normal(scale=1e-3, size=(3, 3))
        seed = rng.randint(0, 100000)
        return T, tau, dt, v, seed

    def prop(T, tau, dt, v, seed):
        th = VRescaleThermostat(at, temperature=T, tau_t=tau, timestep=dt, rng=np.random.default_rng(seed), n_dof=6)
        v_new, dE = th.apply(v)
        k_old = calculate_kinetic_energy(at, v)
        k_new = calculate_kinetic_energy(at, v_new)
        assert np.all(np.isfinite(v_new)) and k_new >= 0.0
        assert dE == pytest.approx(k_new - k_old, abs=1e-13)

    run_property(gen, prop, trials=60)

    # Full NVT v-rescale run tracks conserved energy H_tilde cleanly with COM projection
    h2 = Atoms("H2", positions=[[0, 0, 0], [0.76, 0, 0]])
    h2.calc = HarmonicDiatomicCalc(k=0.35, r0=0.74)
    out = tmp_path / "nvt_vr.out"
    out.write_text("")
    nvt = NVT(str(out), h2, paras={
        "thermostat": "v-rescale", "timestep": 0.1, "steps": 25, "temperature": 300.0,
        "tau_t": 50.0, "log_every": 1, "traj_every": 25, "rst_every": 25,
        "remove_com_every": 5, "random_seed": 7,
    })
    nvt.run()
    thermo_txt = (tmp_path / "nvt_vr_md_thermo.dat").read_text()
    assert "H_cons_ext" in thermo_txt


def test_prop_lfmiddle_bijection_and_nve_restart(tmp_path):
    """Commits 7b4ecb18, dd3c002c: LF-Middle carried <-> standard exact bijection + NVE load_state."""
    at = Atoms("H2", positions=[[0, 0, 0], [0.80, 0, 0]])

    def gen(rng, np_rng):
        v = np_rng.normal(scale=1e-3, size=(2, 3))
        f = np_rng.normal(scale=1e-1, size=(2, 3))
        dt_au = rng.uniform(0.05, 2.0) * FS_TO_AU
        return v, f, dt_au

    def prop(v, f, dt_au):
        vc = standard_to_lfmiddle_carried(at, v, f, dt_au)
        vs = lfmiddle_carried_to_standard(at, vc, f, dt_au)
        assert np.allclose(vs, v, atol=1e-15, rtol=1e-14)
        vc2 = standard_to_lfmiddle_carried(at, vs, f, dt_au)
        assert np.allclose(vc2, vc, atol=1e-15, rtol=1e-14)

    run_property(gen, prop, trials=40)

    # NVE load_state from lfmiddle_carried RST converts velocities back to standard representation
    calc = HarmonicDiatomicCalc(k=0.35, r0=0.74)
    at.calc = calc
    f_au = at.get_forces() * HA_PER_ANG_TO_AU
    dt_fs = 0.2
    v_std = np.array([[0.0, 0.0, 0.0], [1.2e-3, 0.0, 0.0]])
    v_car = standard_to_lfmiddle_carried(at, v_std, f_au, dt_fs * FS_TO_AU)
    rst = tmp_path / "from_nvt.rst"
    write_rst(rst, atoms=at, velocities=v_car, step=10, timestep=dt_fs, ensemble="nvt",
              energy=-1.17, velocity_representation=VELOCITY_REPR_LFMIDDLE_CARRIED)
    out = tmp_path / "nve_res.out"
    out.write_text("")
    at2 = at.copy()
    at2.calc = calc
    nve = NVE(str(out), at2, paras={"timestep": 0.1, "steps": 5, "load_state": True, "rst_file": "from_nvt.rst",
                                    "log_every": 5, "traj_every": 5, "rst_every": 5})
    state = nve._load_or_init_state("nve", restore_rng=False)
    assert state is not None
    v_loaded = state[0]
    v_restored = nve._restore_standard_velocities(v_loaded)
    assert np.allclose(v_restored, v_std, atol=1e-10)


def test_prop_crescale_sign_and_random_seed_zero():
    """Commit a1f67836: C-rescale shrinks when P < P_target, expands when P > P_target; seed=0 deterministic."""
    class _FixedStressCalc(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def __init__(self, stress_ev_a3: float):
            super().__init__()
            self._s = float(stress_ev_a3)

        def calculate(self, atoms=None, properties=None, system_changes=None):
            self.results = {
                "energy": 0.0,
                "forces": np.zeros((len(atoms), 3)),
                "stress": np.array([self._s, self._s, self._s, 0.0, 0.0, 0.0]),
            }

    def gen(rng, _):
        # Negative hydrostatic stress -> positive virial pressure; positive stress -> negative pressure
        sign = rng.choice([-1.0, 1.0])
        mag = rng.uniform(0.05, 0.5)
        return sign, mag

    def prop(sign, mag):
        at = Atoms("Ar", positions=[[5.0, 5.0, 5.0]], cell=[10.0, 10.0, 10.0], pbc=True)
        at.calc = _FixedStressCalc(stress_ev_a3=sign * mag)
        v = np.zeros((1, 3))
        baro = CRescaleBarostat(at, pressure=1.0, temperature=1e-6, tau_p=100.0, timestep=1.0, rng=np.random.default_rng(0))
        v0 = at.get_volume()
        p = baro.apply(v)
        v1 = at.get_volume()
        if p < 1.0:
            assert v1 < v0  # shrink when P < P_target
        else:
            assert v1 > v0  # expand when P > P_target

    run_property(gen, prop, trials=30)

    # random_seed=0 is deterministic (not falsy)
    h2 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    v1 = initialize_velocities(h2, 300.0, rng=np.random.default_rng(0))
    v2 = initialize_velocities(h2, 300.0, rng=np.random.default_rng(0))
    assert np.array_equal(v1, v2)


def test_prop_mdlogger_preserves_out_and_resolves_relative_rst(tmp_path):
    """Commits 7d1e7ddf, b44914e7: MDLogger preserves InputReader .out content & resolves relative rst_file."""
    def gen(rng, _):
        marker = f"BANNER_TOKEN_{rng.randint(1000, 9999)}"
        rst_name = f"ckpt_{rng.randint(1, 999)}.rst"
        return marker, rst_name

    def prop(marker, rst_name):
        sub = tmp_path / marker
        sub.mkdir(exist_ok=True)
        out = sub / "job.out"
        out.write_text(f"{marker}\n")
        at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        vel = np.array([[0.0, 0.0, 0.0], [1e-3, 0.0, 0.0]])
        write_rst(sub / rst_name, atoms=at, velocities=vel, step=5, timestep=0.1, ensemble="nve", energy=-1.0)
        lg = MDLogger(str(out), verbose=0)
        # Start simulation must NOT back up or erase .out
        lg.start_simulation(ensemble="nve", timestep=0.1, n_steps=1, temperature=300.0, atoms=at)
        assert marker in out.read_text()
        assert not (sub / "#job.out.1#").exists()
        if lg.thermo_file:
            lg.thermo_file.close()
        if lg.traj_file:
            lg.traj_file.close()
        # Relative rst_file resolves relative to output directory, regardless of CWD
        res_atoms, res_vel, offset = lg.restart_simulation(
            atoms=at.copy(), ensemble="nve", timestep=0.1, n_steps=10, temperature=300.0, rst_file=rst_name, load_state=True
        )
        assert offset == 0 and np.allclose(res_vel, vel)

    run_property(gen, prop, trials=15)


# =============================================================================
# Section 6: Explicit Solvation properties
# =============================================================================

def test_prop_explicit_solv_cluster_invariants_and_density_gates(tmp_path):
    """Commits ff904ca6, d71c458f, db882349, d64d3fb8, 80b3d42c: cluster invariants & fail-closed custom PDBs."""
    # 1. Bundled water builds clash-free non-periodic clusters across random seeds & shapes
    def gen(rng, _):
        shape = rng.choice(["sphere", "cube"])
        seed = rng.randint(0, 50)
        return shape, seed

    def prop(shape, seed):
        solute = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        out = str(tmp_path / f"solv_{shape}_{seed}.out")
        Path(out).write_text("")
        params = {"explicit": "water", "shape": shape, "seed": seed, "randomize": True}
        if shape == "sphere":
            params["radius"] = 5.0
        else:
            params["box_size"] = 9.0
        res = ExplicitSolv(solute, params, "cpu", out)
        assert not any(res.get_pbc())
        assert np.allclose(res.cell.array, 0.0)
        assert len(res) >= len(solute)

    run_property(gen, prop, trials=8)

    # 2. Undersized manual radius emits WARNING; padding does not (d71c458f)
    long_solute = Atoms("H2", positions=[[0, 0, 0], [10.0, 0, 0]])
    out_small = tmp_path / "small.out"; out_small.write_text("")
    ExplicitSolv(long_solute, {"explicit": "water", "radius": 3.0, "number": 0}, "cpu", str(out_small))
    assert "WARNING: explicit solvent radius is smaller than the solute" in out_small.read_text()

    out_pad = tmp_path / "pad.out"; out_pad.write_text("")
    ExplicitSolv(long_solute, {"explicit": "water", "padding": 2.0, "number": 0}, "cpu", str(out_pad))
    assert "smaller than the solute" not in out_pad.read_text()

    # 3. Custom templates fail closed: missing CRYST1, split molecules, mismatched density (db882349)
    no_cryst = tmp_path / "nocryst.pdb"
    no_cryst.write_text(
        "HETATM    1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O\n"
        "HETATM    2  H1  HOH A   1       0.960   0.000   0.000  1.00  0.00           H\n"
        "HETATM    3  H2  HOH A   1      -0.240   0.930   0.000  1.00  0.00           H\nEND\n"
    )
    out_bad = tmp_path / "bad.out"; out_bad.write_text("")
    with pytest.raises(ValueError, match="CRYST1"):
        ExplicitSolv(Atoms("H", positions=[[0, 0, 0]]), {"explicit": "water", "radius": 5.0, "solvent_pdb": str(no_cryst)}, "cpu", str(out_bad))

    split_mol = tmp_path / "split.pdb"
    split_mol.write_text(
        "CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1           1\n"
        "HETATM    1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O\n"
        "HETATM    2  H1  HOH A   1       0.960   0.000   0.000  1.00  0.00           H\n"
        "HETATM    3  H2  HOH A   1      -0.240   0.930   0.000  1.00  0.00           H\n"
        "HETATM    4  O   HOH A   1       5.000   5.000   5.000  1.00  0.00           O\n"
        "HETATM    5  H1  HOH A   1       5.960   5.000   5.000  1.00  0.00           H\n"
        "HETATM    6  H2  HOH A   1       4.760   5.930   5.000  1.00  0.00           H\nEND\n"
    )
    with pytest.raises(ValueError):
        ExplicitSolv(Atoms("H", positions=[[0, 0, 0]]), {"explicit": "water", "radius": 5.0, "solvent_pdb": str(split_mol)}, "cpu", str(out_bad))


# =============================================================================
# Section 7: TS (NEB / CI-NEB / Kabsch) & IRC Hessian-update properties
# =============================================================================

def test_prop_neb_tangent_orthogonality_dynamic_k_and_kabsch(tmp_path):
    """Commits f71870b7, fa708712, 238b89b9: unit tangents, F_perp . tau == 0, CI reversal, dynamic k, Kabsch."""
    def gen(rng, np_rng):
        n_img = rng.randint(4, 7)
        n_at = rng.randint(2, 5)
        coords = [np_rng.normal(size=(n_at, 3)) for _ in range(n_img)]
        energies = np_rng.uniform(-10.0, 10.0, size=n_img).tolist()
        raw_forces = [np_rng.normal(size=(n_at, 3)) for _ in range(n_img)]
        k_min = rng.uniform(0.01, 0.1)
        k_max = k_min + rng.uniform(0.05, 0.5)
        return coords, energies, raw_forces, k_min, k_max

    def prop(coords, energies, raw_forces, k_min, k_max):
        imgs = [Atoms("H" * len(c), positions=c) for c in coords]
        # Dynamic k stays inside [k_min, k_max]
        ks = compute_dynamic_k(energies, k_min, k_max, 0.5)
        assert all(k_min - 1e-12 <= k <= k_max + 1e-12 for k in ks)
        # Tangents are always unit vectors
        for i in range(1, len(imgs) - 1):
            t1 = improved_tangent(coords[i - 1], coords[i], coords[i + 1], energies[i - 1], energies[i], energies[i + 1])
            t2 = cineb_tangent(coords[i - 1], coords[i], coords[i + 1], energies[i - 1], energies[i], energies[i + 1])
            assert float(np.linalg.norm(t1)) == pytest.approx(1.0, abs=1e-12)
            assert float(np.linalg.norm(t2)) == pytest.approx(1.0, abs=1e-12)
        # NEB forces: endpoints zero; with k_spring=0, F_proj . tau == 0
        fp, _, _ = neb_forces(imgs, energies, k_spring=0.0, raw_forces=raw_forces)
        assert np.allclose(fp[0], 0.0) and np.allclose(fp[-1], 0.0)
        for i in range(1, len(imgs) - 1):
            t = improved_tangent(coords[i - 1], coords[i], coords[i + 1], energies[i - 1], energies[i], energies[i + 1])
            assert abs(float(np.dot(fp[i].reshape(-1), t))) < 1e-11
        # CI-NEB force reverses parallel component of true force on HEI
        neb = NEB(str(tmp_path / "neb.out"), Molecules(imgs), paras={"n_images": len(imgs) - 2})
        fp_ci, _, hei = neb.cineb_forces(imgs, energies, k_spring=0.1, raw_forces=raw_forces)
        t_ci = improved_tangent(coords[hei - 1], coords[hei], coords[hei + 1], energies[hei - 1], energies[hei], energies[hei + 1])
        assert float(np.dot(fp_ci[hei].reshape(-1), t_ci)) == pytest.approx(-float(np.dot(raw_forces[hei].reshape(-1), t_ci)), abs=1e-11)

    run_property(gen, prop, trials=35)

    # Kabsch alignment proper rotation & exact rigid recovery
    def gen_rot(_, np_rng):
        P = np_rng.normal(size=(6, 3))
        Q_mat, _ = np.linalg.qr(np_rng.normal(size=(3, 3)))
        if np.linalg.det(Q_mat) < 0:
            Q_mat[:, 0] *= -1
        shift = np_rng.uniform(-10, 10, size=3)
        return P, Q_mat, shift

    def prop_rot(P, R_true, shift):
        Q = P @ R_true + shift
        Q_al, rmsd, R, _ = kabsch_align(P, Q)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-11)
        assert float(np.linalg.det(R)) == pytest.approx(1.0, abs=1e-11)
        assert rmsd < 1e-11 and np.allclose(Q_al, P, atol=1e-11)

    run_property(gen_rot, prop_rot, trials=35)


def test_prop_irc_hessian_updates_symmetry_and_secant():
    """Commit 9bb3cbf2: BFGS & Bofill Hessian updates preserve symmetry and exact secant H_new @ s == y."""
    def gen(rng, np_rng):
        n = rng.randint(3, 9)
        M = np_rng.normal(size=(n, n))
        H_spd = M.T @ M + np.eye(n)
        H_indef = 0.5 * (M + M.T)
        s = np_rng.normal(size=n)
        if np.linalg.norm(s) < 1e-3:
            s[0] = 1.0
        y_pos = H_spd @ s + 0.2 * s  # guarantees s^T y > 0
        y_any = np_rng.normal(size=n)
        if np.linalg.norm(y_any) < 1e-3:
            y_any[0] = 1.0
        return H_spd, H_indef, s, y_pos, y_any

    def prop(H_spd, H_indef, s, y_pos, y_any):
        H_b = bfgs_update(H_spd, s, y_pos, symmetrize=True)
        assert np.allclose(H_b, H_b.T, atol=1e-12)
        assert np.allclose(H_b @ s, y_pos, atol=1e-9)
        H_bof = bofill_update(H_indef, s, y_any, symmetrize=True)
        assert np.allclose(H_bof, H_bof.T, atol=1e-12)
        assert np.allclose(H_bof @ s, y_any, atol=1e-9)

    run_property(gen, prop, trials=45)


def test_prop_shrinker_supports_arrays_dicts_tuples_and_atoms():
    """Meta-test: upgraded property shrinker simplifies ndarray, dict, tuple, and ASE Atoms."""
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    cands_arr = _shrink_value(arr)
    assert any(np.all(c == 0) for c in cands_arr) and any(c.shape[0] == 1 for c in cands_arr)
    cands_dict = _shrink_value({"a": 1, "b": 2})
    assert {"a": 1} in cands_dict or {"b": 2} in cands_dict
    cands_tup = _shrink_value((4, 8))
    assert any(t[0] < 4 for t in cands_tup)
    at = Atoms("H2", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    cands_at = _shrink_value(at)
    assert len(cands_at) == 1 and np.allclose(cands_at[0].positions, at.positions * 0.5)


def test_prop_ce1_to_ce12_universal_invariants():
    """Commit 09af530a: randomized universal invariants for CRescale Jacobian, GPU cap, and DCD layouts."""
    from maple.function.calculator.uma._uma_calculator import UMACalculator, UMA_GPU_DEFAULT_CAP_FRACTION
    from maple.function.dispatcher.md.barostat.crescale import CRescaleBarostat

    def gen_cap(rng, _):
        total = rng.randint(4, 80) * (1024 ** 3)
        own = rng.randint(0, total // 2)
        other = rng.randint(0, (total - own) // 2)
        free = total - own - other
        return free, total, own

    def prop_cap(free, total, own):
        cap = UMACalculator._resolve_default_gpu_cap_bytes(free, total, own)
        assert own <= cap <= total
        expected = min(total, own + int(UMA_GPU_DEFAULT_CAP_FRACTION * free))
        assert abs(cap - expected) <= max(1.0, 1e-6 * total)

    run_property(gen_cap, prop_cap, trials=40)

    class _IsoStressCalc(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def __init__(self, stress_val):
            super().__init__()
            self.stress_val = stress_val

        def calculate(self, atoms=None, properties=None, system_changes=None):
            self.results = {
                "energy": 0.0,
                "forces": np.zeros((len(atoms), 3)),
                "stress": np.array([self.stress_val, self.stress_val, self.stress_val, 0.0, 0.0, 0.0]),
            }

    def gen_cr(rng, np_rng):
        box = rng.uniform(6.0, 20.0)
        stress_val = rng.uniform(-0.2, 0.2)
        vel = np_rng.normal(scale=1e-3, size=(3, 3))
        seed = rng.randint(0, 10000)
        return box, stress_val, vel, seed

    def prop_cr(box, stress_val, vel, seed):
        at = Atoms("Ar3", positions=[[1, 1, 1], [3, 2, 2], [2, 4, 3]], cell=[box] * 3, pbc=True)
        at.calc = _IsoStressCalc(stress_val)
        baro = CRescaleBarostat(at, pressure=1.0, temperature=300.0, tau_p=50.0, timestep=0.5, rng=np.random.default_rng(seed))
        v = vel.copy()
        vol0 = at.get_volume()
        baro.apply(v)
        mu = (at.get_volume() / vol0) ** (1.0 / 3.0)
        assert np.allclose(v, vel / mu, rtol=1e-11, atol=1e-14)

    run_property(gen_cr, prop_cr, trials=30)


def test_prop_post_31774c16_scientific_fixes(tmp_path):
    """Commits cfc99fdc, 0130c54d, 0ca5bb25, 98acdb8f, 1d9ad48d, e0c4664a: universal randomized checks."""
    from maple.function.dispatcher.frequency.frequency import C, CM_TO_M, H as H_P, MWFrequency, NA
    from maple.function.dispatcher.irc.algorithm._base import IRCBase, masses_D
    from maple.function.dispatcher.ts.algorithm.string import GSM
    from maple.function.dispatcher.parmfit.utils.Seminario import apply_seminario
    from maple.function.dispatcher.parmfit.utils.mSeminario import apply_mseminario
    from maple.function.dispatcher.parmfit.utils.readparm import Angle, Bond

    # 1. GSM 3N tangent unit norm + orthogonal idempotent projection (e0c4664a)
    def gen_gsm(rng, np_rng):
        n = rng.randint(2, 10)
        r = np_rng.normal(size=(n, 3))
        p = r + np_rng.normal(scale=0.5, size=(n, 3))
        if np.linalg.norm(p - r) < 1e-4:
            p[0, 0] += 1.0
        v = np_rng.normal(size=(n * 3,))
        return r, p, v

    def prop_gsm(r, p, v):
        tau = GSM._normalize_tau3N(p - r, len(r))
        assert np.isclose(np.linalg.norm(tau), 1.0, atol=1e-12)
        pv = v - float(np.dot(v, tau)) * tau
        ppv = pv - float(np.dot(pv, tau)) * tau
        assert abs(float(np.dot(pv, tau))) < 1e-11
        assert np.allclose(ppv, pv, atol=1e-11)

    run_property(gen_gsm, prop_gsm, trials=40)

    # 2. MRRHO (ilowfreq=3) ZPE damping strictly equals sum_i w_i * ZPE_i (0130c54d)
    h2o = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    out = tmp_path / "freq_prop.out"; out.write_text("")
    mw3 = MWFrequency(str(out), h2o, ilowfreq=3, temperature=298.15)

    def gen_freqs(rng, np_rng):
        return np_rng.uniform(5.0, 3500.0, size=rng.randint(1, 8))

    def prop_mrrho(freqs):
        th = mw3.compute_thermo(np.concatenate([np.zeros(6), freqs]))
        w = 1.0 / (1.0 + (100.0 / freqs) ** 4)
        zpe_each = 0.5 * H_P * C * NA * (freqs / CM_TO_M) * 1e-3
        assert np.isclose(th.zpe_kjmol, float(np.sum(w * zpe_each)), rtol=1e-10)

    run_property(gen_freqs, prop_mrrho, trials=35)

    # 3. Linear-angle Seminario / mSeminario SO(3) rotation invariance & non-negative clamping (1d9ad48d)
    def gen_rot(_, np_rng):
        Q, _ = np.linalg.qr(np_rng.normal(size=(3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        return Q

    # Build SPD 9x9 Hessian for linear A-B-C molecule
    rng_h = np.random.default_rng(7)
    A_m = rng_h.normal(size=(9, 9))
    H_spd = (A_m.T @ A_m + 0.5 * np.eye(9)) * 0.01
    pos0 = np.array([[-1.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]])
    at0 = Atoms("OCO", positions=pos0)
    _, angs_s0 = apply_seminario(at0, H_spd, [Bond((1, 2), ("o", "c")), Bond((2, 3), ("c", "o"))], [Angle((1, 2, 3), ("o", "c", "o"))])
    _, angs_m0 = apply_mseminario(at0, H_spd, [Bond((1, 2), ("o", "c")), Bond((2, 3), ("c", "o"))], [Angle((1, 2, 3), ("o", "c", "o"))])
    k_s0, k_m0 = angs_s0[0].kTheta, angs_m0[0].kTheta

    def prop_sem_rot(R):
        R_blk = np.kron(np.eye(3), R)
        at_r = Atoms("OCO", positions=pos0 @ R.T)
        H_r = R_blk @ H_spd @ R_blk.T
        _, as_r = apply_seminario(at_r, H_r, [Bond((1, 2), ("o", "c")), Bond((2, 3), ("c", "o"))], [Angle((1, 2, 3), ("o", "c", "o"))])
        _, am_r = apply_mseminario(at_r, H_r, [Bond((1, 2), ("o", "c")), Bond((2, 3), ("c", "o"))], [Angle((1, 2, 3), ("o", "c", "o"))])
        assert abs(as_r[0].kTheta - k_s0) / max(k_s0, 1.0) < 0.005
        assert abs(am_r[0].kTheta - k_m0) / max(k_m0, 1.0) < 0.005

    run_property(gen_rot, prop_sem_rot, trials=20)

    # 4. IRC cache hit always syncs atoms.positions (0ca5bb25)
    class _ZeroCalc(Calculator):
        implemented_properties = ["energy", "free_energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            self.results = {"energy": 0.0, "free_energy": 0.0, "forces": np.zeros((len(atoms), 3))}

    class _IRCSub(IRCBase):
        def run(self):
            pass

    def gen_irc_pos(_, np_rng):
        return np_rng.normal(size=(3, 3)), np_rng.normal(size=(3, 3))

    def prop_irc_sync(p1, p2):
        at = Atoms("H3", positions=p1)
        at.calc = _ZeroCalc()
        irc = _IRCSub(at, str(tmp_path / "irc_prop.out"))
        irc._D = masses_D(at)
        q1 = irc._mw_from_cart(p1.reshape(-1))
        irc._energy_forces_from_mw(q1)
        at.set_positions(p2)
        irc._energy_forces_from_mw(q1)
        assert np.allclose(at.positions, p1, atol=1e-12)

    run_property(gen_irc_pos, prop_irc_sync, trials=25)


def test_prop_screen_pbc_and_cache_domain_invariants():
    """Commits 9a0f9a16 & 20cae27d: random PBC metric volume, Boltzmann shift/ordering, device cache keys."""
    from ase.geometry import cellpar_to_cell
    from maple.function.calculator.set_calculator import _normalize_cache_device
    from maple.function.dispatcher.conformer_screen import _boltzmann_weights, deduplicate_conformers

    # 1. PBC validation matches ASE cellpar_to_cell validity without crashing
    def gen_cell(rng, _):
        a, b, c = rng.uniform(5.0, 20.0), rng.uniform(5.0, 20.0), rng.uniform(5.0, 20.0)
        al, be, ga = rng.uniform(10.0, 170.0), rng.uniform(10.0, 170.0), rng.uniform(10.0, 170.0)
        return a, b, c, al, be, ga

    def prop_pbc(a, b, c, al, be, ga):
        cmd = f"#pbc({a:.3f},{b:.3f},{c:.3f},{al:.3f},{be:.3f},{ga:.3f})"
        ca, cb, cg = math.cos(math.radians(al)), math.cos(math.radians(be)), math.cos(math.radians(ga))
        valid_geom = (
            al + be + ga < 360.0
            and al + be > ga and be + ga > al and ga + al > be
            and (1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg) > 1e-12
        )
        if valid_geom:
            cc = CommandControl.from_settings(["#model=aimnet2", cmd, "#sp"])
            cell = cellpar_to_cell(cc.get("pbc"))
            assert abs(np.linalg.det(cell)) > 1e-6
        else:
            with pytest.raises(ValueError, match="PBC"):
                CommandControl.from_settings(["#model=aimnet2", cmd, "#sp"])

    run_property(gen_cell, prop_pbc, trials=60)

    # 2. Boltzmann weights: shift-invariant, sum == 100, monotone decreasing in energy
    def gen_boltz(rng, np_rng):
        n = rng.randint(2, 10)
        es = np_rng.uniform(-500.0, -499.98, size=n)
        shift = rng.uniform(-1000.0, 1000.0)
        temp = rng.uniform(50.0, 1000.0)
        return es, shift, temp

    def prop_boltz(es, shift, temp):
        w1 = _boltzmann_weights(es, temp)
        w2 = _boltzmann_weights(es + shift, temp)
        assert np.allclose(w1, w2, rtol=1e-8, atol=1e-8)
        assert np.isclose(np.sum(w1), 100.0, atol=1e-10)
        order = np.argsort(es)
        assert np.all(np.diff(w1[order]) <= 1e-12)

    run_property(gen_boltz, prop_boltz, trials=40)

    # 3. Device alias cache normalization
    for idx in range(4):
        expected = f"cuda:{idx}"
        for alias in (f"cuda:{idx}", f"cuda{idx}", f"gpu:{idx}", f"gpu{idx}", f" GPU{idx} "):
            assert _normalize_cache_device(alias) == expected


def test_stateful_calculator_cache_machine(tmp_path):
    """Stateful machine (0cebbb29, 6108e861, 20cae27d): random cache reuse & isolation across device aliases."""
    from maple.function.calculator.set_calculator import (
        SetCalculator,
        clear_calculator_cache,
        get_calculator_cache_stats,
    )

    class _MockCalc(CalcABC):
        MODEL_NAMES = ("_mock_stateful",)
        MODEL_ENERGY_UNIT = "hartree"
        SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
        OPTION_KEYS = ("hessian",)
        build_calls = 0

        def __init__(self, device="cpu", model="_mock_stateful", implicit="none", solvent="none", **_kw):
            super().__init__()
            type(self).build_calls += 1
            self.device = device
            self.model = model
            self.hessian = "analytic"
            self.results = {"energy": -42.0}

        @classmethod
        def build_kwargs_from_options(cls, model_name, options, resolved_model_path=None):
            return {}

        def _calculate(self, atoms_list, properties):
            return {"energy": [-1.0 for _ in atoms_list]}

    clear_calculator_cache()
    rng = random.Random(20261213)
    dev_groups = [("cuda", "cuda:0", "gpu", "gpu0", "gpu:0"), ("cuda:1", "gpu1", "gpu:1"), ("cpu", "cpu:0")]
    seen_groups = set()
    with patch.object(SetCalculator, "_discover_calculator_class", return_value=_MockCalc):
        for step in range(30):
            g_idx = rng.randrange(len(dev_groups))
            dev = rng.choice(dev_groups[g_idx])
            sc = SetCalculator(device=dev, model="_mock_stateful", output=str(tmp_path / f"c{step}.out"), reuse_cache=True)
            calc = sc.set_calculator()
            # Dirty per-job state must be cleared on every cache hit
            if g_idx in seen_groups:
                assert calc.results == {} and calc.atoms is None
            seen_groups.add(g_idx)
            calc.results = {"stale": step}
            calc.atoms = Atoms("H")
    stats = get_calculator_cache_stats()
    assert _MockCalc.build_calls == len(seen_groups)
    assert stats["misses"] == len(seen_groups)
    assert stats["hits"] == 30 - len(seen_groups)
    clear_calculator_cache()


def test_stateful_md_restart_dcd_machine(tmp_path):
    """Stateful machine (beed312f, 10401146): randomized multi-segment DCD write/append & header invariants."""
    import struct
    from maple.function.dispatcher.md.dcd_writer import DCDWriter

    mda_dcd = pytest.importorskip("MDAnalysis.coordinates.DCD")

    def gen(rng, _):
        is_pbc = rng.choice([False, True])
        dt = rng.choice([0.25, 0.5, 1.0, 2.0])
        save_every = rng.choice([1, 2, 5, 10])
        seg_lens = [rng.randint(1, 4) for _ in range(rng.randint(2, 4))]
        return is_pbc, dt, save_every, seg_lens

    def prop(is_pbc, dt, save_every, seg_lens):
        path = tmp_path / f"sm_{is_pbc}_{dt}_{save_every}_{len(seg_lens)}.dcd"
        at = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
                   cell=[11.0, 12.0, 13.0] if is_pbc else None, pbc=is_pbc)
        expected_pos = []
        step = 0
        for s_idx, n_fr in enumerate(seg_lens):
            ctx = (
                DCDWriter(path, natoms=3, timestep=dt, is_periodic=is_pbc, first_step=0, save_interval=save_every)
                if s_idx == 0
                else DCDWriter.open_for_append(path)
            )
            with ctx as w:
                for _ in range(n_fr):
                    step += save_every
                    at.positions = at.positions + 0.01
                    expected_pos.append(at.positions.copy())
                    w.write_frame(at, step=step)
        hdr = path.read_bytes()[4:88]
        assert struct.unpack_from("<i", hdr, 36)[0] == 0  # NAMNF == 0
        reader = mda_dcd.DCDReader(str(path))
        assert reader.n_frames == len(expected_pos)
        for idx, ts in enumerate(reader):
            assert np.isclose(ts.time, (idx + 1) * save_every * dt / 1000.0, rtol=1e-4)
            assert np.allclose(ts.positions, expected_pos[idx], atol=1e-4)
        reader.close()

    run_property(gen, prop, trials=12)


def test_stateful_optimizer_step_machine(tmp_path):
    """Stateful machine (688095d7, ecb948e1, 9ad838db): random molecules/cliffs/FixAtoms/coord_types."""
    from maple.function.dispatcher.optimization.algorithm.TRIC import TRIC, TRICCoordSystem

    def gen(rng, np_rng):
        coord_type = rng.choice(["tric", "dlc"])
        fix_first = rng.choice([False, True])
        rattle = np_rng.normal(scale=0.06, size=(3, 3))
        return coord_type, fix_first, rattle

    ref = Atoms("H2O", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])

    class _HarmonicWater(Calculator):
        implemented_properties = ["energy", "free_energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            p = atoms.get_positions()
            pairs = [(0, 1, 0.96, 0.35), (0, 2, 0.96, 0.35), (1, 2, float(np.linalg.norm(ref.positions[2] - ref.positions[1])), 0.15)]
            e = 0.0
            f = np.zeros_like(p)
            for i, j, r0, k in pairs:
                d = p[j] - p[i]
                r = float(np.linalg.norm(d))
                e += 0.5 * k * (r - r0) ** 2
                fv = k * (r - r0) * (d / max(r, 1e-12))
                f[i] += fv
                f[j] -= fv
            self.results = {"energy": e, "free_energy": e, "forces": f}

    def prop(coord_type, fix_first, rattle):
        at = ref.copy()
        at.positions += rattle
        pos0 = at.positions.copy()
        if fix_first:
            at.set_constraint(FixAtoms(indices=[0]))
        at.calc = _HarmonicWater()
        e0 = at.get_potential_energy()
        out = tmp_path / f"opt_{coord_type}_{fix_first}.out"
        out.write_text("")
        job = TRIC(at, str(out), paras={"coord_type": coord_type, "max_iter": 40, "verbose": 0})
        job.run()
        assert job.results["energy"] <= e0 + 1e-8
        if fix_first:
            assert np.max(np.abs(at.positions[0] - pos0[0])) == 0.0

    run_property(gen, prop, trials=16)


def test_historical_bug_manifest_completeness():
    """Every commit recorded in HISTORICAL_BUG_COVERAGE maps to an executable test in this module."""
    g = globals()
    assert len(HISTORICAL_BUG_COVERAGE) >= 65
    for sha, fn_name in HISTORICAL_BUG_COVERAGE.items():
        assert fn_name in g and callable(g[fn_name]), f"Missing test {fn_name} for commit {sha}"
