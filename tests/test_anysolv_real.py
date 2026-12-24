"""Opt-in real-model checks for #solv(method=anysolv) with UMA. CPU only.

    MAPLE_ANYSOLV_REAL=1
    MAPLE_UMA_CHECKPOINT=/path/to/uma checkpoint (native FAIR-Chem load)
    MAPLE_ANYSOLV_SOURCE_ROOT=/path/to/pinned AnySolv checkout (a4fa252e)
    MAPLE_ANYSOLV_MODEL=/path/to/model_moe.pt

Software/numerical consistency on water in methanol, not chemical validation:
composite = independently built gas + correction, forces = -dE/dx, analytic
composite Hessian = central differences, and SP/OPT/FREQ through maple.main.
"""

from __future__ import annotations

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

pytestmark = pytest.mark.skipif(
    os.environ.get("MAPLE_ANYSOLV_REAL") != "1",
    reason="real UMA + AnySolv models are opt-in (MAPLE_ANYSOLV_REAL=1)",
)

EV_PER_HARTREE = 27.211386245988
SOLVENT = "methanol"
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def paths(uma_checkpoint, anysolv_assets):
    source, model = anysolv_assets
    return {"uma": uma_checkpoint, "source": source, "model": model}


def water(positions=None):
    atoms = Atoms("OH2", positions=positions if positions is not None else [
        [0.0, 0.0, 0.1192620024085045],
        [0.0, 0.7632390260696411, -0.4770469963550568],
        [0.0, -0.7632390260696411, -0.4770469963550568]])
    atoms.info.update({"charge": 0, "mult": 1})
    return atoms


@pytest.fixture(scope="module")
def composite(paths, tmp_path_factory):
    from maple.function.calculator.set_calculator import SetCalculator

    output = tmp_path_factory.mktemp("anysolv") / "setcalc.out"
    calc = SetCalculator(
        "cpu", "uma", str(output), atoms=water(), implicit="anysolv", solvent=SOLVENT,
        model_options={"checkpoint_path": paths["uma"]},
        solvation_options={"method": "anysolv", "implicit": SOLVENT, "experimental": True,
                           "source_root": paths["source"], "model_path": paths["model"]},
    ).set_calculator()
    calc._banner = output.read_text()
    return calc


def energy_forces(calc, atoms):
    atoms = atoms.copy()
    atoms.info.update({"charge": 0, "mult": 1})
    atoms.calc = calc
    return float(atoms.get_potential_energy()), np.asarray(atoms.get_forces())


def test_banner_records_both_models(paths, composite):
    banner = composite._banner
    assert "gas model + AnySolv (additive)" in banner
    assert paths["uma"] in banner and "SHA256" in banner
    assert "a4fa252e9030e8b58f034d5af5b66f04d292fe7d" in banner


def test_composite_equals_independent_gas_plus_correction(paths, composite):
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    from maple.function.calculator.extra_correction.anysolv import AnySolvCorrection

    energy, forces = energy_forces(composite, water())
    predictor = load_predict_unit(paths["uma"], inference_settings="default", device="cpu")
    gas = water()
    gas.info.update({"charge": 0, "spin": 1})
    gas.calc = FAIRChemCalculator(predictor, task_name="omol")
    delta_e, delta_f = AnySolvCorrection(SOLVENT, paths["source"], paths["model"]).evaluate(water())
    assert delta_f is not None
    expected_e = float(gas.get_potential_energy()) / EV_PER_HARTREE + delta_e
    expected_f = np.asarray(gas.get_forces(), dtype=np.float64) / EV_PER_HARTREE + delta_f
    # Separate FP32 UMA instances agree to ~2e-9 Ha, ~3e-7 eV/A (measured 2026-12-01).
    assert abs(energy - expected_e) < 1e-8
    np.testing.assert_allclose(forces, expected_f, rtol=0, atol=5e-8)
    assert abs(delta_e) > 1e-3  # the correction is really there


def test_directional_finite_difference_matches_forces(composite):
    atoms = water()
    _, forces = energy_forces(composite, atoms)
    direction = forces / np.linalg.norm(forces)
    step = 0.01
    energies = [energy_forces(composite, water(atoms.positions + s * step * direction))[0]
                for s in (-1.0, 1.0)]
    measured = (energies[1] - energies[0]) / (2 * step)
    predicted = -float(np.sum(forces * direction))
    assert abs(measured - predicted) <= max(2e-4, 0.05 * abs(predicted))


def test_analytic_composite_hessian_matches_central_differences(composite):
    atoms = water()
    assert composite.hessian == "analytic"  # UMA default for conservative omol models
    analytic = composite.get_hessian(atoms)
    composite.hessian = "numerical"
    try:
        numerical = composite.get_hessian(atoms, delta=0.005)
    finally:
        composite.hessian = "analytic"
    np.testing.assert_allclose(analytic, analytic.T, rtol=0, atol=1e-12)
    relative = np.linalg.norm(analytic - numerical) / np.linalg.norm(analytic)
    assert relative < 5e-3, relative


def run_maple(tmp_path, name, text):
    (tmp_path / f"{name}.inp").write_text(text)
    env = dict(os.environ, PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES="")
    done = subprocess.run([sys.executable, "-m", "maple.main", f"{name}.inp"], cwd=tmp_path,
                          env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    return (tmp_path / f"{name}.out").read_text()


def header(paths, task, model_extra=""):
    return (f"#model=uma(checkpoint_path={paths['uma']}{model_extra})\n#device=cpu\n{task}\n"
            f"#solv(implicit={SOLVENT},method=anysolv,experimental=true,"
            f"source_root={paths['source']},model_path={paths['model']})\n\n")


def xyz_block(atoms):
    return "".join(f"{s} {x:.10f} {y:.10f} {z:.10f}\n"
                   for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions))


def test_public_sp_opt_freq(paths, composite, tmp_path):
    sp = run_maple(tmp_path, "sp", header(paths, "#sp") + "0 1\n" + xyz_block(water()))
    assert "gas model + AnySolv (additive)" in sp
    energy, _ = energy_forces(composite, water())
    printed = float(re.search(r"Energy: (-?\d+\.\d+) Hartree", sp).group(1))
    assert abs(printed - energy) < 1e-8

    opt = run_maple(tmp_path, "opt", header(paths, "#opt") + "0 1\n" + xyz_block(water()))
    assert "converged" in opt.lower()

    freq = run_maple(tmp_path, "freq", header(paths, "#freq") + "0 1\n" + xyz_block(water()))
    assert f"SOLVATED SURFACE (gas model + AnySolv, {SOLVENT})" in freq
    assert "Hessian: analytic (double autograd)" in freq

    fd = run_maple(tmp_path, "freq_fd", header(paths, "#freq(fd_step=0.005)", ",hessian=numerical")
                   + "0 1\n" + xyz_block(water()))
    assert "central differences of forces, step 0.005 Angstrom" in fd


def test_public_conformer_workflow_opt_then_freq_summary(paths, tmp_path):
    """Two water starts -> batched #opt -> combined opt_opt.xyz -> #freq -> G table.

    Both starts relax to the same minimum, so their G must agree. The batched
    L-BFGS path evaluates UMA through _calculate_batch, which adds AnySolv itself.
    """
    second = water([[0.0, 0.0, 0.10], [0.0, 0.80, -0.50], [0.0, -0.74, -0.46]])
    with (tmp_path / "starts.xyz").open("w") as handle:
        for index, atoms in enumerate((water(), second), start=1):
            handle.write(f"3\nframe {index}\n" + xyz_block(atoms))
    opt = run_maple(tmp_path, "opt", header(paths, "#opt(max_iter=500)\n#level=extratight")
                    + "XYZTRAJ 0 1 starts.xyz\n")
    assert opt.count("LBFGS converged at iteration") == 2, opt[-2000:]
    assert "Final frames of all 2 members written to" in opt
    text = run_maple(tmp_path, "freq", header(paths, "#freq") + "XYZTRAJ 0 1 opt_opt.xyz\n")
    assert "CONFORMER SUMMARY" in text
    rows = list(csv.DictReader((tmp_path / "freq_summary.csv").open()))
    assert [row["member"] for row in rows] == ["1", "2"]
    assert all(row["n_imag"] == "0" for row in rows)
    assert max(float(row["dG_kcal_mol"]) for row in rows) < 0.02
    assert sum(float(row["wG_percent"]) for row in rows) == pytest.approx(100.0)


def test_calcabc_backend_composition_and_analytic_hessian(paths, tmp_path):
    """AIMNet2 (CalcABC lifecycle) + AnySolv: E/F = independent sum; analytic H = central differences."""
    from maple.function.calculator.extra_correction.anysolv import AnySolvCorrection
    from maple.function.calculator.set_calculator import SetCalculator

    def build(implicit):
        options = {"method": "anysolv", "implicit": SOLVENT, "experimental": True,
                   "source_root": paths["source"], "model_path": paths["model"]}
        return SetCalculator(
            "cpu", "aimnet2", str(tmp_path / f"{implicit}.out"), atoms=water(),
            implicit=implicit, solvent=SOLVENT if implicit == "anysolv" else "none",
            model_options={"hessian": "analytic"},
            solvation_options=options if implicit == "anysolv" else {},
        ).set_calculator()

    composite, gas = build("anysolv"), build("none")
    energy, forces = energy_forces(composite, water())
    gas_energy, gas_forces = energy_forces(gas, water())
    delta_e, delta_f = AnySolvCorrection(SOLVENT, paths["source"], paths["model"]).evaluate(water())
    assert abs(energy - (gas_energy + delta_e)) < 1e-9
    np.testing.assert_allclose(forces, gas_forces + delta_f, rtol=0, atol=1e-9)

    atoms = water()
    analytic = composite.get_hessian(atoms)
    composite.calculate(atoms, ["energy", "hessian"])  # the C1 route: must equal get_hessian
    np.testing.assert_allclose(composite.results["hessian"], analytic, rtol=0, atol=1e-10)
    composite.hessian = "numerical"
    numerical = composite.get_hessian(atoms, delta=0.005)
    relative = np.linalg.norm(analytic - numerical) / np.linalg.norm(analytic)
    assert relative < 5e-3, relative


def test_speed_options_reproduce_the_reference_on_cpu(paths):
    """vmapped rows = row loop (FP32 summation order); TF32 has no effect on CPU."""
    from maple.function.calculator.extra_correction.anysolv import AnySolvCorrection

    atoms = water([[0.0, 0.05, 0.11], [0.0, 0.78, -0.47], [0.02, -0.75, -0.49]])
    reference = AnySolvCorrection(SOLVENT, paths["source"], paths["model"])
    chunked = AnySolvCorrection(SOLVENT, paths["source"], paths["model"], hessian_chunk=4)
    tf32 = AnySolvCorrection(SOLVENT, paths["source"], paths["model"], tf32=True)
    h_ref = reference.evaluate_hessian(atoms)
    h_chunk = chunked.evaluate_hessian(atoms)
    assert np.linalg.norm(h_chunk - h_ref) / np.linalg.norm(h_ref) < 1e-6
    np.testing.assert_array_equal(tf32.evaluate_hessian(atoms), h_ref)
    assert tf32.evaluate(atoms)[0] == reference.evaluate(atoms)[0]
    assert "vmapped blocks of 4 rows" in chunked.provenance["hessian_rows"]
