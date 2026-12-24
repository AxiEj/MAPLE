# -*- coding: utf-8 -*-
"""Tests for empirically verified strict-FP32 (TF32=off) GPU execution fast paths."""
from __future__ import annotations

import gc

import numpy as np
import pytest
import torch
from ase.build import molecule

from maple.function.calculator.aimnet._aimnet2_calculator import AIMNet2Calculator
from maple.function.calculator.extra_correction.anysolv import (
    SUPPORTED_ANYSOLV_EXECUTION_MODES,
    AnySolvCorrection,
)
from maple.function.read.command_control import CommandControl


def test_command_control_accepts_strict_fp32_modes():
    for mode in ("default", "turbo", "fp32_fast", "fp32_gpu", "fp32_turbo"):
        cc = CommandControl.from_settings([f"#model=uma(task=omol,inference={mode})", "#sp"])
        assert cc.get("model_options")["inference"] == mode

    with pytest.raises(ValueError, match="Unsupported UMA inference mode"):
        CommandControl.from_settings(["#model=uma(task=omol,inference=bogus_mode)", "#sp"])

    for em in SUPPORTED_ANYSOLV_EXECUTION_MODES:
        cc = CommandControl.from_settings([
            "#model=uma(task=omol)",
            f"#solv(method=anysolv,implicit=methanol,experimental=true,source_root=/tmp/fake,execution_mode={em})",
            "#sp",
        ])
        assert cc.get("solv")["execution_mode"] == em

    with pytest.raises(ValueError, match="Unsupported AnySolv execution_mode"):
        CommandControl.from_settings([
            "#model=uma(task=omol)",
            "#solv(method=anysolv,implicit=methanol,experimental=true,source_root=/tmp/fake,execution_mode=nope)",
            "#sp",
        ])


def test_uma_resolve_inference_settings_strict_fp32():
    from maple.function.calculator.uma._uma_calculator import UMACalculator

    st_fast = UMACalculator._resolve_inference_settings("fp32_fast", "cuda")
    assert st_fast.tf32 is False
    assert st_fast.activation_checkpointing is False
    assert st_fast.merge_mole is False
    assert st_fast.compile is False
    assert UMACalculator._default_hessian_mode(st_fast, False, "omol") == "analytic"

    st_gpu = UMACalculator._resolve_inference_settings("fp32_gpu", "cuda")
    assert st_gpu.tf32 is False
    assert st_gpu.merge_mole is True
    assert st_gpu.compile is False
    assert st_gpu.execution_mode == "umas_fast_gpu"
    assert UMACalculator._default_hessian_mode(st_gpu, False, "omol") == "numerical"

    st_turbo = UMACalculator._resolve_inference_settings("fp32_turbo", "cuda")
    assert st_turbo.tf32 is False
    assert st_turbo.merge_mole is True
    assert st_turbo.compile is True
    assert st_turbo.execution_mode == "umas_fast_gpu"

    # CUDA-only modes safely fall back to 'default' on CPU with warning
    for mode in ("turbo", "fp32_gpu", "fp32_turbo"):
        with pytest.warns(RuntimeWarning, match="requires CUDA"):
            assert UMACalculator._resolve_inference_settings(mode, "cpu") == "default"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_aimnet2_cuda_ef_followed_by_analytic_hessian_remains_exact():
    """Guard regression: 1st-order CUDA E/F must never poison TorchScript 2nd-order Hessians."""
    calc = AIMNet2Calculator(device="cuda:0", model="aimnet2")
    mol = molecule("CH3CH2OH")
    mol.rattle(0.05, seed=1)
    mol.calc = calc
    e = mol.get_potential_energy()
    f = mol.get_forces()
    assert np.isfinite(e) and np.all(np.isfinite(f))

    # Subsequent analytic Hessian (2nd-order autograd) must succeed cleanly & be symmetric to FP32 precision
    H = calc.get_hessian(mol)
    assert H.shape == (3 * len(mol), 3 * len(mol))
    assert np.all(np.isfinite(H))
    assert np.max(np.abs(H - H.T)) < 1e-5


def test_anysolv_fast_energy_first_preserves_derivatives(anysolv_assets):
    mol = molecule("H2O")
    ref = AnySolvCorrection("methanol", *anysolv_assets)
    fast = AnySolvCorrection("methanol", *anysolv_assets,
                             execution_mode="fast_pt_fp32")
    e_ref, f_ref = ref.evaluate(mol)
    with torch.inference_mode():
        energies, forces = fast.evaluate_batch([mol, mol.copy()], need_forces=False)
    np.testing.assert_allclose(energies, e_ref, rtol=0, atol=1e-7)
    assert forces == [None, None]
    for _ in range(2):
        energy, force = fast.evaluate(mol)
        assert abs(energy - e_ref) < 1e-7
        assert force is not None and f_ref is not None
        np.testing.assert_allclose(force, f_ref, rtol=0, atol=1e-7)
        np.testing.assert_allclose(fast.evaluate_hessian(mol), ref.evaluate_hessian(mol),
                                   rtol=0, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_anysolv_strict_fp32_fast_modes_match_general_and_hessian_safe(anysolv_assets):
    mol = molecule("CH3CH2OH")
    ref = AnySolvCorrection("methanol", *anysolv_assets, device="cuda:0", tf32=False, execution_mode="general")
    e_ref, f_ref = ref.evaluate(mol, need_forces=True)

    fast_pt = AnySolvCorrection("methanol", *anysolv_assets, device="cuda:0", tf32=False, execution_mode="fast_pt_fp32")
    assert abs(fast_pt.evaluate(mol, need_forces=False)[0] - e_ref) < 1e-7
    e_pt, f_pt = fast_pt.evaluate(mol, need_forces=True)
    assert abs(e_pt - e_ref) < 1e-7
    assert float(np.max(np.abs(f_pt - f_ref))) < 1e-7
    assert fast_pt.provenance["execution_mode"] == "fast_pt_fp32"
    assert "TF32 off" in fast_pt.provenance["model_dtype"]
    assert torch.backends.cuda.matmul.allow_tf32 is False

    # Analytic Hessian on fast_pt_fp32 delegates cleanly to unmerged general FP32 model
    h_ref = ref.evaluate_hessian(mol)
    h_pt = fast_pt.evaluate_hessian(mol)
    assert float(np.max(np.abs(h_pt - h_ref))) < 1e-7
    del ref, fast_pt
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_uma_strict_fp32_fast_and_gpu_modes_match_default(uma_checkpoint):
    from maple.function.calculator.uma._uma_calculator import UMACalculator

    mol = molecule("H2O")
    c_def = UMACalculator(device="cuda", task="omol", checkpoint_path=uma_checkpoint, inference_settings="default")
    m0 = mol.copy(); m0.calc = c_def
    e_def, f_def = float(m0.get_potential_energy()), np.array(m0.get_forces(), copy=True)
    del m0, c_def
    gc.collect()
    torch.cuda.empty_cache()

    c_fast = UMACalculator(device="cuda", task="omol", checkpoint_path=uma_checkpoint, inference_settings="fp32_fast")
    m1 = mol.copy(); m1.calc = c_fast
    e_fast, f_fast = float(m1.get_potential_energy()), np.array(m1.get_forces(), copy=True)
    assert abs(e_fast - e_def) < 1e-7
    assert float(np.max(np.abs(f_fast - f_def))) < 1e-7
    assert c_fast.hessian == "analytic"
    assert c_fast._predictor_unit.inference_settings.tf32 is False
    del m1, c_fast
    gc.collect()
    torch.cuda.empty_cache()

    c_gpu = UMACalculator(device="cuda", task="omol", checkpoint_path=uma_checkpoint, inference_settings="fp32_gpu")
    m2 = mol.copy(); m2.calc = c_gpu
    e_gpu, f_gpu = float(m2.get_potential_energy()), np.array(m2.get_forces(), copy=True)
    assert abs(e_gpu - e_def) < 1e-7
    assert float(np.max(np.abs(f_gpu - f_def))) < 1e-7
    assert c_gpu._predictor_unit.inference_settings.tf32 is False
    del m2, c_gpu
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_anysolv_evaluate_hessian_batch_matches_serial(anysolv_assets):
    """Block-diagonal batched AnySolv analytic Hessian matches serial evaluate_hessian to <1e-6."""
    m1 = molecule("CH3CH2OH")
    m2 = molecule("H2O")
    m3 = molecule("CH3CH2OH")
    m3.rattle(0.05, seed=7)
    members = [m1, m2, m3]
    corr = AnySolvCorrection("methanol", *anysolv_assets, device="cuda:0", tf32=False)
    ref = [corr.evaluate_hessian(m) for m in members]
    bat = corr.evaluate_hessian_batch(members)
    assert len(bat) == len(ref)
    for h_bat, h_ref in zip(bat, ref):
        assert np.array_equal(h_bat, h_bat.T)
        assert float(np.max(np.abs(h_bat - h_ref))) < 1e-6
    del corr
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_aimnet2_asr_batched_hessian_matches_full_exact():
    """AIMNet2 batched analytic Hessian with acoustic sum rule matches full row differentiation."""
    from maple.function.calculator._batch import calculate_batch
    import maple.function.calculator._torch as _torch_mod

    m1 = molecule("CH3CH2OH")
    m2 = molecule("H2O")
    m1.rattle(0.04, seed=2)
    m2.rattle(0.03, seed=3)
    calc = AIMNet2Calculator(device="cuda:0", model="aimnet2")
    bat_asr = calculate_batch(calc, [m1, m2], ["energy", "hessian"])["hessian"]

    orig_tp = _torch_mod.tensor_properties
    def _no_asr(*args, **kwargs):
        kwargs["acoustic_sum_rule"] = False
        return orig_tp(*args, **kwargs)

    _torch_mod.tensor_properties = _no_asr
    try:
        bat_full = calculate_batch(calc, [m1, m2], ["energy", "hessian"])["hessian"]
    finally:
        _torch_mod.tensor_properties = orig_tp

    for h_asr, h_full in zip(bat_asr, bat_full):
        assert float(np.max(np.abs(h_asr - h_full))) < 1e-6
    del calc
    gc.collect()
    torch.cuda.empty_cache()


def test_fast_anysolv_rejects_mixed_state_before_merging(anysolv_assets):
    fast = AnySolvCorrection("methanol", *anysolv_assets,
                             execution_mode="fast_pt_fp32")
    a, b = molecule("H2O"), molecule("CH4")
    with pytest.raises(ValueError, match="composition"):
        fast.evaluate_batch([a, b], need_forces=False)
    invalid = a.copy()
    invalid.pbc = True
    with pytest.raises(NotImplementedError, match="non-periodic"):
        fast.evaluate(invalid)
    with pytest.raises(NotImplementedError, match="non-periodic"):
        fast.evaluate_batch([a, invalid], need_forces=False)
    invalid = a.copy()
    invalid.positions[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fast.evaluate_batch([a, invalid], need_forces=False)
    # A rejected batch or invalid input must not lock the model to its first member.
    e, f = fast.evaluate(b)
    assert f is not None and np.isfinite(e) and np.isfinite(f).all()
    for key in ("charge", "mult"):
        changed = b.copy()
        changed.info[key] = 2
        with pytest.raises(ValueError, match="composition"):
            fast.evaluate(changed)


def test_anysolv_hessian_retry_releases_failed_graph(monkeypatch):
    import weakref
    from contextlib import nullcontext

    corr = AnySolvCorrection.__new__(AnySolvCorrection)
    corr.device, corr.execution_mode, corr.tf32 = "cpu", "general", False
    monkeypatch.setattr(corr, "_energy_only_heads", nullcontext)
    corr._mean, corr._rmsd, corr.hessian_chunk = 0., 1., 1
    refs = []

    def batch(members):
        pos = torch.zeros(sum(map(len, members)), 3)
        refs.append(weakref.ref(pos))
        return {"pos": pos, "edge_index": torch.empty((2, 0))}

    def one(atoms):
        assert refs and refs[-1]() is None, "failed graph retained during retry"
        return np.eye(3 * len(atoms))

    def fail(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(corr, "_build_batch_data", batch)
    corr._model = lambda data: {"energy": data["pos"].square().sum().expand(2)}
    corr.evaluate_hessian = one
    monkeypatch.setattr(torch.autograd, "grad", fail)
    rows = corr.evaluate_hessian_batch([molecule("H2O"), molecule("CH4")])
    assert [h.shape for h in rows] == [(9, 9), (15, 15)]


@pytest.mark.parametrize("chunk", [1, 4])
def test_anysolv_mixed_hessian_batch_equals_each_molecule(chunk, anysolv_assets):
    corr = AnySolvCorrection("methanol", *anysolv_assets, hessian_chunk=chunk)
    members = [molecule("H2O"), molecule("CH4")]
    batched = corr.evaluate_hessian_batch(members)
    for h, atoms in zip(batched, members, strict=True):
        np.testing.assert_allclose(h, corr.evaluate_hessian(atoms), rtol=1e-5, atol=1e-7)
