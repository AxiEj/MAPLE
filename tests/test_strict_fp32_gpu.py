# -*- coding: utf-8 -*-
"""Tests for empirically verified strict-FP32 (TF32=off) GPU execution fast paths."""
from __future__ import annotations

import warnings
from pathlib import Path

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


_ANYSOLV_SRC = Path("/home/axie/.cache/maple/anysolv-quaternion-fp32/anysolv")
_ANYSOLV_CKPT = Path("/home/axie/MAPLE/MAPLE-fork/maple/function/calculator/model/anysolv/model_moe.pt")
_UMA_CKPT = Path("/home/axie/.cache/fairchem/native/uma-s-1p2p1.pt")


@pytest.mark.skipif(
    not (torch.cuda.is_available() and _ANYSOLV_SRC.is_dir() and _ANYSOLV_CKPT.is_file()),
    reason="CUDA + pinned AnySolv checkout/checkpoint required",
)
def test_anysolv_strict_fp32_fast_modes_match_general_and_hessian_safe():
    mol = molecule("CH3CH2OH")
    ref = AnySolvCorrection("methanol", _ANYSOLV_SRC, model_path=_ANYSOLV_CKPT, device="cuda:0", tf32=False, execution_mode="general")
    e_ref, f_ref = ref.evaluate(mol, need_forces=True)

    fast_pt = AnySolvCorrection("methanol", _ANYSOLV_SRC, model_path=_ANYSOLV_CKPT, device="cuda:0", tf32=False, execution_mode="fast_pt_fp32")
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


@pytest.mark.skipif(
    not (torch.cuda.is_available() and _UMA_CKPT.is_file()),
    reason="CUDA + UMA checkpoint required",
)
def test_uma_strict_fp32_fast_and_gpu_modes_match_default():
    from maple.function.calculator.uma._uma_calculator import UMACalculator

    mol = molecule("H2O")
    c_def = UMACalculator(device="cuda", task="omol", checkpoint_path=str(_UMA_CKPT), inference_settings="default")
    m0 = mol.copy(); m0.calc = c_def
    e_def, f_def = m0.get_potential_energy(), m0.get_forces()

    c_fast = UMACalculator(device="cuda", task="omol", checkpoint_path=str(_UMA_CKPT), inference_settings="fp32_fast")
    m1 = mol.copy(); m1.calc = c_fast
    e_fast, f_fast = m1.get_potential_energy(), m1.get_forces()
    assert abs(e_fast - e_def) < 1e-7
    assert float(np.max(np.abs(f_fast - f_def))) < 1e-7
    assert c_fast.hessian == "analytic"
    assert c_fast._predictor_unit.inference_settings.tf32 is False

    c_gpu = UMACalculator(device="cuda", task="omol", checkpoint_path=str(_UMA_CKPT), inference_settings="fp32_gpu")
    m2 = mol.copy(); m2.calc = c_gpu
    e_gpu, f_gpu = m2.get_potential_energy(), m2.get_forces()
    assert abs(e_gpu - e_def) < 1e-7
    assert float(np.max(np.abs(f_gpu - f_def))) < 1e-7
    assert c_gpu._predictor_unit.inference_settings.tf32 is False
