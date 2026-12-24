"""Behavioral contract for the optional native fixed-charge provider."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from maple.function.calculator.extra_correction.implicit import _charge_native, charges
from maple.function.calculator.extra_correction.implicit.correction import (
    ImplicitSolvationCorrection,
)
from maple.function.calculator.extra_correction.implicit.obc2_topology import (
    OBC2Topology,
)
from maple.function.read.charge_options import normalize_charge_options
from maple.function.read.command_control import CommandControl
from maple.function.read.filereader.mol2_reader import MOL2Reader

DATA = Path(__file__).parent / "data/amber_gb_reference/audit/methanol/normalized.mol2"
PRINTED = (-0.073, -0.326, 0.098, 0.053, 0.053, 0.195)
AM1BCC_RAW = (0.1167, -0.5988, 0.0287, 0.0287, 0.0287, 0.396)
ABCG2_RAW = (0.1399, -0.661, 0.0287, 0.0287, 0.0287, 0.435)
INPUT_SHA256 = "2cb2c2ebf09739e6036dab39a79130cac6add2cb00f919b8578c4b8777adf0d0"
ATOM_TYPES = ("11", "31", "91", "91", "91", "91")
BOND_TYPES = ((0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1), (1, 5, 1))


def _methanol():
    return MOL2Reader(str(DATA), charge=0, mult=1)


class _Engine:
    API_VERSION = 3

    def __init__(self, *, error=None, changes=None):
        self.error = error
        self.changes = changes or {}
        self.calls = []

    def calculate(self, atoms, *, device, method):
        self.calls.append((atoms.copy(), device, method))
        if self.error is not None:
            raise self.error
        topology = OBC2Topology.from_atoms(atoms)
        raw = np.asarray(ABCG2_RAW if method == "abcg2" else AM1BCC_RAW)
        result = {
            "charges": tuple(raw + (-float(raw.sum())) / len(raw)),
            "raw": tuple(raw),
            "printed": PRINTED,
            "method": method,
            "parameter_sha256": _charge_native.PARAMETER_SHA256[method],
            "rules_sha256": (
                _charge_native.RULES_SHA256 if method == "abcg2" else None
            ),
            "graph_sha256": topology.identity_sha256,
            "input_sha256": INPUT_SHA256,
            "atom_types": ATOM_TYPES,
            "bond_types": BOND_TYPES,
            "am1": SimpleNamespace(
                diagonalizer=1 if method == "abcg2" else 6,
                pseudo_enabled=True,
                cycles=483 if method == "abcg2" else 471,
                cuda_focks=(483 if method == "abcg2" else 471)
                if device == "cuda:0"
                else 0,
                evaluations=94,
            ),
        }
        result.update(self.changes)
        return SimpleNamespace(**result)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            {"source": "NATIVE"},
            {
                "source": "native",
                "method": "am1bcc",
                "device": "cpu",
                "mode": "fixed",
                "geometry": "keep",
            },
        ),
        (
            {"source": "native", "method": "ABCG2", "device": "CUDA:0"},
            {
                "source": "native",
                "method": "abcg2",
                "device": "cuda:0",
                "mode": "fixed",
                "geometry": "keep",
            },
        ),
    ],
)
def test_native_options_are_explicit_and_canonical(options, expected):
    original = deepcopy(options)
    assert normalize_charge_options(options) == expected
    parsed = {"charge": deepcopy(options)}
    CommandControl._validate_charge(parsed, required=True, output_path=None)
    assert parsed["charge"] == expected
    assert options == original


def test_command_parser_preserves_explicit_native_device():
    params = CommandControl.from_settings(
        [
            "#model=ani2x",
            "#sp",
            "#charge(source=native,method=abcg2,device=cuda:0)",
            "#solv(implicit=water,method=gb,experimental=true)",
        ]
    ).as_dict()
    assert params["charge"] == {
        "source": "native",
        "method": "abcg2",
        "device": "cuda:0",
        "mode": "fixed",
        "geometry": "keep",
    }


@pytest.mark.parametrize(
    "options",
    [
        {"source": "native", "executable": "/tmp/antechamber"},
        {"source": "native", "label": "pretend"},
        {"source": "native", "timeout": 1.0},
        {"source": "native", "geometry": "provider"},
        {"source": "maple", "device": "cpu"},
        {"source": "mol2", "device": "cpu"},
        {"source": "native", "device": "gpu0"},
    ],
)
def test_invalid_native_options_fail_before_provider(options, monkeypatch, tmp_path):
    monkeypatch.setattr(
        _charge_native,
        "load_engine",
        lambda: pytest.fail("invalid options reached native provider"),
    )
    with pytest.raises(ValueError):
        charges.prepare_charges(_methanol(), options, tmp_path / "audit")
    assert not (tmp_path / "audit").exists()


@pytest.mark.parametrize(
    ("method", "device", "expected"),
    [
        ("am1bcc", "cpu", AM1BCC_RAW),
        ("abcg2", "cuda:0", ABCG2_RAW),
    ],
)
def test_native_typed_mol2_returns_frozen_charges_and_diagnostics(
    method, device, expected, monkeypatch, tmp_path
):
    engine = _Engine()
    monkeypatch.setattr(_charge_native, "load_engine", lambda: engine)
    monkeypatch.setattr(
        charges,
        "_ambertools_charges",
        lambda *args, **kwargs: pytest.fail("native request reached AmberTools"),
    )
    atoms = _methanol()
    positions = atoms.positions.copy()
    arrays = {key: value.copy() for key, value in atoms.arrays.items()}

    result = charges.prepare_charges(
        atoms,
        {"source": "native", "method": method, "device": device},
        tmp_path / "audit",
    )

    expected = np.asarray(expected)
    expected += (-float(expected.sum())) / len(expected)
    np.testing.assert_array_equal(result.charges, expected)
    np.testing.assert_array_equal(atoms.positions, positions)
    assert set(atoms.arrays) == set(arrays)
    for key, value in arrays.items():
        np.testing.assert_array_equal(atoms.arrays[key], value)
    assert result.method == method
    assert result.mode == "fixed"
    assert result.prepared_atoms is None
    assert result.provenance["source"] == "native"
    assert result.provenance["method"] == method
    assert result.provenance["device"] == device
    assert result.provenance["fallback_used"] is False
    assert (
        result.provenance["parameter_sha256"] == _charge_native.PARAMETER_SHA256[method]
    )
    assert result.provenance["rules_sha256"] == (
        _charge_native.RULES_SHA256 if method == "abcg2" else None
    )
    cycles = 483 if method == "abcg2" else 471
    assert result.provenance["am1"]["cycles"] == cycles
    assert result.provenance["am1"]["cuda_focks"] == (
        cycles if device == "cuda:0" else 0
    )
    assert result.provenance["atom_types"] == ATOM_TYPES
    assert result.provenance["bond_types"] == BOND_TYPES
    assert [(call[1], call[2]) for call in engine.calls] == [(device, method)]


def test_native_failure_never_falls_back_to_ambertools(monkeypatch, tmp_path):
    engine = _Engine(error=RuntimeError("native calculation failed"))
    monkeypatch.setattr(_charge_native, "load_engine", lambda: engine)
    monkeypatch.setattr(
        charges,
        "_ambertools_charges",
        lambda *args, **kwargs: pytest.fail("native failure fell back to AmberTools"),
    )
    with pytest.raises(RuntimeError, match="native calculation failed"):
        charges.prepare_charges(
            _methanol(),
            {"source": "native", "method": "abcg2", "device": "cpu"},
            tmp_path,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"method": "am1bcc"},
        {"graph_sha256": "0" * 64},
        {"parameter_sha256": "0" * 64},
        {"rules_sha256": "0" * 64},
        {"charges": (float("nan"), *ABCG2_RAW[1:])},
        {"raw": ABCG2_RAW[:-1]},
        {"atom_types": ATOM_TYPES[:-1]},
        {"bond_types": (*BOND_TYPES[:-1], (0, 99, 1))},
    ],
)
def test_native_rejects_mismatched_result_without_fallback(
    changes, monkeypatch, tmp_path
):
    engine = _Engine(changes=changes)
    monkeypatch.setattr(_charge_native, "load_engine", lambda: engine)
    monkeypatch.setattr(
        charges,
        "_ambertools_charges",
        lambda *args, **kwargs: pytest.fail("invalid native result fell back"),
    )
    with pytest.raises((ValueError, RuntimeError)):
        charges.prepare_charges(
            _methanol(),
            {"source": "native", "method": "abcg2", "device": "cpu"},
            tmp_path / "audit",
        )
    assert not (tmp_path / "audit").exists()


def test_native_rejects_cartesian_input_before_loading_engine(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _charge_native,
        "load_engine",
        lambda: pytest.fail("Cartesian input reached native provider"),
    )
    atoms = _methanol()
    atoms.info.pop("mol2")
    with pytest.raises(ValueError, match="typed MOL2"):
        charges.prepare_charges(
            atoms,
            {"source": "native", "method": "abcg2", "device": "cpu"},
            tmp_path,
        )


def test_cha_rejects_native_charges_before_loading_engine(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _charge_native,
        "load_engine",
        lambda: pytest.fail("unsupported CHA request reached native provider"),
    )
    with pytest.raises(ValueError, match="AmberTools"):
        ImplicitSolvationCorrection(
            _methanol(),
            {"source": "native", "method": "am1bcc", "device": "cpu"},
            {
                "implicit": "water",
                "method": "gb",
                "provider": "ambertools",
                "model": "chagb",
                "profile": "chagb-bondi-pbsa-inp2",
                "nonpolar": "cavity-dispersion",
                "experimental": True,
            },
            output=tmp_path / "cha.out",
        )
