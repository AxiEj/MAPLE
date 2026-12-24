"""Contract tests for the optional, source-bound complete topology provider."""

from __future__ import annotations

import hashlib
import importlib
import json
import py_compile
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
from ase import Atoms

from maple.function.calculator.extra_correction.implicit import (
    _topology_native,
    amber_chagb,
    cartesian_preparation,
)
from maple.function.calculator.extra_correction.implicit.amber_chagb import (
    AmberToolsChaGB,
)
from maple.function.read.filereader.mol2_reader import MOL2Reader

RECEIPT = "5d7c4af9a249be33a761241edac0bdca8eae2dab0efbe20793d4bade77452b57"


def _water(path: Path) -> Path:
    path.write_text(
        textwrap.dedent(
            """\
            @<TRIPOS>MOLECULE
            WATER
             3 2 1 0 0
            SMALL
            USER_CHARGES

            @<TRIPOS>ATOM
                  1 O1          0.000000    0.000000    0.000000 O.3       1 WAT       -0.834000
                  2 H1          0.957200    0.000000    0.000000 H         1 WAT        0.417000
                  3 H2         -0.239987    0.927297    0.000000 H         1 WAT        0.417000
            @<TRIPOS>BOND
                 1    1    2 1
                 2    1    3 1
            @<TRIPOS>SUBSTRUCTURE
                 1 WAT         1 TEMP              0 ****  ****    0 ROOT
            """
        ),
        encoding="utf-8",
    )
    return path


class _Topology:
    def __init__(self, *, identity=RECEIPT, error=None):
        self._identity = identity
        self.error = error
        self.build_calls = []

    def identity(self):
        return self._identity

    def build(self, payload, work, timeout):
        self.build_calls.append((payload, work, timeout))
        if self.error is not None:
            raise self.error
        (work / "molecule.mol2").write_bytes(payload)
        (work / "molecule.frcmod").write_text(
            "MASS\n\nBOND\n\nANGLE\n\nDIHE\n\nIMPROPER\n\nNONBON\n\n",
            encoding="utf-8",
        )
        (work / "molecule.prmtop").write_bytes(b"complete-prmtop")
        (work / "molecule.inpcrd").write_text("coordinates\n", encoding="utf-8")
        receipt = {
            "provider": "route1-full-topology",
            "identity": self._identity,
            "profile": "gaff2-bondi",
            "fallback_used": False,
            "external_commands": [],
            "input_sha256": hashlib.sha256(payload).hexdigest(),
            "stages": [
                {"native_stage": "parm", "status": "complete"},
                {"native_stage": "leap", "status": "complete"},
            ],
        }
        for label in ("parmchk2", "tleap"):
            (work / f"{label}.command.json").write_text(json.dumps(receipt))
            (work / f"{label}.stdout.log").write_text("")
            (work / f"{label}.stderr.log").write_text("")
        return receipt


def _installed(tmp_path, monkeypatch, *, tamper=False):
    root = tmp_path / "provider"
    package = root / "maple_topology"
    package.mkdir(parents=True)
    source = textwrap.dedent(
        """\
        import hashlib
        from pathlib import Path
        from .worker import TOOLS
        PREFIX = Path(__file__).resolve().parent.parent
        def build(payload, work, timeout):
            return {"source": "current", "worker": TOOLS}
        def perceive(payload, work, timeout):
            raise AssertionError("loading must not infer a graph")
        def identity():
            return hashlib.sha256((PREFIX / "identity.json").read_bytes()).hexdigest()
        """
    )
    (package / "__init__.py").write_text(source)
    (package / "worker.py").write_text("TOOLS = {}\n")
    files = {
        f"maple_topology/{name}": hashlib.sha256(
            (package / name).read_bytes()
        ).hexdigest()
        for name in ("__init__.py", "worker.py")
    }
    (root / "identity.json").write_text(
        json.dumps({"files": files, "profile": "gaff2-bondi-v1"})
    )
    receipt = hashlib.sha256((root / "identity.json").read_bytes()).hexdigest()
    monkeypatch.setattr(_topology_native, "TOPOLOGY_SHA256", receipt)
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.delitem(sys.modules, "maple_topology", raising=False)
    importlib.invalidate_caches()
    if tamper:
        (package / "worker.py").write_text("TOOLS = {'tampered': True}\n")
    return receipt


def _bundle(path: Path):
    path.mkdir()
    for name in ("gbnsr6", "pbsa"):
        executable = path / name
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
    return path / "gbnsr6"


def _provider(tmp_path, monkeypatch, topology, *, cha="cpu"):
    atoms = MOL2Reader(str(_water(tmp_path / "water.mol2")), charge=0, mult=1)
    monkeypatch.setenv("MAPLE_CHA_NATIVE", cha)
    monkeypatch.setattr(_topology_native, "resolve_topology", lambda: topology)
    if cha != "off":
        monkeypatch.setattr(
            amber_chagb.NativeBinding,
            "prepare",
            lambda *args, **kwargs: SimpleNamespace(session=object()),
        )
    return atoms, AmberToolsChaGB(
        atoms,
        atoms.get_initial_charges(),
        executable=(
            "/missing/gbnsr6" if cha != "off" else str(_bundle(tmp_path / "bin"))
        ),
        model_device="cpu",
    )


def test_receipt_constant_pins_verified_v2():
    assert _topology_native.TOPOLOGY_SHA256 == RECEIPT


def test_auto_uses_compatible_installed_provider(tmp_path, monkeypatch):
    monkeypatch.delenv("MAPLE_TOPOLOGY", raising=False)
    receipt = _installed(tmp_path, monkeypatch)
    monkeypatch.delitem(sys.modules, "maple_topology.worker", raising=False)
    try:
        provider = _topology_native.resolve_topology()
        assert provider is not None and provider.identity() == receipt
    finally:
        sys.modules.pop("maple_topology", None)
        sys.modules.pop("maple_topology.worker", None)


def test_auto_preserves_ambertools_when_provider_is_absent(monkeypatch):
    monkeypatch.delenv("MAPLE_TOPOLOGY", raising=False)
    monkeypatch.setattr(
        _topology_native.importlib.util, "find_spec", lambda _name: None
    )
    assert _topology_native.resolve_topology() is None


def test_explicit_native_rejects_missing_provider(monkeypatch):
    monkeypatch.setenv("MAPLE_TOPOLOGY", "native")
    monkeypatch.setattr(
        _topology_native.importlib.util, "find_spec", lambda _name: None
    )
    with pytest.raises(ImportError, match="TOPOLOGY|topology"):
        _topology_native.resolve_topology()


def test_explicit_ambertools_never_imports_private_provider(monkeypatch):
    monkeypatch.setenv("MAPLE_TOPOLOGY", "ambertools")
    monkeypatch.setattr(
        _topology_native.importlib.util,
        "find_spec",
        lambda _name: pytest.fail("explicit ambertools searched private modules"),
    )
    assert _topology_native.resolve_topology() is None


def test_unknown_selection_fails_closed(monkeypatch):
    monkeypatch.setenv("MAPLE_TOPOLOGY", "automatic")
    with pytest.raises(ValueError, match="MAPLE_TOPOLOGY"):
        _topology_native.resolve_topology()


def test_changed_receipt_never_falls_back_to_ambertools(tmp_path, monkeypatch):
    monkeypatch.delenv("MAPLE_TOPOLOGY", raising=False)
    _installed(tmp_path, monkeypatch, tamper=True)
    with pytest.raises(RuntimeError, match="changed|source|identity|receipt"):
        _topology_native.resolve_topology()


def test_native_cha_needs_no_ambertools_executable_bundle(tmp_path, monkeypatch):
    topology = _Topology()
    monkeypatch.setattr(
        amber_chagb,
        "_resolve_bundle",
        lambda *_: pytest.fail("native CHA resolved external executables"),
    )
    _, provider = _provider(tmp_path, monkeypatch, topology)
    try:
        prepared = provider.prepare_topology()
        assert prepared["topology_generator_sha256"] == RECEIPT
        assert provider.executables == {}
        assert len(topology.build_calls) == 1
    finally:
        provider.close()


def test_external_energy_with_native_topology_needs_only_energy_pair(
    tmp_path, monkeypatch
):
    topology = _Topology()
    _, provider = _provider(tmp_path, monkeypatch, topology, cha="off")
    try:
        provider.prepare_topology()
        assert set(provider.executables) == {"gbnsr6", "pbsa"}
        assert provider.provenance["topology_generator"] == "route1-full-topology"
    finally:
        provider.close()


def test_native_build_failure_does_not_retry_with_ambertools(tmp_path, monkeypatch):
    topology = _Topology(error=RuntimeError("native-stage-failed"))
    monkeypatch.setattr(
        amber_chagb,
        "_run",
        lambda *_args, **_kwargs: pytest.fail("native failure used external fallback"),
    )
    _, provider = _provider(tmp_path, monkeypatch, topology, cha="off")
    try:
        with pytest.raises(RuntimeError, match="native-stage-failed"):
            provider.prepare_topology()
        assert len(topology.build_calls) == 1
    finally:
        provider.close()


def test_cached_topology_rechecks_generator_identity(tmp_path, monkeypatch):
    topology = _Topology()
    _, provider = _provider(tmp_path, monkeypatch, topology)
    try:
        first = provider.prepare_topology()
        assert first["cache_hit"] is False
        topology._identity = "f" * 64
        with pytest.raises(RuntimeError, match="changed|identity|receipt"):
            provider.prepare_topology()
        assert len(topology.build_calls) == 1
    finally:
        provider.close()


def test_cartesian_inference_uses_native_perception_and_restores_exact_positions(
    tmp_path, monkeypatch
):
    topology = _Topology()
    calls = []

    def perceive(gcrt, output, timeout):
        calls.append((gcrt, output, timeout))
        hydrogen = gcrt.decode().splitlines()[6].split()
        assert float(hydrogen[1]) == positions[1][0]
        _water(output)
        return {
            "provider": "route1-full-topology",
            "identity": RECEIPT,
            "command": ["private/r1-perceive"],
            "fallback_used": False,
            "input_sha256": hashlib.sha256(gcrt).hexdigest(),
            "output_mol2_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "status": "complete",
        }

    monkeypatch.setattr(topology, "perceive", perceive, raising=False)
    monkeypatch.setattr(_topology_native, "resolve_topology", lambda: topology)
    positions = [
        [0.000000123456789, 0.0, 0.0],
        [0.957200123456789, 0.0, 0.0],
        [-0.239987076543211, 0.927297123456789, 0.0],
    ]
    atoms = Atoms("OH2", positions=positions)
    atoms.info.update(charge=0, mult=1)
    audit = tmp_path / "audit"
    audit.mkdir()
    record = cartesian_preparation.preparation_record(atoms)
    prepared = cartesian_preparation.infer_cartesian_topology(
        atoms,
        {"timeout": 17.0},
        audit,
        cartesian_preparation.ResolvedAmberTools("/never/run/antechamber", {}, {}),
        {},
        record,
    )
    assert len(calls) == 1
    assert prepared.positions.tobytes() == atoms.positions.tobytes()
    assert record["topology_receipt"]["identity"] == RECEIPT
    assert record["connected_graph_verified"] is True


@pytest.mark.parametrize("filename", ["__init__.py", "worker.py"])
def test_cached_bytecode_is_not_executed(tmp_path, monkeypatch, filename):
    """Installation may contain old Python caches even when source files are correct."""
    monkeypatch.delenv("MAPLE_TOPOLOGY", raising=False)
    _installed(tmp_path, monkeypatch)
    source = tmp_path / "provider" / "maple_topology" / filename
    correct = source.read_bytes()
    older = correct.replace(b'"current"', b'"previous"').replace(
        b"TOOLS = {}", b'TOOLS = {"old": True}'
    )
    assert correct != older
    source.write_bytes(older)
    py_compile.compile(
        str(source),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )
    source.write_bytes(correct)
    monkeypatch.delitem(sys.modules, "maple_topology.worker", raising=False)
    try:
        provider = _topology_native.resolve_topology()
        assert provider is not None
        assert provider.build(b"test", tmp_path, timeout=1.0) == {
            "source": "current",
            "worker": {},
        }
    finally:
        sys.modules.pop("maple_topology.worker", None)
        sys.modules.pop("maple_topology", None)
