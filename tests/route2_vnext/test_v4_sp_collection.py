from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from maple.function.calculator.route2._mace_polar_torch_calculator import (
    ExpectedChildIdentity,
    RegisteredSPCollectionCalculatorFactory,
)
from maple.function.dispatcher.sp.collection import (
    _CollectionRuntimeContext,
    CollectionSpec,
    SourceEncounter,
    SPCollectionFailure,
    SPCollectionGlobalPreflightError,
    SPCollectionOutputOwner,
    SPCollectionOutcome,
    run_sp_collection,
)
from maple.function.dispatcher.sp.sp import SinglePoint
from maple.function.read.command_control import CommandControl
from maple.function.read.input_reader import InputReader
from maple.function.utility import Molecules


def _collection_settings() -> list[str]:
    return [
        "#sp(mode=collection,verbose=1)",
        "#model=macepolm",
        "#device=cpu",
        (
            "#solv(method=smd,implicit=water,experimental=true,provider=torch,"
            "profile=pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v4)"
        ),
    ]


def _standalone_collection_settings() -> list[str]:
    return [
        "#sp",
        "#mode=collection",
        "#verbose=1",
        "#model=macepolm",
        "#device=cpu",
        (
            "#solv(method=smd,implicit=water,experimental=true,provider=torch,"
            "profile=pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v4)"
        ),
    ]


def test_command_control_accepts_registered_v4_collection_mode() -> None:
    control = CommandControl.from_settings(_collection_settings())

    assert control.task == "sp"
    assert control.params["mode"] == "collection"
    assert control.params["verbose"] == 1


def test_input_reader_uses_authoritative_standalone_collection_syntax(tmp_path):
    input_path = tmp_path / "standalone.inp"
    input_path.write_text(
        "\n".join(
            _standalone_collection_settings()
            + [
                "0 1",
                "O 0 0 0",
                "H 0.96 0 0",
                "H -0.24 0.93 0",
                "&",
                "0 1",
                "C 0 0 0",
                "H 0.63 0.63 0.63",
                "H -0.63 -0.63 0.63",
                "H -0.63 0.63 -0.63",
                "H 0.63 -0.63 -0.63",
            ]
        )
        + "\n"
    )
    reader = InputReader()
    result = reader(str(input_path), str(tmp_path / "standalone.log"))
    try:
        assert isinstance(result, Molecules)
        assert reader.collection_context is not None
        assert reader.command_control.params["mode"] == "collection"
        assert reader.collection_context.spec.frames[0].symbols == ("O", "H", "H")
        assert reader.collection_context.spec.frames[1].symbols == (
            "C",
            "H",
            "H",
            "H",
            "H",
        )
    finally:
        if reader.collection_context is not None:
            reader.collection_context.output_owner.close()


def test_legacy_postprocessing_text_is_not_collection_intent(tmp_path):
    input_path = tmp_path / "legacy-postproc.inp"
    input_path.write_text(
        "#sp\n0 1\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n\n"
        "#sp(mode=collection)\n"
    )
    output = tmp_path / "legacy-postproc.log"
    with pytest.raises(ValueError, match="Invalid post-processing command"):
        InputReader()(str(input_path), str(output))

    assert output.exists()
    text = output.read_text()
    assert "M   A   P   L   E" in text
    assert "ERROR: Invalid post-processing command" in text


def test_malformed_resolved_collection_engine_creates_no_unowned_output(tmp_path):
    from maple.function.engine import engine

    input_path = tmp_path / "malformed-engine.inp"
    input_path.write_text(
        "\n".join(_standalone_collection_settings() + ["0 1", "NOT_COORDINATES"])
        + "\n"
    )
    output = tmp_path / "malformed-engine.log"
    with pytest.raises(ValueError):
        engine()(str(input_path), str(output))

    assert not output.exists()
    assert not (tmp_path / "malformed-engine_sp_frames.jsonl").exists()
    assert not (tmp_path / "malformed-engine_status.json").exists()


def test_malformed_resolved_collection_cli_creates_no_unowned_output(
    tmp_path, monkeypatch
):
    from maple import main as main_module

    input_path = tmp_path / "malformed-cli.inp"
    input_path.write_text(
        "\n".join(_standalone_collection_settings() + ["0 1", "NOT_COORDINATES"])
        + "\n"
    )
    output = tmp_path / "malformed-cli.log"
    monkeypatch.setattr(
        main_module.sys,
        "argv",
        ["maple", str(input_path), str(output)],
    )
    with pytest.raises(SystemExit) as captured:
        main_module.main()

    assert captured.value.code == 1
    assert not output.exists()
    assert not (tmp_path / "malformed-cli_sp_frames.jsonl").exists()
    assert not (tmp_path / "malformed-cli_status.json").exists()


def test_missing_legacy_input_preserves_backup_banner_and_error(tmp_path):
    from maple.function.engine import engine

    output = tmp_path / "missing.out"
    output.write_text("foreign prior run\n")
    with pytest.raises(OSError):
        engine()(str(tmp_path / "missing.inp"), str(output))

    assert (tmp_path / "#missing.out.1#").read_text() == "foreign prior run\n"
    text = output.read_text()
    assert "M   A   P   L   E" in text
    assert "ERROR:" in text
    assert "foreign prior run" not in text


def test_malformed_legacy_replays_only_emitted_error(tmp_path):
    source = tmp_path / "bad-legacy.inp"
    source.write_text("#sp(verbose=2)\n0 1\nH 0 0 0\n")
    output = tmp_path / "bad-legacy.out"
    with pytest.raises(ValueError):
        InputReader()(str(source), str(output))

    text = output.read_text()
    assert "M   A   P   L   E" in text
    assert "ERROR:" in text
    assert "Parsing # commands..." not in text
    assert "Task set to" not in text


class _OneCallCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, state: dict[str, object], index: int):
        super().__init__()
        self._state = state
        self._index = index

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        assert atoms is not None
        forwards = self._state["forwards"]
        if not isinstance(forwards, int):
            raise TypeError("test forward counter must be int")
        self._state["forwards"] = forwards + 1
        if self._index == self._state.get("fail_at"):
            raise RuntimeError("injected evaluation failure")
        value = float(self._index + 1)
        self.results = {
            "energy": value,
            "free_energy": value,
            "forces": np.full((len(atoms), 3), -value),
        }
        if self._index == self._state.get("mutate_at"):
            atoms.positions[0, 0] += 0.25


def _identity(atoms: Atoms, index: int) -> ExpectedChildIdentity:
    marker = f"{index:064x}"[-64:]
    return ExpectedChildIdentity(
        ordered_symbols=tuple(atoms.get_chemical_symbols()),
        exact_masses_amu=tuple(float(value) for value in atoms.get_masses()),
        charge=int(atoms.info["charge"]),
        multiplicity=int(atoms.info["mult"]),
        model_input_sha256=marker,
        solvent="water",
        profile="pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v4",
        scalar_contract_id="scalar-test",
        device="cpu",
        dtype="float32",
        provider_id="provider-test",
        model_provider_id="model-provider-test",
        model_profile_id="model-profile-test",
        model_configuration_sha256="a" * 64,
        checkpoint_sha256="b" * 64,
        ddpcm_configuration_sha256="c" * 64,
        cds_configuration_sha256="d" * 64,
        pes_configuration_sha256=marker,
        source_configuration_epoch="test-epoch",
    )


def _runtime(tmp_path: Path, frames: list[Atoms]) -> _CollectionRuntimeContext:
    raw = b"#sp(mode=collection,verbose=1)\n"
    encounter = SourceEncounter.from_bytes(
        kind="input", path=tmp_path / "job.inp", encounter_ordinal=0, data=raw
    )
    spec = CollectionSpec.create(
        encounters=(encounter,),
        live_frames=tuple(frames),
        frame_sources=tuple((0, (index, index + 1)) for index in range(len(frames))),
        output_label=str(tmp_path / "job.log"),
        invariant_values={"profile": "test", "device": "cpu"},
    )
    return _CollectionRuntimeContext(
        command_control=SimpleNamespace(params={"mode": "collection"}),
        spec=spec,
        frames=tuple(frames),
        output_owner=SPCollectionOutputOwner.reserve(spec),
    )


def _authority(monkeypatch, state: dict[str, object]):
    import maple.function.calculator.route2._mace_polar_torch_calculator as calculator_module

    authority = object.__new__(RegisteredSPCollectionCalculatorFactory)
    object.__setattr__(
        authority,
        "record",
        SimpleNamespace(
            profile="pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v4"
        ),
    )
    object.__setattr__(authority, "_pes_factory", object())
    object.__setattr__(
        authority,
        "_registration_token",
        calculator_module._REGISTERED_COLLECTION_CALCULATOR_FACTORY_TOKEN,
    )

    def frame_index(atoms):
        return int(
            atoms.info.get(
                "index",
                0
                if atoms.get_chemical_symbols() in (["H"], ["O", "H", "H"])
                else 1,
            )
        )

    monkeypatch.setattr(
        RegisteredSPCollectionCalculatorFactory,
        "preflight",
        lambda self, atoms: _identity(atoms, frame_index(atoms)),
    )
    monkeypatch.setattr(
        RegisteredSPCollectionCalculatorFactory,
        "build",
        lambda self, atoms: _OneCallCalculator(state, frame_index(atoms)),
    )
    monkeypatch.setattr(
        RegisteredSPCollectionCalculatorFactory,
        "verify",
        lambda self, atoms, child, expected: None,
    )
    return authority


def _frames(count: int) -> list[Atoms]:
    result = []
    for index in range(count):
        atoms = Atoms("H" if index % 2 == 0 else "He", positions=[[0, 0, index]])
        atoms.info.update(charge=0, mult=1, index=index)
        result.append(atoms)
    return result


def test_collection_spec_is_immutable_serializable_and_maps_every_frame(tmp_path):
    frames = _frames(3)
    runtime = _runtime(tmp_path, frames)
    try:
        manifest = runtime.spec.manifest_record()
        manifest_frames = manifest["frames"]
        assert isinstance(manifest_frames, list)
        assert all(isinstance(item, dict) for item in manifest_frames)
        assert [item["source_encounter_ordinal"] for item in manifest_frames] == [
            0,
            0,
            0,
        ]
        assert [item["local_boundary"] for item in manifest_frames] == [
            [0, 1],
            [1, 2],
            [2, 3],
        ]
        assert b"Atoms" not in runtime.spec.manifest_bytes
        with pytest.raises(AttributeError):
            runtime.spec.output_label = "changed"  # type: ignore[misc]
    finally:
        runtime.output_owner.close()


def test_collection_success_uses_one_same_call_per_frame_and_restores_calculators(
    tmp_path, monkeypatch
):
    frames = _frames(3)
    originals = [object(), object(), object()]
    for atoms, original in zip(frames, originals):
        atoms.calc = original
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    runtime.authority = _authority(monkeypatch, state)
    outcome = run_sp_collection(
        runtime,
        SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
    )

    assert outcome.counts == (3, 3, 0, 0, 0)
    assert outcome.model_forward_count == 3
    assert state["forwards"] == 3
    assert [atoms.calc for atoms in frames] == originals
    assert outcome.frame_receipt is not None
    rows = [json.loads(line) for line in Path(outcome.frame_receipt.path).read_text().splitlines()]
    assert [row["state"] for row in rows] == ["success"] * 3
    assert [row["energy_eV"] for row in rows] == [1.0, 2.0, 3.0]


def test_collection_uses_calcabc_and_the_sole_finalizer_once(
    tmp_path, monkeypatch
):
    from maple.function.calculator.calculator_base import CalcABC
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
    )
    from maple.function.route2_smd_profiles import route2_smd_profile_spec
    from maple.solvation.coupling.state_equation import geometry_sha256
    from maple.solvation.derivatives.analytic import AnalyticForceEvaluation
    from maple.solvation.models.base import model_input_sha256
    from maple.solvation.api.scalar_registry import (
        PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID,
    )

    profile = route2_smd_profile_spec(
        "pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v4"
    )
    expected_scalar = profile.scalar_contract_id
    if expected_scalar is None:
        raise AssertionError("registered V4 profile requires a scalar contract")
    atoms = Atoms(
        "OHH",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        info={"charge": 0, "mult": 1, "index": 0},
    )
    runtime = _runtime(tmp_path, [atoms])
    state: dict[str, object] = {"forwards": 0}
    authority = _authority(monkeypatch, state)
    counts = {"calculate": 0, "evaluate": 0, "finalize": 0}

    class FakePES:
        scalar_contract_id = expected_scalar
        provider_id = "test-torch-pes"
        device = "cpu"

        @staticmethod
        def configuration_sha256() -> str:
            return "f" * 64

        def evaluate_forces(self, target):
            counts["evaluate"] += 1
            return AnalyticForceEvaluation(
                energy_eV=-2.5,
                forces_eV_per_A=np.full((len(target), 3), 0.125),
                geometry_sha256=geometry_sha256(target),
                model_input_sha256=model_input_sha256(target),
                configuration_sha256=self.configuration_sha256(),
                scalar_contract_id=self.scalar_contract_id,
                device=self.device,
                component_energies_eV={"test": -2.5},
                provider_id=self.provider_id,
                profile_id=profile.name,
                verification_evidence_id=(
                    PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID
                ),
                computation_dtype="float32",
            )

    def build(self, target):
        return PureMACEPolarTorchCalculator._from_test_pes(
            atoms=target,
            solvent="water",
            pes=FakePES(),
            profile_spec=profile,
        )

    real_calculate = PureMACEPolarTorchCalculator.calculate
    real_finalize = CalcABC._finalize_results

    def calculate(self, *args, **kwargs):
        counts["calculate"] += 1
        return real_calculate(self, *args, **kwargs)

    def finalize(self, *args, **kwargs):
        counts["finalize"] += 1
        return real_finalize(self, *args, **kwargs)

    monkeypatch.setattr(RegisteredSPCollectionCalculatorFactory, "build", build)
    monkeypatch.setattr(PureMACEPolarTorchCalculator, "calculate", calculate)
    monkeypatch.setattr(PureMACEPolarTorchCalculator, "_finalize_results", finalize)
    runtime.authority = authority
    outcome = run_sp_collection(
        runtime,
        SinglePoint(str(tmp_path / "unused"), [atoms], {"mode": "collection", "verbose": 1}),
    )

    assert outcome.task_success is True
    assert counts == {"calculate": 1, "evaluate": 1, "finalize": 1}
    assert outcome.frame_receipt is not None
    row = json.loads(Path(outcome.frame_receipt.path).read_text().strip())
    assert row["energy_eV"] == -2.5
    assert row["forces_eV_per_A"] == [[0.125, 0.125, 0.125]] * 3


def test_collection_preflight_failure_rejects_before_any_forward(tmp_path, monkeypatch):
    frames = _frames(4)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    authority = _authority(monkeypatch, state)

    def preflight(self, atoms):
        if atoms.info["index"] in {0, 2}:
            raise ValueError("rejected frame")
        return _identity(atoms, int(atoms.info["index"]))

    monkeypatch.setattr(RegisteredSPCollectionCalculatorFactory, "preflight", preflight)
    runtime.authority = authority
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )
    assert captured.value.outcome.terminal_states == (
        "rejected_preflight",
        "not_attempted",
        "rejected_preflight",
        "not_attempted",
    )
    assert captured.value.outcome.model_forward_count == 0
    assert state["forwards"] == 0


def test_nonfinite_frame_is_diagnostic_only_and_never_evaluated(
    tmp_path, monkeypatch
):
    frames = _frames(2)
    frames[1].positions[0, 0] = np.nan
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    runtime.authority = _authority(monkeypatch, state)
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )

    assert captured.value.outcome.terminal_states == (
        "not_attempted",
        "rejected_preflight",
    )
    assert captured.value.outcome.model_forward_count == 0
    assert captured.value.outcome.frame_receipt is not None
    rows = [
        json.loads(line)
        for line in Path(captured.value.outcome.frame_receipt.path).read_text().splitlines()
    ]
    assert rows[1]["input_geometry"]["positions_angstrom"][0][0] == {
        "nonfinite": "nan"
    }


def test_nonfinite_mass_is_tagged_and_rejected_before_forward(tmp_path, monkeypatch):
    frames = [
        Atoms(
            "OHH",
            positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
            info={"charge": 0, "mult": 1, "index": 0},
        )
    ]
    frames[0].arrays["masses"] = np.array([np.nan, 1.008, 1.008])
    runtime = _runtime(tmp_path, frames)
    try:
        manifest = runtime.spec.manifest_record()
        manifest_frames = manifest["frames"]
        assert isinstance(manifest_frames, list)
        assert isinstance(manifest_frames[0], dict)
        assert manifest_frames[0]["masses_amu"][0] == {"nonfinite": "nan"}
        state: dict[str, object] = {"forwards": 0}
        runtime.authority = _authority(monkeypatch, state)
        with pytest.raises(SPCollectionFailure) as captured:
            run_sp_collection(
                runtime,
                SinglePoint(
                    str(tmp_path / "unused"),
                    frames,
                    {"mode": "collection", "verbose": 1},
                ),
            )
        assert captured.value.outcome.terminal_states == ("rejected_preflight",)
        assert captured.value.outcome.model_forward_count == 0
        assert state["forwards"] == 0
    finally:
        runtime.output_owner.close()


def test_registered_factory_failure_marks_every_frame_not_attempted(
    tmp_path, monkeypatch
):
    frames = _frames(4)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    authority = _authority(monkeypatch, state)
    calls = {"preflight": 0}

    def global_failure(self, atoms):
        calls["preflight"] += 1
        raise SPCollectionGlobalPreflightError("adapter identity drift")

    monkeypatch.setattr(
        RegisteredSPCollectionCalculatorFactory, "preflight", global_failure
    )
    runtime.authority = authority
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )

    assert calls["preflight"] == 1
    assert captured.value.outcome.terminal_states == ("not_attempted",) * 4
    assert captured.value.outcome.model_forward_count == 0


def test_collection_runtime_failure_keeps_prefix_and_marks_suffix(tmp_path, monkeypatch):
    frames = _frames(4)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0, "fail_at": 1}
    runtime.authority = _authority(monkeypatch, state)
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )
    assert captured.value.outcome.terminal_states == (
        "success",
        "runtime_failed",
        "not_attempted",
        "not_attempted",
    )
    assert captured.value.outcome.model_forward_count == 2
    assert state["forwards"] == 2


def test_collection_detects_frame_mutation_during_the_one_forward(
    tmp_path, monkeypatch
):
    frames = _frames(3)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0, "mutate_at": 1}
    runtime.authority = _authority(monkeypatch, state)
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )
    assert captured.value.outcome.terminal_states == (
        "success",
        "runtime_failed",
        "not_attempted",
    )
    assert captured.value.outcome.model_forward_count == 2


def test_collection_detects_child_identity_drift_after_evaluation(
    tmp_path, monkeypatch
):
    frames = _frames(2)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    authority = _authority(monkeypatch, state)
    calls = {"verify": 0}

    def verify(self, atoms, child, expected):
        calls["verify"] += 1
        if calls["verify"] == 2:
            raise RuntimeError("child identity drift")

    monkeypatch.setattr(RegisteredSPCollectionCalculatorFactory, "verify", verify)
    runtime.authority = authority
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )
    assert captured.value.outcome.terminal_states == (
        "runtime_failed",
        "not_attempted",
    )
    assert captured.value.outcome.model_forward_count == 1


def test_collection_rejects_missing_canonical_finalizer_publication(
    tmp_path, monkeypatch
):
    frames = _frames(2)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    authority = _authority(monkeypatch, state)
    monkeypatch.setattr(
        RegisteredSPCollectionCalculatorFactory,
        "build",
        lambda self, atoms: Calculator(),
    )
    runtime.authority = authority
    single_point = SinglePoint(
        str(tmp_path / "unused"),
        frames,
        {"mode": "collection", "verbose": 1},
    )
    monkeypatch.setattr(
        single_point,
        "_evaluate_structure",
        lambda atoms: (7.0, np.zeros((len(atoms), 3))),
    )

    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(runtime, single_point)

    assert captured.value.outcome.terminal_states == (
        "runtime_failed",
        "not_attempted",
    )
    assert captured.value.outcome.model_forward_count == 1
    receipt = captured.value.outcome.frame_receipt
    assert receipt is not None
    rows = [
        json.loads(line)
        for line in Path(receipt.path).read_text().splitlines()
    ]
    assert "energy_eV" not in rows[0]
    assert "forces_eV_per_A" not in rows[0]


def test_collection_jsonl_short_writes_are_completed_and_verified(
    tmp_path, monkeypatch
):
    frames = _frames(2)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    runtime.authority = _authority(monkeypatch, state)
    frames_fd = runtime.output_owner._frames_fd
    real_write = os.write

    def short_write(descriptor, data):
        if descriptor == frames_fd and len(data) > 11:
            return real_write(descriptor, data[:11])
        return real_write(descriptor, data)

    monkeypatch.setattr(os, "write", short_write)
    outcome = run_sp_collection(
        runtime,
        SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
    )
    assert outcome.task_success is True
    assert outcome.frame_receipt is not None
    outcome.frame_receipt.verify()


def test_collection_jsonl_zero_progress_keeps_physical_success_and_stops_suffix(
    tmp_path, monkeypatch
):
    frames = _frames(3)
    originals = [object(), object(), object()]
    for frame, original in zip(frames, originals):
        frame.calc = original
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    runtime.authority = _authority(monkeypatch, state)
    frames_fd = runtime.output_owner._frames_fd
    real_write = os.write

    def zero_second_record(descriptor, data):
        if descriptor == frames_fd and b'"frame-000001"' in bytes(data):
            return 0
        return real_write(descriptor, data)

    monkeypatch.setattr(os, "write", zero_second_record)
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )

    assert captured.value.outcome.terminal_states == (
        "success",
        "success",
        "not_attempted",
    )
    assert captured.value.outcome.model_forward_count == 2
    assert captured.value.outcome.frame_receipt is None
    assert [frame.calc for frame in frames] == originals


def test_status_failure_retains_verified_jsonl_and_physical_partition(
    tmp_path, monkeypatch
):
    frames = _frames(2)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    runtime.authority = _authority(monkeypatch, state)
    monkeypatch.setattr(
        SPCollectionOutputOwner,
        "finalize_status",
        lambda self, record: (_ for _ in ()).throw(OSError("status write failed")),
    )
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )

    outcome = captured.value.outcome
    assert outcome.terminal_states == ("success", "success")
    assert outcome.model_forward_count == 2
    assert outcome.frame_receipt is not None
    outcome.frame_receipt.verify()
    assert outcome.persistence_issues[0].message == "status write failed"


def test_disk_artifacts_are_records_not_terminal_completion_authority(
    tmp_path, monkeypatch
):
    frames = _frames(2)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    runtime.authority = _authority(monkeypatch, state)
    outcome = run_sp_collection(
        runtime,
        SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
    )

    assert outcome.task_success is True
    status = json.loads(Path(runtime.spec.status_path).read_text())
    log_text = Path(runtime.spec.output_path).read_text()
    assert status["artifact_record_only"] is True
    assert status["completion_authority"] == (
        "successful_api_outcome_or_observed_cli_exit_code_0"
    )
    assert "task_success" not in status
    assert "completed" not in status
    assert '"task_success":true' not in log_text
    assert '"completed":true' not in log_text
    assert outcome.frame_receipt is not None
    assert outcome.log_receipt is not None
    assert outcome.status_receipt is not None


def test_log_close_failure_is_typed_and_never_leaves_disk_success(
    tmp_path, monkeypatch
):
    frames = _frames(1)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    runtime.authority = _authority(monkeypatch, state)
    log_fd = runtime.output_owner._log_fd
    real_close = os.close

    def fail_log_close(descriptor):
        if descriptor == log_fd:
            raise OSError("injected log close failure")
        return real_close(descriptor)

    monkeypatch.setattr(os, "close", fail_log_close)
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )

    assert any(
        issue.artifact == "log" and issue.operation == "close"
        for issue in captured.value.outcome.persistence_issues
    )
    status_path = Path(runtime.spec.status_path)
    if status_path.exists() and status_path.stat().st_size:
        status = json.loads(status_path.read_text())
        assert "task_success" not in status
        assert "completed" not in status


@pytest.mark.parametrize(
    ("artifact", "operation"),
    [
        ("frames", "fsync"), ("log", "fsync"), ("status", "fsync"),
        ("frames", "close"), ("log", "close"), ("status", "close"),
    ],
)
def test_artifact_fsync_and_close_faults_are_typed_and_consumed(
    tmp_path, monkeypatch, artifact, operation
):
    frames = _frames(1)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    runtime.authority = _authority(monkeypatch, state)
    descriptor = getattr(runtime.output_owner, f"_{artifact}_fd")
    real_fsync = os.fsync
    real_close = os.close
    calls = {"target_fsync": 0}

    def injected_fsync(fd):
        if fd == descriptor:
            calls["target_fsync"] += 1
            threshold = 2 if artifact == "frames" else 1
            if operation == "fsync" and calls["target_fsync"] == threshold:
                raise OSError(f"injected {artifact} fsync failure")
        return real_fsync(fd)

    def injected_close(fd):
        if operation == "close" and fd == descriptor:
            raise OSError(f"injected {artifact} close failure")
        return real_close(fd)

    monkeypatch.setattr(os, "fsync", injected_fsync)
    monkeypatch.setattr(os, "close", injected_close)
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )

    assert any(
        issue.artifact == artifact and issue.operation == operation
        for issue in captured.value.outcome.persistence_issues
    )
    assert getattr(runtime.output_owner, f"_{artifact}_fd") == -1


@pytest.mark.parametrize("artifact", ["frames", "log", "status"])
def test_artifact_readback_content_mismatch_is_typed(
    tmp_path, monkeypatch, artifact
):
    import maple.function.dispatcher.sp.collection as collection_module

    frames = _frames(1)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    runtime.authority = _authority(monkeypatch, state)
    target = (
        runtime.spec.output_path
        if artifact == "log"
        else getattr(runtime.spec, f"{artifact}_path")
    )
    real_readback = collection_module._readback_owned

    def altered_readback(path, device, inode):
        data = real_readback(path, device, inode)
        if path != target:
            return data
        if artifact == "frames":
            return data.replace(b'"frame_id"', b'"Frame_id"', 1)
        if artifact == "log":
            return b"X" + data[1:]
        return data.replace(b'"workflow":"sp"', b'"workflow":"xx"', 1)

    monkeypatch.setattr(collection_module, "_readback_owned", altered_readback)
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(
            runtime,
            SinglePoint(str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}),
        )

    assert any(
        issue.artifact == artifact and issue.operation == "content_verify"
        for issue in captured.value.outcome.persistence_issues
    )


def test_owned_readback_rejects_inode_mismatch_before_read(tmp_path, monkeypatch):
    import maple.function.dispatcher.sp.collection as collection_module

    path = tmp_path / "identity-bound.log"
    path.write_bytes(b"foreign-data-must-not-be-read")
    identity = path.stat()
    monkeypatch.setattr(
        os,
        "read",
        lambda *args, **kwargs: pytest.fail("inode mismatch must precede read"),
    )

    with pytest.raises(RuntimeError, match="inode changed"):
        collection_module._readback_owned(
            str(path), identity.st_dev, identity.st_ino + 1
        )


def test_output_reservation_rejects_existing_entry_without_truncation(tmp_path):
    frames = _frames(1)
    foreign = tmp_path / "job.log"
    foreign.write_text("foreign\n")
    raw = b"input"
    encounter = SourceEncounter.from_bytes(
        kind="input", path=tmp_path / "job.inp", encounter_ordinal=0, data=raw
    )
    spec = CollectionSpec.create(
        encounters=(encounter,),
        live_frames=tuple(frames),
        frame_sources=((0, (0, 1)),),
        output_label=str(foreign),
        invariant_values={},
    )
    with pytest.raises(FileExistsError):
        SPCollectionOutputOwner.reserve(spec)
    assert foreign.read_text() == "foreign\n"


def test_partial_output_reservation_remains_visible_and_unclaimed(
    tmp_path, monkeypatch
):
    frames = _frames(1)
    raw = b"input"
    encounter = SourceEncounter.from_bytes(
        kind="input", path=tmp_path / "job.inp", encounter_ordinal=0, data=raw
    )
    spec = CollectionSpec.create(
        encounters=(encounter,),
        live_frames=tuple(frames),
        frame_sources=((0, (0, 1)),),
        output_label=str(tmp_path / "partial.log"),
        invariant_values={},
    )
    real_open = os.open
    calls = {"count": 0}

    def fail_second_reservation(path, flags, mode=0o777):
        calls["count"] += 1
        if calls["count"] == 2:
            raise FileExistsError("injected sidecar race")
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "open", fail_second_reservation)
    with pytest.raises(FileExistsError, match="sidecar race"):
        SPCollectionOutputOwner.reserve(spec)

    assert Path(spec.output_label).exists()
    assert Path(spec.output_label).read_bytes() == b""
    assert not Path(spec.frames_label).exists()
    assert not Path(spec.status_label).exists()


def test_setcalculator_collection_logging_shares_the_owned_descriptor(
    tmp_path
):
    from maple.function.calculator.set_calculator import SetCalculator

    frames = _frames(1)
    runtime = _runtime(tmp_path, frames)
    runtime.output_owner.write_log("owned-prefix\n")
    calculator = SetCalculator(
        "cpu",
        "macepolm",
        runtime.spec.output_path,
        log_sink=runtime.output_owner.write_log,
    )
    calculator.log_info(["setcalculator-direct\n"])
    runtime.output_owner.write_log("collection-outcome\n")
    runtime.output_owner.close()

    assert Path(runtime.spec.output_path).read_text() == (
        "owned-prefix\nsetcalculator-direct\ncollection-outcome\n"
    )


def test_input_reader_builds_explicit_heterogeneous_encounter_mapping(tmp_path):
    input_path = tmp_path / "heterogeneous.inp"
    input_path.write_text(
        "\n".join(
            _collection_settings()
            + [
                "0 1", "O 0 0 0", "H 0.96 0 0", "H -0.24 0.93 0", "&",
                "0 1", "C 0 0 0", "H 0.63 0.63 0.63",
                "H -0.63 -0.63 0.63", "H -0.63 0.63 -0.63",
                "H 0.63 -0.63 -0.63",
            ]
        )
        + "\n"
    )
    reader = InputReader()
    result = reader(str(input_path), str(tmp_path / "heterogeneous.log"))
    try:
        assert isinstance(result, Molecules)
        assert len(result.multiatoms) == 2
        context = reader.collection_context
        assert context is not None
        assert context.spec.frames[0].symbols == ("O", "H", "H")
        assert context.spec.frames[1].symbols == ("C", "H", "H", "H", "H")
        assert context.spec.frames[0].source_encounter_ordinal == 0
        assert context.spec.frames[1].source_encounter_ordinal == 0
    finally:
        assert reader.collection_context is not None
        reader.collection_context.output_owner.close()


def test_malformed_collection_parse_creates_no_unowned_outputs(tmp_path):
    input_path = tmp_path / "malformed.inp"
    input_path.write_text("#sp(mode=collection,verbose=1)\n0 1\nH 0 0 0\n")
    output = tmp_path / "malformed.log"

    with pytest.raises(ValueError, match="registered pure Torch V4 profile"):
        InputReader()(str(input_path), str(output))

    assert not output.exists()
    assert not (tmp_path / "malformed_sp_frames.jsonl").exists()
    assert not (tmp_path / "malformed_status.json").exists()


def test_input_reader_parses_the_same_external_bytes_it_hashes(
    tmp_path, monkeypatch
):
    import maple.function.read.input_reader as input_reader_module

    source = tmp_path / "frame.xyz"
    original = b"3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"
    source.write_bytes(original)
    input_path = tmp_path / "snapshot.inp"
    input_path.write_text(
        "\n".join(_collection_settings() + ["0 1", f"XYZ {source}"]) + "\n"
    )
    real_reader = input_reader_module.XYZReader

    def mutate_after_snapshot(file_path, *args, **kwargs):
        source.write_bytes(b"1\nchanged\nC 9 9 9\n")
        return real_reader(file_path, *args, **kwargs)

    monkeypatch.setattr(input_reader_module, "XYZReader", mutate_after_snapshot)
    reader = InputReader()
    atoms = reader(str(input_path), str(tmp_path / "snapshot.log"))
    try:
        assert isinstance(atoms, Atoms)
        assert atoms.get_chemical_symbols() == ["O", "H", "H"]
        assert reader.collection_context is not None
        encounter = reader.collection_context.spec.encounters[1]
        assert encounter.data == original
        assert encounter.sha256 == __import__("hashlib").sha256(original).hexdigest()
        assert reader.collection_context.spec.frames[0].source_encounter_ordinal == 1
    finally:
        assert reader.collection_context is not None
        reader.collection_context.output_owner.close()


def test_engine_routes_collection_through_dispatcher_and_single_point(
    tmp_path, monkeypatch
):
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
    )
    from maple.function.dispatcher import channel as channel_module
    from maple.function.dispatcher.dispatcher import Dispatcher
    from maple.function.dispatcher import legacy_units
    from maple.function.engine import engine

    input_path = tmp_path / "engine.inp"
    input_path.write_text(
        "\n".join(
            _collection_settings()
            + [
                "0 1", "O 0 0 0", "H 0.96 0 0", "H -0.24 0.93 0", "&",
                "0 1", "C 0 0 0", "H 0.63 0.63 0.63",
                "H -0.63 -0.63 0.63", "H -0.63 0.63 -0.63",
                "H 0.63 -0.63 -0.63",
            ]
        )
        + "\n"
    )
    state: dict[str, object] = {"forwards": 0}
    authority = _authority(monkeypatch, state)
    counts = {"resolve": 0, "preflight": 0, "units": 0, "executor": 0, "sp": 0}
    real_resolve = channel_module.resolve_dispatch_request
    real_preflight = channel_module.preflight_dispatch_request
    real_units = legacy_units.legacy_hartree_job_calculators
    real_executor = Dispatcher._dispatch_legacy
    real_sp_init = SinglePoint.__init__

    def counted_resolve(*args, **kwargs):
        counts["resolve"] += 1
        return real_resolve(*args, **kwargs)

    def counted_preflight(*args, **kwargs):
        counts["preflight"] += 1
        return real_preflight(*args, **kwargs)

    @contextmanager
    def counted_units(atoms):
        counts["units"] += 1
        with real_units(atoms):
            yield

    def counted_executor(self, *args, **kwargs):
        counts["executor"] += 1
        return real_executor(self, *args, **kwargs)

    def counted_sp_init(self, *args, **kwargs):
        counts["sp"] += 1
        real_sp_init(self, *args, **kwargs)

    def fake_initiator(self, model, device):
        self.calulator = object.__new__(PureMACEPolarTorchCalculator)

    monkeypatch.setattr(engine, "_mlp_initiator", fake_initiator)
    monkeypatch.setattr(channel_module, "resolve_dispatch_request", counted_resolve)
    monkeypatch.setattr(
        channel_module, "preflight_dispatch_request", counted_preflight
    )
    monkeypatch.setattr(legacy_units, "legacy_hartree_job_calculators", counted_units)
    monkeypatch.setattr(Dispatcher, "_dispatch_legacy", counted_executor)
    monkeypatch.setattr(SinglePoint, "__init__", counted_sp_init)
    monkeypatch.setattr(
        RegisteredSPCollectionCalculatorFactory,
        "from_seed",
        classmethod(lambda cls, seed: authority),
    )
    outcome = engine()(str(input_path), str(tmp_path / "engine.log"))

    assert isinstance(outcome, SPCollectionOutcome)
    assert outcome.task_success is True
    assert outcome.terminal_states == ("success", "success")
    assert outcome.model_forward_count == 2
    assert state["forwards"] == 2
    assert counts == {
        "resolve": 1,
        "preflight": 1,
        "units": 1,
        "executor": 1,
        "sp": 1,
    }


def test_legacy_engine_keeps_none_return_after_common_execution(
    tmp_path, monkeypatch
):
    import torch
    from maple.function.engine import engine

    eng = engine()
    output = tmp_path / "legacy-engine.log"

    def fake_reader(input_file_name, output_file_name=None):
        eng.atoms = Atoms("H")
        eng.output = str(output)
        eng.device = torch.device("cpu")
        eng.model = 0
        eng.jobtype = 0
        eng.d4 = False
        eng.model_options = {}
        eng.extra = {}
        eng.commandcontrol = CommandControl.from_settings(["#sp"])
        eng.collection_context = None

    monkeypatch.setattr(eng, "_input_reader", fake_reader)
    monkeypatch.setattr(eng, "_mlp_initiator", lambda model, device: None)
    monkeypatch.setattr(
        eng, "_jobtype_dispatcher", lambda *args, **kwargs: {"legacy": "result"}
    )
    monkeypatch.setattr(
        "maple.function.timer.timer.print_summary",
        lambda output_path: Path(output_path).write_text("summary\n"),
    )

    assert eng("unused.inp", str(output)) is None
    assert output.read_text() == "summary\n"


def test_engine_output_collision_preserves_foreign_file_and_skips_model(
    tmp_path, monkeypatch
):
    from maple.function.engine import engine

    input_path = tmp_path / "collision.inp"
    input_path.write_text(
        "\n".join(_collection_settings() + ["0 1", "H 0 0 0", "&", "0 1", "He 0 0 1"]) + "\n"
    )
    output = tmp_path / "collision.log"
    output.write_text("foreign-content\n")
    called = {"model": False}

    def forbidden_model(self, model, device):
        called["model"] = True
        raise AssertionError("collision must fail before model construction")

    monkeypatch.setattr(engine, "_mlp_initiator", forbidden_model)
    with pytest.raises(SPCollectionFailure) as captured:
        engine()(str(input_path), str(output))

    assert called["model"] is False
    assert output.read_text() == "foreign-content\n"
    assert captured.value.outcome.terminal_states == (
        "not_attempted",
        "not_attempted",
    )
    assert captured.value.outcome.model_forward_count == 0


def test_engine_model_construction_failure_finalizes_all_not_attempted(
    tmp_path, monkeypatch
):
    from maple.function.engine import engine

    input_path = tmp_path / "model-failure.inp"
    input_path.write_text(
        "\n".join(
            _collection_settings()
            + [
                "0 1", "O 0 0 0", "H 0.96 0 0", "H -0.24 0.93 0", "&",
                "0 1", "C 0 0 0", "H 0.63 0.63 0.63",
                "H -0.63 -0.63 0.63", "H -0.63 0.63 -0.63",
                "H 0.63 -0.63 -0.63",
            ]
        )
        + "\n"
    )

    def fail_model(self, model, device):
        raise RuntimeError("registered seed construction failed")

    monkeypatch.setattr(engine, "_mlp_initiator", fail_model)
    with pytest.raises(SPCollectionFailure) as captured:
        engine()(str(input_path), str(tmp_path / "model-failure.log"))

    outcome = captured.value.outcome
    assert outcome.terminal_states == ("not_attempted", "not_attempted")
    assert outcome.model_forward_count == 0
    assert outcome.frame_receipt is not None
    rows = [
        json.loads(line)
        for line in Path(outcome.frame_receipt.path).read_text().splitlines()
    ]
    assert [row["state"] for row in rows] == ["not_attempted", "not_attempted"]


@pytest.mark.parametrize(
    ("first_symbols", "second_symbols", "expected_states"),
    [
        (("Xe",), ("O", "H", "H"), ("rejected_preflight", "not_attempted")),
        (("O", "H", "H"), ("Xe",), ("not_attempted", "rejected_preflight")),
    ],
)
def test_engine_domain_preflights_all_frames_before_seed_construction(
    tmp_path, monkeypatch, first_symbols, second_symbols, expected_states
):
    from maple.function.engine import engine

    def block(symbols):
        if symbols == ("Xe",):
            return ["0 1", "Xe 0 0 0"]
        return ["0 1", "O 0 0 0", "H 0.96 0 0", "H -0.24 0.93 0"]

    input_path = tmp_path / "domain-preflight.inp"
    input_path.write_text(
        "\n".join(
            _collection_settings()
            + block(first_symbols)
            + ["&"]
            + block(second_symbols)
        )
        + "\n"
    )
    called = {"seed": False}

    def forbidden_seed(self, model, device):
        called["seed"] = True
        raise AssertionError("domain rejection must precede seed construction")

    monkeypatch.setattr(engine, "_mlp_initiator", forbidden_seed)
    with pytest.raises(SPCollectionFailure) as captured:
        engine()(str(input_path), str(tmp_path / "domain-preflight.log"))

    assert called["seed"] is False
    assert captured.value.outcome.terminal_states == expected_states
    assert captured.value.outcome.model_forward_count == 0


def test_collection_preserves_exact_output_label_and_separate_resolved_path(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    input_path = tmp_path / "relative-label.inp"
    input_path.write_text(
        "\n".join(
            _collection_settings()
            + ["0 1", "O 0 0 0", "H 0.96 0 0", "H -0.24 0.93 0"]
        )
        + "\n"
    )
    reader = InputReader()
    reader(str(input_path), "relative-label.log")
    try:
        assert reader.collection_context is not None
        spec = reader.collection_context.spec
        assert spec.output_label == "relative-label.log"
        assert spec.output_path == str(tmp_path / "relative-label.log")
        assert spec.frames_label == "relative-label_sp_frames.jsonl"
        assert spec.frames_path == str(tmp_path / "relative-label_sp_frames.jsonl")
    finally:
        if reader.collection_context is not None:
            reader.collection_context.output_owner.close()
