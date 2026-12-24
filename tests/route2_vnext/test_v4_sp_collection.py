from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms

from maple.function.calculator.calculator_base import EV2HARTREE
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


def _molecule_block(name: str) -> list[str]:
    blocks = {
        "water": ["0 1", "O 0 0 0", "H 0.96 0 0", "H -0.24 0.93 0"],
        "methane": [
            "0 1", "C 0 0 0", "H 0.63 0.63 0.63",
            "H -0.63 -0.63 0.63", "H -0.63 0.63 -0.63",
            "H 0.63 -0.63 -0.63",
        ],
        "xenon": ["0 1", "Xe 0 0 0"],
    }
    return blocks[name]


def _collection_input(names: tuple[str, ...]) -> str:
    lines = list(_collection_settings())
    for index, name in enumerate(names):
        if index:
            lines.append("&")
        lines.extend(_molecule_block(name))
    return "\n".join(lines) + "\n"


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
        if self._index == self._state.get("oom_at"):
            raise MemoryError("injected out of memory")
        if self._index == self._state.get("fail_at"):
            raise RuntimeError("injected evaluation failure")
        # Publish like a real MAPLE calculator: Hartree and Hartree/A for
        # a frame whose eV energy is index + 1.
        value = float(self._index + 1)
        self.results = {
            "energy": value * EV2HARTREE,
            "free_energy": value * EV2HARTREE,
            "forces": np.full((len(atoms), 3), -value * EV2HARTREE),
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
        output_owner=SPCollectionOutputOwner.reserve(spec, frames),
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
    assert sorted(f.name for f in tmp_path.iterdir()) == [
        "job.log", "job_0001.log", "job_0002.log", "job_0003.log",
    ]
    summary = (tmp_path / "job.log").read_text()
    for number in (1, 2, 3):
        filename = f"job_{number:04d}.log"
        text = (tmp_path / filename).read_text()
        assert f"Member {number}: success" in summary and filename in summary
        assert f"Energy: {number * EV2HARTREE:.10f} Hartree" in text
        assert text.count("Charge: 0, Multiplicity: 1") == 1
        assert "Gradients (Hartree/Angstrom)" in text
        assert f"{number * EV2HARTREE:.8f}" in text


def test_collection_prints_the_same_constrained_gradient_as_ordinary_sp(
    tmp_path, monkeypatch
):
    ordinary = _frames(1)[0]
    collection = ordinary.copy()
    ordinary.set_constraint(FixAtoms(indices=[0]))
    collection.set_constraint(FixAtoms(indices=[0]))
    state: dict[str, object] = {"forwards": 0}
    calculator = _OneCallCalculator(state, 0)
    ordinary.calc = calculator
    single = SinglePoint(str(tmp_path / "ordinary.log"), ordinary, {"verbose": 1})
    single._run_single()

    runtime = _runtime(tmp_path, [collection])
    runtime.authority = _authority(monkeypatch, state)
    run_sp_collection(
        runtime,
        SinglePoint("unused", [collection], {"mode": "collection", "verbose": 1}),
    )

    ordinary_gradient = (tmp_path / "ordinary.log").read_text().split(
        "Gradients (Hartree/Angstrom):\n", 1
    )[1].splitlines()[:3]
    collection_gradient = (tmp_path / "job_0001.log").read_text().split(
        "Gradients (Hartree/Angstrom):\n", 1
    )[1].splitlines()[:3]
    assert collection_gradient == ordinary_gradient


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
    text = (tmp_path / "job_0001.log").read_text()
    assert f"Energy: {-2.5 * EV2HARTREE:.10f} Hartree" in text
    assert text.count(f"{-0.125 * EV2HARTREE:.8f}") == 9


def test_collection_preflight_failure_skips_only_rejected_frames(tmp_path, monkeypatch):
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
        "success",
        "rejected_preflight",
        "success",
    )
    assert captured.value.outcome.model_forward_count == 2
    assert state["forwards"] == 2
    for i in range(1, 5):
        member = (tmp_path / f"job_{i:04d}.log").read_text()
        if i in (1, 3):
            assert "ERROR: ValueError: rejected frame" in member
        else:
            assert "Energy:" in member and "ERROR:" not in member
    assert not list(tmp_path.glob("*.json*"))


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
        "success",
        "rejected_preflight",
    )
    assert captured.value.outcome.model_forward_count == 1
    assert state["forwards"] == 1
    assert "ERROR:" in (tmp_path / "job_0002.log").read_text()
    assert "Energy:" in (tmp_path / "job_0001.log").read_text()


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


def test_collection_runtime_failure_does_not_stop_later_members(tmp_path, monkeypatch):
    frames = _frames(4)
    originals = [object() for _ in frames]
    for atoms, calculator in zip(frames, originals):
        atoms.calc = calculator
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
        "success",
        "success",
    )
    assert captured.value.outcome.model_forward_count == 4
    assert captured.value.outcome.task_success is False
    assert state["forwards"] == 4
    assert [atoms.calc for atoms in frames] == originals
    assert "Energy:" in (tmp_path / "job_0001.log").read_text()
    failed = (tmp_path / "job_0002.log").read_text()
    assert "ERROR: RuntimeError: injected evaluation failure" in failed
    assert "Traceback (most recent call last)" in failed
    for i in (3, 4):
        text = (tmp_path / f"job_{i:04d}.log").read_text()
        assert "Energy:" in text
        assert "ERROR:" not in text
    assert "Member 2: runtime_failed" in (tmp_path / "job.log").read_text()
    assert not list(tmp_path.glob("*.json*"))


def test_skip_and_child_build_failure_preserve_remaining_indices(tmp_path, monkeypatch):
    frames = _frames(4)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0, "fail_at": 2}
    runtime.authority = _authority(monkeypatch, state)
    built = []

    def preflight(self, atoms):
        index = atoms.info["index"]
        if index == 0:
            raise ValueError("bad input")
        return _identity(atoms, index)

    def build(self, atoms):
        index = atoms.info["index"]
        built.append(index)
        if index == 1:
            raise ValueError("cannot construct this member")
        return _OneCallCalculator(state, index)

    monkeypatch.setattr(RegisteredSPCollectionCalculatorFactory, "preflight", preflight)
    monkeypatch.setattr(RegisteredSPCollectionCalculatorFactory, "build", build)
    with pytest.raises(SPCollectionFailure) as failure:
        run_sp_collection(
            runtime, SinglePoint("unused", frames, {"mode": "collection", "verbose": 1})
        )
    assert built == [1, 2, 3]
    assert failure.value.outcome.terminal_states == (
        "rejected_preflight", "runtime_failed", "runtime_failed", "success",
    )
    assert failure.value.outcome.model_forward_count == state["forwards"] == 2
    assert "cannot construct this member" in (tmp_path / "job_0002.log").read_text()
    assert "injected evaluation failure" in (tmp_path / "job_0003.log").read_text()
    assert f"Energy: {4 * EV2HARTREE:.10f}" in (tmp_path / "job_0004.log").read_text()


def test_collection_out_of_memory_aborts_remaining_members(tmp_path, monkeypatch):
    frames = _frames(4)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0, "oom_at": 1}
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

    assert captured.value.outcome.terminal_states == (
        "success",
        "runtime_failed",
        "not_attempted",
        "not_attempted",
    )
    assert captured.value.outcome.model_forward_count == 2
    assert state["forwards"] == 2
    assert "injected out of memory" in (tmp_path / "job_0002.log").read_text()
    assert "not_attempted" in (tmp_path / "job_0003.log").read_text()
    assert "not_attempted" in (tmp_path / "job_0004.log").read_text()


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
    text = (tmp_path / "job_0001.log").read_text()
    assert "ERROR:" in text and "Energy:" not in text and "Gradients" not in text


def test_old_collection_sidecars_are_ignored_and_untouched(tmp_path, monkeypatch):
    old = [tmp_path / "job_sp_frames.jsonl", tmp_path / "job_status.json"]
    for path in old:
        path.write_text("previous run")
    frames = _frames(1)
    runtime = _runtime(tmp_path, frames)
    runtime.authority = _authority(monkeypatch, {"forwards": 0})
    run_sp_collection(
        runtime, SinglePoint("unused", frames, {"mode": "collection", "verbose": 1})
    )
    assert [path.read_text() for path in old] == ["previous run"] * 2


def test_member_replaced_before_header_setup_returns_is_not_ours(tmp_path, monkeypatch):
    from maple.function.dispatcher.optimization.algorithm import _common

    init_outputs = _common.member_outputs
    foreign = tmp_path / "job_0001.log"

    def replace_member(*args, **kwargs):
        outputs = init_outputs(*args, **kwargs)
        foreign.rename(tmp_path / "moved.log")
        foreign.write_text("foreign")
        return outputs

    monkeypatch.setattr(_common, "member_outputs", replace_member)
    frames = _frames(1)
    runtime = _runtime(tmp_path, frames)
    runtime.authority = _authority(monkeypatch, {"forwards": 0})
    with pytest.raises(SPCollectionFailure) as caught:
        run_sp_collection(
            runtime, SinglePoint("unused", frames, {"mode": "collection", "verbose": 1})
        )
    assert not caught.value.outcome.task_success
    assert foreign.read_text() == "foreign"


def test_member_collision_during_calculation_cannot_overwrite_or_report_success(
    tmp_path, monkeypatch
):
    frames = _frames(3)
    runtime = _runtime(tmp_path, frames)
    state: dict[str, object] = {"forwards": 0}
    runtime.authority = _authority(monkeypatch, state)
    foreign = tmp_path / "job_0002.log"
    assert "Member 2" in foreign.read_text()
    foreign.write_text("foreign")
    with pytest.raises(SPCollectionFailure) as caught:
        run_sp_collection(
            runtime, SinglePoint("unused", frames, {"mode": "collection", "verbose": 1})
        )
    assert foreign.read_text() == "foreign"
    assert not caught.value.outcome.task_success
    assert caught.value.outcome.termination_reason == "persistence_failure"
    assert caught.value.outcome.terminal_states == ("success", "runtime_failed", "not_attempted")
    assert "ERROR:" in (tmp_path / "job.log").read_text()
    assert state["forwards"] == 2


@pytest.mark.parametrize("operation", ["write", "close"])
def test_job_log_failure_cannot_report_success(tmp_path, monkeypatch, operation):
    import os
    from maple.function.dispatcher.sp import collection

    frames = _frames(1)
    runtime = _runtime(tmp_path, frames)
    runtime.authority = _authority(monkeypatch, {"forwards": 0})
    descriptor = runtime.output_owner._log_fd
    real_operation = getattr(os, operation)

    def fail_log(fd, *args):
        if fd == descriptor:
            if operation == "close":
                real_operation(fd)
            raise OSError(f"job log {operation} failed")
        return real_operation(fd, *args)

    monkeypatch.setattr(collection.os, operation, fail_log)
    with pytest.raises(SPCollectionFailure, match=f"job log {operation} failed") as caught:
        run_sp_collection(
            runtime, SinglePoint("unused", frames, {"mode": "collection", "verbose": 1})
        )
    assert not caught.value.outcome.task_success
    assert caught.value.outcome.termination_reason == "persistence_failure"
    assert runtime.output_owner._log_fd == -1
    assert "Energy:" in (tmp_path / "job_0001.log").read_text()


def test_replaced_job_log_fails_without_touching_replacement(tmp_path, monkeypatch):
    frames = _frames(1)
    runtime = _runtime(tmp_path, frames)
    runtime.authority = _authority(monkeypatch, {"forwards": 0})
    output = tmp_path / "job.log"
    output.rename(tmp_path / "moved.log")
    output.write_text("foreign")
    with pytest.raises(SPCollectionFailure) as caught:
        run_sp_collection(
            runtime, SinglePoint("unused", frames, {"mode": "collection", "verbose": 1})
        )
    assert not caught.value.outcome.task_success
    assert output.read_text() == "foreign"


def test_cli_startup_failure_is_logged_once(tmp_path, monkeypatch, capsys):
    from maple import main as cli
    import maple.function.engine as module

    src = tmp_path / "startup.inp"
    src.write_text("#sp\n0 1\nH 0 0 0\n")

    def fail_startup(self):
        raise RuntimeError("engine could not start")

    monkeypatch.setattr(module.engine, "__init__", fail_startup)
    monkeypatch.setattr(cli.sys, "argv", ["maple", str(src)])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 1
    text = (tmp_path / "startup.out").read_text()
    assert text.count("ERROR:") == 1 and text.count("Traceback") == 1
    assert "engine could not start" in capsys.readouterr().err


def test_engine_reuse_cannot_append_next_parse_failure_to_previous_output(tmp_path):
    from maple.function.engine import engine

    previous = tmp_path / "previous.out"
    previous.write_text("earlier job\n")
    eng = engine()
    eng.output = str(previous)
    src = tmp_path / "ordinary.inp"
    src.write_text("#sp(verbose=2)\n0 1\nH 0 0 0\n")
    with pytest.raises(ValueError):
        eng(str(src))
    assert previous.read_text() == "earlier job\n"
    assert "Traceback" in (tmp_path / "ordinary.out").read_text()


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
        SPCollectionOutputOwner.reserve(spec, frames)
    assert foreign.read_text() == "foreign\n"


def test_cli_member_collision_preserves_existing_file_before_model(tmp_path, monkeypatch):
    from maple import main as cli
    from maple.function.engine import engine

    src = tmp_path / "batch.inp"
    src.write_text("\n".join(_collection_settings() + [
        "0 1", "O 0 0 0", "H 0.96 0 0", "H -0.24 0.93 0", "&",
        "0 1", "O 0 0 0", "H 0.96 0 0", "H -0.24 0.93 0",
    ]) + "\n")
    old = tmp_path / "batch_0002.out"
    old.write_text("previous run")
    monkeypatch.setattr(engine, "_mlp_initiator", lambda *args: pytest.fail("model loaded"))
    monkeypatch.setattr(cli.sys, "argv", ["maple", str(src)])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 1
    assert old.read_text() == "previous run"
    assert set(tmp_path.iterdir()) == {src, old}


def test_cli_ordinary_error_keeps_traceback_and_exit_code(tmp_path, monkeypatch, capsys):
    from maple import main as cli

    src = tmp_path / "ordinary.inp"
    src.write_text("#sp(verbose=2)\n0 1\nH 0 0 0\n")
    monkeypatch.setattr(cli.sys, "argv", ["maple", str(src)])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 1
    text = (tmp_path / "ordinary.out").read_text()
    assert "ERROR:" in text and text.count("Traceback (most recent call last)") == 1
    assert "SP verbose must be 0 or 1" in capsys.readouterr().err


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


def test_interleaved_frames_preserve_source_order_and_empty_encounters(tmp_path):
    sources = tuple(
        SourceEncounter.from_bytes(
            kind="xyz", path=tmp_path / f"{i}.xyz", encounter_ordinal=i, data=b""
        )
        for i in range(3)
    )
    spec = CollectionSpec.create(
        encounters=sources,
        live_frames=tuple(_frames(3)),
        frame_sources=((2, (0, 5)), (1, (3, 8)), (2, (6, 9))),
        output_label=str(tmp_path / "multi.out"),
        invariant_values={},
    )
    assert [s.frame_boundaries for s in spec.encounters] == [(), ((3, 8),), ((0, 5), (6, 9))]
    assert [f.source_encounter_ordinal for f in spec.frames] == [2, 1, 2]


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

    source = tmp_path / "water frame.xyz"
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


@pytest.mark.parametrize("keyword", ["XYZ", "XYZTRAJ"])
@pytest.mark.parametrize("reference", ["{keyword} 0 1 frame.xyz", "{keyword} frame.xyz 0 1"])
def test_collection_snapshots_inline_xyz_metadata_path(
    tmp_path, keyword, reference
):
    source = tmp_path / "frame.xyz"
    source.write_text("1\ncharge=0 mult=1\nH 0 0 0\n")
    input_path = tmp_path / "inline-state.inp"
    input_path.write_text(
        "\n".join(_collection_settings() + [reference.format(keyword=keyword)]) + "\n"
    )
    reader = InputReader()
    result = reader(str(input_path), str(tmp_path / "inline-state.log"))
    try:
        frames = result.multiatoms if isinstance(result, Molecules) else [result]
        assert len(frames) == 1
        assert frames[0].info["charge"] == 0
        assert frames[0].info["mult"] == 1
        assert reader.collection_context is not None
        encounter = reader.collection_context.spec.encounters[1]
        assert Path(encounter.supplied_path) == source
        assert encounter.data == source.read_bytes()
    finally:
        assert reader.collection_context is not None
        reader.collection_context.output_owner.close()


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ("#sp(mode=collection,verbose=1)\n#model=macepolm\n#model=macepolm", "Duplicate parameter"),
        ("#mode=collection\n#model=macepolm\n#model=macepolm", "Duplicate parameter"),
        ("#sp\n#batch_size=-1\n#mode=collection", "batch_size"),
    ],
)
def test_collection_early_parse_failure_preserves_existing_output(tmp_path, settings, message):
    source = tmp_path / "duplicate.inp"
    source.write_text(settings + "\n0 1\nH 0 0 0\n")
    output = tmp_path / "duplicate.out"
    output.write_text("foreign prior run\n")

    with pytest.raises(ValueError, match=message):
        InputReader()(str(source), str(output))

    assert output.read_text() == "foreign prior run\n"
    assert not (tmp_path / "#duplicate.out.1#").exists()


@pytest.mark.parametrize("fail_at", [None, 1])
def test_cli_collection_numbered_outputs_and_exit_code(tmp_path, monkeypatch, capsys, fail_at):
    from maple import main as cli
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
    )
    from maple.function.engine import engine

    source = tmp_path / "batch.inp"
    source.write_text(_collection_input(("water", "methane", "water")))

    state: dict[str, object] = {"forwards": 0, "fail_at": fail_at}
    authority = _authority(monkeypatch, state)

    def initiate(self, model, device):
        for index in (1, 2, 3):
            header = (tmp_path / f"batch_{index:04d}.out").read_text()
            assert f"Member {index}\nCharge: 0, Multiplicity: 1" in header
        self.calulator = object.__new__(PureMACEPolarTorchCalculator)

    monkeypatch.setattr(engine, "_mlp_initiator", initiate)
    monkeypatch.setattr(RegisteredSPCollectionCalculatorFactory, "from_seed",
                        classmethod(lambda cls, seed: authority))
    monkeypatch.setattr(cli.sys, "argv", ["maple", str(source)])
    if fail_at is None:
        cli.main()
        assert "Calculation completed successfully" in capsys.readouterr().out
    else:
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
        assert "injected evaluation failure" in capsys.readouterr().err
    assert state["forwards"] == 3
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "batch.inp", "batch.out", "batch_0001.out", "batch_0002.out",
        "batch_0003.out",
    ]
    summary = (tmp_path / "batch.out").read_text()
    assert "Member 1: success" in summary and "Traceback" not in summary
    assert "Energy:" in (tmp_path / "batch_0001.out").read_text()
    second = (tmp_path / "batch_0002.out").read_text()
    third = (tmp_path / "batch_0003.out").read_text()
    assert "Energy:" in third and "ERROR:" not in third
    assert "Member 3: success" in summary
    if fail_at is None:
        assert "Energy:" in second and "Member 2: success" in summary
    else:
        assert "Member 2: runtime_failed" in summary
        assert "ERROR: RuntimeError: injected evaluation failure" in second
        assert "Traceback" in second and "Energy:" not in second


def test_engine_routes_collection_through_dispatcher_and_single_point(
    tmp_path, monkeypatch
):
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
    )
    from maple.function.dispatcher import channel as channel_module
    from maple.function.dispatcher.dispatcher import Dispatcher
    from maple.function.engine import engine

    input_path = tmp_path / "engine.inp"
    input_path.write_text(_collection_input(("water", "methane")))

    state: dict[str, object] = {"forwards": 0}
    authority = _authority(monkeypatch, state)
    counts = {"resolve": 0, "preflight": 0, "executor": 0, "sp": 0}
    real_resolve = channel_module.resolve_dispatch_request
    real_preflight = channel_module.preflight_dispatch_request
    real_executor = Dispatcher._dispatch_legacy
    real_sp_init = SinglePoint.__init__

    def counted_resolve(*args, **kwargs):
        counts["resolve"] += 1
        return real_resolve(*args, **kwargs)

    def counted_preflight(*args, **kwargs):
        counts["preflight"] += 1
        return real_preflight(*args, **kwargs)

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
    monkeypatch.setattr(Dispatcher, "_dispatch_legacy", counted_executor)
    monkeypatch.setattr(SinglePoint, "__init__", counted_sp_init)
    monkeypatch.setattr(
        RegisteredSPCollectionCalculatorFactory,
        "from_seed",
        classmethod(lambda cls, seed: authority),
    )
    outcome = engine()(str(input_path), str(tmp_path / "engine.log"))

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "engine.inp", "engine.log", "engine_0001.log", "engine_0002.log",
    ]
    assert isinstance(outcome, SPCollectionOutcome)
    assert outcome.task_success is True
    assert outcome.terminal_states == ("success", "success")
    assert outcome.model_forward_count == 2
    assert state["forwards"] == 2
    assert counts == {
        "resolve": 1,
        "preflight": 1,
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
    input_path.write_text(_collection_input(("water", "methane")))

    def fail_model(self, model, device):
        raise RuntimeError("registered seed construction failed")

    monkeypatch.setattr(engine, "_mlp_initiator", fail_model)
    with pytest.raises(SPCollectionFailure) as captured:
        engine()(str(input_path), str(tmp_path / "model-failure.log"))

    outcome = captured.value.outcome
    assert outcome.terminal_states == ("not_attempted", "not_attempted")
    assert outcome.model_forward_count == 0
    assert "registered seed construction failed" in (tmp_path / "model-failure.log").read_text()
    for i in (1, 2):
        text = (tmp_path / f"model-failure_{i:04d}.log").read_text()
        assert "not_attempted" in text and "ERROR:" not in text
    assert not list(tmp_path.glob("*.json*"))


@pytest.mark.parametrize(
    ("names", "expected_states"),
    [
        (("xenon", "water", "methane"),
         ("rejected_preflight", "success", "success")),
        (("water", "xenon", "methane"),
         ("success", "rejected_preflight", "success")),
        (("water", "methane", "xenon"),
         ("success", "success", "rejected_preflight")),
    ],
)
def test_engine_skips_xenon_and_seeds_from_first_valid_member(
    tmp_path, monkeypatch, names, expected_states
):
    import maple.function.calculator as calculator_package
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
    )
    from maple.function.engine import engine

    input_path = tmp_path / "domain-preflight.inp"
    input_path.write_text(_collection_input(names))
    state: dict[str, object] = {"forwards": 0}
    authority = _authority(monkeypatch, state)
    seeds: list[tuple[str, ...]] = []
    builds: list[tuple[str, ...]] = []

    class FakeSetCalculator:
        def __init__(self, device, model, output, *, atoms, **kwargs):
            seeds.append(tuple(atoms.get_chemical_symbols()))

        @staticmethod
        def set_calculator():
            return object.__new__(PureMACEPolarTorchCalculator)

    def preflight(self, atoms):
        symbols = tuple(atoms.get_chemical_symbols())
        assert symbols != ("Xe",)
        return _identity(atoms, 0 if symbols == ("O", "H", "H") else 1)

    def build(self, atoms):
        symbols = tuple(atoms.get_chemical_symbols())
        builds.append(symbols)
        return _OneCallCalculator(state, 0 if symbols == ("O", "H", "H") else 1)

    monkeypatch.setattr(calculator_package, "SetClaculator", FakeSetCalculator)
    monkeypatch.setattr(RegisteredSPCollectionCalculatorFactory, "preflight", preflight)
    monkeypatch.setattr(RegisteredSPCollectionCalculatorFactory, "build", build)
    monkeypatch.setattr(
        RegisteredSPCollectionCalculatorFactory,
        "from_seed",
        classmethod(lambda cls, seed: authority),
    )

    with pytest.raises(SPCollectionFailure) as captured:
        engine()(str(input_path), str(tmp_path / "domain-preflight.log"))

    expected_seed = next(
        tuple({"water": "OHH", "methane": "CHHHH"}[name])
        for name in names if name != "xenon"
    )
    assert seeds == [expected_seed]
    assert builds == [("O", "H", "H"), ("C", "H", "H", "H", "H")]
    assert captured.value.outcome.terminal_states == expected_states
    assert captured.value.outcome.model_forward_count == 2
    assert captured.value.outcome.task_success is False
    assert state["forwards"] == 2
    for index, state_name in enumerate(expected_states, start=1):
        text = (tmp_path / f"domain-preflight_{index:04d}.log").read_text()
        if state_name == "success":
            assert "Energy:" in text and "ERROR:" not in text
        else:
            assert "unsupported elements: Xe" in text and "Energy:" not in text


def test_engine_does_not_load_model_when_every_member_is_rejected(
    tmp_path, monkeypatch
):
    from maple.function.engine import engine

    input_path = tmp_path / "all-rejected.inp"
    input_path.write_text(_collection_input(("xenon", "xenon")))
    called = {"model": False}

    def forbidden_model(self, model, device):
        called["model"] = True
        raise AssertionError("model must not load without a valid member")

    monkeypatch.setattr(engine, "_mlp_initiator", forbidden_model)
    with pytest.raises(SPCollectionFailure) as captured:
        engine()(str(input_path), str(tmp_path / "all-rejected.log"))

    assert called["model"] is False
    assert captured.value.outcome.terminal_states == (
        "rejected_preflight",
        "rejected_preflight",
    )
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
        assert not list(tmp_path.glob("*.json*"))
    finally:
        if reader.collection_context is not None:
            reader.collection_context.output_owner.close()
