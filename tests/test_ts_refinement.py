from unittest.mock import patch

import numpy as np
import pytest
from ase.build import molecule

from maple.function.dispatcher.pure_nonmd_status import (
    NonMDWorkflowFailure,
    make_status,
)
from maple.function.dispatcher.ts.algorithm import neb
from maple.function.dispatcher.ts.algorithm.PRFO import PRFO
from maple.function.dispatcher.ts.algorithm.string import GSM


def _water_path():
    return [molecule("H2O") for _ in range(3)]


def test_string_prfo_does_not_relabel_provider_runtime_error():
    job = object.__new__(GSM)
    job.output = "gsm.out"

    with (
        patch.object(PRFO, "__init__", return_value=None),
        patch.object(
            PRFO, "run", side_effect=RuntimeError("unexpected calculator failure")
        ),
        pytest.raises(RuntimeError, match="unexpected calculator failure"),
    ):
        job.restart_run(_water_path(), 1, "probe")


def test_string_prfo_preserves_typed_scientific_failure():
    job = object.__new__(GSM)
    job.output = "gsm.out"
    status = make_status(
        workflow="ts",
        method="prfo",
        converged=False,
        termination_reason="index_one_validation_failed",
        termination_class="validation_failure",
        iterations=3,
        final_metrics={"optimizer_converged": True},
        atoms=_water_path()[1],
    )

    with (
        patch.object(PRFO, "__init__", return_value=None),
        patch.object(PRFO, "run", side_effect=NonMDWorkflowFailure(status)),
    ):
        assert job.restart_run(_water_path(), 1, "probe") == status


@pytest.mark.parametrize("checks", [(True,), (False, True)])
def test_cineb_convergence_updates_status_and_owned_results(tmp_path, checks):
    images = _water_path()
    job = object.__new__(neb.NEB)
    job.output = str(tmp_path / "neb.out")
    job.params = neb.NEBParams()
    job.params.max_iter = 1
    job.params.refine = "cineb"
    job.results = {"before": True}
    energies = np.array([0.0, 1.0, 0.25])
    forces = [np.zeros((3, 3)) for _ in images]

    with (
        patch.object(neb, "energy_forces_images", return_value=(energies, forces)),
        patch.object(
            neb.NEB,
            "cineb_forces",
            return_value=([np.zeros((3, 3)) for _ in images], 0.0, 1),
        ),
        patch.object(neb.LBFGSDriver, "ci_should_stop", side_effect=checks),
    ):
        status = job.restart_run(images)

    assert status["converged"] is True
    assert status["termination_reason"] == "climbing_image_force_criteria_satisfied"
    assert job.results["images"] is images
    assert np.array_equal(job.results["energy"], energies)
    assert job.results["forces"] is forces
    assert job.results["iterations"] == len(checks) - 1
    assert job.results["converged"] is True
    assert (tmp_path / "neb.out").read_text().count("CINEB converged after") == 1


def test_neb_prfo_does_not_relabel_provider_runtime_error(tmp_path):
    images = _water_path()
    job = object.__new__(neb.NEB)
    job.output = str(tmp_path / "neb.out")
    job.params = neb.NEBParams()
    job.params.max_iter = 0
    job.params.refine = "nebts"
    job.atoms_R = images[0]
    for name in ("f_max_th", "f_rms_th", "dp_max_th", "dp_rms_th"):
        setattr(images[0], name, 0.01)
    energies = np.array([0.0, 1.0, 0.25])
    forces = [np.zeros((3, 3)) for _ in images]

    with (
        patch.object(neb, "energy_forces_images", return_value=(energies, forces)),
        patch.object(
            neb.NEB,
            "cineb_forces",
            return_value=([np.zeros((3, 3)) for _ in images], 0.0, 1),
        ),
        patch.object(neb.LBFGSDriver, "ci_should_stop", return_value=True),
        patch.object(PRFO, "__init__", return_value=None),
        patch.object(
            PRFO, "run", side_effect=RuntimeError("unexpected calculator failure")
        ),
        pytest.raises(RuntimeError, match="unexpected calculator failure"),
    ):
        job.restart_run(images)
