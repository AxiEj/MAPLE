"""Exercise the live provider's first external call without a GAFF1 fallthrough."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from maple.function.calculator.extra_correction.implicit import amber_chagb
from maple.function.read.filereader.mol2_reader import MOL2Reader


def test_numeric_gaff2_and_nonbonded_rejection(tmp_path, water_mol2, monkeypatch):
    atoms = MOL2Reader(str(water_mol2), charge=0, mult=1)
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("gbnsr6", "pbsa", "parmchk2", "tleap"):
        tool = tools / name
        tool.write_text("#!/bin/sh\nexit 1\n")
        tool.chmod(0o700)
    attempts = []

    def run(command, **kwargs):
        attempts.append((Path(command[0]).name, command[-2:]))
        assert attempts == [("parmchk2", ["-s", "2"])]
        (Path(kwargs["cwd"]) / "molecule.frcmod").write_text(
            "MASS\n\nNONBON\nn8 1.8240 0.1700\n"
        )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(amber_chagb.subprocess, "run", run)
    monkeypatch.delenv("MAPLE_CHA_NATIVE", raising=False)
    monkeypatch.setenv("MAPLE_TOPOLOGY", "ambertools")
    provider = amber_chagb.AmberToolsChaGB(
        atoms, np.zeros(len(atoms)), executable=str(tools / "gbnsr6")
    )
    try:
        with pytest.raises(ValueError, match="nonbonded overrides"):
            provider.prepare_topology()
        assert len(attempts) == 1
    finally:
        provider.close()
