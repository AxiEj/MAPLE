"""Multi-structure #opt: combined <job>_opt.xyz (input order) for every optimizer method.

EMT (ASE) is a cheap analytic potential; no ML model is loaded.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT

from maple.function.calculator._batch import numerical_hessian
from maple.function.dispatcher.optimization.optimization import Optimization
from maple.function.read.filereader.xyz_traj_reader import XYZTrajReader


class EMTWithHessian(EMT):
    """RFO needs get_hessian(), which every MAPLE calculator provides."""

    hessian = "numerical"

    def get_hessian(self, atoms, delta=0.002):
        return numerical_hessian(self, atoms, delta)


def starts():
    members = []
    for distance in (0.70, 0.95):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, distance]])
        atoms.info.update({"charge": 0, "mult": 1})
        atoms.calc = EMTWithHessian()
        # Dispatcher.set_throshould, #level=medium (Eh/Å and Å).
        atoms.f_max_th, atoms.f_rms_th = 0.00285, 0.00190
        atoms.dp_max_th, atoms.dp_rms_th = 0.00315, 0.00210
        members.append(atoms)
    return members


@pytest.mark.parametrize("method", ["lbfgs", "rfo", "sd", "tric", "dlc"])
def test_combined_final_frames_match_members(tmp_path, method):
    output = tmp_path / "job.out"
    output.write_text("")
    members = starts()
    job = Optimization(params={"method": method, "max_iter": 200}, output=str(output), atoms=members)
    job.run()
    combined = tmp_path / "job_opt.xyz"
    frames = XYZTrajReader(str(combined)).multiatoms
    assert len(frames) == 2
    for index, frame in enumerate(frames, start=1):
        member = XYZTrajReader(str(tmp_path / f"job_{index:04d}_opt.xyz")).multiatoms
        assert len(member) == 1
        np.testing.assert_allclose(frame.positions, member[0].positions)
    assert "Final frames of all 2 members written to" in output.read_text()

    # A rerun backs up the previous combined file instead of overwriting it.
    Optimization(params={"method": method, "max_iter": 200}, output=str(output),
                 atoms=starts()).run()
    assert any(path.name.startswith("#job_opt.xyz") for path in tmp_path.iterdir())
