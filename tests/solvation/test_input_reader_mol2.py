from __future__ import annotations

import pytest

from maple.function.read.input_reader import InputReader


def test_input_reader_accepts_charge_mult_then_mol2(water_mol2, tmp_path):
    inp = tmp_path / "job.inp"
    out = tmp_path / "job.out"
    inp.write_text(
        "\n".join(
            [
                "#model=macepol-m",
                "#sp",
                (
                    "#solv(implicit=water,method=smd,profile=smd-iefpcm,"
                    "response=scf,experimental=true)"
                ),
                "",
                "0 1",
                f"MOL2 {water_mol2}",
                "",
            ]
        )
    )
    atoms = InputReader()(str(inp), str(out))
    assert atoms.info["charge"] == 0
    assert atoms.info["mult"] == 1
    assert atoms.info["_maple_charge_options"] == {}
    assert atoms.info["_maple_solvation_options"]["profile"] == "smd-iefpcm"


def test_canonical_route2_profile_accepts_xyz_with_explicit_domain_metadata(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text("3\nwater\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\n")
    inp = tmp_path / "job.inp"
    inp.write_text(
        "\n".join(
            [
                "#model=macepol-m",
                (
                    "#solv(implicit=water,method=smd,profile=smd-iefpcm,"
                    "experimental=true)"
                ),
                "",
                "0 1",
                f"XYZ {xyz}",
            ]
        )
    )
    atoms = InputReader()(str(inp), str(tmp_path / "job.out"))

    assert atoms.info["charge"] == 0
    assert atoms.info["mult"] == 1
    assert "mol2" not in atoms.info
    assert atoms.info["_maple_solvation_options"]["profile"] == "smd-iefpcm"


def test_gaff2_route2_profile_still_requires_mol2_topology(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text("3\nwater\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\n")
    inp = tmp_path / "job.inp"
    inp.write_text(
        "\n".join(
            [
                "#model=macepol-m",
                (
                    "#solv(implicit=water,method=smd,"
                    "profile=smd-iefpcm-gaff2-o,experimental=true)"
                ),
                "",
                "0 1",
                f"XYZ {xyz}",
            ]
        )
    )

    with pytest.raises(ValueError, match="requires a MOL2"):
        InputReader()(str(inp), str(tmp_path / "job.out"))


def test_gbsa_xyz_input_does_not_inherit_route2_topology_or_singlet_rules(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text("3\nwater\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\n")
    inp = tmp_path / "job.inp"
    inp.write_text(
        "\n".join(
            [
                "#model=aimnet2",
                "#sp",
                "#solv(implicit=water,method=gbsa,experimental=true)",
                "",
                f"XYZ {xyz}",
            ]
        )
    )

    atoms = InputReader()(str(inp), str(tmp_path / "job.out"))

    assert "charge" not in atoms.info
    assert "mult" not in atoms.info
    assert atoms.info["_maple_solvation_options"]["method"] == "gbsa"


def test_implicit_mol2_requires_explicit_integer_charge_and_multiplicity(
    water_mol2, tmp_path
):
    inp = tmp_path / "job.inp"
    inp.write_text(
        "\n".join(
            [
                "#model=macepol-m",
                (
                    "#solv(implicit=water,method=smd,profile=smd-iefpcm,"
                    "experimental=true)"
                ),
                "",
                f"MOL2 {water_mol2}",
            ]
        )
    )
    with pytest.raises(
        ValueError, match="explicit integer charge/multiplicity line"
    ):
        InputReader()(str(inp), str(tmp_path / "job.out"))


@pytest.mark.parametrize("state", ["2 1", "0 3"])
def test_legacy_route2_profile_still_requires_a_neutral_singlet(water_mol2, tmp_path, state):
    inp = tmp_path / "job.inp"
    inp.write_text(
        "#model=macepol-m\n"
        "#solv(implicit=water,method=smd,profile=smd-iefpcm,experimental=true)\n\n"
        f"{state}\nMOL2 {water_mol2}\n"
    )
    with pytest.raises(ValueError, match="neutral closed-shell"):
        InputReader()(str(inp), str(tmp_path / "job.out"))
