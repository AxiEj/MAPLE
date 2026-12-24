import pytest
from ase import Atoms

from maple.function.calculator.set_calculator import SetCalculator


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("macepols", "mace-polar-1s"),
        ("macepolm", "mace-polar-1m"),
        ("macepoll", "mace-polar-1l"),
    ],
)
def test_compact_mace_polar_alias_preserves_mainline_backend(alias, canonical):
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.85, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    builder = SetCalculator(
        "cpu",
        alias,
        "/dev/null",
        atoms=atoms,
        model_options={"dtype": "float64"},
    )

    cls = builder._discover_calculator_class(alias)
    builder._validate_model_options(cls)
    builder._validate_against_class(cls)

    assert builder.model == canonical
    assert cls.__module__.endswith("._macepol_native_calculator")
    assert cls.SUPPORTS_PBC is True
    assert cls.REQUIRES_LOCAL_MODEL_FILE is True


@pytest.mark.parametrize("model", ["macepolm", "macepol-m"])
def test_explicit_route2_smd_keeps_compact_mace_polar_backend(model):
    builder = SetCalculator(
        "cpu",
        model,
        "/dev/null",
        implicit="smd",
    )

    cls = builder._discover_calculator_class(model)

    assert builder.model == "macepolm"
    assert cls.__module__.endswith("._macepol_calculator")
    assert cls.SUPPORTS_PBC is False
    assert cls.REQUIRES_LOCAL_MODEL_FILE is False
