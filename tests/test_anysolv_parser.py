"""#solv(method=anysolv) parsing: accepted forms, rejections, GBSA rules unchanged."""

import pytest

from maple.function.read.command_control import CommandControl

SOURCE = "/Path/With/Case/anysolv"
ANYSOLV = f"#solv(implicit=water,method=anysolv,experimental=true,source_root={SOURCE})"


def parse(*lines):
    return CommandControl.from_settings(["#model=uma", *lines])


@pytest.mark.parametrize("task", ["#sp", "#opt", "#freq", "#md", "#irc"])
def test_anysolv_is_accepted_for_every_task(task):
    control = parse(task, ANYSOLV)
    solv = control.get("solv")
    assert solv["method"] == "anysolv"
    assert solv["implicit"] == "water"
    assert solv["source_root"] == SOURCE  # paths keep their case


def test_model_path_and_solvent_alias_are_accepted():
    control = parse(
        "#opt",
        f"#solv(solvent=Methanol,method=anysolv,experimental=true,source_root={SOURCE},"
        "model_path=/M/model_moe.pt)",
    )
    solv = control.get("solv")
    assert solv["implicit"] == "methanol"
    assert solv["model_path"] == "/M/model_moe.pt"


def test_sp_verbose_forces_are_allowed_with_anysolv():
    parse("#sp(verbose=1)", ANYSOLV)


@pytest.mark.parametrize(
    "solv, message",
    [
        (f"#solv(implicit=water,method=anysolv,source_root={SOURCE})", "experimental=true"),
        ("#solv(implicit=water,method=anysolv,experimental=true)", "requires source_root"),
        (f"#solv(implicit=none,method=anysolv,experimental=true,source_root={SOURCE})", "real solvent"),
        (f"#solv(implicit=water,method=anysolv,experimental=true,source_root={SOURCE},radius=8)",
         "AnySolv solvation: radius"),
        (f"#solv(method=anysolv,experimental=true,source_root={SOURCE})", "method=anysolv requires implicit"),
        (f"#solv(implicit=water,method=gbsa,experimental=true,source_root={SOURCE})",
         "only valid with method=anysolv"),
        ("#solv(explicit=water,model_path=/x)", "only valid with method=anysolv"),
        ("#solv(implicit=water,method=cosmo,experimental=true)", "'gbsa' or 'anysolv'"),
    ],
)
def test_invalid_anysolv_requests_fail(solv, message):
    with pytest.raises(ValueError, match=message):
        parse("#opt", solv)


def test_anysolv_rejects_pbc():
    with pytest.raises(ValueError, match="non-periodic"):
        parse("#sp", "#pbc(20,20,20)", ANYSOLV)


def test_gbsa_rules_are_unchanged():
    gbsa = "#solv(implicit=water,method=gbsa,experimental=true)"
    parse("#sp", gbsa)
    with pytest.raises(ValueError, match="only with task 'sp'"):
        parse("#opt", gbsa)
    with pytest.raises(ValueError, match="verbose=1"):
        parse("#sp(verbose=1)", gbsa)
    with pytest.raises(ValueError, match="GB-polar solvation: radius"):
        parse("#sp", "#solv(implicit=water,method=gbsa,experimental=true,radius=8)")
    with pytest.raises(ValueError, match="method=gbsa requires implicit"):
        parse("#sp", "#solv(method=gbsa)")


def test_speed_options_are_parsed_and_validated():
    solv = parse("#freq", ANYSOLV[:-1] + ",hessian_chunk=16,tf32=true)").get("solv")
    assert solv["hessian_chunk"] == 16 and solv["tf32"] is True
    with pytest.raises(ValueError, match="positive integer"):
        parse("#freq", ANYSOLV[:-1] + ",hessian_chunk=0)")
    with pytest.raises(ValueError, match="tf32 must be"):
        parse("#freq", ANYSOLV[:-1] + ",tf32=maybe)")
    with pytest.raises(ValueError, match="only valid with method=anysolv"):
        parse("#sp", "#solv(implicit=water,method=gbsa,experimental=true,hessian_chunk=8)")


@pytest.mark.parametrize("order", ["device_first", "task_first"])
def test_global_device_survives_task_defaults(order):
    lines = ["#device=cuda:0", "#freq"] if order == "device_first" else ["#freq", "#device=cuda:0"]
    assert CommandControl.from_settings(["#model=uma", *lines]).get("device") == "cuda:0"
    # Without an explicit device the freq default stays.
    assert CommandControl.from_settings(["#model=uma", "#freq"]).get("device") == "cpu"


# Every solvent name with a comma in the pinned AnySolv table (locants, not separators).
COMMA_SOLVENTS = [
    "1,1,1-trichloroethane", "1,1,2-trichloroethane", "1,2,4-trimethylbenzene",
    "1,2-dibromoethane", "1,2-dichloroethane", "1,2-ethanediol", "1,4-dioxane",
    "2,2,2-trifluoroethanol", "2,2,4-trimethylpentane", "2,4-dimethylpentane",
    "2,4-dimethylpyridine", "2,6-dimethylpyridine", "E-1,2-dichloroethene",
    "Z-1,2-dichloroethene", "cis-1,2-dimethylcyclohexane", "N,N-dimethylacetamide",
    "N,N-dimethylformamide", "tetrahydrothiophene-S,S-dioxide",
]


@pytest.mark.parametrize("name", COMMA_SOLVENTS)
@pytest.mark.parametrize("position", ["first", "middle", "last"])
def test_solvent_names_with_commas_are_kept_whole(name, position):
    rest = ["method=anysolv", "experimental=true", f"source_root={SOURCE}"]
    item = f"implicit={name}"
    args = {"first": [item, *rest], "middle": [rest[0], item, *rest[1:]],
            "last": [*rest, item]}[position]
    solv = parse("#opt", f"#solv({','.join(args)})").get("solv")
    assert solv["implicit"] == name.lower()
    assert solv["method"] == "anysolv" and solv["experimental"] is True
    assert solv["source_root"] == SOURCE


def test_solvent_alias_key_and_bare_flag_after_a_comma_name():
    solv = parse("#opt", f"#solv(solvent=1,2-dichloroethane,method=anysolv,experimental,"
                         f"source_root={SOURCE})").get("solv")
    assert solv["implicit"] == "1,2-dichloroethane"
    assert solv["experimental"] is True


def test_comma_joining_is_limited_to_solvent_name_keys():
    # Other options keep plain comma splitting: "2-x" stays a separate flag.
    target = {}
    CommandControl._parse_nested(target, "max_iter=1,2-x")
    assert target == {"max_iter": 1, "2-x": True}


def test_value_ending_in_a_number_does_not_swallow_a_following_flag():
    solv = parse("#opt", f"#solv(implicit=freon-11,experimental,method=anysolv,"
                         f"source_root={SOURCE})").get("solv")
    assert solv["implicit"] == "freon-11"
    assert solv["experimental"] is True


@pytest.fixture
def gpu_reader(monkeypatch, tmp_path):
    import torch
    from maple.function.read.input_reader import InputReader

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    reader = InputReader()
    reader.output = str(tmp_path / "gpu.out")
    return reader


@pytest.mark.parametrize("request_name", ["cuda:256", "cuda:-1", "gpufff", "gpu2"])
def test_invalid_gpu_cannot_be_silently_redirected(gpu_reader, request_name):
    with pytest.raises(ValueError, match="device"):
        gpu_reader.settings_command(["#model=uma", ANYSOLV, f"#device={request_name}", "#sp"])


@pytest.mark.parametrize("name", ["gpu1", "gpu:1", "cuda:1", "cuda1"])
def test_requested_gpu_is_preserved_in_anysolv_input(gpu_reader, name):
    gpu_reader.settings_command(["#model=uma", ANYSOLV, f"#device={name}", "#sp"])
    assert str(gpu_reader.device) == "cuda:1"


@pytest.mark.parametrize("device", ["cuda", "gpu", "cuda:1", "gpu1"])
def test_gpuid_selects_a_concrete_device(gpu_reader, device):
    gpu_reader.settings_command(["#model=uma", ANYSOLV, f"#device={device}", "#gpuid=1", "#sp"])
    assert str(gpu_reader.device) == "cuda:1"


@pytest.mark.parametrize("device, gpuid", [
    ("cuda:0", "1"), ("gpu1", "0"), ("cpu", "1"), ("cuda", "-1"), ("gpu", "true"),
])
def test_conflicting_or_invalid_gpuid_is_rejected(gpu_reader, device, gpuid):
    with pytest.raises(ValueError, match="gpuid|GPU ID"):
        gpu_reader.settings_command(["#model=uma", ANYSOLV, f"#device={device}", f"#gpuid={gpuid}", "#sp"])
