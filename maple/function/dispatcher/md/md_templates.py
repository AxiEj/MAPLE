"""MDP template generator for MAPLE MD ensembles."""
from pathlib import Path

_COMMON_TAIL = """\
traj_every  = 100
log_every   = 100
traj_format = xyz

remove_com = yes
remove_angular = no
remove_com_every = 100
remove_angular_every = 0
"""

_MDP_TEMPLATES = {
    "nve": f"""; NVE (microcanonical) ensemble - Constant N, V, E
integrator  = md
ensemble    = nve
timestep    = 0.1        ; fs
steps       = 400000     ; 40 ps
temperature = 300.0      ; K (used only if init_velocities = yes)
{_COMMON_TAIL}init_velocities = no
restart     = no
load_state  = yes
rst_file    = nvt_md.rst
rst_every   = 1000
""",
    "nvt": f"""; NVT (canonical) ensemble - Constant N, V, T
integrator  = md
ensemble    = nvt
timestep    = 0.1        ; fs
steps       = 100000     ; 10 ps
temperature = 300.0      ; K
thermostat  = langevin   ; langevin or v-rescale
friction    = 0.001      ; 1/fs (Langevin only)
; tau_t     = 100.0      ; fs (V-rescale only)
{_COMMON_TAIL}init_velocities = yes
restart     = no
load_state  = no
; rst_file  =
rst_every   = 1000
""",
    "npt": f"""; NPT (isothermal-isobaric) ensemble - Constant N, P, T
integrator  = md
ensemble    = npt
timestep    = 0.1        ; fs
steps       = 20000      ; 2 ps
temperature = 300.0      ; K
thermostat  = v-rescale  ; langevin or v-rescale
; tau_t     = 100.0      ; fs (V-rescale only)
pressure    = 1.0        ; bar
barostat    = c-rescale  ; berendsen or c-rescale
tau_p       = 2000.0     ; fs
compressibility = 4.5e-5 ; 1/bar
{_COMMON_TAIL}init_velocities = yes
restart     = no
load_state  = no
; rst_file  =
rst_every   = 1000
""",
}


def generate_mdp_template(ensemble: str, output: str = None, force: bool = False) -> None:
    ensemble = ensemble.lower()
    if ensemble not in _MDP_TEMPLATES:
        raise ValueError(f"Unknown ensemble: {ensemble}. Valid options are: {', '.join(sorted(_MDP_TEMPLATES))}")
    output = output or f"{ensemble}.mdp"
    out_path = Path(output)
    if out_path.exists() and not force:
        raise FileExistsError(f"File '{output}' already exists. Use -f/--force to overwrite.")
    out_path.write_text(_MDP_TEMPLATES[ensemble])
    print(f"Generated: {output}\n  Ensemble: {ensemble.upper()}\n  Edit the file to adjust parameters, then use:\n  #md(mdp={output})")


def list_templates() -> None:
    print("Available MDP templates:")
    for name in sorted(_MDP_TEMPLATES):
        print(f"  maple md {name}")
