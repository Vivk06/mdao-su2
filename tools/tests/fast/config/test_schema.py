"""The config layer means what it says. Fast, no solver, no MPI --"""

import json
import os

import pytest
from support import (
    RAE_FD_CHECK,
    RAE_MESH_REL,
    RAE_MP4,
    RAE_PARENT,
    RAE_REL,
    RAE_SP,
    composite_overrides,
    fill_schema_defaults_file,
    write_case_delta,
)

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.execution_settings import TASKS
from mdao_su2.config.optimization_settings import OPTIMIZERS
from mdao_su2.config.run_settings import RunConfig
from mdao_su2.config.toml_processor import load_config, parse_set_override

MP4 = RAE_MP4
SP = RAE_SP
CHECK = RAE_FD_CHECK
WEIGHTED_DRAG_EXPRESSION = "obj = (C_D_0 + C_D_1 + 2.0*C_D_2 + 3.0*C_D_3) / 7.0"
COMPOSITE = composite_overrides()


def write(tmp_path, body, name="run.toml"):
    """A config file that includes the real case, so only the delta is written."""
    return write_case_delta(tmp_path, body, name)


MINIMAL = '\nname = "t"\n[[points]]\nid = "pt0"\nmach = 0.74\n'


def test_include_and_override_precedence(tmp_path):
    """Include and override precedence."""
    sp, mp = (load_config(SP), load_config(MP4))
    assert sp.n_points == 1 and mp.n_points == 4
    assert sp.objective.expression == mp.objective.expression == "wsum(drag)"
    cfg = load_config(write(tmp_path, MINIMAL))
    assert cfg.case.name == "rae2822"
    assert cfg.case.wall_single == "AIRFOIL"
    assert cfg.geometry.zspan == 0.5
    cfg = load_config(write(tmp_path, MINIMAL + '\n[geometry]\nffd = "ffd20"\n'))
    assert cfg.geometry.ffd == "ffd20"
    assert cfg.geometry.ffd_box["ffd10"], "the rest of the table survives"
    cfg = load_config(MP4, {"optimizer.name": "IPOPT"})
    assert cfg.optimizer.name == "IPOPT"
    assert cfg.optimizer.opt_settings["max_iter"] == 100, (
        "switching optimizer must pick up that optimizer settings block"
    )
    cfg = load_config(MP4, {"optimizer.SLSQP.MAXIT": 2})
    assert cfg.optimizer.opt_settings["MAXIT"] == 2
    assert cfg.optimizer.opt_settings["ACC"] == 1e-05, "siblings survive"
    cfg = load_config(MP4, {"points.2.mach": 0.75})
    assert [p.mach for p in cfg.points] == [0.68, 0.71, 0.75, 0.76]
    cfg = load_config(MP4, {"remesh.growth_ratio": 1.15})
    assert '"growth_ratio": 1.15' in json.dumps(cfg.to_dict(), default=str)
    assert any(("growth_ratio" in o for o in cfg.overrides))
    assert cfg.source == f"{RAE_REL}/input/configs/run_mp4.toml"
    cfg = load_config(CHECK)
    assert cfg.case.wall_single == "AIRFOIL"
    assert cfg.optimizer.opt_settings["MAXIT"] == 50
    assert cfg.execution.task == "check_totals"
    p = tmp_path / "two.toml"
    p.write_text(
        f'schema_version = 1\ninclude = "{MP4}"\nname = "two"\n[[points]]\nid="a"\nmach=0.7\n[[points]]\nid="b"\nmach=0.75\n'
    )
    cfg = load_config(fill_schema_defaults_file(p))
    assert cfg.point_ids == ["a", "b"]
    a = tmp_path / "a.toml"
    b = tmp_path / "b.toml"
    a.write_text(f'schema_version = 1\ninclude = "{b}"\n')
    b.write_text(f'schema_version = 1\ninclude = "{a}"\n')
    with pytest.raises(ConfigError, match="cycle"):
        load_config(str(a))


def test_cli_override_types_and_effects():
    """Cli override types and effects."""
    for text, key, value in [
        ("remesh.growth_ratio=1.15", "remesh.growth_ratio", 1.15),
        ("remesh.n_bl_layers=35", "remesh.n_bl_layers", 35),
        ("execution.parallel_points=false", "execution.parallel_points", False),
        ('optimizer.name="IPOPT"', "optimizer.name", "IPOPT"),
    ]:
        got_key, got_value = parse_set_override(text)
        assert got_key == key
        assert got_value == value
        assert type(got_value) is type(value)
    assert parse_set_override("optimizer.name=IPOPT") == ("optimizer.name", "IPOPT")
    cfg = load_config(MP4, dict([parse_set_override("trim.enabled=false")]))
    assert cfg.trim.enabled is False
    with pytest.raises(ConfigError, match="dotted.key=value"):
        parse_set_override("remesh.growth_ratio")


def test_compiled_objective_reaches_openmdao_once_weighted():
    """Compiled objective reaches openmdao once weighted."""
    assert load_config(MP4).objective_expr == WEIGHTED_DRAG_EXPRESSION
    cfg = load_config(MP4, {"points.3.weight": 5})
    assert cfg.objective_expr == "obj = (C_D_0 + C_D_1 + 2.0*C_D_2 + 5.0*C_D_3) / 9.0"
    assert cfg.weights == pytest.approx([1 / 9, 1 / 9, 2 / 9, 5 / 9])
    assert load_config(SP).objective_expr == "obj = (C_D_0) / 1.0"
    cfg = load_config(MP4, COMPOSITE)
    assert cfg.objective_inputs == ["C_D_0", "C_L_0", "C_D_1", "C_L_1", "C_D_2", "C_L_2", "C_D_3", "C_L_3"]
    assert "C_L" in cfg.aero_functionals
    cfg = load_config(MP4, COMPOSITE)
    cds = [0.011, 0.013, 0.02, 0.031]
    cls = [0.7, 0.733, 0.75, 0.72]
    env = {f"C_D_{i}": v for i, v in enumerate(cds)}
    env.update({f"C_L_{i}": v for i, v in enumerate(cls)})
    o = cfg.objective.parameters
    expected = sum(
        (
            w
            * (
                o["omega_d"] * (max(d - o["cd_target"], 0.0) / o["cd_target"]) ** 2
                + o["omega_l"] * (1 - lift / o["cl_target"]) ** 2
            )
            for w, d, lift in zip(cfg.weights, cds, cls)
        )
    )
    assert cfg.objective_compiled.evaluate(env) == pytest.approx(expected)
    for overrides in [{}, COMPOSITE]:
        os.environ.setdefault("OPENMDAO_REPORTS", "0")
        import numpy as np
        import openmdao.api as om

        cfg = load_config(MP4, overrides)
        prob = om.Problem()
        prob.model.add_subsystem(
            "obj_comb",
            om.ExecComp(cfg.objective_expr, **{n: {"val": 0.0} for n in cfg.objective_inputs}),
            promotes=["*"],
        )
        prob.model.add_design_var("C_D_0")
        prob.model.add_objective("obj")
        prob.setup(force_alloc_complex=True)
        for name in cfg.objective_inputs:
            prob.set_val(name, 0.02 if name.startswith("C_D") else 0.7)
        prob.run_model()
        assert np.isfinite(prob.get_val("obj")[0])
        tot = prob.compute_totals(of=["obj"], wrt=["C_D_0"])["obj", "C_D_0"]
        assert np.all(np.isfinite(tot)) and tot[0][0] != 0.0
    cfg = load_config(MP4)
    cds = [0.011, 0.013, 0.02, 0.031]
    env = {f"C_D_{i}": v for i, v in enumerate(cds)}
    assert cfg.objective_compiled.evaluate(env) == pytest.approx(sum((w * c for w, c in zip(cfg.weights, cds))))


def test_config_errors_stop_before_model_creation(tmp_path, task_cli, monkeypatch):
    """Config errors stop before model creation."""
    from support import explicit_dict

    from mdao_su2.config.toml_processor import validate

    d = explicit_dict({"points": [{"id": "pt0", "mach": 0.74}]})
    d["objective"] = {"expression": "wsum(drag)"}
    with pytest.raises(ConfigError, match="scaler is required"):
        validate(RunConfig.from_dict(d), check_files=False)
    d["objective"] = {"scaler": 100.0}
    with pytest.raises(ConfigError, match="expression is required"):
        validate(RunConfig.from_dict(d), check_files=False)
    with pytest.raises(ConfigError, match="replacement keys"):
        load_config(MP4, {"objective.kind": "anything"})
    with pytest.raises(ConfigError, match="column 5"):
        load_config(MP4, {"objective.expression": "wsum(drg)"})
    with pytest.raises(ConfigError, match='task="trim"'):
        load_config(SP, {"execution.task": "trim", "constraints.lift.enabled": False})
    with pytest.raises(ConfigError, match='task="trim"'):
        load_config(SP, {"execution.task": "trim", "trim.enabled": False})
    actions = {a.dest: a for a in task_cli.build_parser()._actions}
    assert set(actions["task"].choices) == set(TASKS)
    assert set(actions["optimizer"].choices) == set(OPTIMIZERS)
    with pytest.raises(ConfigError, match="not found"):
        load_config(MP4, {"case.mesh": "mesh/does_not_exist.su2"})
    with pytest.raises(ConfigError, match="ffd"):
        load_config(MP4, {"geometry.ffd": "ffd99"})

    class FakeComm:
        size, rank = (2, 0)

    with pytest.raises(ConfigError, match="np >="):
        load_config(MP4, {"execution.parallel_points": True}, comm=FakeComm())
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(write(tmp_path, MINIMAL + "\n[remesh]\ngrowth_rate = 1.2\n"))
    with pytest.raises(ConfigError, match="unknown top-level"):
        load_config(write(tmp_path, MINIMAL + '\n[optimiser]\nname = "SLSQP"\n'))
    with pytest.raises(ConfigError, match="points"):
        load_config(write(tmp_path, '\nname = "t"\n'))
    p = tmp_path / "v.toml"
    p.write_text(f'''schema_version = 99\ninclude = "{RAE_PARENT}"\n''' + MINIMAL)
    with pytest.raises(ConfigError, match="schema_version"):
        load_config(str(p))
    import wall_force_extension

    wall_force_extension.install(monkeypatch)
    for settings, message in [
        ({"marker": "FARFIELD", "scale": 1.0}, "not a design marker"),
        ({"marker": "AIRFOIL", "scale": 0.0}, "must be > 0"),
        ({"marker": "AIRFOIL", "scale": float("nan")}, "must be finite"),
        ({"marker": "AIRFOIL"}, "must be set"),
    ]:
        overrides = {"extensions.modules": ["wall_force"], "extensions.wall_force": settings}
        with pytest.raises(ConfigError, match=message):
            load_config(MP4, overrides)
    with pytest.raises(ConfigError, match="reserved"):
        load_config(
            write(tmp_path, '\nname="t"\n[extensions]\nmodules=["wall_force"]\n[[points]]\nid="p1_wforce"\nmach=0.74\n')
        )


def test_boundary_config_generates_a_runnable_pair(tmp_path):
    """Boundary config generates a runnable pair."""
    from mdao_su2.solver.cfg_file import generate_cfg_content, parse_cfg_content

    cfg = load_config(MP4)
    wall = cfg.case.design_markers
    values = parse_cfg_content(generate_cfg_content(cfg, cfg.points[0], is_adjoint=False))
    for key in ("MARKER_MONITORING", "MARKER_PLOTTING", "MARKER_DEFORM_MESH", "MARKER_HEATFLUX"):
        for name in wall:
            assert name in values[key], f"{key}={values[key]} is not the wall"
    for name in cfg.case.markers_of("far"):
        assert name in values["MARKER_FAR"]
    boundary = [
        {"markers": ["AIRFOIL"], "bc": "heatflux", "value": 0.0, "roles": ["design", "plot", "deform"]},
        {"markers": ["FARFIELD"], "bc": "far", "roles": ["monitor"]},
    ]
    with pytest.raises(ConfigError, match="not the design wall"):
        load_config(MP4, {"case.boundary": boundary})
    for table in ['[case.markers]\nwall = "AIRFOIL"\n', '[case]\nwall_marker = "AIRFOIL"\n']:
        p = tmp_path / "retired.toml"
        p.write_text(f'schema_version = 1\ninclude = "{MP4}"\nname = "retired"\n' + table)
        with pytest.raises(ConfigError, match="replacement keys"):
            load_config(str(p))
    from mdao_su2.config.case_settings import CaseConfig

    with pytest.raises(ConfigError, match="needs \\[\\[case.boundary\\]\\]"):
        CaseConfig.from_dict({"physics": {"kind": "euler"}})
    from mdao_su2.solver.cfg_file import generate_point_cfgs, parse_cfg

    p = tmp_path / "minimal.toml"
    p.write_text(
        'schema_version = 1\nname = "minimal"\n[case]\nname = "rae2822"\nroot = "@ROOT@"\nmesh = "@MESH@"\n[[case.boundary]]\nmarkers = ["AIRFOIL"]\nbc = "heatflux"\nvalue = 0.0\nroles = ["design", "monitor", "plot", "deform"]\n[[case.boundary]]\nmarkers = ["FARFIELD"]\nbc = "far"\n[case.freestream]\nreynolds_number = "9.0E6"\n[geometry]\nffd = "ffd10"\n[geometry.ffd_box.ffd10]\ncorners = [[-0.01, -0.08, -0.5], [1.01, -0.08, -0.5], [-0.01, 0.08, -0.5], [1.01, 0.08, -0.5], [-0.01, -0.08, 0.5], [1.01, -0.08, 0.5], [-0.01, 0.08, 0.5], [1.01, 0.08, 0.5]]\ncounts = [10, 2, 2]\n[[points]]\nid = "only"\nmach = 0.74\n[objective]\nexpression = "wsum(drag)"\nscaler = 100.0\n[constraints.lift]\nenabled = true\nkind = "equals"\nequals = 0.733\nscaler = 1.0\n[dv.shape]\nenabled = true\npattern = "control_point_2d"\nbound = 0.05\nscaler = "auto"\ndirection = "y"\n[restart]\nwarm_start = { primal = false, adjoint = false }\n'.replace(
            "@ROOT@", RAE_REL
        ).replace("@MESH@", RAE_MESH_REL)
    )
    cfg = load_config(str(p))
    out = str(tmp_path / "cfg")
    primal, adjoint = generate_point_cfgs(cfg, out, relative_to=out)[0]
    for name in (primal, adjoint):
        values = parse_cfg(os.path.join(out, name))
        assert values["MACH_NUMBER"] == "0.74"
        assert values["SOLVER"] == "RANS"
        assert os.path.isfile(values["MESH_FILENAME"])
        assert values["MARKER_MONITORING"] == "( AIRFOIL )"
    cfg = load_config(MP4, {"output.su2.wrt_freq": 42})
    assert cfg.output.su2.wrt_freq == 42
    assert cfg.output.su2.history_output_primal.startswith("ITER")
