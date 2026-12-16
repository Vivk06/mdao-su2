"""Unit tests for ``config/feature_switches.py`` — through its PUBLIC API."""

import copy
import warnings

import pytest
from support import fill_schema_defaults, synthetic_run_dict

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.checks.task import URANS_REQUIRED, URANS_TASK_OWNED
from mdao_su2.config.run_settings import RunConfig
from mdao_su2.config.toml_processor import validate

BASE = synthetic_run_dict()
BASE["case"]["reference"] = {"length": 1.0, "area": 1.0}
BASE["case"]["freestream"] = {"temperature": 300.0, "reynolds_number": 6500000.0, "reynolds_length": 1.0}
BASE["points"][0].update(aoa_upper=5.0, weight=1.0)
BASE["constraints"]["lift"]["scaler"] = 1.0
BASE["constraints"].update(
    {
        "geometry": True,
        "volume": {"enabled": True, "le_x": 0.01, "te_x": 0.99, "n_span": 2, "n_chord": 10, "lower": 1.0},
        "le_radius": {
            "enabled": True,
            "le_x": 0.01,
            "n_span": 2,
            "lower": 0.8,
            "axis": [0.0, 1.0, 0.0],
            "chord_dir": [-1.0, 0.0, 0.0],
        },
        "thickness": {
            "enabled": True,
            "axes": "chord_zspan",
            "n_span": 2,
            "n_chord": 2,
            "scaled": False,
            "te_offset": 0.05,
            "stations": [[0.35, 0.1204], [0.96, 0.005], [0.99, 0.0012]],
        },
    }
)
BASE["dv"] = {
    "shape": {"enabled": True, "pattern": "control_point_2d", "bound": 0.05, "scaler": "auto", "direction": "y"}
}
BASE["trim"] = {"enabled": True, "max_iter": 6, "tol": 0.0001, "dcl_da_init": 0.11, "alpha_clip": [0.0, 5.0]}
BASE["restart"] = {"warm_start": {"primal": True, "adjoint": True}}


def _patch(dotted, value):
    """`BASE` with one dotted path replaced.  `points.0.x` indexes the list."""
    d = copy.deepcopy(BASE)
    node = d
    parts = dotted.split(".")
    for i, key in enumerate(parts[:-1]):
        nxt = parts[i + 1]
        if key.isdigit():
            node = node[int(key)]
        else:
            node = node.setdefault(key, {} if not nxt.isdigit() else [])
    last = parts[-1]
    if last.isdigit():
        node[int(last)] = value
    else:
        node[last] = value
    return d


def _cfg(d=None):
    """Build a row's config; tables a row replaces keep their implicit-default values."""
    d = d if d is not None else copy.deepcopy(BASE)
    return RunConfig.from_dict(fill_schema_defaults(d), source="synthetic")


RULES = [
    ("check_points", "points", [], "at least one [[points]]"),
    (
        "check_points",
        "points",
        [{"id": "pt0", "mach": 0.74, "aoa_init": 2.7}, {"id": "pt0", "mach": 0.71, "aoa_init": 2.7}],
        "duplicate id",
    ),
    ("check_points", "points.0.id", "pt 0", "free of spaces"),
    ("check_points", "points.0.weight", -1.0, "weight must be finite and >= 0"),
    ("check_points", "points.0.mach", 0.0, "outside the transonic range"),
    ("check_points", "points.0.aoa_init", 99.0, "is outside"),
    ("check_points", "points.0.aoa_init", 0.047, "looks like radians"),
    ("check_shape", "dv.shape.bound", -1.0, "bound must be > 0"),
    ("check_shape", "dv.shape.pattern", "nope", "is not implemented"),
    ("check_shape", "dv.shape.n_le", -1, "n_le must be >= 0"),
    (
        "check_twist",
        "dv.twist",
        {
            "enabled": True,
            "n": 3,
            "lower_deg": -4.0,
            "upper_deg": 4.0,
            "scaler": 1.0,
            "include_root": True,
            "axis_x_fraction": 0.95,
            "init_deg": 0.0,
        },
        "needs a 3D case",
    ),
    ("check_dv_and_objective", "dv.alpha.per_point", False, "per_point=false is not implemented"),
    ("check_dv_and_objective", "objective.scaler", 0.0, "zeroes the objective gradient"),
    (
        "check_band_discriminating_power",
        "verification",
        {"alpha_band_moment": 0.01, "alpha_band_moment_pivot": 0.0001},
        "alpha_band_moment OR alpha_band_moment_pivot",
    ),
    ("check_band_discriminating_power", "verification", {"shape_band_cap": -1.0}, "shape_band_cap must be >= 0"),
    ("check_band_discriminating_power", "verification", {"shape_rows_unverifiable": {"C_M": [2]}}, "has 0 entries"),
    (
        "check_band_discriminating_power",
        "verification",
        {
            "cancellation_cr_param": "ffdbox",
            "cancellation_cr": {"C_M": [1.0, 1.0, 1.0]},
            "shape_rows_unverifiable": {"C_M": [2]},
            "shape_band_floor": 0.001,
            "shape_band_slope": 0.002,
        },
        "the row IS verifiable",
    ),
    ("check_optimizer_and_task", "execution.task", "nope", "task="),
    ("check_optimizer_and_task", "optimizer.name", "NOPE", "unknown"),
    ("check_optimizer_and_task", "verification.form", "nope", "unknown"),
    ("check_optimizer_and_task", "verification.shape_step", 0.0, "shape_step must be > 0"),
    ("check_optimizer_and_task", "verification.alpha_step", -1.0, "alpha_step must be > 0"),
    ("check_optimizer_and_task", "trim.max_iter", 0, "max_iter must be >= 1"),
    ("check_optimizer_and_task", "trim.tol", 0.0, "tol must be > 0"),
    ("check_optimizer_and_task", "trim.dcl_da_init", 0.0, "must be non-zero"),
    ("check_optimizer_and_task", "trim.alpha_clip", [5.0, -5.0], "alpha_clip must be increasing"),
    ("check_solver", "solver.adjoint.mglevel", 3, "mglevel must be 0"),
    ("check_solver", "solver.primal.mglevel", -1, "mglevel must be >= 0"),
    ("check_solver", "solver.primal.iter", 0, "iter must be >= 1"),
    ("check_solver", "solver.primal.conv_residual_minval", 3, "must be negative"),
    ("check_solver", "solver.linear.iter", 0, "iter must be >= 1"),
    ("check_solver", "solver.numerics.cfl_number", 0.0, "cfl_number"),
    ("check_case", "case.boundary.0.roles", ["monitor", "plot", "deform"], 'no marker has role "design"'),
    ("check_case", "case.boundary.0.roles", ["design", "plot", "deform"], 'role "monitor" is on []'),
    ("check_case", "case.reference.length", 0.0, "length must be > 0"),
    ("check_case", "case.reference.area", -1.0, "area="),
    ("check_case", "case.freestream.temperature", 0.0, "temperature="),
    ("check_case", "case.freestream.reynolds_length", 0.0, "reynolds_length must be > 0"),
    ("check_case", "case.freestream.reynolds_number", -1.0, "reynolds_number"),
    ("check_boundary_physics", "case.physics.kind", "euler", "only compatible with slip walls"),
    ("check_su2_extra", "solver.su2_extra.NOT_A_KEY", 1, "is not an SU2 v8.5 option"),
    ("check_su2_extra", "solver.su2_extra.MATH_PROBLEM", "DIRECT", "set by the pipeline at runtime"),
    ("check_su2_extra", "solver.su2_extra.CFL_NUMBER", 5.0, "is typed; set solver.numerics.cfl_number"),
    ("check_su2_extra", "solver.su2_extra.MARKER_OUTLET", ["OUT", 1.0], "emitted from [[case.boundary]]"),
    (
        "check_su2_extra",
        "solver.su2_extra.SST_OPTIONS",
        ["NOT_AN_OPTION"],
        "['NOT_AN_OPTION'] not accepted by SU2 v8.5",
    ),
    (
        "check_emitted_enums",
        "solver.numerics.slope_limiter_flow",
        "BOGUS",
        "SLOPE_LIMITER_FLOW= BOGUS: ['BOGUS'] not accepted by SU2 v8.5",
    ),
    ("check_remesh", "remesh.mode", "nope", "mode="),
    ("check_remesh", "remesh.mode", "gmsh", "retired from the run path"),
    ("check_execution", "execution.n_ranks_per_point", 0, "n_ranks_per_point"),
]


#: name -> (alpha_outputs, moment-pivot settings, expected error fragment)
PIVOT_PRECONDITIONS = [
    ("unmoved-pivot", (["C_M"], {"dcl_dalpha": 0.1386, "reference_pivot_x": 0.25}, "tests nothing")),
    ("no-reference-slope", (["C_M"], {"dcl_dalpha": 0.0, "reference_pivot_x": 0.0}, "--dcl-dalpha 0")),
    (
        "no-band",
        (["C_M"], {"dcl_dalpha": 0.1386, "reference_pivot_x": 0.0, "band_pivot": 0.0}, "--band-pivot must be > 0"),
    ),
    ("no-moment-output", ([], {"dcl_dalpha": 0.1386, "reference_pivot_x": 0.0}, "needs C_M in")),
]


def test_moment_pivot_preconditions_report_unusable_reference():
    """The moment-pivot instrument names each reason its reference state cannot be judged."""
    from mdao_su2.workflows.verification.moment_pivot import MomentPivotConfig, check_preconditions

    for name, (alpha_outputs, mp, fragment) in PIVOT_PRECONDITIONS:
        cfg = _cfg(_patch("verification", {"alpha_outputs": alpha_outputs}))
        errors = check_preconditions(cfg, MomentPivotConfig(**mp))
        assert any(fragment in error for error in errors), f"{name}: {errors}"


def _escape(fragment):
    import re

    return re.escape(fragment)


def _problems(d):
    """The problem lines one load-and-validate pass reports for ``d``."""
    with pytest.raises(ConfigError) as info:
        validate(_cfg(d), check_files=False)
    return [line.strip() for line in str(info.value).splitlines()[1:]]


def _three_points(**case_freestream):
    d = copy.deepcopy(BASE)
    d["points"] = [dict(d["points"][0], id=f"pt{i}") for i in range(3)]
    d["case"]["freestream"].update(case_freestream)
    return d


_URANS = {
    "TIME_MARCHING": "DUAL_TIME_STEPPING-2ND_ORDER",
    "TIME_STEP": "1.5E-4",
    "INNER_ITER": 100,
    "TIME_ITER": 6000,
    "RESTART_ITER": 2,
    "WINDOW_START_ITER": 3500,
    "OUTPUT_WRT_FREQ": 500,
    "CFL_NUMBER": 25,
}


def _polar(urans=None, drop=(), **polar):
    """A valid ``polar`` run: one fixed-alpha point, URANS enabled; keys replaced or dropped."""
    d = _patch("execution.task", "polar")
    d["points"][0].update(alpha="fixed", aoa_init=6.0, aoa_lower=6.0, aoa_upper=6.0)
    d["trim"] = {"enabled": False}
    table = {**_URANS, **(urans or {})}
    for key in drop:
        table.pop(key)
    d["polar"] = {
        "enabled": True,
        "alpha": [6.0, 7.0],
        "cl_band": 0.001,
        "run_urans": True,
        "urans_max_angles": 1,
        "urans_min_cycles": 3,
        "urans": table,
        **polar,
    }
    return d


def _check_totals(verification):
    d = _patch("execution.task", "check_totals")
    d["restart"] = {"warm_start": {"primal": False, "adjoint": True}}
    d["verification"] = verification
    return _cfg(d)


def _with_shape(**shape):
    d = copy.deepcopy(BASE)
    d["dv"] = {"shape": shape}
    return d


def test_invalid_configuration_rules_stop_before_solves(tmp_path):
    """Invalid configuration rules stop before solves."""
    with pytest.raises(ConfigError, match="weight must be finite"):
        validate(_cfg(_patch("points.0.weight", float("nan"))), check_files=False)
    with pytest.raises(ConfigError, match="at least one weight"):
        validate(_cfg(_patch("points.0.weight", 0.0)), check_files=False)
    data = _patch("points.0.target_cl", 0.7)
    data["constraints"] = {"lift": {"enabled": False}}
    with pytest.raises(ConfigError, match="requires \\[constraints.lift\\]"):
        validate(_cfg(data), check_files=False)
    data["constraints"] = {"lift": {"enabled": True, "kind": "equals", "equals": 0.733}}
    data["points"][0]["alpha"] = "fixed"
    with pytest.raises(ConfigError, match='alpha="fixed"'):
        validate(_cfg(data), check_files=False)
    with pytest.raises(ConfigError, match="unknown response"):
        validate(_cfg(_patch("points.0.responses", ["not-a-response"])), check_files=False)
    data = _patch("points.0.responses", ["force_x"])
    data["execution"] = {"task": "run_driver"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validate(_cfg(data), check_files=False)
    for _checker, dotted, value, fragment in RULES:
        with pytest.raises(ConfigError, match=_escape(fragment)):
            validate(_cfg(_patch(dotted, value)), check_files=False)
    with pytest.raises(ConfigError):
        validate(_cfg(), check_files=True)
    cfg = _cfg()
    assert validate(cfg, check_files=False) is cfg


def test_validation_reports_all_problems_without_inherited_duplicates():
    """Validation reports all problems without inherited duplicates."""
    d = _patch("optimizer.name", "NOPE")
    d["execution"] = {"task": "nope"}
    d["points"][0]["weight"] = -1.0
    with pytest.raises(ConfigError, match="synthetic") as exc:
        validate(_cfg(d), check_files=False)
    message = str(exc.value)
    for field in ("[optimizer] name=", "[execution] task=", "[[points]] pt0: weight"):
        assert field in message
    cfg = RunConfig.from_dict(_patch("optimizer.name", "NOPE"))
    with pytest.raises(ConfigError, match="config"):
        validate(cfg, check_files=False)
    for key, value, text in [
        ("temperature", -1.0, "[case.freestream] temperature=-1.0 must be > 0"),
        ("reynolds_length", 0.0, "[case.freestream] reynolds_length must be > 0"),
        ("reynolds_number", -1.0, "[case.freestream] reynolds_number must be > 0"),
        ("reynolds_number", "lots", "[case.freestream] reynolds_number='lots' is not a number"),
    ]:
        problems = _problems(_three_points(**{key: value}))
        assert len(problems) == 1, problems
        assert problems[0].startswith(text)
    d = _three_points()
    d["points"][1]["freestream"] = {"temperature": -5.0}
    assert _problems(d) == ["[[points]] pt1.freestream.temperature must be finite and > 0"]
    for constraint, value, problem in [
        (
            "constraints.lift.kind",
            "above",
            "[constraints.lift] kind='above' must be one of ['equals', 'min', 'range']; an enabled lift constraint states it",
        ),
        (
            "constraints.moment",
            {"enabled": True, "kind": "MIN", "scaler": 1.0, "axis": "z"},
            "[constraints.moment] kind='min' needs lower to be set",
        ),
    ]:
        d = _patch(constraint, value)
        d["objective"]["scaler"] = 0.0
        assert _problems(d) == ["[objective] scaler=0 zeroes the objective gradient", problem]


def test_fd_bands_are_explicit_complete_and_cli_addressable():
    """Fd bands are explicit complete and cli addressable."""
    cfg = _check_totals({})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validate(cfg, check_files=False)
    assert not cfg.verification.judged and cfg.verification.alpha_band is None
    with pytest.raises(ConfigError, match="states alpha_band but not shape_band"):
        validate(_check_totals({"alpha_band": 0.0001}), check_files=False)
    with pytest.raises(ConfigError, match="but not alpha_band, shape_band"):
        validate(_check_totals({"alpha_band_moment_pivot": 0.0001}), check_files=False)
    cfg = _check_totals({"alpha_band": 0.0001, "shape_band": 0.05})
    validate(cfg, check_files=False)
    assert cfg.verification.judged
    validate(_cfg(_patch("verification", {"alpha_band": 0.0001})), check_files=False)
    for text, key in [
        ("alpha=1e-4", "verification.alpha_band"),
        ("shape=0.05", "verification.shape_band"),
        ("moment_pivot=1e-4", "verification.alpha_band_moment_pivot"),
    ]:
        from mdao_su2.config.toml_processor import parse_band_override

        assert parse_band_override(text) == (key, float(text.split("=")[1]))
    for text in ["floor=1e-3", "alpha", "alpha=tight"]:
        from mdao_su2.config.toml_processor import parse_band_override

        with pytest.raises(ConfigError, match="--band"):
            parse_band_override(text)


def test_task_coupling_preserves_cold_fd_and_reverse_mode():
    """Task coupling preserves cold fd and reverse mode."""
    d = _patch("execution.task", "check_totals")
    d["restart"] = {"warm_start": {"primal": True, "adjoint": True}}
    with pytest.raises(ConfigError, match="warm_start.primal must be false"):
        validate(_cfg(d), check_files=False)
    d = _patch("execution.task", "run_driver")
    d["restart"] = {"warm_start": {"primal": True, "adjoint": True}}
    validate(_cfg(d), check_files=False)
    d = _patch("execution.task", "trim")
    d["trim"] = {"enabled": False}
    with pytest.raises(ConfigError, match="enabled=true"):
        validate(_cfg(d), check_files=False)
    d = _patch("execution.task", "run_driver")
    d["constraints"] = {"lift": {"enabled": False}}
    with pytest.raises(ConfigError, match="target nothing asked"):
        validate(_cfg(d), check_files=False)
    d["trim"] = {"enabled": False}
    validate(_cfg(d), check_files=False)
    d = _patch("points.0.aoa_init", 0.0)
    d["points"][0].update(aoa_lower=0.0, aoa_upper=0.0)
    with pytest.raises(ConfigError, match="alpha is fixed"):
        validate(_cfg(d), check_files=False)
    for mode in ["rev", "fwd", "auto", "sideways"]:
        d = _patch("execution.derivative_mode", mode)
        with pytest.raises(ConfigError, match="derivative_mode was retired"):
            _cfg(d)


def test_requested_functionals_cover_constraints_and_verification():
    """Requested functionals cover constraints and verification."""
    for task, constraints, verification, expected in [
        ("run_driver", {"lift": {"enabled": False}}, None, ("C_D",)),
        ("run_driver", None, None, ("C_D", "C_L")),
        ("compute_totals", {"lift": {"enabled": False}}, None, ("C_D", "C_L")),
        ("check_totals", None, {"alpha_outputs": ["C_M"]}, ("C_D", "C_L", "C_M")),
    ]:
        d = _patch("execution.task", task)
        if constraints is not None:
            d["constraints"] = constraints
        if verification is not None:
            d["verification"] = verification
        assert _cfg(d).aero_functionals == expected


def test_cancellation_reference_matches_the_parameterization():
    """Cancellation reference matches the parameterization."""
    d = copy.deepcopy(BASE)
    d["verification"] = {"cancellation_cr_ffd": "ffdbox", "cancellation_cr": {"C_D": [1.0]}}
    with pytest.raises(ConfigError, match="write cancellation_cr_param"):
        _cfg(d)
    d = copy.deepcopy(BASE)
    d["verification"] = {"cancellation_cr_param": "ffdbox", "cancellation_cr": {"C_D": [1.0]}}
    validate(_cfg(d), check_files=False)
    d["verification"]["cancellation_cr_param"] = "other_ffd"
    with pytest.raises(ConfigError, match="cancellation_cr_param"):
        validate(_cfg(d), check_files=False)
    d = copy.deepcopy(BASE)
    d["geometry"] = {"parameterization": "cst", "dat_file": "airfoil.dat", "n_cst": 8}
    d["case"]["ndim"] = 2
    d["verification"] = {"cancellation_cr_param": "cst8", "cancellation_cr": {"C_D": [1.0] * 16}}
    d["constraints"] = {"thickness": {"axes": "chord_zspan"}}
    validate(_cfg(d), check_files=False)
    d["verification"]["cancellation_cr_param"] = "cst12"
    with pytest.raises(ConfigError, match="cancellation_cr_param"):
        validate(_cfg(d), check_files=False)


def test_outward_only_requires_a_compatible_shape_map():
    """Outward only requires a compatible shape map."""
    validate(_cfg(_with_shape(pattern="thickness2d", outward_only=True)), check_files=False)
    validate(_cfg(_with_shape(pattern="ffd3d", freeze_j=[0], outward_only=True)), check_files=False)
    with pytest.raises(ConfigError, match="freeze_j"):
        validate(_cfg(_with_shape(pattern="ffd3d", outward_only=True)), check_files=False)
    with pytest.raises(ConfigError, match="outward_only needs parameterization"):
        validate(_cfg(_with_shape(pattern="control_point_2d", outward_only=True)), check_files=False)
    with pytest.raises(ConfigError, match="thickness2d"):
        validate(_cfg(_with_shape(pattern="thickness2d", direction="x")), check_files=False)


def test_polar_task_requires_valid_time_domain_and_point_settings():
    """Polar task requires valid time domain and point settings."""
    validate(_cfg(_polar()), check_files=False)
    for urans, drop, match in [
        ({"ITER": 100}, (), "ITER is rejected"),
        ({"WINDOW_START_ITER": 1}, (), "at least RESTART_ITER"),
        ({"TIME_ITER": 3500}, (), "must exceed WINDOW_START_ITER"),
        ({"RESTART_ITER": 1}, (), "RESTART_ITER=1 must be 2"),
        ({}, ("CFL_NUMBER",), "must state .*CFL_NUMBER"),
        ({"WRT_VOLUME_OVERWRITE": False}, (), "WRT_VOLUME_OVERWRITE= NO"),
        ({"MAX_TIME": 1.0}, (), "MAX_TIME"),
        ({"AOA": 3.0}, (), "AOA is set by the task"),
        ({"NOT_AN_SU2_KEY": 1}, (), "not an SU2 v8.5 option"),
        ({"CONV_WINDOW_STARTITER": 2500}, (), "CONV_WINDOW_STARTITER is not used"),
    ]:
        assert "OUTPUT_WRT_FREQ" in URANS_REQUIRED and "CFL_NUMBER" in URANS_REQUIRED
        assert "AOA" in URANS_TASK_OWNED and "WINDOW_CAUCHY_CRIT" in URANS_TASK_OWNED
        with pytest.raises(ConfigError, match=match):
            validate(_cfg(_polar(urans, drop)), check_files=False)
    validate(_cfg(_polar({"TIME_MARCHING": "DUAL_TIME_STEPPING-1ST_ORDER", "RESTART_ITER": 1})), check_files=False)
    d = _patch("execution.task", "run_model")
    d["restart"] = {"warm_start": {"primal": True, "adjoint": True}}
    d["solver"] = {"su2_extra": {"TIME_DOMAIN": True}}
    with pytest.raises(ConfigError, match="TIME_DOMAIN"):
        validate(_cfg(d), check_files=False)
    d = _polar()
    d["points"][0].update(alpha="design", aoa_lower=0.0, aoa_upper=5.0)
    with pytest.raises(ConfigError, match='alpha="fixed"'):
        validate(_cfg(d), check_files=False)
    d = _polar()
    d["points"].append({**d["points"][0], "id": "pt1"})
    d["polar"]["mach_floor"] = 0.4
    with pytest.raises(ConfigError, match="parallel_points=true"):
        validate(_cfg(d), check_files=False)
    d["execution"]["parallel_points"] = True
    validate(_cfg(d), check_files=False)
    d = _polar()
    d["polar"]["enabled"] = False
    with pytest.raises(ConfigError, match="needs \\[polar\\] enabled=true"):
        validate(_cfg(d), check_files=False)
    d = _polar()
    d["restart"] = {"warm_start": {"primal": False, "adjoint": True}}
    with pytest.raises(ConfigError, match="warm_start.primal=true"):
        validate(_cfg(d), check_files=False)
    for change, match in [
        ({"alpha": [6.0]}, "at least 2 angles"),
        ({"alpha": [7.0, 6.0]}, "strictly increasing"),
        ({"cl_band": 0.0}, "cl_band"),
        ({"urans_max_angles": 0}, "urans_max_angles"),
        ({"urans_min_cycles": 0}, "urans_min_cycles"),
    ]:
        with pytest.raises(ConfigError, match=match):
            validate(_cfg(_polar(**change)), check_files=False)
    for key in ["urans_min_cycles"]:
        d = _polar()
        del d["polar"][key]
        with pytest.raises(ConfigError, match=f"polar.{key}"):
            _cfg(d)
    d = _polar()
    d["points"].append({**d["points"][0], "id": "pt1"})
    d["execution"]["parallel_points"] = True
    with pytest.raises(ConfigError, match="polar.mach_floor"):
        _cfg(d)
    d["polar"]["mach_floor"] = 0.0
    with pytest.raises(ConfigError, match="mach_floor must be > 0"):
        validate(_cfg(d), check_files=False)
    d["polar"]["mach_floor"] = 0.4
    validate(_cfg(d), check_files=False)
    d = _polar()
    del d["polar"]["cl_band"]
    with pytest.raises(ConfigError, match="polar.cl_band"):
        _cfg(d)
