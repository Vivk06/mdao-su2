"""Cfg writer contracts: pair parity, per-point files, and the registry walk."""

import os

import pytest
from support import RAE_MP4, RAE_SP, WING3D_SP, fill_schema_defaults_file, generated_keys

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.toml_processor import load_config
from mdao_su2.solver import cfg_file as cfggen
from mdao_su2.solver.cfg_file import parse_cfg, parse_cfg_content

MP4 = RAE_MP4
SP = RAE_SP
WING3D = WING3D_SP


def abs_pairs(generated):
    out, pairs = generated
    return [(os.path.join(out, p), os.path.join(out, a)) for p, a in pairs]


def _keys(cfg, is_adjoint=False):
    return generated_keys(cfg, adjoint=is_adjoint)


class TestGeneratedPair:
    def test_pair_parity_and_solver_controls(self, cfg, generated):
        # generated pair passes parity and declares its differences
        from mdao_su2.solver.cfg_file import assert_cfg_parity

        for point in cfg.points:
            assert_cfg_parity(
                cfggen.generate_cfg_content(cfg, point, is_adjoint=False),
                cfggen.generate_cfg_content(cfg, point, is_adjoint=True),
                as_text=True,
            )
        for point in cfg.points:
            p = parse_cfg_content(cfggen.generate_cfg_content(cfg, point, is_adjoint=False))
            a = parse_cfg_content(cfggen.generate_cfg_content(cfg, point, is_adjoint=True))
            differ = {k for k in set(p) | set(a) if p.get(k) != a.get(k)}
            allowed = cfggen.intentional_differences(cfg)
            assert differ <= allowed, f"undeclared primal/adjoint difference(s) {sorted(differ - allowed)}"

        # mg smooth length matches mglevel
        cfg = load_config(MP4)
        text = cfggen.generate_cfg_content(cfg, cfg.points[0], is_adjoint=False)
        values = parse_cfg_content(text)
        assert values["MG_PRE_SMOOTH"] == "( 4, 4, 4, 4 )"
        assert values["MG_CORRECTION_SMOOTH"] == "( 1, 1, 1, 1 )"
        cfg = load_config(MP4, {"solver.primal.mglevel": 1})
        values = parse_cfg_content(cfggen.generate_cfg_content(cfg, cfg.points[0], is_adjoint=False))
        assert values["MG_PRE_SMOOTH"] == "( 4, 4 )"
        assert values["MGLEVEL"] == "1"

        # deform block is absent until asked for then matches su2 defaults
        cfg = load_config(MP4)
        text = cfggen.generate_cfg_content(cfg, cfg.points[0], is_adjoint=False)
        assert "DEFORM_LINEAR_SOLVER" not in parse_cfg_content(text)
        cfg = load_config(MP4, {"deform.nonlinear_iter": 1})
        text = cfggen.generate_cfg_content(cfg, cfg.points[0], is_adjoint=False)
        emitted = parse_cfg_content(text)
        got = {k: emitted.get(k) for k in self.SU2_DEFORM_DEFAULTS}
        assert got == self.SU2_DEFORM_DEFAULTS

        # iteration, multigrid and residual floor are written on both sides rather than inherited
        # written on both sides
        for key in ("ITER", "MGLEVEL", "CONV_RESIDUAL_MINVAL"):
            for primal, adjoint in abs_pairs(generated):
                for path in (primal, adjoint):
                    assert key in parse_cfg(path), key

        # values come from the config
        cfg = load_config(MP4, {"solver.primal.iter": 1234, "solver.adjoint.conv_residual_minval": -7})
        assert _keys(cfg)["ITER"] == "1234"
        assert _keys(cfg, is_adjoint=True)["CONV_RESIDUAL_MINVAL"] == "-7"

        # the adjoint mglevel is zero and cfl adapt can be turned off
        for _, adjoint in abs_pairs(generated):
            assert parse_cfg(adjoint)["MGLEVEL"] == "0"
        keys = _keys(load_config(MP4, {"solver.primal.cfl_adapt": False}))
        assert keys["CFL_ADAPT"] == "NO"
        assert "CFL_ADAPT_PARAM" not in keys, "leaving the param behind would half-apply the setting"

        # native mesh output is not requested
        for point in cfg.points:
            for is_adjoint in (False, True):
                text = cfggen.generate_cfg_content(cfg, point, is_adjoint)
                assert "OUTPUT_FILES" not in parse_cfg_content(text)

    SU2_DEFORM_DEFAULTS = {
        "DEFORM_LINEAR_SOLVER": "FGMRES",
        "DEFORM_LINEAR_SOLVER_PREC": "ILU",
        "DEFORM_LINEAR_SOLVER_ERROR": "1e-14",
        "DEFORM_LINEAR_SOLVER_ITER": "1000",
        "DEFORM_STIFFNESS_TYPE": "WALL_DISTANCE",
        "DEFORM_NONLINEAR_ITER": "1",
        "DEFORM_CONSOLE_OUTPUT": "NO",
    }


class TestPairContracts:
    """Writer contracts that held under the retired golden cfgs, stated as
    properties over the four-point RAE pair set."""

    def test_pair_paths_history_and_point_isolation(self, cfg, generated):
        # screen output shows the coefficients
        for primal, adjoint in abs_pairs(generated):
            p_screen = parse_cfg(primal)["SCREEN_OUTPUT"]
            a_screen = parse_cfg(adjoint)["SCREEN_OUTPUT"]
            for field in ("LIFT", "DRAG"):
                assert field in p_screen, f"primal SCREEN_OUTPUT lost {field}"
                assert field not in a_screen, f"adjoint SCREEN_OUTPUT asks for {field}, which it does not register"
            assert "RMS_RES" in p_screen and "RMS_RES" in a_screen
            assert "SENS_AOA" in a_screen

        # mesh path is absolute and is the configured mesh
        for pair in abs_pairs(generated):
            for path in pair:
                named = parse_cfg(path)["MESH_FILENAME"]
                assert os.path.isabs(named)
                assert os.path.realpath(named) == os.path.realpath(cfg.mesh_path)
                assert os.path.isfile(named)

        # filenames are per point and the flow files are shared
        assert len(generated[1]) == cfg.n_points == 4
        by_key = {}
        for (primal, adjoint), point in zip(abs_pairs(generated), cfg.points):
            for side, path in (("primal", primal), ("adjoint", adjoint)):
                for key, value in parse_cfg(path).items():
                    if key.endswith("_FILENAME") and key != "MESH_FILENAME":
                        assert value.endswith(point.id), f"{key}={value} lacks {point.id}"
                        by_key.setdefault((side, key), set()).add(value)
        assert len(by_key) >= 10
        for (side, key), names in by_key.items():
            assert len(names) == cfg.n_points, f"{side} {key}: {sorted(names)}"
        for primal, adjoint in abs_pairs(generated):
            p, a = (parse_cfg(primal), parse_cfg(adjoint))
            assert p["RESTART_FILENAME"] == a["RESTART_FILENAME"]
            assert p["SOLUTION_FILENAME"] == a["SOLUTION_FILENAME"]


@pytest.fixture(scope="module")
def wing3d():
    return load_config(WING3D)


def test_reference_and_physics_profiles_reach_primal_and_adjoint(wing3d):
    # reference area origin and units
    cfg = load_config(WING3D, {"case.reference.area": 0.0})
    assert cfg.case.reference.area_is_auto
    assert _keys(cfg)["REF_AREA"] == "0"
    with pytest.raises(ConfigError, match="REF_AREA"):
        load_config(WING3D, {"case.reference.area": -1.0})
    cfg = load_config(WING3D, {"case.reference.origin_moment": [0.2015, 0.0, 0.0]})
    assert _keys(cfg)["REF_ORIGIN_MOMENT_X"] == "0.2015"
    assert _keys(wing3d)["REF_DIMENSIONALIZATION"] == "FREESTREAM_PRESS_EQ_ONE"

    # euler and rans boundary routing
    for is_adjoint in (False, True):
        present = [k for k in TestInviscidCfg.MUST_BE_ABSENT if k in _keys(wing3d, is_adjoint)]
        assert not present, f"SOLVER= EULER but the cfg still writes {present} (adjoint={is_adjoint})"
    keys = _keys(wing3d)
    assert keys["SOLVER"] == "EULER"
    assert keys["MARKER_EULER"] == "( WING, TIP )"
    assert keys["MARKER_SYM"] == "( SYMMETRY )"
    viscous = [
        {
            "markers": list(b.markers),
            "bc": "heatflux" if b.bc == "euler" else b.bc,
            "roles": list(b.roles),
            **({"value": 0.0} if b.bc == "euler" else b.params),
        }
        for b in wing3d.case.boundaries
    ]
    keys = _keys(
        load_config(
            WING3D,
            {"case.physics.kind": "rans_sa", "case.freestream.reynolds_number": "1.0E6", "case.boundary": viscous},
        )
    )
    assert keys["SOLVER"] == "RANS"
    assert keys["KIND_TURB_MODEL"] == "SA"
    assert keys["MARKER_HEATFLUX"] == "( WING, 0.0, TIP, 0.0 )"


class TestInviscidCfg:
    """G3 -- MARKER_EULER, and the ABSENCE of the turbulent keys."""

    MUST_BE_ABSENT = (
        "KIND_TURB_MODEL",
        "REYNOLDS_NUMBER",
        "REYNOLDS_LENGTH",
        "MARKER_HEATFLUX",
        "CONV_NUM_METHOD_TURB",
        "SLOPE_LIMITER_TURB",
        "TIME_DISCRE_TURB",
        "FROZEN_VISC_DISC",
    )


class TestArbitraryPointCount:
    pass


def test_point_and_output_overrides_reach_cfgs(tmp_path):
    # ids name the files
    p = tmp_path / "named.toml"
    p.write_text(
        f'schema_version = 1\ninclude = "{MP4}"\nname = "named"\n[[points]]\nid = "cruise"\nmach = 0.74\n[[points]]\nid = "dive"\nmach = 0.76\n'
    )
    cfg = load_config(fill_schema_defaults_file(p))
    out = str(tmp_path / "out")
    pairs = cfggen.generate_point_cfgs(cfg, out, relative_to=out)
    assert [os.path.basename(x) for x in pairs[0]] == ["rae2822_primal_cruise.cfg", "rae2822_adjoint_cruise.cfg"]
    values = parse_cfg(os.path.join(out, pairs[1][0]))
    assert values["MACH_NUMBER"] == "0.76"
    assert values["RESTART_FILENAME"] == "restart_flow_dive"

    # point freestream and requested history field emit per point
    cfg = load_config(
        MP4,
        {
            "points.0.freestream.reynolds_number": "5.0E6",
            "points.1.freestream.reynolds_number": "7.0E6",
            "points.0.responses": ["efficiency"],
        },
    )
    first = parse_cfg_content(cfggen.generate_cfg_content(cfg, cfg.points[0], False))
    first_adj = parse_cfg_content(cfggen.generate_cfg_content(cfg, cfg.points[0], True))
    second = parse_cfg_content(cfggen.generate_cfg_content(cfg, cfg.points[1], False))
    assert first["REYNOLDS_NUMBER"] == first_adj["REYNOLDS_NUMBER"] == "5.0E6"
    assert second["REYNOLDS_NUMBER"] == "7.0E6"
    assert "EFFICIENCY" in first["HISTORY_OUTPUT"]

    # output su2 names and fields emit identically on both sides
    cfg = load_config(
        SP,
        {
            "output.su2.volume_output": ["COORDINATES", "SOLUTION", "PRIMITIVE"],
            "output.su2.output_files": ["RESTART", "PARAVIEW", "SURFACE_CSV"],
            "output.su2.restart_basename": "rst",
            "output.su2.volume_basename": "vol",
            "output.su2.surface_basename": "surf",
        },
    )
    p, a = (_keys(cfg), _keys(cfg, is_adjoint=True))
    for key in ("VOLUME_OUTPUT", "OUTPUT_FILES", "RESTART_FILENAME"):
        assert p[key] == a[key], key
    assert "PRIMITIVE" in p["VOLUME_OUTPUT"] and "SURFACE_CSV" in p["OUTPUT_FILES"]
    assert p["RESTART_FILENAME"].startswith("rst")
    assert p["VOLUME_FILENAME"].startswith("vol") and p["SURFACE_FILENAME"].startswith("surf")
    with pytest.raises(ConfigError, match="RESTART"):
        load_config(SP, {"output.su2.output_files": ["PARAVIEW"]})
