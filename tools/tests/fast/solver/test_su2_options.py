"""The SU2 option registry, boundary emission, and passthrough rules."""

import pytest
from support import ADODG1_CASE, RAE_MP4, case_config, fill_schema_defaults, generated_keys, synthetic_run_dict

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.run_settings import RunConfig
from mdao_su2.config.toml_processor import load_config, validate
from mdao_su2.solver import cfg_file as cfggen
from mdao_su2.solver import option_registry as reg

REPRESENTATIVE = {"run_mp4": RAE_MP4, "run_half_sp": case_config(ADODG1_CASE, "run_half_sp")}


@pytest.fixture(scope="module")
def shipped():
    return {name: load_config(path, check_files=False) for name, path in REPRESENTATIVE.items()}


def _pair(cfg, point=None):
    point = point or cfg.points[0]
    return tuple(generated_keys(cfg, point, adj) for adj in (False, True))


def _synthetic(boundary=None, **solver):
    d = synthetic_run_dict()
    if boundary is not None:
        d["case"]["boundary"] += boundary
    if solver:
        d["solver"] = solver
    return validate(RunConfig.from_dict(fill_schema_defaults(d), source="synthetic"), check_files=False)


def _check_shipped_pair(name, cfg):
    """Both shipped configs reach every key; the pair differences are the writer's for the half model.

    The four-point RAE pair parity and the adjoint MGLEVEL belong to ``test_point_cfg_writer.py``.
    """
    assert cfggen.unreachable_keys(cfg) == []
    if name == "run_half_sp":
        allowed = cfggen.intentional_differences(cfg)
        for point in cfg.points:
            p, a = _pair(cfg, point)
            differ = {k for k in set(p) | set(a) if p.get(k) != a.get(k)}
            assert differ <= allowed, sorted(differ - allowed)
        assert _pair(cfg)[1]["MGLEVEL"] == "0"
    for side in _pair(cfg):
        assert not set(side) & reg.FIXED_CL_KEYS


def test_toml_values_and_passthrough_reach_the_correct_cfg_sides(shipped):
    """Toml values and passthrough reach the correct cfg sides."""
    for name, cfg in shipped.items():
        try:
            _check_shipped_pair(name, cfg)
        except BaseException as exc:
            exc.add_note(f"shipped config: {name}")
            raise
    for dotted, value, key, want in [
        ("case.reference.area", 2.5, "REF_AREA", "2.5"),
        ("case.boundary.0.value", 1.5, "MARKER_HEATFLUX", "( AIRFOIL, 1.5 )"),
        ("solver.su2_extra.CFL_REDUCTION_TURB", 0.5, "CFL_REDUCTION_TURB", "0.5"),
    ]:
        cfg = load_config(RAE_MP4, {dotted: value}, check_files=False)
        assert _pair(cfg)[0][key] == want
    p, a = _pair(_synthetic(su2_extra={"WRT_FORCES_BREAKDOWN": False}))
    assert p["WRT_FORCES_BREAKDOWN"] == a["WRT_FORCES_BREAKDOWN"] == "NO"
    cfg = _synthetic(su2_extra={"adjoint": {"CFL_REDUCTION_TURB": 0.5}})
    p, a = _pair(cfg)
    assert a["CFL_REDUCTION_TURB"] == "0.5" and "CFL_REDUCTION_TURB" not in p
    assert "CFL_REDUCTION_TURB" in cfggen.intentional_differences(cfg)
    p, _ = _pair(_synthetic(su2_extra={"LOOKUP_NAMES": ["COORDINATES", "SOLUTION"]}))
    assert p["LOOKUP_NAMES"] == "( COORDINATES, SOLUTION )"
    for entry, key, want in [
        ({"markers": ["HOT"], "bc": "isothermal", "value": 300.0}, "MARKER_ISOTHERMAL", "( HOT, 300.0 )"),
        (
            {
                "markers": ["IN"],
                "bc": "inlet",
                "total_temperature": 288.6,
                "total_pressure": 102010.0,
                "direction": [1, 0, 0],
            },
            "MARKER_INLET",
            "( IN, 288.6, 102010.0, 1.0, 0.0, 0.0 )",
        ),
        ({"markers": ["NF"], "bc": "nearfield"}, "MARKER_NEARFIELD", "( NF )"),
        ({"markers": ["PLANE"], "bc": "internal", "roles": ["analyze"]}, "MARKER_ANALYZE", "( PLANE )"),
        (
            {"markers": ["D_IN", "D_OUT"], "bc": "actdisk", "values": [0, 0, 1, 0, 0, 1]},
            "MARKER_ACTDISK",
            "( D_IN, D_OUT, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0 )",
        ),
    ]:
        p, a = _pair(_synthetic([entry]))
        assert p[key] == a[key] == want
    p, _ = _pair(_synthetic(numerics={"conv_method_flow": "ROE"}))
    assert p["MUSCL_FLOW"] == "NO"
    p, _ = _pair(_synthetic())
    assert "MUSCL_FLOW" not in p


def test_invalid_boundary_and_physics_overrides_stop_at_load():
    """Invalid boundary and physics overrides stop at load."""
    for extra, fragment in [
        ({"MARKER_MONITORING": ["FAR"]}, "emitted from [[case.boundary]]"),
        ({"CFL_REDUCTION_TURB": 1.0, "primal": {"CFL_REDUCTION_TURB": 0.5}}, "a key has one home"),
    ]:
        with pytest.raises(ConfigError, match=fragment.replace("[", "\\[").replace("]", "\\]")):
            _synthetic(su2_extra=extra)
    with pytest.raises(ConfigError, match="needs parameter 'pressure'"):
        _synthetic([{"markers": ["OUT"], "bc": "outlet"}])
    with pytest.raises(ConfigError, match="needs a wall bc"):
        _synthetic([{"markers": ["OUT"], "bc": "outlet", "pressure": 1.0, "roles": ["design"]}])
    for key in ["FREESTREAM_VISCOSITY", "ROE_KAPPA"]:
        with pytest.raises(ConfigError, match="primal and adjoint must share it"):
            _synthetic(su2_extra={"primal": {key: 1.0}})
    d = synthetic_run_dict()
    d["case"]["boundary"] = d["case"]["boundary"][:1]
    with pytest.raises(ConfigError, match="no outer boundary"):
        validate(RunConfig.from_dict(fill_schema_defaults(d)), check_files=False)
    d = synthetic_run_dict()
    d["case"]["boundary"][0] = {"markers": ["WALL"], "bc": "euler", "roles": ["design", "monitor", "plot", "deform"]}
    with pytest.raises(ConfigError, match="slip walls under RANS"):
        validate(RunConfig.from_dict(fill_schema_defaults(d)), check_files=False)
    d = synthetic_run_dict()
    d["trim"] = {"fixed_cl_mode": True}
    with pytest.raises(ConfigError, match="\\[constraints.lift\\] equals"):
        RunConfig.from_dict(fill_schema_defaults(d))
    for key in sorted(reg.FIXED_CL_KEYS):
        with pytest.raises(ConfigError, match="fixed-CL mode"):
            _synthetic(su2_extra={key: 1})
