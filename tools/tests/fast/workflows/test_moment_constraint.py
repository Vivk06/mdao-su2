"""Moment constraint schema, validation, and model registration."""

import pytest
from support import explicit_dict

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.optimization_settings import MomentConstraintConfig
from mdao_su2.config.run_settings import RunConfig
from mdao_su2.config.toml_processor import validate
from mdao_su2.solver.cfg_file import generate_cfg_content, parse_cfg_content


def _make_cfg(moment_overrides, **top):
    """Synthetic RunConfig with a moment block."""
    d = {"points": [{"id": "pt0", "mach": 0.74}]}
    d.update(top)
    d.setdefault("constraints", {})["moment"] = moment_overrides
    return RunConfig.from_dict(explicit_dict(d), source="synthetic")


def test_moment_bounds_axis_and_pivot_reach_cfgs_and_model():
    """Moment bounds axis and pivot reach cfgs and model."""
    rows = [
        ({"kind": "min", "lower": -0.092}, {"lower": -0.092, "scaler": 1.0}),
        ({"kind": "equals", "equals": 0.0}, {"equals": 0.0, "scaler": 1.0}),
        ({"kind": "max", "upper": 0.05}, {"upper": 0.05, "scaler": 1.0}),
        ({"kind": "range", "lower": -0.1, "upper": 0.05}, {"lower": -0.1, "upper": 0.05, "scaler": 1.0}),
    ]
    for block, want in rows:
        cfg = _make_cfg({"enabled": True, "axis": "z", **block})
        assert cfg.constraints.moment.constraint_kwargs == want, block["kind"]
    for axis, expected in (("x", "MOMENT_X"), ("y", "MOMENT_Y"), ("z", "MOMENT_Z")):
        assert MomentConstraintConfig(axis=axis).objective_key == expected
    for axis in ("x", "y"):
        cfg = _make_cfg({"axis": axis}, case={"ndim": 2})
        with pytest.raises(ConfigError, match='2D case requires axis="z"'):
            validate(cfg, check_files=False)
    cfg = _make_cfg({"axis": "y"}, case={"ndim": 2, "reference": {"origin_moment": [0.25, 0, 0]}})
    with pytest.raises(ConfigError, match='2D case requires axis="z"'):
        validate(cfg, check_files=False)
    cfg = _make_cfg({"enabled": True, "kind": "min", "lower": -0.1, "axis": "z", "pivot": [0.3, 0.0, 0.0]})
    validate(cfg, check_files=False)
    for is_adjoint in (False, True):
        values = parse_cfg_content(generate_cfg_content(cfg, cfg.points[0], is_adjoint))
        assert values["REF_ORIGIN_MOMENT_X"] == "0.30", (
            f"{('adjoint' if is_adjoint else 'primal')} cfg has wrong REF_ORIGIN_MOMENT_X"
        )
        assert values["REF_ORIGIN_MOMENT_Y"] == "0.00"
        assert values["REF_ORIGIN_MOMENT_Z"] == "0.00"
    with pytest.raises(ConfigError, match="constraints\\.moment\\.equals  \\(needed by"):
        _make_cfg({"enabled": True, "kind": "equals", "axis": "z"})
    with pytest.raises(ConfigError, match="constraints\\.moment\\.lower  \\(needed by"):
        _make_cfg({"enabled": True, "axis": "z"})
    for block, match in (
        ({"kind": "range", "lower": 0.1, "upper": 0.05}, "lower < upper"),
        ({"kind": "bogus"}, "kind="),
    ):
        cfg = _make_cfg({"enabled": True, "axis": "z", **block})
        with pytest.raises(ConfigError, match=match):
            validate(cfg, check_files=False)
