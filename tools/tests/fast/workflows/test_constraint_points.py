"""``[constraints.lift] points`` and ``[constraints.moment] points``: a constraint
applies at the listed points only; an absent key keeps every point."""

import pytest
from support import RAE_MP4

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.toml_processor import load_config
from mdao_su2.records.output.solve_progress import _derivative_functionals
from mdao_su2.workflows.model.problem import responses

MP4 = RAE_MP4
MOMENT = {
    "constraints.moment.enabled": True,
    "constraints.moment.kind": "max",
    "constraints.moment.upper": 0.1,
    "constraints.moment.scaler": 1.0,
    "constraints.moment.axis": "z",
}


def _cfg(**overrides):
    return load_config(MP4, {**MOMENT, **overrides}, check_files=False)


def _rows(cfg):
    return [
        (path, kind, kwargs) for path, kind, kwargs in responses(cfg, "", "geometry", []) if kind in ("lift", "moment")
    ]


BAD_POINT_LISTS = [
    ({"constraints.moment.points": ["zz"]}, "\\['zz'\\] are not \\[\\[points\\]\\] ids"),
    ({"constraints.lift.points": []}, "is empty; disable the constraint"),
    ({"constraints.lift.points": ["pt0", "pt0"]}, "listed more than once"),
    ({"constraints.lift.points": "pt0"}, "must be a list of point ids"),
    (
        {"constraints.lift.points": ["pt1"], "points.0.target_cl": 0.7},
        "point\\(s\\) \\['pt0'\\] set target_cl but are not listed",
    ),
]


def test_listed_points_select_constraint_rows_targets_and_adjoints():
    """Listed points select constraint rows targets and adjoints."""
    cfg = _cfg()
    assert [(p, k) for p, k, _ in _rows(cfg)] == [(f"{pid}.C_L", "lift") for pid in cfg.point_ids] + [
        (f"{pid}.C_M", "moment") for pid in cfg.point_ids
    ]
    plan = _derivative_functionals(cfg, "compute_totals", cfg.point_ids)
    assert all((plan[pid] == ("C_D", "C_L", "C_M") for pid in cfg.point_ids))
    cfg = _cfg(**{"constraints.moment.points": ["pt2"], "constraints.lift.points": ["pt0", "pt2"]})
    assert [(p, k) for p, k, _ in _rows(cfg)] == [("pt0.C_L", "lift"), ("pt2.C_L", "lift"), ("pt2.C_M", "moment")]
    plan = _derivative_functionals(cfg, "compute_totals", cfg.point_ids)
    assert plan == {"pt0": ("C_D", "C_L"), "pt1": ("C_D",), "pt2": ("C_D", "C_L", "C_M"), "pt3": ("C_D",)}
    targets = {p.id: p.target_cl for p in cfg.resolved_points}
    assert targets == {"pt0": 0.733, "pt1": None, "pt2": 0.733, "pt3": None}
    cfg = _cfg(
        **{
            "constraints.lift.kind": "min",
            "constraints.lift.lower": 1.2,
            "constraints.lift.equals": None,
            "constraints.lift.points": ["pt0", "pt3"],
            "constraints.moment.points": ["pt0"],
            "points.0.target_cl": 0.733,
            "points.3.alpha": "fixed",
            "points.3.aoa_init": 4.0,
            "points.3.aoa_lower": 4.0,
            "points.3.aoa_upper": 4.0,
            "points.3.weight": 0.0,
            "trim.enabled": False,
        }
    )
    lift = [(p, kw) for p, k, kw in _rows(cfg) if k == "lift"]
    assert lift == [("pt0.C_L", {"equals": 0.733, "scaler": 1.0}), ("pt3.C_L", {"lower": 1.2, "scaler": 1.0})]
    plan = _derivative_functionals(cfg, "compute_totals", cfg.point_ids)
    assert plan["pt3"] == ("C_L",)
    for overrides, match in BAD_POINT_LISTS:
        with pytest.raises(ConfigError, match=match):
            _cfg(**overrides)
    bound = {
        "constraints.lift.kind": "min",
        "constraints.lift.lower": 0.7,
        "constraints.lift.equals": None,
        "points.1.aoa_upper": 2.7,
        "trim.enabled": False,
    }
    with pytest.raises(ConfigError, match="point 'pt1'"):
        _cfg(**bound)
    assert _cfg(**bound, **{"constraints.lift.points": ["pt0"]}).constraints.lift.points == ("pt0",)
