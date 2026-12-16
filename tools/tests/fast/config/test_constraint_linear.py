"""``[[constraints.linear]]``: ``sum(coeff * response(point)) + offset``
bounded by ``equals`` or by ``lower``, ``upper`` or both, at any catalog
response a point provides."""

import pytest
from support import RAE_MP4

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.toml_processor import load_config
from mdao_su2.records.output.solve_progress import _derivative_functionals
from mdao_su2.workflows.model.problem import add_linear_comps, responses

MP4 = RAE_MP4
BRACKET = {
    "name": "bracket_low",
    "scaler": 10.0,
    "lower": 0.0,
    "terms": [
        {"point": "pt0", "response": "drag", "coeff": 1.0},
        {"point": "pt1", "response": "drag", "coeff": -0.71 / 0.68},
    ],
}
LEVEL = {
    "name": "level_m068",
    "scaler": 1.0,
    "equals": 0.0,
    "terms": [
        {"point": "pt0", "response": "lift", "coeff": 1.0},
        {"point": "pt1", "response": "lift", "coeff": -((0.71 / 0.68) ** 2)},
    ],
}
LOADING = {
    "name": "loading",
    "scaler": 1.0,
    "lower": 0.45,
    "upper": 0.8,
    "terms": [{"point": "pt1", "response": "lift", "coeff": 1.0}],
}
EPSILON = {
    "name": "eps_m076",
    "scaler": 100.0,
    "upper": 0.03,
    "offset": -0.001,
    "terms": [{"point": "pt3", "response": "drag", "coeff": 1.0}],
}


def _cfg(linear, **overrides):
    return load_config(MP4, {"constraints.linear": linear, **overrides}, check_files=False)


def _with(base, **changes):
    out = {**base, **changes}
    return {k: v for k, v in out.items() if v is not None}


BAD_LINEAR = [
    ([BRACKET, BRACKET], {}, "duplicate name\\(s\\) \\['bracket_low'\\]"),
    ([_with(BRACKET, name="a-b")], {}, "names the model subsystem"),
    ([_with(BRACKET, terms=[])], {}, "terms is empty"),
    (
        [_with(BRACKET, terms=[{"point": "zz", "response": "drag", "coeff": 1.0}])],
        {},
        "point 'zz' is not a \\[\\[points\\]\\] id",
    ),
    (
        [_with(BRACKET, terms=[{"point": "pt0", "response": "drag", "coeff": float("nan")}])],
        {},
        "\\['terms\\[0\\] coeff'\\] must be finite",
    ),
    ([_with(BRACKET, offset=float("inf"))], {}, "\\['offset'\\] must be finite"),
    ([_with(BRACKET, lower=None)], {}, "states no bound"),
    ([_with(BRACKET, equals=0.0)], {}, "equals excludes lower and upper"),
    ([_with(LOADING, lower=0.8, upper=0.8)], {}, "needs lower < upper"),
    ([_with(BRACKET, scaler=-1.0)], {}, "scaler must be > 0"),
    (
        [_with(BRACKET, terms=BRACKET["terms"] + BRACKET["terms"][:1])],
        {},
        "\\(point, response\\) \\[\\('pt0', 'drag'\\)\\] listed more than once",
    ),
    ([_with(BRACKET, terms=[{"point": "pt0", "response": "nosuch", "coeff": 1.0}])], {}, "unknown response 'nosuch'"),
    (
        [_with(BRACKET, terms=[{"point": "pt0", "response": "moment_z", "coeff": 1.0}])],
        {},
        "response 'moment_z' \\(C_MZ\\) is not in point 'pt0' responses",
    ),
]
MALFORMED_LINEAR = [
    ({k: v for k, v in BRACKET.items() if k != "scaler"}, "scaler must be stated"),
    ({**BRACKET, "weight": 1.0}, "unknown key\\(s\\) \\['weight'\\]"),
    ({**BRACKET, "terms": {"point": "pt0"}}, "terms must be a list"),
    ({**BRACKET, "terms": [{"point": "pt0", "response": "drag"}]}, "missing \\['coeff'\\]"),
    ({**BRACKET, "terms": [{"point": "pt0", "response": "drag", "coeff": "one"}]}, "coeff must be a number"),
    ({**BRACKET, "name": ""}, "name must be a non-empty string"),
]


def test_linear_constraint_rows_values_and_derivative_plan_reach_the_model():
    """Linear constraint rows values and derivative plan reach the model."""
    cfg = _cfg([BRACKET, LEVEL, LOADING, EPSILON])
    rows = [(path, kind, kwargs) for path, kind, kwargs in responses(cfg, "", "geometry", []) if kind == "linear"]
    assert rows == [
        ("linear_bracket_low.value", "linear", {"lower": 0.0, "scaler": 10.0}),
        ("linear_level_m068.value", "linear", {"equals": 0.0, "scaler": 1.0}),
        ("linear_loading.value", "linear", {"lower": 0.45, "upper": 0.8, "scaler": 1.0}),
        ("linear_eps_m076.value", "linear", {"upper": 0.03, "scaler": 100.0}),
    ]
    kinds = [kind for _, kind, _ in responses(cfg, "", "geometry", [])]
    assert kinds == ["objective"] + ["lift"] * 4 + ["linear"] * 4
    import openmdao.api as om

    cfg = _cfg([BRACKET, EPSILON])
    prob = om.Problem(reports=False)
    values = {"pt0": 0.011, "pt1": 0.012, "pt3": 0.031}
    for pid, cd in values.items():
        prob.model.add_subsystem(pid, om.IndepVarComp("C_D", cd))
    add_linear_comps(prob.model, cfg.linear_compiled)
    prob.setup()
    prob.run_model()
    ratio = 0.71 / 0.68
    assert prob.get_val("linear_bracket_low.value")[0] == pytest.approx(
        values["pt0"] - ratio * values["pt1"], rel=1e-14
    )
    assert prob.get_val("linear_eps_m076.value")[0] == pytest.approx(values["pt3"] - 0.001, rel=1e-14)
    totals = prob.compute_totals(
        of=["linear_bracket_low.value", "linear_eps_m076.value"], wrt=["pt0.C_D", "pt1.C_D", "pt3.C_D"]
    )
    expected = {
        ("linear_bracket_low.value", "pt0.C_D"): 1.0,
        ("linear_bracket_low.value", "pt1.C_D"): -ratio,
        ("linear_bracket_low.value", "pt3.C_D"): 0.0,
        ("linear_eps_m076.value", "pt0.C_D"): 0.0,
        ("linear_eps_m076.value", "pt1.C_D"): 0.0,
        ("linear_eps_m076.value", "pt3.C_D"): 1.0,
    }
    for key, value in expected.items():
        assert totals[key][0, 0] == pytest.approx(value, abs=1e-14), key
    cfg = _cfg([LEVEL])
    _, compiled = cfg.linear_compiled[0]
    assert compiled.sources == {"C_L_0": ("pt0", "C_L"), "C_L_1": ("pt1", "C_L")}
    assert compiled.connections == (("pt0.C_L", "linear_level_m068.C_L_0"), ("pt1.C_L", "linear_level_m068.C_L_1"))
    values = {"C_L_0": 0.8, "C_L_1": 0.7}
    assert compiled.evaluate(values) == pytest.approx(0.8 - (0.71 / 0.68) ** 2 * 0.7)
    assert compiled.partials(values) == pytest.approx({"C_L_0": 1.0, "C_L_1": -((0.71 / 0.68) ** 2)})
    cfg = _cfg(
        [BRACKET, LOADING, EPSILON], **{"points.3.weight": 0.0, "constraints.lift.points": ["pt0", "pt1", "pt2"]}
    )
    plan = _derivative_functionals(cfg, "compute_totals", cfg.point_ids)
    assert plan == {"pt0": ("C_D", "C_L"), "pt1": ("C_D", "C_L"), "pt2": ("C_D", "C_L"), "pt3": ("C_D",)}
    assert set(cfg.aero_functionals) == {"C_D", "C_L"}
    moment = {
        "name": "cmz",
        "scaler": 1.0,
        "upper": 0.1,
        "terms": [{"point": "pt2", "response": "moment_z", "coeff": 1.0}],
    }
    cfg = _cfg([moment], **{"points.2.responses": ["moment_z"]})
    plan = _derivative_functionals(cfg, "compute_totals", cfg.point_ids)
    assert plan["pt2"] == ("C_D", "C_L", "C_MZ")
    assert "C_MZ" in cfg.aero_functionals
    cfg = _cfg([BRACKET, LOADING])
    record = cfg.objective_formulation["linear_constraints"]
    assert [r["name"] for r in record] == ["bracket_low", "loading"]
    bracket = record[0]
    assert bracket["path"] == "linear_bracket_low.value"
    assert [(t["point"], t["response"], t["output"], t["coeff"]) for t in bracket["terms"]] == [
        ("pt0", "drag", "C_D", 1.0),
        ("pt1", "drag", "C_D", -0.71 / 0.68),
    ]
    assert {k: bracket[k] for k in ("offset", "lower", "scaler")} == {"offset": 0.0, "lower": 0.0, "scaler": 10.0}
    assert "upper" not in bracket and "equals" not in bracket
    assert bracket["rendered"].startswith("value = 1.0*drag[pt0] + (-")
    assert {k: record[1][k] for k in ("lower", "upper")} == {"lower": 0.45, "upper": 0.8}
    cfg = load_config(MP4, check_files=False)
    assert cfg.constraints.linear == ()
    assert cfg.objective_formulation["linear_constraints"] == []


def test_invalid_linear_constraints_stop_at_load():
    """Invalid linear constraints stop at load."""
    for linear, overrides, match in BAD_LINEAR:
        with pytest.raises(ConfigError, match=match):
            _cfg(linear, **overrides)
    for entry, match in MALFORMED_LINEAR:
        with pytest.raises(ConfigError, match=match):
            _cfg([entry])
