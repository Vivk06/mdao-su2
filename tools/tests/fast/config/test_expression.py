"""Objective expression compiler: values, partials, rejections."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from support import COMPOSITE_EXPRESSION, COMPOSITE_PARAMS

from mdao_su2.config.formulation_compiler import ExpressionError, compile_expression
from mdao_su2.solver.response_catalog import lookup

os.environ.setdefault("OPENMDAO_REPORTS", "0")
COMPOSITE = COMPOSITE_EXPRESSION


def points(*weights, responses=()):
    return [SimpleNamespace(id=f"p{i}", weight=w, responses=tuple(responses)) for i, w in enumerate(weights)]


def pre_p3_weighted_drag(pts):
    """The objective string the hand-written driver built, transcribed here as the reference."""
    terms = [f"cd{i}" if p.weight == 1.0 else f"{float(p.weight)}*cd{i}" for i, p in enumerate(pts) if p.weight > 0.0]
    total = float(sum((p.weight for p in pts if p.weight > 0.0)))
    return f"obj = ({' + '.join(terms)}) / {total}"


def pre_p3_composite(pts, o):
    terms = []
    for i, p in enumerate(pts):
        if p.weight == 0.0:
            continue
        body = f"({o['omega_d']}*(maximum(cd{i} - {o['cd_target']}, 0.0)/{o['cd_target']})**2 + {o['omega_l']}*(1 - cl{i}/{o['cl_target']})**2)"
        terms.append(body if p.weight == 1.0 else f"{float(p.weight)}*{body}")
    total = float(sum((p.weight for p in pts if p.weight > 0.0)))
    return f"obj = ({' + '.join(terms)}) / {total}"


def evaluate(src, env):
    scope = dict(env, maximum=np.maximum, minimum=np.minimum)
    exec(src, {}, scope)
    return scope["obj"]


def compiled_env(compiled, cds, cls):
    env = {}
    for name in compiled.inputs:
        output, i = name.rsplit("_", 1)
        env[name] = (cds if output == "C_D" else cls)[int(i)]
    return env


def legacy_env(cds, cls):
    env = {f"cd{i}": v for i, v in enumerate(cds)}
    env.update({f"cl{i}": v for i, v in enumerate(cls)})
    return env


WEIGHT_SETS = [(1.0, 1.0, 2.0, 3.0), (0.25, 0.0, 1.5)]


def test_compiled_weighting_and_objective_partials():
    # wsum drag equals the pre p3 weighted drag
    rng = np.random.default_rng(0)
    for weights in WEIGHT_SETS:
        pts = points(*weights)
        c = compile_expression("wsum(drag)", {}, lookup, pts)
        for _ in range(50):
            cds = rng.uniform(0.005, 0.05, len(pts))
            new = evaluate(c.execcomp_src, compiled_env(c, cds, None))
            old = evaluate(pre_p3_weighted_drag(pts), legacy_env(cds, []))
            assert new == old, weights
            assert abs(new - old) <= 1e-15 * abs(old), weights

    # quadratic composite equals the pre p3 form on both sides of the target
    rng = np.random.default_rng(1)
    for weights in WEIGHT_SETS:
        pts = points(*weights)
        c = compile_expression(COMPOSITE, COMPOSITE_PARAMS, lookup, pts)
        for lo, hi in ((0.005, 0.012), (0.014, 0.05)):
            for _ in range(25):
                cds = rng.uniform(lo, hi, len(pts))
                cls = rng.uniform(0.5, 0.9, len(pts))
                new = evaluate(c.execcomp_src, compiled_env(c, cds, cls))
                old = evaluate(pre_p3_composite(pts, COMPOSITE_PARAMS), legacy_env(cds, cls))
                assert abs(new - old) <= 1e-15 * max(abs(old), 1e-300), weights

    # partials match analytic derivatives by complex step
    import openmdao.api as om

    pts = points(1.0, 2.0, 0.5)
    c = compile_expression(COMPOSITE, COMPOSITE_PARAMS, lookup, pts)
    rng = np.random.default_rng(2)
    for side, (lo, hi) in (("below", (0.005, 0.012)), ("above", (0.014, 0.05))):
        cds = rng.uniform(lo, hi, 3)
        cls = rng.uniform(0.5, 0.9, 3)
        prob = om.Problem()
        prob.model.add_subsystem(
            "obj_comb", om.ExecComp(c.execcomp_src, **{n: {"val": 0.0} for n in c.inputs}), promotes=["*"]
        )
        prob.setup(force_alloc_complex=True)
        for name, value in compiled_env(c, cds, cls).items():
            prob.set_val(name, value)
        prob.run_model()
        expected = _analytic_partials(pts, cds, cls, COMPOSITE_PARAMS)
        totals = prob.compute_totals(of=["obj"], wrt=list(expected))
        for name, value in expected.items():
            got = totals["obj", name][0, 0]
            assert abs(got - value) <= 1e-10 * max(abs(value), 1.0), (side, name)


def test_response_connections_and_weight_selection():
    # a zero weight point is absent from wsum and no weighted point is an error
    with pytest.raises(ExpressionError, match="weight > 0"):
        compile_expression("wsum(drag)", {}, lookup, points(0.0))
    c = compile_expression("wsum(drag)", {}, lookup, points(1.0, 0.0, 2.0))
    assert c.inputs == ("C_D_0", "C_D_2")
    assert set(c.base_functionals) == {"p0", "p2"}
    assert c.execcomp_src == "obj = (C_D_0 + 2.0*C_D_2) / 3.0"

    # connections and rendered name points
    c = compile_expression(COMPOSITE, COMPOSITE_PARAMS, lookup, points(0.7, 0.3), prefix="scenarios.")
    assert ("scenarios.p1.C_L", "obj_comb.C_L_1") in c.connections
    assert c.base_functionals == {"p0": ("C_D", "C_L"), "p1": ("C_D", "C_L")}
    assert "drag[p0]" in c.rendered and "C_D_0" not in c.rendered
    assert c.responses == ("drag", "lift")

    # a catalog response must be requested by every weighted point
    with pytest.raises(ExpressionError, match="efficiency"):
        compile_expression("wsum(-efficiency)", {}, lookup, points(1.0))
    c = compile_expression("wsum(-efficiency)", {}, lookup, points(1.0, responses=("efficiency",)))
    assert c.base_functionals == {"p0": ("C_EFF",)}
    pts = points(1.0, responses=("efficiency", "not_a_response"))
    c = compile_expression("wsum(-efficiency)", {}, lookup, pts)
    assert c.sources == {"C_EFF_0": ("p0", "C_EFF")}

    # a negative parameter keeps its sign under a power
    c = compile_expression("k**2 * wsum(drag)", {"k": -0.5}, lookup, points(1.0))
    assert c.evaluate({"C_D_0": 0.02}) == pytest.approx(0.25 * 0.02)


def _analytic_partials(pts, cds, cls, o):
    total = sum((p.weight for p in pts if p.weight > 0))
    out = {}
    for i, p in enumerate(pts):
        if p.weight == 0:
            continue
        w = p.weight / total
        excess = max(cds[i] - o["cd_target"], 0.0)
        out[f"C_D_{i}"] = w * 2 * o["omega_d"] * excess / o["cd_target"] ** 2
        out[f"C_L_{i}"] = -w * 2 * o["omega_l"] * (1 - cls[i] / o["cl_target"]) / o["cl_target"]
    return out


REJECTED = [
    ("maximum(wsum(drag), 0)", 0, "base of an integer power"),
    ("wsum(maximum(drag - 0.01, 0.0))", 5, "base of an integer power"),
    ("wsum(maximum(drag - 0.01, 0.0)**1.5)", 32, "fractional exponent"),
    ("wsum(maximum(drag, 0.01)**2)", 5, "literal 0"),
    ("wsum((maximum(drag, 0.0) + lift)**2)", 6, "base of an integer power"),
    ("wsum(lift/drag)", 10, "divisor"),
    ("drag.p0", 0, "point-qualified"),
    ("wsum(drg)", 5, "unknown name"),
    ("drag + wsum(lift)", 0, "outside wsum"),
    ("wsum(wsum(drag))", 5, "may not nest"),
    ("wsum(drag) if 1 else 0", 0, "conditional"),
    ("wsum(drag) > 0", 0, "comparisons"),
    ("wsum(drag, weights=1)", 19, "keyword"),
    ("wsum(drag)/0", 11, "division by zero"),
    ("wsum(drag**drag)", 11, "integer literal"),
]


def test_expression_validation_and_rendering():
    # each rejected construct names its column
    for text, col, match in REJECTED:
        with pytest.raises(ExpressionError, match=match) as exc:
            compile_expression(text, {}, lookup, points(1.0))
        assert exc.value.col == col, text

    # c1 forms scaled by constants are accepted and 2 times wsum keeps its parentheses
    for text in ("wsum((2*maximum(drag - 0.01, 0))**2)", "wsum(-(minimum(0.0, lift - 0.5)/k)**2)", "3*wsum(drag)**2"):
        compile_expression(text, {"k": 0.5}, lookup, points(1.0))
    c = compile_expression("2*wsum(drag)", {}, lookup, points(1.0, 3.0))
    assert c.execcomp_src == "obj = 2 * ((C_D_0 + 3.0*C_D_1) / 4.0)"

    # parameter names may not shadow responses or functions
    with pytest.raises(ExpressionError, match="shadows the response"):
        compile_expression("wsum(drag)", {"lift": 1.0}, lookup, points(1.0))
    with pytest.raises(ExpressionError, match="shadows the function"):
        compile_expression("wsum(drag)", {"maximum": 1.0}, lookup, points(1.0))
    with pytest.raises(ExpressionError, match="shadows the function log"):
        compile_expression("wsum(drag)", {"log": 1.0}, lookup, points(1.0))

    # the grammar around log still rejects
    for text, match in (
        ("wsum(log(drag, 2))", "log takes one argument"),
        ("log(drag)", "outside wsum"),
        ("wsum(log(drag)**0.5)", "fractional exponent"),
        ("wsum(log(lift/drag))", "divisor"),
        ("wsum(sqrt(drag))", "function 'sqrt' is not allowed"),
    ):
        with pytest.raises(ExpressionError, match=match):
            compile_expression(text, {}, lookup, points(1.0))


class TestLog:
    """``log``: the range-factor proxy wsum(log(drag))."""

    def test_log_domain_values_and_component_errors(self):
        # wsum log drag compiles and renders per point
        c = compile_expression("wsum(log(drag))", {}, lookup, points(1.0, 3.0))
        assert c.execcomp_src == "obj = (log(C_D_0) + 3.0*log(C_D_1)) / 4.0"
        assert c.rendered == "obj = (log(drag[p0]) + 3.0*log(drag[p1])) / 4.0"
        assert c.domain == (("C_D_0", "drag[p0]"), ("C_D_1", "drag[p1]"))
        c = compile_expression("wsum(log(drag))", {}, lookup, points(1.0, 0.0))
        assert c.inputs == ("C_D_0",)

        # value and partials are the weighted relative drag change
        weights, cds = ((0.135, 0.607, 1.0), (0.0097, 0.0121, 0.0207))
        c = compile_expression("wsum(log(drag))", {}, lookup, points(*weights))
        values = {f"C_D_{i}": cd for i, cd in enumerate(cds)}
        total = sum(weights)
        assert c.evaluate(values) == pytest.approx(
            sum((w * np.log(cd) for w, cd in zip(weights, cds))) / total, rel=1e-14
        )
        partials = c.partials(values)
        for i, (w, cd) in enumerate(zip(weights, cds)):
            assert partials[f"C_D_{i}"] == pytest.approx(w / cd / total, rel=1e-12)

        # a non positive argument fails the evaluation and names it
        c = compile_expression("wsum(log(drag))", {}, lookup, points(1.0, 1.0))
        for cd in (0.0, -0.0001, float("nan")):
            with pytest.raises(ValueError, match="log argument drag\\[p1\\] = .* is not positive"):
                c.evaluate({"C_D_0": 0.01, "C_D_1": cd})

        # the objective component raises an analysis error
        import openmdao.api as om

        from mdao_su2.workflows.model.problem import ObjectiveComp

        c = compile_expression("wsum(log(drag))", {}, lookup, points(1.0, 1.0))
        prob = om.Problem()
        prob.model.add_subsystem("obj_comb", ObjectiveComp(c))
        prob.setup(force_alloc_complex=True)
        prob.set_val("obj_comb.C_D_0", 0.01)
        prob.set_val("obj_comb.C_D_1", 0.02)
        prob.run_model()
        totals = prob.compute_totals(of=["obj_comb.obj"], wrt=["obj_comb.C_D_0", "obj_comb.C_D_1"])
        assert totals["obj_comb.obj", "obj_comb.C_D_0"][0, 0] == pytest.approx(50.0, rel=1e-12)
        assert totals["obj_comb.obj", "obj_comb.C_D_1"][0, 0] == pytest.approx(25.0, rel=1e-12)
        prob.set_val("obj_comb.C_D_1", -0.001)
        with pytest.raises(om.AnalysisError, match="log argument drag\\[p1\\]"):
            prob.run_model()

        # log of the weighted mean is allowed
        c = compile_expression("log(wsum(drag))", {}, lookup, points(1.0, 1.0))
        assert c.evaluate({"C_D_0": 0.01, "C_D_1": 0.03}) == pytest.approx(np.log(0.02))
