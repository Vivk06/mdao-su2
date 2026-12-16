import types

import numpy as np
import pytest
from support import PROJECTION_COEFFICIENTS, RAE_SP

from mdao_su2.config.extension_api import load_extensions
from mdao_su2.config.toml_processor import load_config
from mdao_su2.solver.builder import SU2Builder
from mdao_su2.solver.response_catalog import lookup
from mdao_su2.solver.response_comp import MultiMarkerSU2AeroComp, ResponseSU2AeroComp, ResponseSU2Builder
from mdao_su2.workflows.model.problem import TopOpt


def test_one_requested_response_seed_runs_one_adjoint(tmp_path):
    comp = ResponseSU2AeroComp(
        primal_cfg="primal.cfg", adjoint_cfg="adjoint.cfg", wall_markers=["WALL"], responses=[lookup("efficiency")]
    )
    solution = tmp_path / "solution.dat"
    solution.write_text("stub")
    comp._solution_file = str(solution)
    comp._cl, comp._cd = (0.5, 0.02)
    comp._response_records = (lookup("efficiency"),)
    calls = []

    def adjoint(record, inputs):
        calls.append(record.su2_objective)
        return (np.ones(4), 3.0)

    comp._run_response_adjoint = adjoint
    d_inputs = {"x_aero": np.zeros(4), "alpha": np.zeros(1)}
    comp.compute_jacvec_product({}, d_inputs, {"C_EFF": np.ones(1)}, "rev")
    assert calls == ["EFFICIENCY"]
    assert np.array_equal(d_inputs["x_aero"], np.ones(4))
    assert d_inputs["alpha"][0] == 3.0


def test_builder_routes_only_extra_responses_to_response_path():
    path = RAE_SP
    cfg = load_config(path)
    point = cfg.points[0]
    assert type(TopOpt._solver_builder(cfg, "p.cfg", "a.cfg", point)) is SU2Builder
    cfg = load_config(path, {"points.0.responses": ["efficiency"]})
    from mdao_su2.solver.response_comp import ResponseSU2Builder

    assert isinstance(TopOpt._solver_builder(cfg, "p.cfg", "a.cfg", cfg.points[0]), ResponseSU2Builder)


def test_response_builder_lifts_2d_surface_points_to_pygeo_xyz():
    builder = ResponseSU2Builder("p.cfg", "a.cfg", ["WALL"], [lookup("efficiency")])
    builder.comm = types.SimpleNamespace(rank=0)
    builder.n_nodes = 2
    builder.ndim = 2
    builder.x_ref = np.array([0.0, 1.0, 2.0, 3.0])
    assert np.array_equal(builder.get_surface_points(), np.array([0.0, 1.0, 0.0, 2.0, 3.0, 0.0]))
    builder.comm.rank = 1
    assert builder.get_surface_points().size == 0


def test_legacy_triple_matches_multi_marker_stub(monkeypatch, tmp_path):

    class Driver:
        def __init__(self, *args):
            pass

        def SetFarFieldAoA(self, alpha):
            self.alpha = alpha

        def StartSolver(self):
            pass

        def GetOutputValue(self, name):
            return {"LIFT": 0.5, "DRAG": 0.02, "MOMENT_Z": 0.01, "EFFICIENCY": 25.0, "RMS_DENSITY": -10.0}[name]

        def Finalize(self):
            pass

    monkeypatch.setitem(__import__("sys").modules, "pysu2", types.SimpleNamespace(CSinglezoneDriver=Driver))

    def cfg_copy(*args, **kwargs):
        path = tmp_path / f"cfg-{len(list(tmp_path.iterdir()))}.cfg"
        path.write_text("stub")
        return str(path)

    monkeypatch.setattr("mdao_su2.solver.response_comp.rewrite_cfg", cfg_copy)
    monkeypatch.setattr("mdao_su2.solver.aero_comp._rewrite_cfg", cfg_copy)
    baseline = MultiMarkerSU2AeroComp(primal_cfg="p.cfg", adjoint_cfg="a.cfg", wall_markers=["WALL"], restart=False)
    candidate = ResponseSU2AeroComp(
        primal_cfg="p.cfg", adjoint_cfg="a.cfg", wall_markers=["WALL"], restart=False, responses=[lookup("efficiency")]
    )
    solution = tmp_path / "solution.dat"
    solution.write_text("stub")
    # Distinct sensitivities per objective, so a swapped objective cannot pass.
    adjoints = {
        "DRAG": (np.array([1.0, 2.0, 3.0, 4.0]), 0.25),
        "LIFT": (np.array([10.0, 20.0, 30.0, 40.0]), 0.5),
        "MOMENT_Z": (np.array([100.0, 200.0, 300.0, 400.0]), 0.75),
    }
    for comp in (baseline, candidate):
        comp._solution_file = str(solution)
        comp._cl, comp._cd = (0.5, 0.02)
        comp._apply_surface = lambda driver, surface: []
        comp._primal_failure = lambda driver, cl, cd: None
        comp._sync_solution = lambda: None
        comp._run_adjoint = lambda objective, inputs: adjoints[objective]
    candidate._response_records = (lookup("efficiency"),)
    baseline_outputs = {key: np.zeros(1) for key in ("C_L", "C_D", "C_M")}
    candidate_outputs = {key: np.zeros(1) for key in ("C_L", "C_D", "C_M", "C_EFF")}
    inputs = {"x_aero": np.zeros(4), "alpha": np.array([2.7])}
    baseline.compute(inputs, baseline_outputs)
    candidate.compute(inputs, candidate_outputs)
    for key in ("C_L", "C_D", "C_M"):
        assert np.array_equal(candidate_outputs[key], baseline_outputs[key])
    base_dinputs = {"x_aero": np.zeros(4), "alpha": np.zeros(1)}
    response_dinputs = {"x_aero": np.zeros(4), "alpha": np.zeros(1)}
    seeds = {name: np.array([1.0]) for name in ("C_L", "C_D", "C_M")}
    baseline.compute_jacvec_product(inputs, base_dinputs, seeds, "rev")
    candidate.compute_jacvec_product(inputs, response_dinputs, seeds, "rev")
    assert np.array_equal(response_dinputs["x_aero"], base_dinputs["x_aero"])
    assert np.array_equal(response_dinputs["alpha"], base_dinputs["alpha"])


def test_efficiency_adjoint_applies_the_quotient_rule_to_sens_aoa(monkeypatch, tmp_path):
    """dE/dalpha = SENS_AOA - (1 + E**2) * pi/180, not the drag rule."""
    import math

    class Driver:
        def SetFarFieldAoA(self, alpha):
            pass

        def StartSolver(self):
            pass

        def GetOutputValue(self, name):
            return {"SENS_AOA": 21.0, "RMS_ADJ_DENSITY": -10.0}[name]

        def Finalize(self):
            pass

    monkeypatch.setitem(
        __import__("sys").modules, "pysu2ad", types.SimpleNamespace(CDiscAdjSinglezoneDriver=lambda *args: Driver())
    )
    adjoint_cfg = tmp_path / "adjoint.cfg"
    adjoint_cfg.write_text("CONV_RESIDUAL_MINVAL= -9\n")
    rewritten = tmp_path / "rewritten.cfg"

    def rewrite(*args):
        rewritten.write_text("stub")
        return str(rewritten)

    monkeypatch.setattr("mdao_su2.solver.response_comp.rewrite_cfg", rewrite)
    monkeypatch.setattr("mdao_su2.solver.wall_seam.reduce", lambda comm, local: local)
    comp = ResponseSU2AeroComp(
        primal_cfg="p.cfg", adjoint_cfg=str(adjoint_cfg), wall_markers=["WALL"], responses=[lookup("efficiency")]
    )
    comp._cl, comp._cd = PROJECTION_COEFFICIENTS
    comp._apply_surface = lambda driver, surface: []
    comp._read_sensitivities = lambda driver, markers: np.zeros(4)
    _, djdalpha = comp._run_response_adjoint(lookup("efficiency"), {"x_aero": np.zeros(4), "alpha": np.array([10.0])})
    assert djdalpha == pytest.approx(
        21.0 - (1.0 + (PROJECTION_COEFFICIENTS[0] / PROJECTION_COEFFICIENTS[1]) ** 2) * math.pi / 180.0, rel=1e-12
    )


class _WallDriver:
    """Three-node wall with known nodal loads; records seeds and the runtime cfg."""

    LOADS = [(1.0, 2.0), (-3.0, 4.0), (0.5, -1.5)]

    def __init__(self, cfg_text="", force_x=None):
        self.cfg_text, self.seeds = cfg_text, {}
        k = 8.0 * 0.01
        self.out = {
            "REFERENCE_FORCE": 0.01,
            "SENS_AOA": 21.0,
            "RMS_ADJ_DENSITY": -10.0,
            "FORCE_X": sum(f[0] for f in self.LOADS) / k if force_x is None else force_x,
            "FORCE_Y": sum(f[1] for f in self.LOADS) / k,
        }

    def GetForceRef(self):
        return 8.0

    def GetOutputValue(self, name):
        return self.out[name]

    def GetMarkerNode(self, marker, iv):
        return iv

    def GetNodeDomain(self, i):
        return True

    def GetNodeGlobalIndex(self, i):
        return i

    def GetMarkerFlowLoad(self, marker, iv):
        return self.LOADS[iv]

    def SetMarkerCustomFlowLoadAdjoint(self, marker, iv, seed):
        self.seeds[iv] = tuple(seed)

    def SetFarFieldAoA(self, alpha):
        pass

    def StartSolver(self):
        pass

    def Finalize(self):
        pass


SCALE = 2.5


def _wall_force_comp(monkeypatch, adjoint_cfg="adjoint.cfg"):
    import wall_force_extension

    wall_force_extension.install(monkeypatch)
    registry = load_extensions(["wall_force"], [])
    registry.set_settings("wall_force", wall_force_extension.WallForceSettings(marker="WALL", scale=SCALE))
    record = registry.record("wall_force")
    comp = ResponseSU2AeroComp(
        primal_cfg="p.cfg",
        adjoint_cfg=str(adjoint_cfg),
        wall_markers=["WALL"],
        responses=[record],
        extensions=registry,
    )
    comp._ndim, comp._gid_pos = 2, {0: 0, 1: 1, 2: 2}
    comp.x_aero0 = np.array([0.5, 0.01, 0.75, 0.02, 1.0, 0.0])
    comp._response_records = (record,)
    comp._apply_surface = lambda driver, surface: [(0, 3)]
    return comp, np.array([0.5, 0.011, 0.75, 0.021, 1.0, 0.002]), record, registry


def _extension_primal(comp, registry, driver, x_aero):
    """The seam's primal path for an extension response: context, then ``spec.evaluate``."""
    spec = registry.response("wall_force")
    ctx = comp._extension_context(driver, [(0, 3)], x_aero, spec, 2.0, "p.cfg")
    return spec.evaluate(ctx)


def test_extension_response_primal_adjoint_and_load_guard(monkeypatch, tmp_path):
    """An extension response: value from nodal loads, load guard, flow-load seeds and the adjoint cfg."""
    monkeypatch.setattr("mdao_su2.solver.wall_seam.reduce", lambda comm, local: local)
    monkeypatch.chdir(tmp_path)
    k = 8.0 * 0.01
    expected = SCALE * sum(load[0] for load in _WallDriver.LOADS) / k

    comp, x_aero, record, registry = _wall_force_comp(monkeypatch)
    result = _extension_primal(comp, registry, _WallDriver(), x_aero)
    assert result.failure is None and result.value == pytest.approx(expected, rel=1e-12)
    assert result.state["k"] == pytest.approx(k)
    failure = _extension_primal(comp, registry, _WallDriver(force_x=9.0), x_aero).failure
    assert "FORCE_X" in failure and "9" in failure

    adjoint_cfg = tmp_path / "adjoint.cfg"
    adjoint_cfg.write_text(
        "CONV_RESIDUAL_MINVAL= -9\nOBJECTIVE_FUNCTION= DRAG\n"
        "SOLUTION_ADJ_FILENAME= solution_adj_p1\nRESTART_ADJ_FILENAME= restart_adj_p1\n"
    )
    driver = _WallDriver()
    monkeypatch.setitem(
        __import__("sys").modules,
        "pysu2ad",
        types.SimpleNamespace(
            CDiscAdjSinglezoneDriver=lambda cfg, *args: setattr(driver, "cfg_text", open(cfg).read()) or driver
        ),
    )
    comp, x_aero, record, registry = _wall_force_comp(monkeypatch, adjoint_cfg)
    comp._extension_state = {"WALL_FORCE": {"k": k}}
    comp._read_sensitivities = lambda drv, markers: np.zeros(6)
    djdx, djdalpha = comp._run_response_adjoint(record, {"x_aero": x_aero, "alpha": np.array([2.0])})
    for line in (
        "OBJECTIVE_FUNCTION= FORCE_X",
        "OBJECTIVE_WEIGHT= 0",
        "SOLUTION_ADJ_FILENAME= solution_adj_p1_wforce",
        "RESTART_ADJ_FILENAME= restart_adj_p1_wforce",
    ):
        assert line in driver.cfg_text
    for i in range(3):
        assert driver.seeds[i] == pytest.approx((SCALE / k, 0.0))
    assert djdx == pytest.approx(np.zeros(6))
    assert djdalpha == 21.0
