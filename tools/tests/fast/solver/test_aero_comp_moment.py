"""Unit gates for the configurable SU2 moment functional."""

import sys
import types

import numpy as np
import openmdao.api as om
import pytest
from mpi4py import MPI

from mdao_su2.solver import aero_comp as A


class _Comm:
    rank = 0

    def Barrier(self):
        pass

    def Allreduce(self, send, recv=None, op=None):
        pass


class _PrimalDriver:
    def __init__(self, values):
        self.values = values
        self.requested = []
        self.finalized = False

    def GetMarkerIndices(self):
        return {}

    def SetFarFieldAoA(self, alpha):
        self.alpha = alpha

    def StartSolver(self):
        pass

    def GetOutputValue(self, name):
        self.requested.append(name)
        return self.values[name]

    def Finalize(self):
        self.finalized = True


def _component(tmp_path, moment_key="MOMENT_Z", comp_class=A.SU2AeroComp):
    primal = tmp_path / "primal.cfg"
    adjoint = tmp_path / "adjoint.cfg"
    primal.write_text("AOA= 2.7\n")
    adjoint.write_text("MATH_PROBLEM= DISCRETE_ADJOINT\nOBJECTIVE_FUNCTION= DRAG\n")
    comp = comp_class(primal_cfg=str(primal), adjoint_cfg=str(adjoint), moment_key=moment_key, restart=False)
    comp.comm = _Comm()
    comp.x_aero0 = np.array([0.0, 0.0])
    comp._gid_order = [0]
    comp._gid_pos = {0: 0}
    comp._ndim = 2
    comp._alpha0 = 2.7
    comp._conv_minval = None
    comp._conv_field = "RMS_DENSITY"
    comp._fixed_cl_mode = False
    comp._target_cl = None
    comp._solution_file = str(tmp_path / "solution_flow.dat")
    comp._restart_file = str(tmp_path / "restart_flow.dat")
    comp._cl = 0.79
    comp._cd = 0.021
    return comp


def test_moment_output_and_adjoint_seed_follow_the_selected_axis(monkeypatch, tmp_path):
    """Moment output and adjoint seed follow the selected axis."""
    monkeypatch.setattr(A, "get_reference_surface", lambda *args: (np.array([0.0, 0.0]), [0], 2))
    cfg = tmp_path / "primal.cfg"
    cfg.write_text("AOA= 2.7\n")
    prob = om.Problem(comm=MPI.COMM_SELF)
    comp = prob.model.add_subsystem("aero", A.SU2AeroComp(primal_cfg=str(cfg), adjoint_cfg=str(cfg)))
    prob.setup()
    assert "C_M" in comp._var_rel_names["output"]
    assert "mphys_result" in comp._var_rel2meta["C_M"]["tags"]
    monkeypatch.undo()
    comp = _component(tmp_path, moment_key="MOMENT_Y")
    driver = _PrimalDriver({"LIFT": 0.79, "DRAG": 0.021, "MOMENT_Y": -0.08, "MOMENT_Z": 99.0})
    module = types.ModuleType("pysu2")
    module.CSinglezoneDriver = lambda *args: driver
    monkeypatch.setitem(sys.modules, "pysu2", module)
    monkeypatch.setattr(comp, "_sync_solution", lambda: None)
    outputs = {"C_L": np.zeros(1), "C_D": np.zeros(1), "C_M": np.zeros(1)}
    comp.compute({"x_aero": comp.x_aero0, "alpha": np.array([2.7])}, outputs)
    assert outputs["C_M"] == pytest.approx(-0.08)
    assert "MOMENT_Y" in driver.requested
    assert "MOMENT_Z" not in driver.requested
    monkeypatch.undo()
    comp = _component(tmp_path)
    open(comp._solution_file, "w").close()
    calls = []
    monkeypatch.setattr(
        comp, "_run_adjoint", lambda objective, inputs: (calls.append(objective) or np.array([1.0, 2.0]), 0.3)
    )
    d_inputs = {"x_aero": np.zeros(2), "alpha": np.zeros(1)}
    comp.compute_jacvec_product({}, d_inputs, {"C_M": np.array([2.0])}, "rev")
    assert calls == ["MOMENT_Z"]
    assert np.allclose(d_inputs["x_aero"], [2.0, 4.0])
    assert d_inputs["alpha"] == pytest.approx([0.6])
    calls = []
    monkeypatch.setattr(comp, "_run_adjoint", lambda objective, inputs: calls.append(objective))
    comp.compute_jacvec_product({}, {"alpha": np.zeros(1)}, {"C_M": np.zeros(1)}, "rev")
    assert calls == []
    monkeypatch.undo()
    comp = _component(tmp_path)
    driver = _PrimalDriver({"LIFT": 0.79, "DRAG": 0.021, "MOMENT_Z": float("nan")})
    module = types.ModuleType("pysu2")
    module.CSinglezoneDriver = lambda *args: driver
    monkeypatch.setitem(sys.modules, "pysu2", module)
    with pytest.raises(om.AnalysisError, match="C_M"):
        comp.compute(
            {"x_aero": comp.x_aero0, "alpha": np.array([2.7])},
            {"C_L": np.zeros(1), "C_D": np.zeros(1), "C_M": np.zeros(1)},
        )
    monkeypatch.undo()
    from mdao_su2.solver.response_comp import MultiMarkerSU2AeroComp

    class _AdjointDriver(_PrimalDriver):
        def GetOutputValue(self, name):
            return {"SENS_AOA": 0.123, "RMS_ADJ_DENSITY": -10.0}[name]

    for multimarker in (False, True):
        if multimarker:
            comp = _component(tmp_path, "MOMENT_Y", MultiMarkerSU2AeroComp)
            monkeypatch.setattr(comp, "_apply_surface", lambda *args: [])
        else:
            comp = _component(tmp_path)
        driver = _AdjointDriver({})
        module = types.ModuleType("pysu2ad")
        module.CDiscAdjSinglezoneDriver = lambda *args, driver=driver: driver
        monkeypatch.setitem(sys.modules, "pysu2ad", module)
        djdx, djdalpha = comp._run_adjoint(
            comp.options["moment_key"], {"x_aero": comp.x_aero0, "alpha": np.array([2.7])}
        )
        assert np.allclose(djdx, 0.0), multimarker
        assert djdalpha == pytest.approx(0.123), multimarker
    monkeypatch.undo()
