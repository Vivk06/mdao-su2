"""Real OpenMDAO FD must not leave the next adjoint using a perturbed restart."""

import contextlib
import json
import os
from types import SimpleNamespace

os.environ.setdefault("OPENMDAO_REPORTS", "0")
import numpy as np
import openmdao.api as om
import pytest
from support import run_rows

from mdao_su2.config.execution_settings import VerificationConfig
from mdao_su2.config.extension_api import ExtensionRegistry
from mdao_su2.workflows.verification.check_totals import check_totals


class _DiskPrimalComp(om.ExplicitComponent):
    """Polynomial primal; reverse derivatives consume its on-disk state."""

    def initialize(self):
        self.options.declare("path")

    def setup(self):
        self.add_input("shape", val=np.array([0.2, -0.1]))
        self.add_input("alpha", val=0.1)
        for name in ("C_D", "C_L", "C_M"):
            self.add_output(name)
        self.adjoint_states = []

    def compute(self, inputs, outputs):
        shape = inputs["shape"].tolist()
        alpha = float(inputs["alpha"][0])
        self.options["path"].write_text(json.dumps([*shape, alpha]))
        self.cached_state = np.array([*shape, alpha])
        value = 0.02 + alpha * (1 + shape[0] + 2 * shape[1]) + alpha**2
        for factor, name in enumerate(("C_D", "C_L", "C_M"), 1):
            outputs[name] = factor * value

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode):
        assert mode == "rev"
        state = np.array(json.loads(self.options["path"].read_text()))
        self.adjoint_states.append((state, self.cached_state.copy()))
        s0, s1, alpha = state
        for factor, name in enumerate(("C_D", "C_L", "C_M"), 1):
            if name not in d_outputs:
                continue
            seed = factor * d_outputs[name][0]
            if "shape" in d_inputs:
                d_inputs["shape"] += seed * alpha * np.array([1.0, 2.0])
            if "alpha" in d_inputs:
                d_inputs["alpha"] += seed * (1 + s0 + 2 * s1 + 2 * alpha)


@contextlib.contextmanager
def _disk_problem_in(tmp_path):
    """A fresh problem around ``_DiskPrimalComp``, run from ``tmp_path``."""
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path)
        prob = om.Problem(reports=False)
        prob.model._scenario_prefix = ""
        prob.model.driver_responses = [("obj_comb.obj", "objective", {}), ("sp0.C_L", "lift", {})]
        dvs = om.IndepVarComp()
        dvs.add_output("shape", val=np.array([0.2, -0.1]))
        dvs.add_output("alpha_0", val=0.1)
        prob.model.add_subsystem("dvs", dvs, promotes_outputs=["*"])
        aero = prob.model.add_subsystem("sp0", _DiskPrimalComp(path=tmp_path / "solution.json"))
        prob.model.connect("shape", "sp0.shape")
        prob.model.connect("alpha_0", "sp0.alpha")
        prob.model.add_subsystem("obj_comb", om.ExecComp("obj = cd"))
        prob.model.connect("sp0.C_D", "obj_comb.cd")
        prob.model.add_design_var("shape")
        prob.model.add_design_var("alpha_0")
        prob.model.add_objective("obj_comb.obj")
        prob.setup(mode="rev")
        try:
            yield (prob, aero)
        finally:
            prob.cleanup()


@pytest.fixture
def disk_problem(tmp_path):
    with _disk_problem_in(tmp_path) as pair:
        yield pair


def test_openmdao_restores_vectors_but_not_external_primal(disk_problem):
    prob, aero = disk_problem
    prob.run_model()
    baseline = prob.get_val("sp0.C_M").copy()
    prob.check_totals(of=["sp0.C_M"], wrt=["shape"], step=0.01, form="central", out_stream=None)
    np.testing.assert_allclose(prob.get_val("shape"), [0.2, -0.1])
    np.testing.assert_allclose(prob.get_val("sp0.C_M"), baseline)
    np.testing.assert_allclose(json.loads(aero.options["path"].read_text()), [0.2, -0.11, 0.1])
    np.testing.assert_allclose(aero.cached_state, [0.2, -0.11, 0.1])
    data = prob.check_totals(of=["sp0.C_M"], wrt=["alpha_0"], step=0.001, form="central", out_stream=None)
    row = data["sp0.C_M", "alpha_0"]
    np.testing.assert_allclose(row["J_rev"], [[3.54]], atol=1e-12)
    np.testing.assert_allclose(row["J_fd"], [[3.6]], atol=1e-12)


def _check_refresh(tmp_path, rank0):
    with _disk_problem_in(tmp_path) as (prob, aero):
        cfg = SimpleNamespace(
            registry=ExtensionRegistry(),
            verification=VerificationConfig(
                shape_step=0.01,
                alpha_step=0.001,
                shape_outputs=("C_M",),
                alpha_outputs=("C_M",),
                alpha_band=0.0001,
                shape_band=0.05,
            ),
            points=[SimpleNamespace(id="sp0")],
            n_points=1,
            geometry=SimpleNamespace(parameterization="ffd", ffd="toy"),
            geometry_dvs=("shape",),
        )
        result = check_totals(prob, cfg, rank0=rank0, rundir=SimpleNamespace(root=str(tmp_path)))
        assert aero.adjoint_states
        for disk_state, cache_state in aero.adjoint_states:
            np.testing.assert_allclose(disk_state, [0.2, -0.1, 0.1], atol=1e-14)
            np.testing.assert_allclose(cache_state, [0.2, -0.1, 0.1], atol=1e-14)
        if rank0:
            assert result["judged"] and result["pass"] and (not result["failures"])
            assert len(result["rows"]) == 9
            factors = {"obj_comb.obj": 1, "sp0.C_L": 2, "sp0.C_M": 3}
            for row in result["rows"]:
                derivative = 1.2 if row["kind"] == "alpha" else [0.1, 0.2][row["index"]]
                expected = factors[row["of"]] * derivative
                assert row["analytic"] == pytest.approx(expected, abs=1e-12)
                assert row["fd"] == pytest.approx(expected, abs=1e-12)


def test_task_refreshes_disk_and_cache_before_alpha(tmp_path):
    run_rows([("non-root", {"rank0": False}), ("root", {"rank0": True})], _check_refresh, tmp_path)


def _check_nonfinite(tmp_path, field, value):
    """Exercise the gate's record and its hard gate against the same bad row."""
    analytic = value if field == "analytic" else 1.0
    fd = value if field == "fd" else 1.0
    band = value if field == "band" else 0.0001

    class _Problem:
        model = SimpleNamespace(_scenario_prefix="", driver_responses=[("obj_comb.obj", "objective", {})])

        def run_model(self):
            pass

        def check_totals(self, **kwargs):
            wrt = kwargs["wrt"][0]
            return {("obj_comb.obj", wrt): {"J_rev": np.array([[analytic]]), "J_fd": np.array([[fd]])}}

    cfg = SimpleNamespace(
        registry=ExtensionRegistry(),
        verification=VerificationConfig(alpha_band=band, shape_band=band),
        points=[SimpleNamespace(id="sp0")],
        n_points=1,
        geometry=SimpleNamespace(parameterization="ffd", ffd="toy"),
        geometry_dvs=("shape",),
    )
    with np.errstate(invalid="ignore"), pytest.raises(AssertionError, match="check_totals failed") as raised:
        check_totals(_Problem(), cfg, rank0=True, rundir=SimpleNamespace(root=str(tmp_path)))
    # The task writes this record before the failure propagates (tasks.execute).
    result = json.loads(json.dumps(raised.value.result))
    assert not result["pass"]
    assert len(result["failures"]) == 2
    assert len(result["rows"]) == 2
    assert all((not row["pass"] for row in result["rows"]))


def test_nonfinite_rows_fail_gate_and_serialized_verdict(tmp_path):
    rows = [
        (f"{field}-{label}", {"field": field, "value": value})
        for field in ("analytic", "fd", "band")
        for label, value in (("nan", float("nan")), ("inf", float("inf")))
    ]
    run_rows(rows, _check_nonfinite, tmp_path)
