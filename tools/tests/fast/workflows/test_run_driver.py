"""Task results, solve counts, progress records and the gate exit code."""

import dataclasses
import json
import os
import types

os.environ.setdefault("OPENMDAO_REPORTS", "0")
import numpy as np
import openmdao.api as om
import pytest
from support import FakeComm, FakeRunDir, make_cfg

from mdao_su2.workflows.tasks import run_driver as D
from mdao_su2.workflows.tasks import runner as T


class _CountingAeroComp(om.ExplicitComponent):
    """A fake SU2 point with the frozen component's reverse interface.

    It records each solve as ``primal``, ``fd_primal`` (run while OpenMDAO
    approximates) or ``adjoint``, and writes SU2-style history files.
    """

    def initialize(self):
        self.options.declare("primal_cfg")
        self.options.declare("adjoint_cfg")
        self.options.declare("moment_key", default="MOMENT_Z")
        self.options.declare("solves", recordable=False)
        self.options.declare("drift", default=0.0)

    def setup(self):
        self.add_input("x_aero", val=np.zeros(3))
        self.add_input("alpha", val=1.0)
        for name in ("C_L", "C_D", "C_M"):
            self.add_output(name)

    @staticmethod
    def _history(name, field, last):
        with open(name, "w") as stream:
            stream.write(f'"Inner_Iter",   "{field}"   \n0, -1.0\n{last}, -9.5\n')

    def compute(self, inputs, outputs):
        self.options["solves"].append("fd_primal" if self.under_approx else "primal")
        x, a = (inputs["x_aero"], float(inputs["alpha"][0]))
        outputs["C_L"] = 0.1 * a + x[0]
        outputs["C_D"] = 0.01 + 0.002 * a * a + 0.1 * x[0] ** 2 + x[1] ** 2
        outputs["C_M"] = -0.02 * a + 0.3 * x[1]
        cl, cd, drift = (float(outputs["C_L"][0]), float(outputs["C_D"][0]), self.options["drift"])
        with open("history_sp0.csv", "w") as stream:
            stream.write(
                f'"Inner_Iter",   "rms[Rho]",   "CL",   "CD"   \n0, -1.0, {cl + drift!r}, {cd + drift!r}\n41, -9.5, {cl!r}, {cd!r}\n'
            )

    def _run_adjoint(self, objective, inputs):
        self.options["solves"].append("adjoint")
        self._history("history_adj_sp0.csv", "rms[A_Rho]", 17)
        x, a = (inputs["x_aero"], float(inputs["alpha"][0]))
        if objective == "LIFT":
            return (np.array([1.0, 0.0, 0.0]), 0.1)
        if objective == "DRAG":
            return (np.array([0.2 * x[0], 2.0 * x[1], 0.0]), 0.004 * a)
        return (np.array([0.0, 0.3, 0.0]), -0.02)

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode):
        assert mode == "rev"
        for objective, name in (("DRAG", "C_D"), ("LIFT", "C_L"), ("MOMENT_Z", "C_M")):
            if name not in d_outputs or float(d_outputs[name][0]) == 0.0:
                continue
            seed = float(d_outputs[name][0])
            djdx, djdalpha = self._run_adjoint(objective, inputs)
            if "x_aero" in d_inputs:
                d_inputs["x_aero"] += seed * djdx
            if "alpha" in d_inputs:
                d_inputs["alpha"] += seed * djdalpha


def _contract_problem(tmp_path, solves, with_driver, drift=0.0):
    import openmdao.api as om
    from mphys import MPhysVariables

    from mdao_su2.workflows.model.problem import responses

    SURF = MPhysVariables.Aerodynamics.Surface
    surface = SURF.Geometry.COORDINATES_OUTPUT

    class _GeometryComp(om.ExplicitComponent):
        def setup(self):
            self.add_input("shape", val=np.zeros(3))
            self.add_input("twist", val=np.zeros(1))
            self.add_output(surface, val=np.zeros(3))
            self.add_output("thickness", val=0.12)
            self.declare_partials(surface, "shape", val=np.eye(3))
            self.declare_partials(surface, "twist", val=np.ones((3, 1)))
            self.declare_partials("thickness", "shape", val=np.array([[0.0, 1.0, 0.0]]))

        def compute(self, inputs, outputs):
            outputs[surface] = inputs["shape"] + inputs["twist"][0]
            outputs["thickness"] = 0.12 + inputs["shape"][1]

    primal = tmp_path / "primal_sp0.cfg"
    adjoint = tmp_path / "adjoint_sp0.cfg"
    primal.write_text("CONV_FILENAME= history_sp0\n")
    adjoint.write_text("CONV_FILENAME= history_adj_sp0\n")
    prob = om.Problem(reports=False)
    model = prob.model
    dvs = model.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])
    dvs.add_output("shape", val=np.array([0.01, 0.02, 0.0]))
    dvs.add_output("twist", val=np.zeros(1))
    dvs.add_output("alpha_0", val=1.0)
    model.add_subsystem("geometry", _GeometryComp())
    model.add_subsystem(
        "sp0", _CountingAeroComp(primal_cfg=str(primal), adjoint_cfg=str(adjoint), solves=solves, drift=drift)
    )
    model.add_subsystem("obj_comb", om.ExecComp("obj = C_D"))
    model.add_subsystem("adj_warmstart", om.ExecComp("obj_out = obj_in"))
    model.connect("shape", "geometry.shape")
    model.connect("twist", "geometry.twist")
    model.connect(f"geometry.{surface}", "sp0.x_aero")
    model.connect("alpha_0", "sp0.alpha")
    model.connect("sp0.C_D", "obj_comb.C_D")
    model.connect("obj_comb.obj", "adj_warmstart.obj_in")
    model._scenario_prefix = ""
    model.geometry_name = "geometry"
    model._meta_builder = types.SimpleNamespace(ndim=2, n_nodes=1, x_ref=np.zeros(2))
    cfg = _contract_cfg("run_model")
    model.driver_responses = responses(cfg, "", "geometry", [("thickness", {"lower": 0.1})])
    for name, lower, upper in (("shape", -0.1, 0.1), ("twist", -1.0, 1.0), ("alpha_0", -5.0, 10.0)):
        model.add_design_var(name, lower=lower, upper=upper)
    for path, kind, kwargs in model.driver_responses:
        (model.add_objective if kind == "objective" else model.add_constraint)(path, **kwargs)
    if with_driver:
        prob.driver = om.pyOptSparseDriver(optimizer="SLSQP", print_results=False)
        prob.driver.opt_settings["MAXIT"] = 2
        prob.driver.opt_settings["IPRINT"] = -1
    prob.setup(mode="rev")
    return prob


def _contract_cfg(task):
    from mdao_su2.config.execution_settings import VerificationConfig

    cfg = make_cfg(task=task)
    cfg.points = [types.SimpleNamespace(id="sp0", mach=0.7, alpha="design", target_cl=None)]
    cfg.point_ids = ["sp0"]
    cfg.objective_compiled = types.SimpleNamespace(
        base_functionals={"sp0": ("C_D",)},
        connections=[("sp0.C_D", "obj_comb.C_D")],
        execcomp_src="obj = C_D",
        inputs=("C_D",),
    )
    cfg.geometry_dvs = ("shape", "twist")
    cfg.geometry = types.SimpleNamespace(parameterization="ffd", ffd="toy")
    cfg.objective = types.SimpleNamespace(expression="wsum(drag)", scaler=1.0, effective_scaler=1.0)
    cfg.constraints = types.SimpleNamespace(
        lift=types.SimpleNamespace(
            enabled=True,
            trim_target=0.35,
            scaler=1.0,
            constraint_kwargs={"equals": 0.35},
            points=None,
            applies=lambda pid: True,
        ),
        moment=types.SimpleNamespace(
            enabled=False, points=None, applies=lambda pid: False, resolved_pivot=lambda origin: (0.25, 0.0, 0.0)
        ),
        linear=(),
    )
    cfg.case = types.SimpleNamespace(
        ndim=2, is_multi_marker_wall=False, reference=types.SimpleNamespace(origin_moment=(0.25, 0.0, 0.0))
    )
    cfg.trim = types.SimpleNamespace(enabled=False, alpha_clip=(-5.0, 10.0), max_iter=10, tol=1e-10, dcl_da_init=0.1)
    cfg.verification = VerificationConfig(twist_step=1e-06)
    cfg.output.snapshots = types.SimpleNamespace(mode="off", keep_volume="none")
    return cfg


_CONTRACT = {
    "run_model": ({"primal"}, {"points"}),
    "trim": ({"primal"}, {"points"}),
    "compute_totals": ({"primal", "adjoint"}, {"points", "totals", "cost"}),
    "check_totals": (
        {"primal", "adjoint", "fd_primal"},
        {"points", "rows", "failures", "pass", "judged", "parameterization"},
    ),
    "run_driver": ({"primal", "adjoint"}, {"points", "optimizer"}),
}


_REMOVED = (
    "cost.json",
    "span_load.json",
    "shape_sensitivities.json",
    "results_moment_pivot.json",
    "resolved_points.json",
    "formulation.json",
)


@pytest.fixture
def contract_run(tmp_path, monkeypatch, quiet_console):
    import openmdao.api as om

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(T, "finish", lambda rd, *a, **k: None)
    monkeypatch.setattr(D, "write_snapshot", lambda *a, **k: None)
    monkeypatch.setattr("mdao_su2.records.output.solve_hooks.install_solve_hooks", lambda *a, **k: lambda: None)

    class _Recorder(om.SqliteRecorder):
        def __init__(self, *a, **k):
            super().__init__(str(tmp_path / f"recorder_{id(self)}.sql"))

        def finish(self, **kwargs):
            pass

    monkeypatch.setattr(D, "IterationSnapshotter", _Recorder)
    monkeypatch.setattr(D, "IterationPrinter", _Recorder)
    invocations = 0
    quiet_solver_console = T.SolverConsole

    def run(task, verification=None, console=False, drift=0.0):
        nonlocal invocations
        invocations += 1
        monkeypatch.setattr(T, "SolverConsole", quiet_solver_console)
        if console:
            from mdao_su2.records.output.console import SolverConsole

            monkeypatch.setattr(T, "SolverConsole", SolverConsole)
        solves = []
        rd = FakeRunDir(str(tmp_path / (task if invocations == 1 else f"{task}_{invocations}")))
        run.output_root = rd.root
        cfg = _contract_cfg(task)
        if verification:
            cfg.verification = dataclasses.replace(cfg.verification, **verification)
        monkeypatch.setattr(T, "prepare", lambda cfg, comm=None, argv=None: ([], rd))
        monkeypatch.setattr(
            T,
            "build_problem",
            lambda cfg, pairs, comm=None, rundir=None, with_driver=False: _contract_problem(
                tmp_path, solves, with_driver, drift
            ),
        )
        T.run(cfg, comm=FakeComm())
        return (solves, rd)

    return run


def test_task_results_solve_counts_and_progress_contract(contract_run, capsys):
    """Task results solve counts and progress contract."""
    for task in sorted(_CONTRACT):
        "One results file per task, with the derivative\n    route, the driver's responses, the coefficients and the convergence."
        kinds, keys = _CONTRACT[task]
        solves, rd = contract_run(task)
        assert set(solves) == kinds
        result = json.load(open(os.path.join(rd.root, f"results_{task}.json")))
        assert {"responses", "convergence"} | keys <= set(result)
        assert not {"name", "task", "optimizer"} - keys & set(result)
        assert not {"weighted_drag", "objective", "objective_expression"} & set(result)
        assert not {"mach", "weight"} & set(result["points"][0])
        assert [r["path"] for r in result["responses"]] == [
            "adj_warmstart.obj_out",
            "sp0.C_L",
            "geometry.thickness",
        ]
        assert result["responses"][0]["expression"] == "wsum(drag)"
        assert result["responses"][1]["equals"] == 0.35
        if task == "run_driver":
            block = result["optimizer"]
            assert block["name"] == "SLSQP" and set(block["final_design"]) == {"shape", "twist", "alpha_0"}
        assert result["convergence"]["primal"]["sp0"]["iterations"] == 42
        assert result["convergence"]["primal"]["sp0"]["final_residual"] == -9.5
        if "adjoint" in kinds:
            adjoint = result["convergence"]["adjoint"]["sp0"]
            assert adjoint and all((e["iterations"] == 18 for e in adjoint.values()))
        assert sorted((n for n in os.listdir(rd.root) if n.endswith(".json"))) == [f"results_{task}.json"]
        for name in _REMOVED:
            assert not os.path.exists(os.path.join(rd.root, name))
    solves, rd = contract_run("compute_totals")
    totals = json.load(open(os.path.join(rd.root, "results_compute_totals.json")))["totals"]
    assert set(totals) == {"adj_warmstart.obj_out", "sp0.C_L", "geometry.thickness"}
    assert totals["adj_warmstart.obj_out"]["shape"][0] == pytest.approx([0.002, 0.04, 0.0])
    assert totals["geometry.thickness"]["shape"][0] == pytest.approx([0.0, 1.0, 0.0])
    "The shape, twist and alpha groups each recomputed the\n    analytic totals, repeating every adjoint. One per functional now."
    solves, rd = contract_run("check_totals")
    assert solves.count("adjoint") == 2
    rows = json.load(open(os.path.join(rd.root, "results_check_totals.json")))["rows"]
    assert {r["of"] for r in rows} == {"adj_warmstart.obj_out", "sp0.C_L", "geometry.thickness"}
    assert {r["wrt"] for r in rows} == {"shape", "twist", "alpha_0"}
    capsys.readouterr()
    "No stated band, no verdict. The run finishes normally\n    (the CLI exits 0), every row reads 'not judged', and the report carries\n    the warning under the table."
    from mdao_su2.workflows.verification.fd_verdict import NO_BAND_WARNING

    _, rd = contract_run("check_totals")
    out = capsys.readouterr().out
    result = json.load(open(os.path.join(rd.root, "results_check_totals.json")))
    assert result["judged"] is False and result["pass"] is None
    assert result["failures"] == []
    assert {r["verdict"] for r in result["rows"]} == {"not judged"}
    assert all((r["pass"] is None for r in result["rows"]))
    assert out.count(NO_BAND_WARNING) == 1
    assert out.index(NO_BAND_WARNING) > out.index("[check_totals] sp0   central FD")
    assert "PASSED" not in out and "FAILED" not in out
    capsys.readouterr()
    _, rd = contract_run("check_totals", verification={"alpha_band": 1000.0, "shape_band": 1000.0})
    result = json.load(open(os.path.join(rd.root, "results_check_totals.json")))
    assert result["judged"] is True and result["pass"] is True
    verdicts = {(r["of"] == "geometry.thickness", r["verdict"]) for r in result["rows"]}
    assert verdicts == {(True, "not judged"), (False, "pass")}
    assert "check_totals passed" in capsys.readouterr().out
    for task, form in [(t, None) for t in ("trim", "compute_totals")] + [("check_totals", "central")]:
        "Each task's planned solves equal the solves the fake solver counts,\n    the last line of each kind reaches its total, and nothing is unplanned.\n    Trim plans the secant limit, an upper bound."
        solves, rd = contract_run(task, console=True, verification={"form": form} if form else None)
        lines = _progress_lines(rd)
        plan = lines[lines.index("Plan") + 1].split()
        assert plan[0] == task and plan[1:3] == ["point", "sp0"]
        assert not any(("unplanned" in line for line in lines))
        if task == "trim":
            rows = _table_rows(lines, "step")
            assert 0 < len(rows) <= 10 and solves.count("primal") == len(rows)
            continue
        rows = _table_rows(lines, "solve")
        assert [row[0] for row in rows].count("primal") == sum((kind in ("primal", "fd_primal") for kind in solves))
        assert [row[0] for row in rows].count("adjoint") == solves.count("adjoint")
    for form, signs in [("forward", ["+h"]), ("central", ["+h", "-h"]), ("backward", ["-h"])]:
        "The k-th solve under approximation is the k-th planned FD step:\n    every index of a group in turn, +h before -h."
        solves, rd = contract_run("check_totals", console=True, verification={"form": form})
        import re

        labels = [
            re.search("FD \\S+ [+-]h", line).group(0)
            for line in _progress_lines(rd)
            if " FD " in line and line.startswith("primal")
        ]
        expected = [
            f"FD {group}[{i}] {sign}" for group, n in (("shape", 3), ("twist", 1)) for i in range(n) for sign in signs
        ]
        expected += [f"FD alpha[sp0] {sign}" for sign in signs]
        assert labels == expected
        assert solves.count("fd_primal") == len(expected)
    solves, rd = contract_run("check_totals", console=True)
    kept = sorted(os.listdir(os.path.join(rd.logs, "solves")))
    assert len(kept) == len(solves)
    assert kept[0] == "0001_primal_sp0_baseline.csv"
    assert "0002_adjoint_sp0_C_D.csv" in kept and "0003_adjoint_sp0_C_L.csv" in kept
    assert kept[3] == "0004_primal_sp0_shape0p.csv" and kept[4] == "0005_primal_sp0_shape0m.csv"
    assert any((name.endswith("_refresh.csv") for name in kept))
    for name in kept:
        assert os.path.isfile(os.path.join(rd.logs, "solves", name))
    solver_log = open(os.path.join(rd.logs, "solver.log")).read()
    assert solver_log.count("==== solve ") == len(solves)
    assert "==== solve 4: primal sp0 FD shape[0] +h ====" in solver_log
    solves, rd = contract_run("run_driver", console=True)
    lines = _progress_lines(rd)
    assert "solves as the optimizer requests" in lines[lines.index("Plan") + 1]
    assert not any(line.startswith(("primal", "adjoint", "[primal", "[adjoint")) for line in lines)
    assert not os.path.exists(os.path.join(rd.logs, "solves"))
    _, rd = contract_run("check_totals", console=True)
    progress = open(os.path.join(rd.logs, "progress.log")).read()
    assert "[check_totals] sp0   central FD" in progress
    assert "[check_totals] sp0   central FD" not in open(os.path.join(rd.logs, "solver.log")).read()
    report = open(os.path.join(rd.logs, "check_totals_openmdao.txt")).read()
    assert "Raw FD Derivative" not in progress
    for of in ("adj_warmstart.obj_out", "sp0.C_L", "geometry.thickness"):
        for wrt in ("shape", "twist", "alpha_0"):
            assert f"Full Model: '{of}' wrt '{wrt}'" in report


def _progress_lines(rd):
    return open(os.path.join(rd.logs, "progress.log")).read().splitlines()


def _table_rows(lines, first_header):
    """The cell lists of the rows of the table whose header starts with ``first_header``."""
    start = next(k for k, line in enumerate(lines) if line.split()[:1] == [first_header] and set(lines[k + 1]) == {"-"})
    rows = []
    for line in lines[start + 2 :]:
        if not line.strip():
            break
        rows.append(line.split())
    return rows


def test_gate_status_is_written_and_cli_returns_its_exit_code(contract_run, tmp_path, monkeypatch, capsys, task_cli):
    """Gate status is written and cli returns its exit code."""
    "Every judged row misses an absurdly tight band, but the primals'\n    histories drift more than the differences: inconclusive, exit code 3,\n    the record written, and a summary instead of a stack trace."
    from mdao_su2.base.errors import GateError

    with pytest.raises(GateError) as raised:
        contract_run("check_totals", console=True, drift=0.001, verification={"alpha_band": 1e-14, "shape_band": 1e-14})
    assert raised.value.exit_code == 3 and raised.value.reported
    rd = contract_run.output_root
    result = json.load(open(os.path.join(rd, "results_check_totals.json")))
    assert result["verdict"] == "inconclusive" and result["pass"] is None
    judged = [r for r in result["rows"] if r["band"] is not None]
    verdicts = [r["verdict"] for r in judged]
    assert "within FD noise" in verdicts and set(verdicts) <= {"within FD noise", "pass"}
    progress = open(os.path.join(rd, "logs", "progress.log")).read()
    assert "check_totals inconclusive" in progress and "Traceback" not in progress
    from mdao_su2.base.errors import GateError

    with pytest.raises(GateError) as raised:
        contract_run("check_totals", console=True, drift=0.0, verification={"alpha_band": 1e-14, "shape_band": 1e-14})
    assert raised.value.exit_code == 1
    result = json.load(open(os.path.join(contract_run.output_root, "results_check_totals.json")))
    assert result["verdict"] == "fail" and result["pass"] is False
    capsys.readouterr()
    import sys

    from mdao_su2.base.errors import GateError

    cfg = make_cfg(task="check_totals")
    monkeypatch.setitem(sys.modules, "mpi4py", types.SimpleNamespace(MPI=types.SimpleNamespace(COMM_WORLD=FakeComm())))
    monkeypatch.setattr("mdao_su2.config.toml_processor.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(
        "mdao_su2.config.toml_processor.resolve_dict", lambda *a, **k: {"execution": {"task": cfg.execution.task}}
    )

    def _inconclusive(*a, **k):
        raise GateError("check_totals inconclusive: 1 row(s) outside their band", {}, exit_code=3)

    monkeypatch.setattr(T, "execute", _inconclusive)
    assert task_cli.main(["--config", "x.toml"]) == 3
    assert "Traceback" not in capsys.readouterr().err
