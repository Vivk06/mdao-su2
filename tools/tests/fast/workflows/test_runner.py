"""Task preparation, dispatch and handler wiring in ``tasks/runner.py``."""

import json
import os
import types

os.environ.setdefault("OPENMDAO_REPORTS", "0")
import numpy as np
import pytest
from support import FakeComm, FakeRunDir, make_cfg, run_rows

from mdao_su2.config.extension_api import RunHook
from mdao_su2.workflows.tasks import run_model as RM
from mdao_su2.workflows.tasks import runner as T
from mdao_su2.workflows.tasks import trim as TR
from mdao_su2.workflows.tasks.compute_totals import compute_totals


class _Prob:
    """Just the surface ``tasks/runner.py`` touches on a problem."""

    def __init__(self, vals=None):
        self.comm = FakeComm()
        self._vals = vals or {}
        self.ran = 0
        self.totals_asked = None
        self.totals_calls = []
        self.model = types.SimpleNamespace(
            _scenario_prefix="", driver_responses=[("adj_warmstart.obj_out", "objective", {"scaler": 100.0})]
        )
        self._metadata = {"mode": "rev"}
        self.final_setups = 0

    def final_setup(self):
        self.final_setups += 1
        self._metadata["mode"] = "fwd"

    def run_model(self):
        self.ran += 1

    def get_val(self, name, get_remote=False):
        return np.atleast_1d(self._vals.get(name, 0.0))

    def compute_totals(self, of, wrt):
        self.totals_asked = (list(of), list(wrt))
        self.totals_calls.append(self.totals_asked)
        return {(o, w): np.array([[0.5]]) for o in of for w in wrt}


def _wire_prepare(tmp_path, mp):
    """A fake run directory and the call order of ``prepare``'s collaborators."""
    order = []
    rd = FakeRunDir(str(tmp_path / "run"))

    def _mkdir(cfg, comm=None, argv=None):
        order.append("make_run_dir")
        return rd

    def _gen(cfg, out, comm=None, relative_to=None):
        order.append("generate")
        return [("primal.cfg", "adjoint.cfg")]

    mp.setattr(T, "make_run_dir", _mkdir)
    mp.setattr(T.cfggen, "generate_point_cfgs", _gen)
    mp.setattr(T, "run_banner", lambda cfg, rd_, ranks: ["banner"])
    mp.setattr(T, "setup_blocks", lambda cfg, rd_, pairs: [])
    real_enter = rd.enter

    def _enter():
        order.append("enter")
        real_enter()

    rd.enter = _enter
    return rd, order


def _check_prepare(tmp_path, capsys, rank):
    capsys.readouterr()
    with pytest.MonkeyPatch.context() as mp:
        rd, order = _wire_prepare(tmp_path, mp)
        comm = FakeComm()
        comm.rank = rank
        pairs, out = T.prepare(make_cfg(), comm=comm)
    assert order == ["make_run_dir", "generate", "enter"]
    assert pairs == [("primal.cfg", "adjoint.cfg")] and out is rd
    if rank:
        assert capsys.readouterr().out == ""
    assert rd.entered


def test_prepare_generates_before_every_rank_enters(tmp_path, capsys):
    rows = [("root", {"rank": 0}), ("non-root", {"rank": 1})]
    run_rows(rows, lambda tmp_path, rank: _check_prepare(tmp_path, capsys, rank), tmp_path)


def _wire_dispatch(tmp_path, mp):
    """Fake run directory, problem builder, finish and handlers; returns ``(state, rd)``."""
    rd = FakeRunDir(str(tmp_path / "run"))
    state = {"finish": [], "handler": None, "with_driver": None}
    mp.setattr(T, "prepare", lambda cfg, comm=None, argv=None: ([], rd))
    mp.setattr(
        T,
        "build_problem",
        lambda cfg, pairs, comm=None, rundir=None, with_driver=False: (
            state.__setitem__("with_driver", with_driver) or _Prob()
        ),
    )
    mp.setattr(T, "finish", lambda rd_, status, *a, **k: state["finish"].append(status))
    mp.setattr(T, "write_results", lambda cfg, rd_, r: None)
    for name in ("run_model", "trim", "compute_totals", "check_totals", "run_driver"):
        mp.setitem(
            T.HANDLERS,
            name,
            (
                lambda n: (
                    lambda prob, cfg, rank0, console=None, rundir=None, progress=None: (
                        state.__setitem__("handler", n) or {"ok": n}
                    )
                )
            )(name),
        )
    return state, rd


#: name -> (task, error raised by the model handler, clean_solver_files, seed, extension hook outcome)
DISPATCH_ROWS = [
    ("model", ("run_model", None, False, False, None)),
    ("trim", ("trim", None, False, False, None)),
    ("totals", ("compute_totals", None, False, False, None)),
    ("fd", ("check_totals", None, False, False, None)),
    ("optimizer", ("run_driver", None, False, False, None)),
    ("failed", ("run_model", RuntimeError, False, False, None)),
    ("interrupted", ("run_model", KeyboardInterrupt, False, False, None)),
    ("keep-model-seed", ("run_model", None, True, False, None)),
    ("clear-optimizer-seed", ("run_driver", None, True, False, None)),
    ("restore-after-clean", ("run_driver", None, True, True, None)),
    ("span-error", ("run_driver", None, False, False, "failure")),
    ("span-result", ("run_model", None, False, False, "result")),
]


def _check_dispatch(tmp_path, task, error, clean, seed, span):
    with pytest.MonkeyPatch.context() as mp:
        state, rd = _wire_dispatch(tmp_path, mp)
        cfg = make_cfg(task=task)
        cfg.restart.clean_solver_files = clean
        cleaned, written, seen = ([], [], {})
        mp.setattr(T, "clear_stale_solutions", lambda cfg, comm: cleaned.append(cfg.execution.task))
        if seed:
            field = os.path.join(rd.workdir, "solution_flow_pt0.dat")
            open(field, "w").write("stale")

            def clear(cfg, comm):
                cleaned.append(cfg.execution.task)
                os.remove(field)

            mp.setattr(T, "clear_stale_solutions", clear)
            mp.setattr(T, "seed_solutions", lambda cfg, rd_, comm=None: open(field, "w").write("seed"))
            mp.setitem(
                T.HANDLERS, "run_driver", lambda prob, cfg, rank0, **k: seen.update(field=open(field).read()) or {}
            )
            cfg.restart.seed = ("flow",)
        if span:
            mp.setattr(T, "write_results", lambda cfg, rd_, r: written.append(json.loads(json.dumps(r))))

            def span_load(*a, **k):
                if span == "failure":
                    raise RuntimeError("no sections")
                return {"points": [{"point": "pt0", "e": 0.9}]}

            cfg.registry.add_hook(
                RunHook("span_load", lambda ctx: span_load(ctx.cfg, ctx.rundir, ctx.result), result_key="span_load")
            )
        if error:

            def fail(*args, **kwargs):
                raise error("solver died")

            mp.setitem(T.HANDLERS, "run_model", fail)
            with pytest.raises(error) as raised:
                T.run(cfg, comm=FakeComm())
            assert str(raised.value) == "solver died"
            assert state["finish"] == ["STOPPED" if error is KeyboardInterrupt else "FAILED"]
        else:
            result = T.run(cfg, comm=FakeComm())
            if not seed:
                assert result["ok"] == task and state["handler"] == task
            assert state["with_driver"] == (task == "run_driver")
            assert state["finish"] == ["DONE"]
            assert cleaned == (["run_driver"] if clean and task == "run_driver" else [])
            if seed:
                assert seen["field"] == "seed"
            if span:
                assert written[-1]["span_load"] == (
                    {"error": "no sections"} if span == "failure" else {"points": [{"point": "pt0", "e": 0.9}]}
                )


def test_task_dispatch_lifecycle_and_seed_order(tmp_path, quiet_console):
    keys = ("task", "error", "clean", "seed", "span")
    run_rows([(name, dict(zip(keys, row, strict=True))) for name, row in DISPATCH_ROWS], _check_dispatch, tmp_path)


class TestTaskHandlers:
    @pytest.fixture
    def rss(self, monkeypatch):
        vals = iter([100.0, 218.0])
        monkeypatch.setattr("mdao_su2.workflows.tasks.compute_totals.get_peak_rss_mb", lambda comm: next(vals))

    @staticmethod
    def _prob():
        prob = _Prob()
        prob.model.driver_responses = [
            ("adj_warmstart.obj_out", "objective", {"scaler": 100.0}),
            ("pt0.C_L", "lift", {"equals": 0.5}),
            ("pt1.C_L", "lift", {"equals": 0.5}),
            ("pt0.C_M", "moment", {"lower": -0.1}),
            ("geometry.thickness", "geometry", {"lower": 1.0}),
        ]
        return prob

    def test_model_trim_and_totals_handlers_keep_response_contracts(
        self, monkeypatch, quiet_console, capsys, rss, tmp_path
    ):
        gather_coeffs = RM.gather_coeffs
        for n, rank0 in ((1, True), (2, True), (1, False)):
            lifts, drags = ([0.79], [0.0207]) if n == 1 else ([0.7, 0.8], [0.02, 0.03])
            calls = []
            monkeypatch.setattr(
                RM,
                "gather_coeffs",
                lambda p, c, calls=calls, lifts=lifts, drags=drags: calls.append(1) or (lifts, drags),
            )
            prob = _Prob({"obj_comb.obj": 0.02, "alpha_0": 2.7, "alpha_1": 0.0})
            out = RM.run_model(prob, make_cfg(n=n), rank0=rank0)
            assert prob.ran == 1 and calls == [1]
            printed = capsys.readouterr().out
            if rank0:
                assert out["points"][0]["C_L"] == pytest.approx(lifts[0])
                assert out["points"][0]["C_D"] == pytest.approx(drags[0])
                assert out["points"][0]["alpha"] == pytest.approx(2.7)
                assert not {"weighted_drag", "objective", "objective_expression"} & set(out)
                assert "objective wsum(drag) 0.020000" in printed
            else:
                assert printed == ""
        monkeypatch.setattr(RM, "gather_coeffs", gather_coeffs)
        monkeypatch.setattr(
            TR, "alpha_trim", lambda prob, cfg, rank0, progress=None: ([2.3145, 2.5], [0.733001, 0.733], [0.016, 0.02])
        )
        out = TR.trim(_Prob(), make_cfg(n=2), rank0=True)
        assert [p["C_D"] for p in out["points"]] == pytest.approx([0.016, 0.02])
        assert [p["alpha"] for p in out["points"]] == pytest.approx([2.3145, 2.5])
        printed = capsys.readouterr().out
        assert "[trim] pt0 trimmed: alpha 2.3145 deg, C_L 0.733001, C_D 0.016000" in printed
        assert "objective wsum(drag)" in printed
        prob = self._prob()
        rd = FakeRunDir(str(tmp_path / "run"))
        result = compute_totals(prob, make_cfg(n=2), rank0=True, rundir=rd)
        of, wrt = prob.totals_asked
        assert of == ["adj_warmstart.obj_out", "pt0.C_L", "pt1.C_L", "pt0.C_M", "geometry.thickness"]
        assert wrt == ["shape", "alpha_0", "alpha_1"]
        assert result["totals"]["pt0.C_L"]["alpha_0"] == [[0.5]]
        assert result["cost"]["primal"]["peak_rss_mb"] == 100.0
        assert result["cost"]["adjoint"]["peak_rss_mb"] == 218.0
        assert result["cost"]["n_ranks"] == 1
        printed = capsys.readouterr().out
        assert "RAE 2822" not in printed and "2.18x" not in printed
        assert not [n for n in os.listdir(rd.root) if n.endswith(".json")]
