"""FD progress labels, resolution and the alpha-row verdict."""

import json
import os
import types

os.environ.setdefault("OPENMDAO_REPORTS", "0")
import numpy as np
import pytest
from support import make_verification


def _two_point_plan(form="central"):
    from mdao_su2.records.output.solve_progress import plan_task

    pts = [types.SimpleNamespace(id=name) for name in ("cruise", "climb")]
    cfg = types.SimpleNamespace(
        points=pts,
        geometry_dvs=("shape",),
        execution=types.SimpleNamespace(task="check_totals"),
        verification=make_verification(form=form),
        constraints=types.SimpleNamespace(
            lift=types.SimpleNamespace(enabled=False, applies=lambda pid: False),
            moment=types.SimpleNamespace(enabled=False, applies=lambda pid: False),
        ),
        linear_compiled=(),
        objective_compiled=types.SimpleNamespace(base_functionals={"cruise": ("C_D",), "climb": ("C_D",)}),
    )
    return plan_task(cfg, {"shape": 1})


def _drive(progress, steps, values):
    """Run plain and FD solves; ``steps`` is [(fd, point, {dv: value})]."""
    for fd, point, change in steps:
        values.update(change)
        progress.finished(progress.started("primal", point, fd=fd))


def test_distributed_progress_records_and_fd_labels(tmp_path):
    """Distributed progress records and fd labels."""
    "Two points, central FD: alpha[<point>] +h then alpha[<point>] -h."
    from mdao_su2.records.output.solve_progress import Progress

    values = {"shape": np.zeros(1), "alpha_0": np.array([2.0]), "alpha_1": np.array([3.0])}
    progress = Progress(_two_point_plan(), dv_values=lambda: {k: v.copy() for k, v in values.items()})
    progress.announce()
    base = dict(values)
    _drive(
        progress,
        [
            (False, "cruise", {}),
            (False, "climb", {}),
            (True, "cruise", {"shape": np.array([1e-06])}),
            (True, "climb", {}),
            (True, "cruise", {"shape": np.array([-1e-06])}),
            (True, "climb", {}),
            (False, "cruise", {"shape": base["shape"]}),
            (False, "climb", {}),
            (True, "cruise", {"alpha_0": np.array([2.001])}),
            (True, "cruise", {"alpha_0": np.array([1.999])}),
            (True, "climb", {"alpha_0": base["alpha_0"], "alpha_1": np.array([3.001])}),
            (True, "climb", {"alpha_1": np.array([2.999])}),
        ],
        values,
    )
    fd = [line for line in progress.lines if line.startswith("primal") and " FD " in line]
    labels = [line.split()[1:5] for line in fd]
    assert labels == [
        ["cruise", "FD", "shape[0]", "+h"],
        ["climb", "FD", "shape[0]", "+h"],
        ["cruise", "FD", "shape[0]", "-h"],
        ["climb", "FD", "shape[0]", "-h"],
        ["cruise", "FD", "alpha[cruise]", "+h"],
        ["cruise", "FD", "alpha[cruise]", "-h"],
        ["climb", "FD", "alpha[climb]", "+h"],
        ["climb", "FD", "alpha[climb]", "-h"],
    ]
    assert not any(("unplanned" in line for line in progress.lines))
    "If every point re-solves for an alpha step, the label stays right and\n    the count says unplanned instead of showing a wrong total."
    from mdao_su2.records.output.solve_progress import Progress

    values = {"shape": np.zeros(1), "alpha_0": np.array([2.0]), "alpha_1": np.array([3.0])}
    plan = _two_point_plan(form="forward")
    progress = Progress(plan, dv_values=lambda: {k: v.copy() for k, v in values.items()})
    progress.announce()
    steps = [
        (False, "cruise", {}),
        (False, "climb", {}),
        (True, "cruise", {"shape": np.array([1e-06])}),
        (True, "climb", {}),
        (False, "cruise", {"shape": np.zeros(1)}),
        (False, "climb", {}),
        (True, "cruise", {"alpha_0": np.array([2.001])}),
        (True, "climb", {}),
        (True, "cruise", {"alpha_0": np.array([2.0]), "alpha_1": np.array([3.001])}),
        (True, "climb", {}),
    ]
    _drive(progress, steps, values)
    fd = [line for line in progress.lines if line.startswith("primal") and " FD " in line]
    assert [line.split()[1:4] for line in fd][2:] == [
        ["cruise", "FD", "alpha[cruise]"],
        ["climb", "FD", "alpha[cruise]"],
        ["cruise", "FD", "alpha[climb]"],
        ["climb", "FD", "alpha[climb]"],
    ]
    total = plan.totals["primal"]
    assert progress.done["primal"] == total + 2
    from mdao_su2.records.output.console import PointInbox, PointSink, points_dir

    PointSink(str(tmp_path), "sp1", "old").write({"kind": "primal"})
    sink = PointSink(str(tmp_path), "sp1", "new")
    sink.write({"kind": "primal", "n": 1})
    line = json.dumps({"attempt": "new", "point": "sp1", "kind": "primal", "n": 2})
    with open(os.path.join(points_dir(str(tmp_path)), "sp1.jsonl"), "a") as stream:
        stream.write(line[:15])
    inbox = PointInbox(str(tmp_path), "new")
    assert [r["n"] for r in inbox.drain()] == [1]
    assert inbox.drain() == []
    with open(os.path.join(points_dir(str(tmp_path)), "sp1.jsonl"), "a") as stream:
        stream.write(line[15:] + "\n")
    assert [r["n"] for r in inbox.drain()] == [2]
    import io

    from mdao_su2.records.output.solve_progress import Plan, Progress

    points = ("sp0", "sp1", "sp2", "sp3")
    console = types.SimpleNamespace(terminal=io.StringIO())

    def plan(owned):
        return Plan(task="run_driver", points=owned, dv_counts={}, all_points=points, open_ended=True)

    remote = [
        _record("sp1", group="call 3", call=3, iters=1750, residual=-10.3),
        _record("sp2", group="call 3", call=3, cap=True, iters=3000, residual=-8.9),
        _record("sp1", "adjoint", group="call 3", call=3, functional="C_D", iters=1566),
        _record("sp1", "adjoint", group="call 3", call=3, functional="C_L", status="FAILED", error="diverged"),
    ]
    progress = Progress(
        plan(points), console, call=lambda kind=None: "call 3", local_plan=plan(("sp0",)), inbox=_Inbox(remote)
    )
    progress.call_started({})
    progress.finished(progress.started("primal", "sp0"))
    progress.call_ended({"call": 3, "status": "accepted", "objective": 0.0068})
    progress.drain()
    assert set(progress.call_primals(3)) == {"sp0", "sp1", "sp2"}
    progress.expect_grid(3)
    progress.finish_task()
    lines = console.terminal.getvalue().splitlines()
    assert not any(line.startswith("call 3") for line in lines)
    table = lines[lines.index("  adjoints (iterations / minutes)") :]
    assert table[1].split() == ["point", "C_D", "C_L"]
    assert [row.split()[0] for row in table[3:7]] == list(points)
    assert table[4].split()[:2] == ["sp1", "1566/0"] and "failed" in table[4]
    assert [table[3].split(), table[5].split(), table[6].split()] == [["sp0"], ["sp2"], ["sp3"]]
    "Parallel points: another rank's FD solves arrive as records; a point the\n    plan has re-solving but whose sample is absent resolves nothing (None),\n    while a point the plan does not re-solve resolves exactly (0.0)."
    from mdao_su2.records.output.solve_progress import FDStep, Progress

    points = ("cruise", "climb")
    plan = Plan(task="check_totals", points=points, dv_counts={}, all_points=points)
    plan.fd = [FDStep("shape", 0, s, p) for s in (1, -1) for p in points]
    plan.fd += [FDStep("alpha", 0, s, "cruise", owner="cruise") for s in (1, -1)]
    local = Plan(task="check_totals", points=("cruise",), dv_counts={}, all_points=points, fd=plan.fd[::2])
    fd = [
        _record("climb", fd={"group": "shape", "index": 0, "sign": sign}, drift={"CL": spread}, base_drift={"CL": 0.0})
        for sign, spread in ((1, 4e-08), (-1, 2e-08))
    ]

    def resolution(records, group, point):
        history = tmp_path / f"{group}{len(records)}.csv"
        progress = Progress(plan, local_plan=local, inbox=_Inbox(records))
        for sign in (1, -1):
            token = progress.started("primal", "cruise", fd=True)
            token["step"] = FDStep(group, 0, sign, "cruise", owner="cruise")
            progress.finished(token, _history_file(history, 0.8, 1e-08))
        progress.drain()
        return progress.fd_resolution(group, 0, point, "CL", 0.001, "central")

    assert resolution(fd, "shape", "climb") == pytest.approx(6e-08 / 0.002)
    assert resolution(fd[:1], "shape", "climb") is None
    assert resolution([], "shape", "climb") is None
    assert resolution([], "alpha", "climb") == 0.0


class _Inbox:
    """Hands over its records at the first ``drain``, as a ``PointInbox`` would."""

    def __init__(self, records):
        self.records = list(records)

    def drain(self):
        records, self.records = (self.records, [])
        return records


def _record(point, kind="primal", **fields):
    base = {
        "attempt": "A",
        "point": point,
        "kind": kind,
        "label": "baseline",
        "group": kind,
        "call": None,
        "functional": None,
        "status": "ok",
        "cap": False,
        "iters": 1000,
        "residual": -10.5,
        "floor": -10.0,
        "elapsed_s": 5.0,
        "error": None,
        "drift": None,
        "base_drift": None,
        "fd": None,
    }
    return {**base, **fields}


def _history_file(path, cl, spread):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'"Inner_Iter", "rms[Rho]", "CL"\n0, -1.0, {cl + spread!r}\n1, -9.0, {cl!r}\n')
    return str(path)


def test_fd_resolution_controls_inconclusive_and_failed_rows(tmp_path):
    """Fd resolution controls inconclusive and failed rows."""
    "Central: (d+ + d-) / 2h; forward: (d+ + d0) / h; a point the step\n    did not re-solve resolves exactly."
    from mdao_su2.records.output.solve_progress import FDStep, Progress

    plan = _two_point_plan()
    progress = Progress(plan)
    for sign, spread in ((1, 2e-08), (-1, 4e-08)):
        token = progress.started("primal", "cruise", fd=True)
        token["step"] = FDStep("alpha", 0, sign, "cruise", owner="cruise")
        progress.finished(token, _history_file(tmp_path / f"a{sign}.csv", 0.8, spread))
    assert progress.fd_resolution("alpha", 0, "cruise", "CL", 0.001, "central") == pytest.approx(6e-08 / 0.002)
    assert progress.fd_resolution("alpha", 0, "climb", "CL", 0.001, "central") == 0.0
    assert progress.fd_resolution("alpha", 0, "cruise", "CD", 0.001, "central") is None
    assert progress.fd_resolution("shape", 0, "cruise", "CL", 1e-06, "central") is None
    plain = progress.started("primal", "cruise")
    progress.finished(plain, _history_file(tmp_path / "base.csv", 0.8, 1e-08))
    token = progress.started("primal", "cruise", fd=True)
    token["step"] = FDStep("shape", 0, 1, "cruise")
    progress.finished(token, _history_file(tmp_path / "s.csv", 0.8, 3e-08))
    assert progress.fd_resolution("shape", 0, "cruise", "CL", 1e-06, "forward") == pytest.approx(4e-08 / 1e-06)
    "The checkpoint run: dC_L/dalpha differed by 2.1x its band, below the\n    4e-4 relative noise the perturbed primals left."
    row, failures = _alpha_row(0.134576016, 0.134547267, noise=5.36e-05)
    assert failures == []
    assert row["verdict"] == "within FD noise" and row["pass"] is None
    assert row["band_ratio"] == pytest.approx(2.137, rel=0.001)
    assert row["fd_noise"] == pytest.approx(0.000398, rel=0.01)
    from mdao_su2.workflows.verification.fd_verdict import summarize_check_totals

    row, failures = _alpha_row(0.134576016, 0.134547267, noise=1e-06)
    assert row["verdict"] == "fail" and row["pass"] is False and (len(failures) == 1)
    lines = summarize_check_totals([row], "fail")
    assert lines[0] == "check_totals failed: 1 of 1 judged rows exceed their allowed rel diff"
    assert lines[2].split() == ["of", "wrt", "rel", "diff", "allowed"]
    assert lines[4].split() == ["C_L@sp0", "alpha", "2.14e-04", "1.0e-04"]


def _alpha_row(adjoint, fd, noise, band=0.0001):
    from mdao_su2.workflows.verification.fd_verdict import judge_rows

    v = make_verification(alpha_band=band, shape_band=0.05)
    data = {("sp0.C_L", "alpha_0"): {"J_rev": np.array([[adjoint]]), "J_fd": np.array([[fd]])}}
    rows, failures = judge_rows(data, set(), v, "ffd", fd_noise={("sp0.C_L", "alpha_0", 0, 0): noise})
    return (rows[0], failures)
