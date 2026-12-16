"""Planned and finished SU2 solves of a task, and the tables that report them.

``plan_task`` counts the solves a task will run from the config and the built
model's DV sizes. ``Progress`` receives each solve from the instance overrides
of ``output/solve_hooks.py``, writes a header line into ``logs/solver.log``
before the solve (the console trims a successful solve's output after it),
copies the solve's history to ``logs/solves/<seq>_<kind>_<point>_<tag>.csv``,
and prints one table row per solve:

- ``run_model``: point, status, iterations, residual, C_L, C_D, C_M, time;
- ``compute_totals`` and ``check_totals``: solve, response, status,
  iterations, residual, time, estimated time left.

A status is ``ok``, ``cap`` (the solve stopped at its iteration limit above
its floor) or ``failed``. ``polar`` and ``trim`` print their own tables
(``tasks/polar.py``, ``tasks/trim.py``) from ``Progress.last_solve``;
``run_driver`` prints one block per major iteration (``IterationPrinter``) and
holds each optimizer call's solves until then.

Under ``[execution] parallel_points = true`` every point root has a
``Progress`` that labels and times its own solves and prints nothing
(``silent``); each finished solve is a record that its ``PointSink`` writes
(``console.py``). World rank 0's ``Progress`` takes the other points'
records from its ``PointInbox`` in ``drain``, which the tasks call at the
boundaries where every rank's records are complete, and prints them as it
prints its own.

An FD solve names the DV entry whose value differs from the last plain
primal's, and the sign of that difference; an alpha step reads
``FD alpha[<point>] +h``. The plan counts FD solves the way OpenMDAO runs
them: each index of a ``wrt`` group in turn, +h before -h under the central
form, re-running only the systems the DV reaches (every point for shape and
twist, the owning point for ``alpha_i``). Without DV values the k-th FD solve
takes the k-th planned step, and ``FD ?`` when its point does not match.
"""

import os
import re
import shutil
import time
from dataclasses import dataclass, field

import numpy as np
from su2live.history import read_history_lines, read_history_tail, split_header

from .tables import Table, fmt_elapsed, fmt_left, fmt_number, fmt_residual, fmt_time, readable_response, render_table

__all__ = [
    "FDStep",
    "Plan",
    "plan_task",
    "Progress",
    "IterationPrinter",
    "adjoint_label",
    "read_coefficients",
    "read_history_drift",
    "FD_DRIFT_WINDOW",
]

#: Iterations at the end of a primal's history over which a functional's
#: remaining drift is measured; the drift bounds how well that solve resolves
#: the functional, and so how small a finite difference it can resolve.
FD_DRIFT_WINDOW = 50

#: Sign order of OpenMDAO's finite-difference forms.
FD_SIGNS = {"forward": (1,), "backward": (-1,), "central": (1, -1)}

_ADJOINT_LABEL = {"DRAG": "C_D", "LIFT": "C_L"}

#: History columns of the coefficients a table row shows, in order of preference.
_COEFFICIENT_COLUMNS = {"cl": ("CL",), "cd": ("CD",), "cm": ("CMz", "CMy", "CMx")}

#: ``logs/solves`` tag of a primal the plan did not foresee.
UNPLANNED_TAG = "unplanned"
#: Optimizer calls whose solves ``Progress`` keeps for the major-iteration block.
KEPT_CALLS = 4
#: Characters of the widest status word (``failed``).
STATUS_WIDTH = 6


def read_history_drift(path, window=FD_DRIFT_WINDOW):
    """``{column: max - min over the last window rows}`` of an SU2 history CSV."""
    lines = read_history_lines(path)
    if lines is None or len(lines) < 2:
        return None
    names = split_header(lines[0])
    rows = []
    for line in lines[1:][-window:]:
        try:
            rows.append([float(value) for value in line.split(",")])
        except ValueError:
            continue
    if not rows:
        return None
    columns = np.array([row for row in rows if len(row) == len(names)])
    if columns.size == 0:
        return None
    return {name: float(np.ptp(columns[:, k])) for k, name in enumerate(names)}


def adjoint_label(objective):
    """``DRAG`` -> ``C_D``; a moment objective -> ``C_M``; others unchanged."""
    name = str(objective)
    if name.upper().startswith("MOMENT_"):
        return "C_M"
    return _ADJOINT_LABEL.get(name.upper(), name)


def read_coefficients(history):
    """``{'cl', 'cd', 'cm'}`` from the last row of an SU2 history CSV; None where absent or not finite."""
    out = {"cl": None, "cd": None, "cm": None}
    lines = read_history_lines(history)
    if lines is None or len(lines) < 2:
        return out
    names = split_header(lines[0])
    values = [value.strip() for value in lines[-1].split(",")]
    row = dict(zip(names, values))
    for key, columns in _COEFFICIENT_COLUMNS.items():
        column = next((c for c in columns if c in row), None)
        try:
            value = float(row[column]) if column is not None else None
        except ValueError:
            value = None
        out[key] = value if value is not None and np.isfinite(value) else None
    return out


@dataclass(frozen=True)
class FDStep:
    """One FD primal: DV group, DV index, sign of the step, solving point.

    An alpha step also names the point that owns the alpha DV (``owner``)
    and reads ``FD alpha[<owner>] +h``.
    """

    group: str
    index: int
    sign: int
    point: str
    owner: str = None

    @property
    def _step(self):
        return "+h" if self.sign > 0 else "-h"

    @property
    def label(self):
        if self.group == "alpha":
            return f"FD alpha[{self.owner}] {self._step}"
        return f"FD {self.group}[{self.index}] {self._step}"

    @property
    def tag(self):
        side = "p" if self.sign > 0 else "m"
        if self.group == "alpha":
            return f"alpha_{self.owner}{side}"
        return f"{self.group}{self.index}{side}"


@dataclass
class Plan:
    """What a task will solve. ``primals`` labels the plain primals in order."""

    task: str
    points: tuple
    dv_counts: dict
    fd_form: str = None
    #: Every point ID in order; ``alpha_i`` belongs to ``all_points[i]``.
    all_points: tuple = ()
    primals: list = field(default_factory=list)
    fd: list = field(default_factory=list)
    adjoints: dict = field(default_factory=dict)
    bounded: bool = False
    open_ended: bool = False
    note: str = ""
    #: Digits of the largest iteration limit of any solve (the ``iter`` column).
    iter_width: int = 5

    @property
    def totals(self):
        """``{'primal': n, 'adjoint': m}``; ``None`` where the optimizer decides."""
        if self.open_ended:
            return {"primal": None, "adjoint": None}
        return {"primal": len(self.primals) + len(self.fd), "adjoint": sum(len(v) for v in self.adjoints.values())}

    @property
    def point_width(self):
        """Width of the longest point ID."""
        return max(len(p) for p in self.all_points or self.points)

    @property
    def label_width(self):
        """Width of the longest response label of a solve table."""
        labels = ["-", "response"] + [step.label for step in self.fd]
        labels += [adjoint_label(f) for names in self.adjoints.values() for f in names]
        return max(len(label) for label in labels)

    def counts_text(self):
        """``2 primal solves``, ``1 primal, 4 adjoint solves`` or the optimizer's open count."""
        if self.open_ended:
            text = "solves as the optimizer requests"
            if self.primals:
                text += f"; trim first, up to {len(self.primals)} primal"
            return text
        bound = "up to " if self.bounded else ""
        total = self.totals
        if total["adjoint"]:
            return f"{bound}{total['primal']} primal, {total['adjoint']} adjoint solves"
        return f"{bound}{total['primal']} primal solves"

    def block(self):
        """The Plan block below the banner: a blank line, ``Plan`` and one line per fact."""
        noun = "point" if len(self.points) == 1 else "points"
        parts = [f"{self.task:<8} {noun} {' '.join(self.points)}"]
        if self.task == "polar":
            parts.append(f"{len(self.primals) // max(len(self.points), 1)} angles")
        if self.task in ("compute_totals", "check_totals", "run_driver") and self.dv_counts:
            parts.append("DVs " + ", ".join(f"{name} {count}" for name, count in self.dv_counts.items()))
        if self.fd_form:
            parts.append(f"FD {self.fd_form}")
        parts.append(self.counts_text())
        lines = ["", "Plan", "  " + "   ".join(parts)]
        if self.note:
            lines.append(f"  {self.note}")
        return lines


def _derivative_functionals(cfg, task, points):
    """Per point, the SU2AeroComp outputs whose adjoint the task runs once.

    One adjoint runs per seeded output; ``check_totals`` reuses them across
    groups (``model/adjoint_cache.py``).
    """
    base = cfg.objective_compiled.base_functionals
    out = {}
    for point in points:
        names = list(base.get(point, ()))
        if cfg.constraints.lift.applies(point):
            names.append("C_L")
        if cfg.constraints.moment.applies(point):
            names.append("C_M")
        for _constraint, compiled in cfg.linear_compiled:
            names += list(compiled.base_functionals.get(point, ()))
        if task == "check_totals":
            names += list(cfg.verification.shape_outputs)
            names += list(cfg.verification.alpha_outputs)
        out[point] = tuple(dict.fromkeys(names))
    return out


def _iteration_digits(cfg):
    """Digits of the largest ``ITER`` of the primal and adjoint solver blocks (5 when unknown)."""
    try:
        blocks = cfg.solver_blocks
        return max([len(str(int(block.iter))) for block in blocks] + [4])
    except AttributeError, TypeError, ValueError:
        return 5


def plan_task(cfg, dv_counts, points=None):
    """The solves ``cfg.execution.task`` will run.

    ``dv_counts`` the built model's sizes ``{'shape': n, 'twist': m}``, and
    ``points`` the point IDs this rank reports (default: every point).
    """
    task = cfg.execution.task
    all_points = tuple(p.id for p in cfg.points)
    points = tuple(points) if points is not None else all_points
    counts = {name: int(dv_counts.get(name, 0)) for name in cfg.geometry_dvs}
    counts["alpha"] = len(all_points)
    plan = Plan(task=task, points=points, dv_counts=counts, all_points=all_points, iter_width=_iteration_digits(cfg))
    if len(points) != len(all_points):
        plan.note = f"this rank reports {len(points)} of {len(all_points)} points (parallel_points)"
    per_call = list(points)

    def run_model(label):
        plan.primals.extend([label] * len(per_call))

    def trim():
        for k in range(cfg.trim.max_iter):
            run_model(f"trim {k + 1}")

    if task == "run_model":
        run_model("baseline")
    elif task == "trim":
        trim()
        plan.bounded = True
        plan.note = (plan.note + "; " if plan.note else "") + (
            f"upper bound: secant limit {cfg.trim.max_iter} per point"
        )
    elif task == "compute_totals":
        run_model("baseline")
        plan.adjoints = _derivative_functionals(cfg, task, points)
    elif task == "check_totals":
        form = cfg.verification.form
        plan.fd_form = form
        signs = FD_SIGNS[form]
        run_model("baseline")
        for group in ("shape", "twist"):
            if group not in cfg.geometry_dvs:
                continue
            plan.fd += [FDStep(group, i, s, p) for i in range(counts[group]) for s in signs for p in points]
            run_model("refresh")
        plan.fd += [FDStep("alpha", i, s, p, owner=p) for i, p in enumerate(all_points) for s in signs if p in points]
        plan.adjoints = _derivative_functionals(cfg, task, points)
    elif task == "polar":
        for angle in cfg.polar.alpha:
            run_model(f"alpha {angle:.2f}")
    elif task == "run_driver":
        plan.open_ended = True
        if cfg.trim.enabled:
            trim()
    return plan


def _reason(error):
    """The first line of an exception's message, or its type."""
    if isinstance(error, str):
        return error.splitlines()[0] if error else "failed"
    return str(error).splitlines()[0] if str(error) else type(error).__name__


def _convergence(history, target, limit):
    """``(iterations, final residual, target, capped, residual field)`` of one solve, or None."""
    if not history:
        return None
    tail = read_history_tail(history)
    if tail is None:
        return None
    iterations, residual_field, residual = tail
    capped = limit is not None and iterations >= limit and (residual is None or target is None or residual > target)
    return iterations, residual, target, capped, residual_field


def _call_number(group):
    """The optimizer call a group label names (``call 3`` -> 3), or None."""
    match = re.fullmatch(r"call (\d+)", str(group))
    return int(match.group(1)) if match else None


def _state(token):
    """``ok``, ``cap`` or ``failed`` for a finished solve."""
    conv = token.get("convergence")
    if conv is not None and conv[3]:
        return "cap"
    return "ok" if token.get("error") is None else "failed"


def _iterations(token):
    conv = token.get("convergence")
    return "-" if conv is None else str(conv[0])


def _residual(token):
    conv = token.get("convergence")
    return fmt_residual(None if conv is None else conv[1])


#: Tasks whose solves print as table rows while they run.
ROW_TASKS = ("run_model", "compute_totals", "check_totals")


class Progress:
    """Count, label and time each solve against a ``Plan``.

    ``console`` provides ``terminal`` (a stream, or ``None``), ``solver_note``
    and ``truncate_last_output``; ``solves_dir`` receives history copies
    (``None`` under ``run_driver``); ``call(kind)`` returns the label of the
    optimizer call the solve of that kind belongs to (``call 3`` names
    ``evaluations/calls/call_0003``), or the driver's counter;
    ``dv_values`` returns ``{name: array}`` for every DV (``shape``,
    ``twist``, ``alpha_<i>``) as the model holds them now.

    ``plan`` covers every point, for the header, the counters and the column
    widths. ``local_plan`` (default ``plan``) covers the points this rank's
    solver components own and labels their solves in order. ``inbox`` (world
    rank 0, when other ranks own points) supplies the other points' finished
    solves; ``silent`` (a point root other than world rank 0) prints nothing.

    An FD solve is labelled from the DV values themselves: the one entry that
    differs from the last plain primal's values names the DV, its index and
    the sign of the step. The planned FD sequence is the fallback when the
    values are not available or differ in more than one entry.
    """

    def __init__(
        self,
        plan,
        console=None,
        solves_dir=None,
        call=None,
        dv_values=None,
        clock=time.monotonic,
        local_plan=None,
        inbox=None,
        silent=False,
    ):
        self.plan = plan
        self.local_plan = local_plan if local_plan is not None else plan
        self.local_points = set(self.local_plan.points)
        self.inbox = inbox
        self.silent = silent
        self.dv_values = dv_values
        self._baseline = None
        self.console = console
        self.solves_dir = solves_dir
        self.call = call
        self.clock = clock
        self.begun = clock()
        self.seq = 0
        self.done = {"primal": 0, "adjoint": 0}
        self._plain = 0
        self._fd = 0
        self.lines = []
        #: Per FD step ``(group, index, sign, point)``: the perturbed primal's
        #: history drift and the drift of the plain primal before it, for the
        #: points of this rank and, once drained, of every other point.
        self.fd_drift = {}
        self._base_drift = {}
        self._group = None
        #: The primals of the optimizer call in progress (non-None inside one).
        self._call_solves = None
        #: ``{call label: {point: primal}}`` and ``{call label: {point: {functional: adjoint}}}``.
        self._primals = {}
        self._adjoints = {}
        #: Calls whose major-iteration block waits for its adjoint grid.
        self._grids = []
        #: ``final`` primals, printed together at the end of the driver.
        self._finals = []
        #: The last finished primal of each point, and the first failed solve.
        self._last = {}
        self._failed = None
        self._durations = []
        self._capped = set()
        self._warned = set()
        self._held_warnings = []
        self._table = None

    # -- console --------------------------------------------------------
    def _say(self, line):
        if self.silent:
            return
        self.lines.append(line)
        stream = getattr(self.console, "terminal", None)
        if stream is not None:
            print(line, file=stream, flush=True)

    def say(self, line):
        """Print a line that is not a solve (the ``major`` block)."""
        self._say(line)

    def elapsed(self):
        """Seconds since this reporter began."""
        return self.clock() - self.begun

    def announce(self):
        """Print the Plan block, then the head and header of the task's solve table."""
        if self.silent:
            return
        for line in self.plan.block():
            self._say(line)
        self._open_table()

    # -- the row tables of run_model, compute_totals and check_totals ----------
    def _open_table(self):
        plan = self.plan
        task = plan.task
        if task not in ROW_TASKS:
            return
        ids = " ".join(plan.points)
        noun = "point" if len(plan.points) == 1 else "points"
        many = len(plan.all_points) > 1
        iters = plan.iter_width
        if task == "run_model":
            head = f"[run_model] {noun} {ids}   {plan.counts_text()}"
            columns = [
                ("point", "<"),
                ("status", "<"),
                ("iter", ">"),
                ("res", ">"),
                ("C_L", ">"),
                ("C_D", ">"),
                ("C_M", ">"),
                ("time", ">"),
            ]
            widths = [plan.point_width, STATUS_WIDTH, iters, 6, 8, 8, 7, 7]
        else:
            head = f"[{task}] {ids}   {plan.counts_text()}"
            columns = [("solve", "<")]
            widths = [7]
            if many:
                columns.append(("point", "<"))
                widths.append(plan.point_width)
            columns += [("response", "<"), ("status", "<"), ("iter", ">"), ("res", ">"), ("time", ">"), ("left", ">")]
            widths += [plan.label_width, STATUS_WIDTH, iters, 6, 7, 6]
        self._table = Table(columns, widths)
        self._say("")
        self._say(head)
        for line in self._table.header():
            self._say(line)

    def _left(self):
        """Estimated seconds left, from the mean duration of the solves so far."""
        total = self.plan.totals
        if total["primal"] is None or not self._durations:
            return None
        remaining = total["primal"] + total["adjoint"] - self.done["primal"] - self.done["adjoint"]
        return max(remaining, 0) * (sum(self._durations) / len(self._durations))

    def _row(self, token, task=None):
        """The cells of a solve's table row; ``task`` picks the table (default: the plan's)."""
        state = _state(token)
        if (task or self.plan.task) == "run_model":
            coeffs = token.get("coeffs") or {}
            return [
                token["point"],
                state,
                _iterations(token),
                _residual(token),
                fmt_number(coeffs.get("cl"), ".5f"),
                fmt_number(coeffs.get("cd"), ".5f"),
                fmt_number(coeffs.get("cm"), ".4f"),
                fmt_time(token["elapsed"]),
            ]
        if token["kind"] == "adjoint":
            solve, response = "adjoint", token.get("functional") or token["label"]
        elif token.get("fd"):
            solve, response = "primal", token["label"]
        else:
            solve, response = "primal", "-"
        cells = [solve]
        if len(self.plan.all_points) > 1:
            cells.append(token["point"])
        cells += [
            response,
            state,
            _iterations(token),
            _residual(token),
            fmt_time(token["elapsed"]),
            fmt_left(self._left()),
        ]
        return cells

    def end_table(self, legend=True):
        """Close the solve table: a blank line, and a legend line for each state that occurred."""
        if self._table is None:
            return
        self._table = None
        self._say("")
        held, self._held_warnings = self._held_warnings, []
        for text in held:
            self._say(text)
        if held:
            self._say("")
        if not legend:
            return
        lines = [
            f"cap: the {kind} stopped at its iteration cap above its floor."
            for kind in ("primal", "adjoint")
            if kind in self._capped
        ]
        for line in lines:
            self._say(line)
        if lines:
            self._say("")

    def _warn(self, found):
        """Show each SU2 warning once per run; ``logs/solver.log`` keeps every copy."""
        for line in found or ():
            if line in self._warned:
                continue
            self._warned.add(line)
            text = f"[su2] {line}   (shown once; logs/solver.log keeps every copy)"
            if self._table is None:
                self._say(text)
            else:
                self._held_warnings.append(text)

    # -- one solve ------------------------------------------------------
    def _snapshot(self):
        return {name: np.array(value, dtype=float).ravel() for name, value in self.dv_values().items()}

    def _call(self, kind=None):
        """The call the solve belongs to: a label, or the driver's counter."""
        number = self.call(kind)
        if isinstance(number, str):
            return number
        return f"call {number}" if number else "call initial"

    def _perturbation(self, point):
        """The ``FDStep`` the current DV values show, or None."""
        if self.dv_values is None or self._baseline is None:
            return None
        moved = []
        for name, value in self._snapshot().items():
            base = self._baseline.get(name)
            if base is None or base.shape != value.shape:
                return None
            for index in np.flatnonzero(value != base):
                moved.append((name, int(index), float(value[index] - base[index])))
        if len(moved) != 1:
            return None
        name, index, delta = moved[0]
        sign = 1 if delta > 0 else -1
        if name.startswith("alpha_") and name[6:].isdigit():
            number = int(name[6:])
            owners = self.plan.all_points
            owner = owners[number] if number < len(owners) else name[6:]
            return FDStep("alpha", number, sign, point, owner=owner)
        return FDStep(name, index, sign, point)

    def started(self, kind, point, functional=None, fd=False):
        """Label the solve about to run; return the token ``finished`` takes."""
        self.seq += 1
        seen = None
        plan = self.local_plan
        if kind == "adjoint":
            label, tag = adjoint_label(functional), adjoint_label(functional)
        elif fd:
            step = plan.fd[self._fd] if self._fd < len(plan.fd) else None
            self._fd += 1
            seen = self._perturbation(point)
            if seen is None and step is not None and step.point == point:
                seen = step
            if seen is not None:
                label, tag = seen.label, seen.tag
            else:
                label, tag = "FD ?", "fd"
        else:
            if self.dv_values is not None:
                self._baseline = self._snapshot()
            planned = self._plain < len(plan.primals)
            label = plan.primals[self._plain] if planned else ""
            self._plain += 1
            tag = label.replace(" ", "") if planned else UNPLANNED_TAG
            if self.call is not None and not planned:
                label = self._call(kind)
        group = kind
        call_no = None
        functional_label = None
        if self.call is not None:
            # Under run_driver a group is one optimizer call and its adjoints.
            group = self._call(kind)
            call_no = _call_number(group)
            if kind == "adjoint":
                functional_label = label
                label = f"{group}  {label}"
        token = {
            "seq": self.seq,
            "kind": kind,
            "point": point,
            "label": label,
            "functional": functional_label if functional_label is not None else (label if kind == "adjoint" else None),
            "tag": tag,
            "start": self.clock(),
            "group": group,
            "call_no": call_no,
            "fd": bool(fd) and kind == "primal",
            "step": seen if (fd and kind == "primal") else None,
        }
        console = self.console
        if console is not None and getattr(console, "solver_stdout", "log") == "discard":
            console.truncate_last_output()
        header = f"==== solve {self.seq}: {kind} {point} {label} ===="
        token["header"] = header
        note = getattr(console, "solve_started", None) or getattr(console, "solver_note", None)
        if note is not None:
            note(header)
        return token

    def finished(self, token, history=None, error=None, target=None, limit=None, archive=None, warnings=()):
        """Print the solve's row, marked ``failed`` or ``cap``, and keep its history.

        ``target`` is the cfg's ``CONV_RESIDUAL_MINVAL`` and ``limit`` its
        ``ITER``; the row reads the solve's iterations, final residual and
        coefficients from ``history``. ``archive`` is the point's solver-log
        path, which the console fills from ``solver.log``; ``warnings`` are
        the SU2 warnings the solve printed. Inside an optimizer call a solve
        waits for the call's block. Returns the solve's record, which the
        caller's ``PointSink`` writes.
        """
        kind = token["kind"]
        elapsed = self.clock() - token["start"]
        close = getattr(self.console, "solve_finished", None)
        found = list(warnings)
        if close is not None:
            found += [w for w in (close(error is None, archive=archive) or []) if w not in found]
        conv = _convergence(history, target, limit)
        coeffs = read_coefficients(history) if kind == "primal" and history else None
        token.update(elapsed=elapsed, error=error, convergence=conv, coeffs=coeffs, warnings=found)
        self._warn(found)
        self._place(token)
        drift = base = fd_identity = None
        if kind == "primal" and error is None:
            drift = read_history_drift(history)
            if token["fd"]:
                step = token["step"]
                if step is not None:
                    key = (step.group, step.index, step.sign, token["point"])
                    base = self._base_drift.get(token["point"])
                    self.fd_drift[key] = (drift, base)
                    fd_identity = {"group": step.group, "index": step.index, "sign": step.sign}
            else:
                self._base_drift[token["point"]] = drift
        if self.solves_dir is not None and history and os.path.isfile(history):
            os.makedirs(self.solves_dir, exist_ok=True)
            name = f"{token['seq']:04d}_{kind}_{token['point']}_{token['tag']}.csv"
            shutil.copyfile(history, os.path.join(self.solves_dir, name))
        return self._record(token, drift, base, fd_identity)

    @staticmethod
    def _record(token, drift, base, fd_identity):
        """The JSON-serializable record of a finished solve (``PointSink.write``)."""
        conv = token["convergence"]
        error = token["error"]
        coeffs = token.get("coeffs") or {}
        return {
            "seq": token["seq"],
            "kind": token["kind"],
            "label": token["label"],
            "group": token["group"],
            "call": token["call_no"],
            "functional": token["functional"],
            "status": "ok" if error is None else "FAILED",
            "cap": bool(conv[3]) if conv is not None else False,
            "iters": conv[0] if conv is not None else None,
            "residual": conv[1] if conv is not None else None,
            "floor": conv[2] if conv is not None else None,
            "field": conv[4] if conv is not None else None,
            "elapsed_s": token["elapsed"],
            "error": None if error is None else _reason(error),
            "cl": coeffs.get("cl"),
            "cd": coeffs.get("cd"),
            "cm": coeffs.get("cm"),
            "warnings": list(token.get("warnings") or ()),
            "drift": drift,
            "base_drift": base,
            "fd_solve": token["fd"],
            "fd": fd_identity,
        }

    # -- what the tasks ask after a solve -----------------------------------
    def last_solve(self, point):
        """The latest primal of ``point`` as ``{state, iterations, residual, elapsed, coeffs}``, or None."""
        token = self._last.get(point)
        if token is None:
            return None
        conv = token.get("convergence")
        return {
            "state": _state(token),
            "iterations": None if conv is None else conv[0],
            "residual": None if conv is None else conv[1],
            "floor": None if conv is None else conv[2],
            "elapsed": token["elapsed"],
            "coeffs": token.get("coeffs") or {},
        }

    def failed_point(self):
        """The point of the first solve that failed, or None."""
        return None if self._failed is None else self._failed["point"]

    def failure_text(self):
        """``<point> <reason>`` of the first solve that failed, or None."""
        token = self._failed
        if token is None:
            return None
        conv = token.get("convergence")
        what = "primal" if token["kind"] == "primal" else f"{token.get('functional') or token['label']} adjoint"
        lead = token["point"] if token["kind"] == "primal" else f"{token['point']} {what}"
        if conv is not None and conv[3]:
            residual = "" if conv[1] is None else f" at {conv[4] or 'the residual'} {conv[1]:.2f}"
            floor = "" if conv[2] is None else f", floor {conv[2]:g}"
            return f"{lead} stopped at its cap ({conv[0]} it){residual}{floor}"
        return f"{lead} {_reason(token['error'])}"

    # -- placing a finished solve ------------------------------------------
    def _place(self, token):
        """Print a finished solve as a row, or hold it for its call or the end."""
        kind, group, point = token["kind"], token["group"], token["point"]
        self.done[kind] += 1
        if token.get("error") is not None and self._failed is None:
            self._failed = token
        if _state(token) == "cap":
            self._capped.add(kind)
        if kind == "primal":
            self._last[point] = token
        if self.silent:
            return
        self._durations.append(token["elapsed"])
        numbered = self.call is not None and token["call_no"] is not None
        if numbered and kind == "adjoint":
            self._adjoints.setdefault(group, {}).setdefault(point, {})[token["functional"]] = token
        elif numbered and kind == "primal" and (token.get("remote") or self._call_solves is not None):
            if not token.get("remote"):
                self._call_solves.append(token)
            self._primals.setdefault(group, {})[point] = token
        elif self.call is not None and kind == "primal" and group == "final":
            self._finals.append(token)
        elif self._table is not None:
            self._say(self._table.row(self._row(token)))

    # -- other points' solves -----------------------------------------------
    def drain(self):
        """Take the records the other point roots have written; print or hold them.

        Non-blocking, no MPI. Called at the boundaries where every rank has
        passed the solves in question (after a gather or a broadcast).
        Records of this rank's own points are already known and skipped.
        """
        if self.inbox is None:
            return
        order = {point: i for i, point in enumerate(self.plan.all_points)}
        fresh = [r for r in self.inbox.drain() if r.get("point") not in self.local_points]
        fresh.sort(key=lambda r: (r.get("kind") != "primal", order.get(r.get("point"), len(order))))
        for record in fresh:
            self._ingest(record)

    def _ingest(self, record):
        """Make another point's finished solve part of this reporter's state."""
        kind, point = record["kind"], record["point"]
        conv = None
        if record.get("iters") is not None:
            conv = (
                record["iters"],
                record.get("residual"),
                record.get("floor"),
                bool(record.get("cap")),
                record.get("field"),
            )
        token = {
            "kind": kind,
            "point": point,
            "label": record.get("label", ""),
            "functional": record.get("functional"),
            "group": record.get("group") or kind,
            "call_no": record.get("call"),
            "error": record.get("error") if record.get("status") == "FAILED" else None,
            "convergence": conv,
            "coeffs": {key: record.get(key) for key in ("cl", "cd", "cm")} if kind == "primal" else None,
            "elapsed": float(record.get("elapsed_s") or 0.0),
            "fd": bool(record.get("fd_solve")),
            "remote": True,
        }
        if kind == "primal" and record.get("status") == "ok" and record.get("fd"):
            fd = record["fd"]
            self.fd_drift[(fd["group"], fd["index"], fd["sign"], point)] = (
                record.get("drift"),
                record.get("base_drift"),
            )
        self._warn(record.get("warnings"))
        self._place(token)

    # -- optimizer calls (run_driver) -------------------------------------
    def call_started(self, entry=None):
        """An optimizer call begins: print the grid a major iteration waits for, hold the primals."""
        self.drain()
        self._flush_grids()
        for group in list(self._primals)[:-KEPT_CALLS]:
            del self._primals[group]
        for group in list(self._adjoints)[:-KEPT_CALLS]:
            del self._adjoints[group]
        self._call_solves = []

    def call_ended(self, entry):
        """A call that failed prints one line naming the point and the reason.

        ``entry`` is the ``IterationSnapshotter`` call record (``call``,
        ``status``, ``reason``, ``objective``). A successful call prints
        nothing; a major iteration prints its block (``IterationPrinter``).
        """
        self.drain()
        self._call_solves = None
        number = entry["call"]
        group = f"call {number}"
        cells = self._primals.get(group, {})
        error = next((t["error"] for t in cells.values() if t["error"] is not None), None)
        if entry.get("status") != "failed" and error is None:
            return
        reason = entry.get("reason") or (_reason(error) if error is not None else "")
        reason = str(reason).splitlines()[0] if reason else "failed"
        self._say(f"call {number} failed: {reason}")

    def call_primals(self, number):
        """``{point: primal}`` of optimizer call ``number``, as far as they are known."""
        self.drain()
        return dict(self._primals.get(f"call {number}", {}))

    def expect_grid(self, number):
        """The block of call ``number`` is printed; its adjoint grid follows once its adjoints ran."""
        self._grids.append(f"call {number}")

    def _flush_grids(self):
        """Print the adjoint grid of each major iteration that waits for one."""
        grids, self._grids = self._grids, []
        for group in grids:
            by_point = self._adjoints.pop(group, None)
            if by_point:
                for line in self._grid_lines(by_point):
                    self._say(line)

    def _grid_lines(self, by_point):
        """``adjoints (iterations / minutes)``: points down, functionals across, a blank where no solve ran."""
        names = []
        for point in self.plan.all_points:
            names += [f for f in by_point.get(point, {}) if f not in names]
        columns = [("point", "<")] + [(name, ">") for name in names]
        rows, capped = [], False
        for point in self.plan.all_points:
            cells = by_point.get(point, {})
            row = [point]
            for name in names:
                token = cells.get(name)
                if token is None:
                    row.append("")
                    continue
                state = _state(token)
                capped = capped or state == "cap"
                prefix = "" if state == "ok" else f"{state} "
                row.append(f"{prefix}{_iterations(token)}/{token['elapsed'] / 60.0:.0f}")
            rows.append(row)
        lines = ["  adjoints (iterations / minutes)", *render_table(columns, rows, indent=2)]
        if capped:
            lines += ["", "  cap: the adjoint stopped at its iteration cap above its floor."]
        return [*lines, ""]

    def finish_calls(self):
        """The driver is done: print what the calls still hold (idempotent)."""
        self.drain()
        self._flush_grids()
        finals, self._finals = self._finals, []
        if finals:
            by_point = {t["point"]: t for t in finals}
            ordered = [by_point[p] for p in self.plan.all_points if p in by_point]
            rows = [self._row(token, "run_model") for token in ordered]
            self._say(f"[final] points {' '.join(t['point'] for t in ordered)}   re-run at the optimized design")
            for line in render_table(_POINT_COLUMNS, rows):
                self._say(line)
            self._say("")

    def finish_task(self):
        """The task is done: take the last records and print everything held."""
        self.finish_calls()
        self.end_table(legend=False)

    # -- finite-difference resolution -------------------------------------
    def fd_resolution(self, group, index, point, column, step, form):
        """Smallest derivative difference this run's FD can resolve, or None.

        From the drift of ``column`` over the last ``FD_DRIFT_WINDOW``
        iterations of the solves the difference used: central
        ``(d+ + d-) / 2h``, forward ``(d+ + d0) / h``, backward
        ``(d- + d0) / h``, d0 being the plain primal before the step. Returns
        0.0 when the step ran at other points but not at ``point`` (OpenMDAO
        did not re-solve it, so its value is exact), and None when the step
        or a drift is unknown, or when ``point`` belongs to another rank and
        the plan expects its solve but no record of it has arrived.
        """
        signs = FD_SIGNS.get(form)
        if signs is None or not step:
            return None
        ran = {key for key in self.fd_drift if key[:2] == (group, index)}
        if not ran:
            return None
        if not any(key[3] == point for key in ran):
            if point not in self.local_points and self._expects(group, index, point):
                return None
            return 0.0

        def drift(sign, base=False):
            entry = self.fd_drift.get((group, index, sign, point))
            if entry is None:
                return None
            record = entry[1] if base else entry[0]
            return None if record is None else record.get(column)

        if form == "central":
            parts, divisor = [drift(1), drift(-1)], 2.0 * step
        else:
            sign = signs[0]
            parts, divisor = [drift(sign), drift(sign, base=True)], step
        if any(part is None for part in parts):
            return None
        return float(sum(parts) / divisor)

    def _expects(self, group, index, point):
        """Whether the plan has ``point`` re-solving this DV entry."""
        return any(s.group == group and s.index == index and s.point == point for s in self.plan.fd)


#: Columns of a table of points: ``run_model`` rows and the final re-run.
_POINT_COLUMNS = [
    ("point", "<"),
    ("status", "<"),
    ("iter", ">"),
    ("res", ">"),
    ("C_L", ">"),
    ("C_D", ">"),
    ("C_M", ">"),
    ("time", ">"),
]


def drain_progress(progress, finish_calls=False):
    """Read the other points' finished solves, at a world-level boundary (no MPI call)."""
    if progress is None:
        return
    if finish_calls:
        progress.finish_calls()
    else:
        progress.drain()


# -------------------------------------------------------------- constraints


def constraint_state(value, lower=None, upper=None, equals=None, tolerance=1.0e-5):
    """``(margin, state)`` of a constraint value.

    The margin is the signed distance to the nearest bound, positive inside
    the feasible set (an equality's is ``value - equals``). ``state`` reads
    ``met``, ``met, slack``, ``met, on bound`` or ``violated``; an equality is
    ``met`` within its tolerance. ``tolerance`` is relative to
    ``max(1, |bound|)``.
    """
    if equals is not None:
        margin = value - equals
        return margin, "met" if abs(margin) <= tolerance * max(1.0, abs(equals)) else "violated"
    margins = []
    if lower is not None:
        margins.append((value - lower, lower))
    if upper is not None:
        margins.append((upper - value, upper))
    margin, bound = min(margins, key=lambda pair: pair[0])
    band = tolerance * max(1.0, abs(bound))
    if margin < -band:
        return margin, "violated"
    return margin, "met, on bound" if abs(margin) <= band else "met, slack"


def _bound_text(lower, upper, equals):
    if equals is not None:
        return f"= {equals:g}"
    if lower is not None and upper is not None:
        return f"in [{lower:g}, {upper:g}]"
    return f">= {lower:g}" if lower is not None else f"<= {upper:g}"


def constraint_rows(responses, prefix, values, tolerance=1.0e-5):
    """Table rows ``[name, value, margin, state]`` of the run's constraints.

    ``responses`` are ``(path, kind, kwargs)``; ``values`` maps a path to its
    value (an array: the entry with the smallest margin is shown).
    """
    rows = []
    for path, kind, kwargs in responses:
        if kind == "objective" or path not in values:
            continue
        lower, upper, equals = (kwargs.get(k) for k in ("lower", "upper", "equals"))
        entries = np.asarray(values[path], dtype=float).ravel()
        scored = [(constraint_state(v, lower, upper, equals, tolerance), v) for v in entries]
        (margin, state), value = min(scored, key=lambda item: abs(item[0][0]) if equals is not None else item[0][0])
        text = "0.0" if margin == 0 else f"{margin:+.1e}"
        name = f"{readable_response(path, prefix)} {_bound_text(lower, upper, equals)}"
        rows.append([name, f"{value:.6g}", text, state])
    return rows


class IterationPrinter:
    """Console blocks of ``run_driver``'s major iterations.

    ``IterationSnapshotter`` calls ``call_started`` and ``call_ended`` around
    every function evaluation, which ``progress`` turns into a failure line
    where a call failed, and ``major`` once a call is classified as a major
    iteration: a ``major <n>   call <c>`` line with the objective and its
    change from the baseline, a table of points, a table of constraints,
    the design variables at their bounds, and (once the call's adjoints ran)
    a grid of the adjoint solves.
    """

    def __init__(self, cfg, terminal, progress=None, responses=(), prefix="", tolerance=1.0e-5):
        self.cfg = cfg
        self._term = terminal
        self.progress = progress
        self.responses = list(responses)
        self.prefix = prefix
        self.tolerance = tolerance
        self._baseline_cds = None
        self._baseline_objective = None

    def set_baseline(self, cds):
        self._baseline_cds = list(cds) if cds is not None else None

    def call_started(self, entry):
        if self.progress is not None:
            self.progress.call_started(entry)

    def call_ended(self, entry):
        if self.progress is not None:
            self.progress.call_ended(entry)

    def _say(self, line=""):
        if self.progress is not None:
            self.progress.say(line)
        else:
            print(line, file=self._term, flush=True)

    def _point_rows(self, entry, cds, cls, alphas):
        tokens = self.progress.call_primals(entry["call"]) if self.progress is not None else {}
        rows = []
        for i, p in enumerate(self.cfg.points):
            token = tokens.get(p.id)
            conv = token.get("convergence") if token else None
            rows.append(
                [
                    p.id,
                    f"{p.mach:.2f}",
                    f"{alphas[i]:.4f}",
                    f"{cls[i]:.6f}",
                    f"{cds[i]:.6f}",
                    "-" if conv is None else str(conv[0]),
                    "-" if conv is None else fmt_residual(conv[1]),
                    "-" if token is None else fmt_time(token["elapsed"]),
                ]
            )
        return rows

    def major(self, entry):
        if self._term is None and self.progress is None:
            return
        cds, cls, alphas = entry.get("summary_points") or (None, None, None)
        objective = entry.get("objective")
        if self._baseline_objective is None:
            self._baseline_objective = objective
        if self._baseline_cds is None and cds is not None:
            # Without a trimmed baseline, major 0 (the starting design) is it.
            self._baseline_cds = list(cds)
        line = f"major {entry['major_iteration']}   call {entry['call']}"
        if objective is not None:
            line += f"   obj {objective:.6e}"
            base = self._baseline_objective
            if entry["major_iteration"] == 0 or base is None:
                line += "  (baseline)"
            elif base:
                line += f"  ({(objective / base - 1.0) * 100:+.2f}% vs baseline)"
        if self.progress is not None:
            line += f"   elapsed {fmt_elapsed(self.progress.elapsed())}"
        self._say(line)
        self._say("")
        if cds is not None:
            columns = [
                ("point", "<"),
                ("M", ">"),
                ("alpha", ">"),
                ("C_L", ">"),
                ("C_D", ">"),
                ("iter", ">"),
                ("res", ">"),
                ("time", ">"),
            ]
            for text in render_table(columns, self._point_rows(entry, cds, cls, alphas), indent=2):
                self._say(text)
            self._say("")
        rows = constraint_rows(self.responses, self.prefix, entry.get("constraint_values") or {}, self.tolerance)
        if rows:
            self._say("  constraints")
            for text in render_table([("name", "<"), ("value", ">"), ("margin", ">"), ("state", "<")], rows, indent=2):
                self._say(text)
            self._say("")
        norms = entry.get("dv_norms")
        if norms is not None:
            _n_dv, dv_norm, _dv_max, at_bound, n_total = norms
            self._say(f"  DVs at bound {at_bound}/{n_total}   ||x|| {dv_norm:.2e}")
            self._say("")
        if self.progress is not None:
            self.progress.expect_grid(entry["call"])
