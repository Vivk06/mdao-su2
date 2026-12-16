"""Per-instance output capture around the frozen SU2 component interface."""

import hashlib
import math
import os
import shutil
from contextlib import contextmanager, nullcontext
from types import MethodType

import numpy as np
import openmdao.api as om
from openmdao.drivers.pyoptsparse_driver import UserRequestedException
from su2live.history import read_history_tail
from su2plot.vtu import vtu_to_csv, write_unstructured

from ...config.design_start import ARTIFACTS, RESTART_TAG
from ...solver.cfg_file import cfg_value
from .console import PointSink, point_solver_log, redirect_stdout_fd


class DriverStopError(UserRequestedException):
    """The optimizer must stop: its first design failed or it proposed NaN.

    Raised inside the model, OpenMDAO returns it as ``fail = 2``. From then
    on the driver wrapper answers every optimizer request at once with NaN
    and ``fail = 2``, without running the model or SU2: IPOPT and SNOPT stop
    at their next callback, and SLSQP, which ignores the flag, runs out its
    iterations in milliseconds. The optimizer returns normally, so it closes
    its history and releases the other ranks; OpenMDAO's final re-run then
    raises the stop on every rank, and ``run_driver`` reports it in place of
    anything OpenMDAO stored on the way. ``reported`` and ``exit_code`` let
    the console and ``run/task.py`` print its one-line message without a
    traceback.
    """

    reported = True
    exit_code = 1


def solver_components(model):
    """Every SU2 component under ``model``: it runs adjoints and names its cfgs."""
    for component in model.system_iter(include_self=True, recurse=True):
        if not hasattr(component, "_run_adjoint") or not hasattr(component, "options"):
            continue
        try:
            component.options["adjoint_cfg"]
            component.options["primal_cfg"]
        except KeyError, AttributeError:
            continue
        yield component


def component_point_id(component, cfg):
    """The point a component solves, from its generated cfg file name.

    ``cfg_name`` ends in ``_<point>.cfg``; the longest matching ID wins, so
    ``cruise_hi`` is not read as ``cruise`` or ``hi``.
    """
    name = os.path.basename(component.options["primal_cfg"])
    suffixed = [point.id for point in cfg.points if name.endswith(f"_{point.id}.cfg")]
    if suffixed:
        return max(suffixed, key=len)
    for point in cfg.points:
        if f"_{point.id}." in name or f"_{point.id}_" in name:
            return point.id
    return cfg.points[0].id


def _stage(snapshotter, objective, point, cfg):
    from .driver_recording import stage_name
    from .run_directory import adjoint_stage_name

    return os.path.join(
        snapshotter.rundir.evaluations, snapshotter.current, stage_name(adjoint_stage_name(objective), point, cfg)
    )


def _copy(source, destination):
    if os.path.isfile(source):
        shutil.copy2(source, destination)
        return True
    return False


def _wrap_driver(driver, snapshotter, state):
    """Mark the optimizer's function and gradient requests for the snapshotter.

    Instance overrides of ``_objfunc`` and ``_gradfunc``: pyOptSparse calls
    them through ``WeakMethodWrapper``, which looks the method up by name.
    Once ``state['stop']`` is set they return NaN with ``fail = 2`` at once
    (see ``DriverStopError``). Returns the restore function.
    """
    if driver is None or not hasattr(driver, "_objfunc"):
        return lambda: None
    objfunc, gradfunc = driver._objfunc, driver._gradfunc
    template = {}  # the shape of the last function values returned

    def wrapped_objfunc(dv_dict):
        if state["stop"] is not None and template:
            return {name: np.full_like(value, np.nan) for name, value in template.items()}, 2
        snapshotter.start_call(dv_dict)
        try:
            funcs, fail = objfunc(dv_dict)
        finally:
            snapshotter.end_call()
        template.clear()
        template.update({name: np.array(value, dtype=float) for name, value in funcs.items()})
        return funcs, fail

    def wrapped_gradfunc(dv_dict, func_dict):
        if state["stop"] is not None:
            return {
                name: {dv: np.full((np.size(value), np.size(dv_value)), np.nan) for dv, dv_value in dv_dict.items()}
                for name, value in func_dict.items()
            }, 2
        snapshotter.gradient_requested(dv_dict)
        return gradfunc(dv_dict, func_dict)

    driver._objfunc = wrapped_objfunc
    driver._gradfunc = wrapped_gradfunc

    def restore():
        driver.__dict__.pop("_objfunc", None)
        driver.__dict__.pop("_gradfunc", None)

    return restore


def _wrap_analysis_errors(driver, snapshotter):
    """Record any ``AnalysisError`` of the model as a failure of the current call.

    pyOptSparse's ``_objfunc`` catches it around ``_run_solve_nonlinear`` and
    returns ``fail = 1``. An error outside the SU2 components (objective
    domain, geometry, mesh) would otherwise leave the call marked ``ok``, so
    the call is marked failed before the recorder's ``take()`` runs.
    ``call_failed`` keeps the first failure. Returns the restore function.
    """
    if driver is None or not hasattr(driver, "_run_solve_nonlinear"):
        return lambda: None
    run = driver._run_solve_nonlinear

    def wrapped_run():
        try:
            return run()
        except om.AnalysisError as exc:
            snapshotter.call_failed(str(exc))
            raise

    driver._run_solve_nonlinear = wrapped_run

    def restore():
        driver.__dict__.pop("_run_solve_nonlinear", None)

    return restore


def install_solve_hooks(prob, cfg, rundir, snapshotter):
    """Capture each adjoint before shared SU2 names are overwritten.

    Instance overrides keep ``aero_comp.py`` and its derived components frozen.
    """
    saved = []
    state = {"stop": None}
    driver = getattr(prob, "driver", None)
    restore_driver = _wrap_driver(driver, snapshotter, state)
    restore_analysis = _wrap_analysis_errors(driver, snapshotter)

    def refuse_non_finite(component, inputs):
        """Stop before SU2 sees a non-finite design: it aborts the MPI job."""
        if all(np.all(np.isfinite(inputs[name])) for name in ("x_aero", "alpha") if name in inputs):
            return
        point = component_point_id(component, cfg)
        if state["stop"] is None:
            state["stop"] = DriverStopError(
                f"The optimizer proposed a non-finite design at {point}; SU2 was "
                f"not called. An earlier evaluation failed: see logs/progress.log."
            )
            snapshotter.call_failed(state["stop"])
        raise state["stop"]

    for component in solver_components(prob.model):
        original = component._run_adjoint
        original_compute = component.compute
        original_response = getattr(component, "_run_response_adjoint", None)
        solved = [False]  # this point has had one successful primal

        def wrapped_compute(self, inputs, outputs, _original=original_compute, _solved=solved):
            point = component_point_id(self, cfg)
            if state["stop"] is not None:
                raise state["stop"]  # OpenMDAO's final re-run after a stop
            refuse_non_finite(self, inputs)
            try:
                result = _original(inputs, outputs)
            except om.AnalysisError as exc:
                snapshotter.call_failed(f"{point}: {exc}")
                if _solved[0]:
                    raise  # a line-search step failed; the optimizer backs off
                state["stop"] = DriverStopError(
                    f"The first primal at {point} failed ({exc}); the optimizer cannot "
                    f"start from a failed design. Converge it (for example a larger "
                    f"[solver.primal] iter)."
                )
                raise state["stop"] from exc
            _solved[0] = True
            return result

        def wrapped(self, objective, inputs, _original=original):
            refuse_non_finite(self, inputs)
            result = _original(objective, inputs)
            capture(self, objective, inputs, result)
            return result

        def wrapped_response(self, record, inputs, _original=original_response):
            refuse_non_finite(self, inputs)
            result = _original(record, inputs)
            capture(self, record.functional, inputs, result)
            return result

        component._run_adjoint = MethodType(wrapped, component)
        component.compute = MethodType(wrapped_compute, component)
        if original_response is not None:
            component._run_response_adjoint = MethodType(wrapped_response, component)
        saved.append((component, original, original_compute, original_response))

    def capture(self, objective, inputs, result):
        """Rank 0: copy one adjoint's files into the current call folder."""
        if self.comm.rank != 0 or snapshotter.current is None:
            return
        point = component_point_id(self, cfg)
        directory = _stage(snapshotter, objective, point, cfg)
        os.makedirs(directory, exist_ok=True)
        suffix = f"_{point}"
        work = rundir.workdir
        _copy(os.path.join(work, f"history_adj{suffix}.csv"), os.path.join(directory, ARTIFACTS["history"]))
        surface = os.path.join(work, f"surface_adjoint{suffix}.vtu")
        if _copy(surface, os.path.join(directory, ARTIFACTS["surface"])):
            vtu_to_csv(os.path.join(directory, ARTIFACTS["surface"]), os.path.join(directory, "surface.csv"))
        from .run_directory import keep_volume

        if keep_volume(snapshotter.snapshots):
            _copy(os.path.join(work, f"adjoint{suffix}.vtu"), os.path.join(directory, ARTIFACTS["volume"]))
        tag = {**RESTART_TAG, **cfg.registry.restart_tags}.get(str(objective).upper(), str(objective).lower())
        for source in (f"restart_adj{suffix}_{tag}.dat", f"restart_adj{suffix}.dat"):
            if _copy(os.path.join(work, source), os.path.join(directory, ARTIFACTS["restart"])):
                break
        from ...solver.cfg_file import derive_cfg
        from ...solver.response_catalog import adjoint_overrides

        derive_cfg(
            self.options["adjoint_cfg"],
            os.path.join(directory, ARTIFACTS["config"]),
            adjoint_overrides(objective, self.options["adjoint_cfg"], cfg.registry),
        )
        djdx, djdalpha = result
        coords = np.asarray(inputs["x_aero"]).reshape(-1, self._ndim)
        sens = np.asarray(djdx).reshape(-1, self._ndim)
        write_unstructured(
            os.path.join(directory, "sensitivity.vtu"),
            coords,
            [],
            np.empty(0, dtype=int),
            point_data={"Sensitivity": np.pad(sens, ((0, 0), (0, 3 - self._ndim)))},
        )
        vtu_to_csv(os.path.join(directory, "sensitivity.vtu"), os.path.join(directory, "sensitivity.csv"))
        digest = hashlib.sha1(np.asarray(inputs["x_aero"]).tobytes()).hexdigest()
        snapshotter.adjoint_done(objective, point, djdalpha, digest)

    def restore():
        for component, original, original_compute, original_response in saved:
            component._run_adjoint = original
            component.compute = original_compute
            if original_response is not None:
                component._run_response_adjoint = original_response
        restore_driver()
        restore_analysis()

    restore.state = state  # run_driver re-raises state['stop'] after the driver
    return restore


def _history_path(cfg_path, default):
    stem = (cfg_value(cfg_path, "CONV_FILENAME") or default).strip()
    return stem if stem.endswith(".csv") else f"{stem}.csv"


def _limits(cfg_path):
    """``(CONV_RESIDUAL_MINVAL, ITER)`` of a cfg, each None when absent."""

    def number(key, kind):
        try:
            return kind(float(cfg_value(cfg_path, key)))
        except TypeError, ValueError:
            return None

    return number("CONV_RESIDUAL_MINVAL", float), number("ITER", int)


class SolveConvergence:
    """Per (kind, point, functional): solve count, last iterations and residual."""

    def __init__(self):
        self.entries = {}

    def note(self, kind, point, functional, history):
        key = (kind, point, functional)
        entry = self.entries.setdefault(key, {"solves": 0})
        entry["solves"] += 1
        tail = read_history_tail(history)
        if tail is None:
            return
        iterations, field, residual = tail
        entry.update(iterations=iterations, residual_field=field, final_residual=residual)
        if residual is not None and math.isfinite(residual):
            worst = entry.get("worst_final_residual")
            entry["worst_final_residual"] = residual if worst is None else max(worst, residual)

    def record(self, comm=None):
        """The JSON block; collective when ``comm`` spans several ranks."""
        entries = dict(self.entries)
        if comm is not None and getattr(comm, "size", 1) > 1:
            for part in comm.allgather(self.entries):
                entries.update(part)
        out = {}
        for (kind, point, functional), entry in sorted(
            entries.items(), key=lambda item: tuple(str(k) for k in item[0])
        ):
            target = out.setdefault(kind, {})
            if functional is None:
                target[point] = entry
            else:
                target.setdefault(point, {})[functional] = entry
        return out


class _Solve:
    """Report one solve to ``progress`` around the original call."""

    def __init__(
        self,
        progress,
        kind,
        point,
        functional=None,
        fd=False,
        limits=(None, None),
        sink=None,
        stdout=None,
        archive=None,
    ):
        self.progress, self.args = progress, (kind, point, functional, fd)
        self.limits = limits
        self.sink = sink
        self.stdout = stdout
        self.archive = archive
        self.found = []
        self.token = None
        self.error = None

    def __enter__(self):
        if self.progress is not None:
            self.token = self.progress.started(*self.args)
        return self

    def __exit__(self, *exc):
        return False

    def solver_stdout(self):
        """The context that routes the solver's stdout: a point log, or none."""
        if self.stdout is None:
            return nullcontext()
        header = self.token["header"] if self.token is not None else None
        return redirect_stdout_fd(self.stdout, header, found=self.found)

    def done(self, history):
        if self.token is not None:
            target, limit = self.limits
            record = self.progress.finished(
                self.token,
                history,
                error=self.error,
                target=target,
                limit=limit,
                archive=self.archive,
                warnings=self.found,
            )
            if self.sink is not None:
                self.sink.write(record)


def _execute(solve, original, args, root, note, history):
    """Run ``original`` inside ``solve``; a root records the solve however it ends."""
    with solve:
        try:
            with solve.solver_stdout():
                return original(*args)
        except BaseException as exc:
            solve.error = exc
            raise
        finally:
            if root:
                note()
                solve.done(history)


@contextmanager
def track_solve_convergence(model, cfg, progress=None, run_root=None, attempt=""):
    """Yield a ``SolveConvergence`` filled by every solve run inside the block.

    ``progress`` is told when each solve starts and finishes on every point
    root (it prints on world rank 0 only). With ``run_root``, each point root
    also appends the solve's record to ``logs/points/<point>.jsonl`` under
    ``attempt``, and a point root other than world rank 0 sends the solver's
    stdout to ``logs/points/<point>.solver.log`` during the solve; world rank 0's
    solves are archived to the same file from ``solver.log``.
    """
    tracker = SolveConvergence()
    installed = []
    sinks = []
    world_root = getattr(getattr(model, "comm", None), "rank", 0) == 0
    systems = solver_components(model) if hasattr(model, "system_iter") else ()
    for component in systems:
        point = component_point_id(component, cfg)
        primal_history = _history_path(component.options["primal_cfg"], "history")
        adjoint_history = _history_path(component.options["adjoint_cfg"], "history_adj")
        primal_limits = _limits(component.options["primal_cfg"])
        adjoint_limits = _limits(component.options["adjoint_cfg"])
        root = component.comm.rank == 0
        report = progress if root else None
        sink = None
        stdout = archive = None
        if root and run_root is not None:
            sink = PointSink(run_root, point, attempt)
            sinks.append(sink)
            if world_root:
                archive = point_solver_log(run_root, point)
            else:
                stdout = point_solver_log(run_root, point)

        def compute(
            self,
            inputs,
            outputs,
            _original=component.compute,
            _point=point,
            _history=primal_history,
            _root=root,
            _report=report,
            _limits=primal_limits,
            _sink=sink,
            _stdout=stdout,
            _archive=archive,
        ):
            fd = bool(getattr(self, "under_approx", False))
            solve = _Solve(
                _report, "primal", _point, fd=fd, limits=_limits, sink=_sink, stdout=_stdout, archive=_archive
            )
            return _execute(
                solve,
                _original,
                (inputs, outputs),
                _root,
                lambda: tracker.note("primal", _point, None, _history),
                _history,
            )

        def run_adjoint(
            self,
            objective,
            inputs,
            _original=component._run_adjoint,
            _point=point,
            _history=adjoint_history,
            _root=root,
            _report=report,
            _limits=adjoint_limits,
            _sink=sink,
            _stdout=stdout,
            _archive=archive,
        ):
            solve = _Solve(
                _report, "adjoint", _point, str(objective), limits=_limits, sink=_sink, stdout=_stdout, archive=_archive
            )
            return _execute(
                solve,
                _original,
                (objective, inputs),
                _root,
                lambda: tracker.note("adjoint", _point, str(objective), _history),
                _history,
            )

        names = ["compute", "_run_adjoint"]
        wrappers = [compute, run_adjoint]
        if hasattr(component, "_run_response_adjoint"):

            def run_response(
                self,
                record,
                inputs,
                _original=component._run_response_adjoint,
                _point=point,
                _history=adjoint_history,
                _root=root,
                _report=report,
                _limits=adjoint_limits,
                _sink=sink,
                _stdout=stdout,
                _archive=archive,
            ):
                functional = str(record.functional)
                solve = _Solve(
                    _report, "adjoint", _point, functional, limits=_limits, sink=_sink, stdout=_stdout, archive=_archive
                )
                return _execute(
                    solve,
                    _original,
                    (record, inputs),
                    _root,
                    lambda: tracker.note("adjoint", _point, functional, _history),
                    _history,
                )

            names.append("_run_response_adjoint")
            wrappers.append(run_response)
        for name, wrapper in zip(names, wrappers):
            had = name in component.__dict__
            installed.append((component, name, had, component.__dict__.get(name)))
            setattr(component, name, MethodType(wrapper, component))
    try:
        yield tracker
    finally:
        for sink in sinks:
            sink.close()
        for component, name, had, previous in reversed(installed):
            if had:
                setattr(component, name, previous)
            else:
                component.__dict__.pop(name, None)
