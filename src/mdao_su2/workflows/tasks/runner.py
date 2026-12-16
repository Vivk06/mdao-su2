"""Task dispatch: turn a validated RunConfig into a completed run."""

import os
import signal
import time

import numpy as np

from ...base.errors import ConfigError, GateError
from ...config.design_start import read_start, seed_lines, seed_plan, seed_solutions, start_lines
from ...config.execution_settings import TASKS
from ...records.output.console import PointInbox, SolverConsole, run_banner, setup_blocks, show_warnings_once
from ...records.output.results import write_results
from ...records.output.run_directory import clear_stale_solutions, finish, keep_final, make_run_dir, mark_stopped
from ...records.output.solve_hooks import track_solve_convergence
from ...records.output.solve_progress import Progress, plan_task
from ...solver import cfg_file as cfggen
from ..model.problem import build_problem, gather_coeffs, gather_diagnostics
from ..verification.check_totals import check_totals
from .compute_totals import compute_totals
from .polar import polar
from .run_driver import run_driver
from .run_model import run_model
from .trim import trim

__all__ = [
    "HANDLERS",
    "run",
    "execute",
    "prepare",
    "failure_lines",
]

#: The handler each ``[execution] task`` runs: ``handler(prob, cfg, rank0, console=, rundir=, progress=)``.
HANDLERS = {
    "run_model": run_model,
    "trim": trim,
    "compute_totals": compute_totals,
    "check_totals": check_totals,
    "run_driver": run_driver,
    "polar": polar,
}
assert set(HANDLERS) == set(TASKS), "every task has exactly one handler"


def prepare(cfg, comm=None, argv=None):
    """Create the run directory, generate the per-point cfgs, enter ``work/``."""
    rank0 = comm is None or comm.rank == 0
    rd = make_run_dir(cfg, comm=comm, argv=argv)
    if rank0:
        # First on the terminal and at the top of logs/progress.log.
        banner = "\n".join(run_banner(cfg, rd, 1 if comm is None else comm.size))
        print(banner, flush=True)
        _log_progress(rd, banner)
    pairs = cfggen.generate_point_cfgs(cfg, rd.su2_cfg, comm=comm, relative_to=rd.workdir)
    if rank0:
        lines = setup_blocks(cfg, rd, pairs)
        extra = []
        start = read_start(cfg)
        if start is not None:
            extra += start_lines(start)
        if cfg.restart.seed:
            extra += seed_lines(seed_plan(cfg))
        if extra:
            lines += ["", *extra]
        # The console's progress.log tee opens later; the log keeps these too.
        print("\n".join(lines), flush=True)
        _log_progress(rd, "\n".join(lines))
    rd.enter()
    return pairs, rd


def run(cfg, comm=None, argv=None):
    """Dispatch on ``cfg.execution.task``.  Returns a result dict."""
    return execute(cfg, comm, argv)[0]


def failure_lines(task, exc, progress=None):
    """The console lines of a failed task, or ``[]`` when the task printed its own report.

    ``<task> failed: <point> <reason>`` and a pointer to the traceback in
    ``logs/solver.log`` and, when a solve failed, to that point's solver log.
    A gate (``GateError``) and a stopped driver print their own report.
    """
    if getattr(exc, "reported", False):
        return []
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return [f"{task} stopped: {_stop_reason(exc)}"]
    first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    text = progress.failure_text() if progress is not None else None
    lines = [f"{task} failed: {text or f'{type(exc).__name__}: {first}'}"]
    pointer = "  traceback: logs/solver.log"
    point = progress.failed_point() if progress is not None else None
    if point is not None:
        pointer += f"   {point} history: logs/points/{point}.solver.log.gz"
    return [*lines, pointer]


def _stop_reason(exc):
    """``SIGINT`` or ``SIGTERM`` for an exception a stop signal raised."""
    if isinstance(exc, KeyboardInterrupt):
        return "SIGINT"
    return "SIGTERM" if getattr(exc, "code", None) == 128 + signal.SIGTERM else "exit"


def _elapsed(seconds):
    if seconds < 90:
        return f"{seconds:.1f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.2f} h"


def _stop_on_signals(rd, rank0):
    """Rank 0: write ``STOPPED`` into the run's STATUS on SIGINT or SIGTERM, then unwind.

    Returns the function that restores the previous handlers. Signals reach a
    Python handler only between bytecodes, so a stop that arrives during a
    long SU2 call takes effect when that call returns.
    """
    if not rank0:
        return lambda: None
    saved = {}

    def handler(signum, frame):
        mark_stopped(rd, signal.Signals(signum).name)
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            saved[signum] = signal.signal(signum, handler)
    except ValueError:  # not the main thread
        return lambda: None

    def restore():
        for signum, previous in saved.items():
            signal.signal(signum, previous)

    return restore


def _log_progress(rd, line):
    """Append ``line`` to ``logs/progress.log`` once the console has closed."""
    os.makedirs(rd.logs, exist_ok=True)
    with open(os.path.join(rd.logs, "progress.log"), "a") as stream:
        stream.write(line + "\n")


def execute(cfg, comm=None, argv=None, instrument=None):
    """Run the task; return ``(result, rd)`` with the ``RunDir`` it used.

    ``instrument(prob, rundir)`` returns a context manager and carries a string
    ``name``. It is entered around the handler; after a normal exit the object it
    yielded is stored as ``result[instrument.name]``. Without one the run is
    unchanged.
    """
    show_warnings_once(comm)
    start = time.monotonic()
    pairs, rd = prepare(cfg, comm, argv)
    task = cfg.execution.task
    spec = cfg.execution.spec
    rank0 = comm is None or comm.rank == 0

    if spec.driver and cfg.restart.clean_solver_files:
        clear_stale_solutions(cfg, comm)
    # After the clean, so a seeded run_driver starts warm.
    if cfg.restart.seed:
        seed_solutions(cfg, rd, comm)

    handler = HANDLERS[task]
    progress = None
    restore_signals = _stop_on_signals(rd, rank0)
    try:
        if spec.geometry_preflight:
            from ..verification.geometry_check import check_geometry

            error = None
            if rank0:
                try:
                    checked = check_geometry(cfg, os.path.join(rd.root, "geometry_check.json"))
                    if checked["status"] != "PASS":
                        error = "geometry preflight failed; see geometry_check.json"
                except Exception as exc:
                    error = f"geometry preflight failed: {type(exc).__name__}: {exc}"
            if comm is not None:
                error = comm.bcast(error, root=0)
            if error is not None:
                raise ConfigError(error)
        # Every task is quiet: SU2 output goes to logs/, never to the terminal.
        # The console opens before the SU2 drivers are built.
        with SolverConsole(
            comm, logdir=rd.logs, quiet=True, solver_stdout=getattr(cfg.output, "solver_stdout", "log")
        ) as console:
            # Library text printed while the model is built (prefoil's CST
            # fit) belongs with the solver output, not on the terminal.
            with console.solver_output():
                prob = build_problem(cfg, pairs, comm=comm, rundir=rd, with_driver=spec.driver)
            progress = _progress(prob, cfg, console, rd, rank0)
            gate = None
            try:
                with track_solve_convergence(
                    prob.model, cfg, progress, run_root=rd.root, attempt=getattr(rd, "attempt", "")
                ) as convergence:
                    try:
                        if instrument is None:
                            result = handler(prob, cfg, rank0, console=console, rundir=rd, progress=progress)
                        else:
                            with instrument(prob, rd) as record:
                                result = handler(prob, cfg, rank0, console=console, rundir=rd, progress=progress)
                            if result is not None:
                                result[instrument.name] = record
                    except GateError as exc:
                        # Write the gate's full record before the failure propagates.
                        gate, result = exc, exc.result
                if result is not None:
                    result = _complete_result(result, prob, cfg, convergence.record(prob.comm))
            finally:
                # Every rank's records are written once the convergence
                # allgather returns; print what the task still holds.
                progress.finish_task()
        if rank0 and result is not None:
            write_results(cfg, rd, result)
        if gate is not None:
            raise gate
    except BaseException as exc:
        # A run left saying RUNNING forever is indistinguishable from one still
        # going.  Label it, then re-raise unchanged.
        stopped = isinstance(exc, (KeyboardInterrupt, SystemExit))
        finish(rd, "STOPPED" if stopped else "FAILED", type(exc).__name__, comm=comm)
        if rank0:
            lines = failure_lines(task, exc, progress)
            if lines:
                lead = "" if progress is not None and progress.lines[-1:] == [""] else "\n"
                print(lead + "\n".join(lines), flush=True)
                _log_progress(rd, lead + "\n".join(lines))
                exc.console_reported = True
        raise
    finally:
        restore_signals()

    # final/ keeps each point's last solver artifacts; su2_workdir/ goes at
    # finish only when final/ was written.
    try:
        kept = keep_final(cfg, rd, comm)
    except Exception as exc:
        kept = False
        if rank0:
            print(f"\n[final] FAILED, su2_workdir/ is kept: {exc}", flush=True)

    hooks = cfg.registry.hooks if hasattr(cfg, "registry") else ()
    if rank0 and result is not None and hooks and spec.hooks:
        run_postprocess_hooks(cfg, rd, result)
        write_results(cfg, rd, result)

    os.chdir(rd.root)  # su2_workdir/ may be removed below
    finish(rd, "DONE", comm=comm, remove_workdir=kept)
    if rank0:
        names_results = task in ("polar", "compute_totals", "check_totals")
        line = f"{task} done in {_elapsed(time.monotonic() - start)}" + (
            "" if names_results else f" -> results_{task}.json"
        )
        print(f"\n{line}", flush=True)
        _log_progress(rd, f"\n{line}")
    return result, rd


def run_postprocess_hooks(cfg, rd, result):
    """Run ordered rank-zero hooks, retaining errors without ending the run."""
    from ...config.extension_api import RunContext

    failed = set()
    for hook in cfg.registry.hooks:
        if hook.enabled is not None and not hook.enabled(cfg.registry.settings(hook.owner)):
            failed.add(hook.name)
            continue
        destination = result if hook.result_key else result.setdefault("extensions", {})
        key = hook.result_key or hook.name
        unavailable = set(hook.requires) & failed
        if unavailable:
            destination[key] = {"error": f"required hook unavailable: {', '.join(sorted(unavailable))}"}
            failed.add(hook.name)
            continue
        try:
            ctx = RunContext(cfg, rd, result, cfg.registry.settings(hook.owner))
            destination[key] = hook.after_run(ctx)
            print(f"[{hook.name}] recorded in the results file", flush=True)
        except Exception as exc:
            print(f"\n[{hook.name}] FAILED: {exc}", flush=True)
            destination[key] = {"error": str(exc)}
            failed.add(hook.name)


def _progress(prob, cfg, console, rd, rank0):
    """Plan the task's solves, return the counter; world rank 0 prints the plan header.

    Every point root gets a counter that labels and times its own solves;
    only world rank 0 prints, and it reads the other points' records.
    """
    from ...records.output.solve_hooks import component_point_id, solver_components

    task = cfg.execution.task
    sizes = {name: int(np.size(prob.get_val(name))) for name in cfg.geometry_dvs}
    owned = []
    if hasattr(prob.model, "system_iter"):
        owned = [component_point_id(c, cfg) for c in solver_components(prob.model) if c.comm.rank == 0]
    local_plan = plan_task(cfg, sizes, points=[p.id for p in cfg.points if p.id in owned] or None)
    plan = plan_task(cfg, sizes)
    remote = len(local_plan.points) < len(plan.points)
    inbox = PointInbox(rd.root, getattr(rd, "attempt", "")) if rank0 and remote else None
    call = None
    if task == "run_driver":
        call = lambda kind=None: getattr(prob.driver, "iter_count", 0)  # noqa: E731
    solves = os.path.join(rd.logs, "solves") if task != "run_driver" else None
    names = list(cfg.geometry_dvs) + [f"alpha_{i}" for i in range(cfg.n_points)]

    def dv_values():
        return {name: prob.get_val(name) for name in names}

    progress = Progress(
        plan,
        console if rank0 else None,
        solves_dir=solves if rank0 else None,
        call=call,
        dv_values=dv_values,
        local_plan=local_plan,
        inbox=inbox,
        silent=not rank0,
    )
    progress.announce()
    return progress


def _complete_result(result, prob, cfg, convergence):
    """Add the blocks every results file carries.

    Collective: response values and coefficients are gathered on every rank.
    """
    checks = result.pop("diagnostics", None)
    if checks is None:
        checks = gather_diagnostics(prob, cfg)  # collective: ALL ranks
    driver = list(getattr(prob.model, "driver_responses", ()))
    listed = []
    for path, kind, kwargs in driver:
        value = np.asarray(prob.get_val(path, get_remote=True), dtype=float)
        entry = {"path": path, "kind": kind, "value": float(value[0]) if value.size == 1 else value.tolist()}
        if kind == "objective":
            entry["expression"] = cfg.objective.expression
        entry.update({key: kwargs[key] for key in ("lower", "upper", "equals") if kwargs.get(key) is not None})
        listed.append(entry)
    if "points" not in result:
        cls, cds = gather_coeffs(prob, cfg)
        result["points"] = [
            {"id": p.id, "alpha": float(prob.get_val(f"alpha_{i}")[0]), "C_L": cls[i], "C_D": cds[i]}
            for i, p in enumerate(cfg.points)
        ]
    for entry in result["points"]:
        if entry["id"] in checks:
            entry["diagnostics"] = checks[entry["id"]]
    head = {
        "responses": listed,
    }
    return {**head, **result, "convergence": convergence}


# ------------------------------------------------------------------ tasks
