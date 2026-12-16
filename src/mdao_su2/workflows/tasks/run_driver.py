"""Driver run and outcome of the ``run_driver`` task."""

import os
import sys
from contextlib import contextmanager

import numpy as np
from mphys import MPhysVariables

from ...records.output.driver_recording import IterationSnapshotter, write_snapshot
from ...records.output.results import build_result
from ...records.output.solve_progress import IterationPrinter, drain_progress
from ..model.adjoint_cache import reuse_adjoints
from ..model.problem import gather_coeffs
from .trim import alpha_trim, trim_result_lines

__all__ = ["OPTIMIZER_LOG", "optimizer_output", "describe_outcome", "outcome", "feasibility_tolerance"]

#: pyOptSparse's problem and result tables and OpenMDAO's ``debug_print``
#: output, in ``opt_hst/``; the terminal keeps the progress lines.
OPTIMIZER_LOG = "optimizer.log"


@contextmanager
def optimizer_output(opt_dir, rank0=True):
    """Send Python's stdout to ``<opt_dir>/optimizer.log`` while the driver runs.

    pyOptSparse and OpenMDAO print their tables through ``print``; the
    progress lines write to the console's terminal stream directly, so they
    stay on the terminal and in ``logs/progress.log``.
    """
    if not rank0 or opt_dir is None:
        yield None
        return
    os.makedirs(opt_dir, exist_ok=True)
    saved = sys.stdout
    with open(os.path.join(opt_dir, OPTIMIZER_LOG), "a") as stream:
        sys.stdout = stream
        try:
            yield stream
        finally:
            sys.stdout.flush()
            sys.stdout = saved


def outcome(driver, calls, final_design=None):
    """The ``optimizer`` block of ``results_run_driver.json``.

    ``calls`` are ``IterationSnapshotter`` call records (``status``,
    ``major_iteration``, ``has_gradient``, ``objective``); ``final_design``
    maps each design variable to its final value. ``major_iterations``
    counts the major iterations after the baseline (major 0).
    """
    # pyOptSparse 2.16: a SolutionInform (value, message); older: a dict.
    inform = getattr(getattr(driver, "pyopt_solution", None), "optInform", None)
    code = getattr(inform, "value", None)
    text = getattr(inform, "message", None)
    if isinstance(inform, dict):
        code, text = inform.get("value"), inform.get("text")
    majors = [c for c in calls if c["major_iteration"] is not None]
    return {
        "name": driver.options["optimizer"],
        "exit_code": None if code is None else int(code),
        "exit_message": str(text or "").strip().rstrip(".") or None,
        "major_iterations": max((c["major_iteration"] for c in majors), default=0),
        "calls": len(calls),
        "failed_calls": sum(1 for c in calls if c["status"] == "failed"),
        "gradient_calls": sum(1 for c in calls if c.get("has_gradient")),
        "final_design": final_design,
    }


def describe_outcome(driver, calls):
    """The closing line of ``run_driver``: exit message, counts, objective change.

    ``calls`` are ``IterationSnapshotter`` call records (``status``,
    ``major_iteration``, ``objective``).
    """
    block = outcome(driver, calls)
    name, code = block["name"], block["exit_code"]
    exit_text = block["exit_message"] or "no exit message"
    head = f"{name} exit {code}: {exit_text}" if code is not None else f"{name}: {exit_text}"
    majors = [c for c in calls if c["major_iteration"] is not None]
    text = (
        f"{head}; {block['major_iterations']} major iteration(s) after the baseline, "
        f"{block['calls']} call(s) ({block['failed_calls']} failed)"
    )
    if majors and majors[0]["objective"] is not None and majors[-1]["objective"] is not None:
        first, last = majors[0]["objective"], majors[-1]["objective"]
        change = f" ({(last / first - 1.0) * 100:+.2f}%)" if first else ""
        text += f"; objective {first:.6e} -> {last:.6e}{change}"
    return text


_V = MPhysVariables.Aerodynamics.Surface


def _shape_values(prob, cfg):
    """The shape DV vector, empty when [dv.shape] is off."""
    if "shape" in cfg.geometry_dvs:
        return np.asarray(prob.get_val("shape"))
    return np.zeros(0)


def feasibility_tolerance(cfg):
    """The optimizer's constraint feasibility tolerance, which decides a constraint's state."""
    settings = getattr(cfg.optimizer, "opt_settings", {})
    for key in ("ACC", "constr_viol_tol", "Major feasibility tolerance"):
        if key in settings:
            return float(settings[key])
    return 1.0e-5


def _snapshot_fields(cfg):
    """``[output.snapshots] mode`` as the ``write_snapshot`` field policy."""
    return "none" if cfg.output.snapshots.mode == "off" else "surface"


def run_driver(prob, cfg, rank0, console=None, rundir=None, progress=None):
    """The full optimization: optional alpha trim, then pyOptSparse to convergence."""
    ndim = prob.model._meta_builder.ndim
    n = prob.model._meta_builder.n_nodes
    x_ref = prob.model._meta_builder.x_ref.copy()
    if rank0:
        np.save("baseline_surface.npy", x_ref.reshape(-1, ndim))

    trim_cds = trim_alphas = None
    snapshotter = None
    terminal = getattr(console, "terminal", None)
    if cfg.trim.enabled:
        trim_alphas, trim_cls, trim_cds = alpha_trim(prob, cfg, rank0, progress)
        if rank0:
            baseline_objective = float(prob.get_val("obj_comb.obj")[0])
            print("\n".join(trim_result_lines(cfg, trim_alphas, trim_cls, trim_cds, baseline_objective)), flush=True)

    # Collective, on EVERY rank: the write is rank-0-only inside on_root, so
    # a rank-0 failure raises everywhere instead of stranding the others at
    baseline_dvs = np.zeros_like(_shape_values(prob, cfg))
    baseline_surface = x_ref.reshape(-1, ndim)
    if cfg.dv.start and trim_cds is not None:
        # The trim solved the [dv] start design, so the baseline records it.
        baseline_dvs = _shape_values(prob, cfg).copy()
        geom = prob.model.geometry_name
        baseline_surface = np.asarray(
            prob.get_val(f"{geom}.{_V.Geometry.COORDINATES_OUTPUT}", get_remote=True)
        ).reshape(n, 3)[:, :ndim]
    if rundir is not None:
        write_snapshot(
            rundir,
            cfg,
            "baseline",
            comm=prob.comm,
            surface=baseline_surface,
            shape_dvs=baseline_dvs,
            cds=trim_cds,
            alphas=trim_alphas,
            # An untrimmed baseline has not solved yet.
            fields=(_snapshot_fields(cfg) if cfg.trim.enabled else "none"),
            want_volume=(cfg.trim.enabled and cfg.output.snapshots.keep_volume != "none"),
        )
        # The call tracker lives here, not in the frozen aero_comp: OpenMDAO
        # calls the recorder once per function evaluation on all ranks.
        snapshotter = IterationSnapshotter(
            rundir,
            cfg,
            prob.comm,
            coefficients=gather_coeffs,
            baseline_surface=x_ref.reshape(-1, ndim),
            baseline_dvs=baseline_dvs,
            hist_file=prob.driver.options["hist_file"],
        )
        prob.driver.add_recorder(snapshotter)
        call_label = getattr(snapshotter, "call_label", None)
        if progress is not None and call_label is not None:
            # Progress lines name the call folder the solve belongs to.
            progress.call = call_label

    def restore_hooks():
        return None

    if rundir is not None and snapshotter is not None:
        from ...records.output.solve_hooks import install_solve_hooks

        restore_hooks = install_solve_hooks(prob, cfg, rundir, snapshotter)

    printer = IterationPrinter(
        cfg,
        terminal=terminal if rank0 else None,
        progress=progress if rank0 else None,
        responses=prob.model.driver_responses,
        prefix=prob.model._scenario_prefix,
        tolerance=feasibility_tolerance(cfg),
    )
    if trim_cds is not None:
        printer.set_baseline(trim_cds)
    if snapshotter is not None:
        # One line per call, and a major line with its block once the call is
        # classified as a major iteration.
        snapshotter.printer = printer

    raised = None
    try:
        # pyOptSparse's tables and debug_print go to opt_hst/optimizer.log.
        with optimizer_output(rundir.opt if rundir is not None else None, rank0):
            # Outermost wrapper: a reused adjoint is not captured, printed or
            # counted as a solve.
            with reuse_adjoints(prob.model) as reuse_counts:
                prob.run_driver()
    except Exception as exc:  # noqa: BLE001 -- re-raised below
        raised = exc
    finally:
        restore_hooks()
        drain_progress(progress, finish_calls=True)
    # A recorded stop is the cause: the hooks raise it from the optimizer's
    # callback, and OpenMDAO may re-raise an exception it stored on the way
    # (for example a gradient requested at the failed first design).
    stop = getattr(restore_hooks, "state", {}).get("stop")
    if stop is not None:
        if snapshotter is not None:
            snapshotter.finish()
        if rank0:
            print(f"\nrun_driver stopped: {stop}", flush=True)
        if raised is not None and raised is not stop:
            raise stop from raised
        raise stop
    if raised is not None:
        raise raised

    # Collective gathers below run on ALL ranks, never inside a rank-0 branch.
    geom = prob.model.geometry_name
    x3d = prob.get_val(f"{geom}.{_V.Geometry.COORDINATES_OUTPUT}", get_remote=True)
    cls, cds = gather_coeffs(prob, cfg)
    alphas = [float(prob.get_val(f"alpha_{i}")[0]) for i in range(cfg.n_points)]
    final_design = {
        name: np.asarray(value, dtype=float).ravel().tolist()
        for name, value in prob.driver.get_design_var_values(driver_scaling=False).items()
    }

    calls = getattr(snapshotter, "calls", None) or []
    result = build_result(cfg, cls, cds, alphas, trim_cds)
    result["optimizer"] = outcome(prob.driver, calls, final_design)
    result["adjoint_reuse"] = dict(reuse_counts)
    if rank0:
        print(describe_outcome(prob.driver, calls))

        surface = np.asarray(x3d).reshape(n, 3)[:, :ndim]
        shape_dvs = _shape_values(prob, cfg)
        np.save("optimized_surface.npy", surface)
        np.save("optimized_shape_dvs.npy", shape_dvs)
        for name in cfg.geometry_dvs:
            if name != "shape":
                np.save(f"optimized_{name}.npy", np.asarray(prob.get_val(name)))
    else:
        surface = shape_dvs = None

    # Collective, and outside the rank-0 block for that reason.  Only
    # rank 0 has the gathered surface, so it is broadcast into the writer rather
    if rundir is not None and snapshotter is not None:
        surface = prob.comm.bcast(surface, root=0) if prob.comm else surface
        shape_dvs = prob.comm.bcast(shape_dvs, root=0) if prob.comm else shape_dvs
        geometry_values = {name: np.asarray(prob.get_val(name)).copy() for name in cfg.geometry_dvs if name != "shape"}
        component = getattr(prob.model, geom, None)
        for constraint_name in getattr(component, "_constraint_names", ()):
            try:
                geometry_values[constraint_name] = np.asarray(prob.get_val(f"{geom}.{constraint_name}")).copy()
            except Exception:
                pass
        # final/ links the call folder at the optimizer's final design, or is
        # written from the final re-run when no call matches it.
        snapshotter.finish(
            surface=surface, shape_dvs=shape_dvs, cds=cds, cls=cls, alphas=alphas, geometry_values=geometry_values
        )
    return result
