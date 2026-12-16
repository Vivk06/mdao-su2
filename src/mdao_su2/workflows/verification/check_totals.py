"""The ``check_totals`` task: cold-start finite-difference verification of the adjoint totals."""

import os
from contextlib import contextmanager

import numpy as np

from ...base.errors import GateError
from ...config.checks.verification import param_tag as param_tag_of
from ..model.adjoint_cache import reuse_adjoints
from ..model.problem import gather_diagnostics, log_diagnostics
from .fd_verdict import FD_NOISE_VERDICT, format_check_totals, judge_rows, summarize_check_totals

__all__ = ["check_totals"]


#: SU2 history columns holding each solver output, in order of preference.
_HISTORY_COLUMNS = {
    "C_D": ("CD",),
    "C_L": ("CL",),
    "C_M": ("CMz", "CMy", "CMx"),
    "C_EFF": ("CEff",),
    "C_BUFFET": ("Buffet",),
}


def check_totals(prob, cfg, rank0, console=None, rundir=None, progress=None):
    """Cold-start FD verification (the validator enforces the cold start).

    Every driver response is differentiated. Geometric constraints are
    reported and never judged.
    """
    v = cfg.verification
    prefix = prob.model._scenario_prefix
    prob.run_model()
    # The baseline primal is the state the adjoints use; FD solves overwrite it.
    checks = gather_diagnostics(prob, cfg)  # collective: ALL ranks
    if rank0:
        log_diagnostics(console, cfg, checks)
    of = [path for path, _kind, _ in prob.model.driver_responses]
    geometry_paths = {path for path, kind, _ in prob.model.driver_responses if kind == "geometry"}
    for output in v.shape_outputs:
        for point in cfg.points:
            path = f"{prefix}{point.id}.{output}"
            if path not in of:
                of.append(path)
    data = {}
    with reuse_adjoints(prob.model), _openmdao_report(rundir, rank0) as report:
        if "shape" in cfg.geometry_dvs:
            data = prob.check_totals(
                of=of,
                wrt=["shape"],
                step=v.shape_step,
                form=v.form,
                step_calc=v.step_calc,
                compact_print=False,
                out_stream=report,
            )
            # FD restores OpenMDAO vectors, not SU2's solution file or coefficient
            # caches. Refresh the baseline primal before the next check's adjoints.
            prob.run_model()
        if "twist" in cfg.geometry_dvs:
            data.update(
                prob.check_totals(
                    of=of,
                    wrt=["twist"],
                    step=v.twist_step,
                    form=v.form,
                    step_calc=v.step_calc,
                    compact_print=False,
                    out_stream=report,
                )
            )
            prob.run_model()
        # Twist rows take the shape band; _row_tag keeps a shape C_r
        # table off them.
        shape_rows = set(data)
        alpha_of = list(of)
        for output in v.alpha_outputs:
            for point in cfg.points:
                path = f"{prefix}{point.id}.{output}"
                if path not in alpha_of:
                    alpha_of.append(path)
                value = float(prob.get_val(path, get_remote=True)[0])
                if output == "C_M":
                    assert np.isfinite(value) and abs(value) < 0.5, (
                        f"{path}={value} violates the finite |C_M|<0.5 quarter-chord sanity gate"
                    )
        # A pivot-gated moment row is normalized by dC_N/dalpha, which needs
        # each point's C_D alpha row and its baseline alpha, C_L and C_D.
        point_state = {}
        if v.alpha_band_moment_pivot > 0:
            for i, point in enumerate(cfg.points):
                path = f"{prefix}{point.id}"
                if f"{path}.C_D" not in alpha_of:
                    alpha_of.append(f"{path}.C_D")
                point_state[path] = tuple(
                    float(prob.get_val(name, get_remote=True)[0])
                    for name in (f"alpha_{i}", f"{path}.C_L", f"{path}.C_D")
                )
        data.update(
            prob.check_totals(
                of=alpha_of,
                wrt=[f"alpha_{i}" for i in range(cfg.n_points)],
                step=v.alpha_step,
                form=v.form,
                step_calc=v.step_calc,
                compact_print=False,
                out_stream=report,
            )
        )

    # Every point root has written its FD solves by now; rank 0 reads them
    # before it builds the noise estimate.
    if progress is not None:
        progress.drain()
    param_tag = param_tag_of(cfg)
    noise = _fd_noise(prob, cfg, data, progress, geometry_paths) if rank0 else None
    comm = getattr(prob, "comm", None)
    if comm is not None and getattr(comm, "size", 1) > 1:
        noise = comm.bcast(noise, root=0)  # every rank must reach one verdict
    rows, failures = judge_rows(data, shape_rows, v, param_tag, geometry_paths, fd_noise=noise, point_state=point_state)
    judged = v.judged
    inside_noise = [r for r in rows if r["verdict"] == FD_NOISE_VERDICT]
    verdict = "not judged" if not judged else "fail" if failures else "inconclusive" if inside_noise else "pass"
    result = {
        "parameterization": param_tag,
        "judged": judged,
        "verdict": verdict,
        "rows": rows,
        "failures": failures,
        "pass": {"pass": True, "fail": False}.get(verdict),
    }
    result["diagnostics"] = checks
    point_ids = [p.id for p in cfg.points]
    if rank0:
        if progress is not None:
            progress.end_table()
        report = format_check_totals(
            rows, v, prefix=prefix, point_ids=point_ids, points_text=" ".join(point_ids), form=v.form
        )
        print("\n".join(report) + "\n")
        print("\n".join(summarize_check_totals(rows, verdict, prefix=prefix, point_ids=point_ids)))
    if failures:
        # The caller writes the complete numerical referee table before the
        # error propagates, so a failed gate stays diagnosable.
        judged_rows = [r for r in rows if r.get("band") is not None]
        raise GateError(
            f"check_totals failed: {len(failures)} of {len(judged_rows)} judged rows exceed their allowed rel diff\n  "
            + "\n  ".join(failures),
            result,
        )
    if verdict == "inconclusive":
        raise GateError(
            f"check_totals inconclusive: {len(inside_noise)} row(s) exceed their allowed rel diff by less than "
            "the FD noise",
            result,
            exit_code=3,
        )
    return result


def _objective_weights(prob, cfg):
    """``{(scenario path, output): d obj / d input}`` at the current point, or None.

    Differentiates the objective's own ``ExecComp`` source on a one-rank copy,
    so the objective row's FD noise is the weighted sum of its inputs' noise.
    """
    compiled = getattr(cfg, "objective_compiled", None)
    if compiled is None or not getattr(compiled, "connections", None):
        return None
    try:
        import openmdao.api as om

        try:
            from mpi4py import MPI

            self_comm = MPI.COMM_SELF
        except ImportError:
            self_comm = None
        values, sources = {}, {}
        for source, target in compiled.connections:
            name = target.rsplit(".", 1)[-1]
            values[name] = float(np.asarray(prob.get_val(target)).ravel()[0])
            sources[name] = tuple(source.rsplit(".", 1))
        sub = om.Problem(comm=self_comm, reports=False)
        sub.model.add_subsystem(
            "objective",
            om.ExecComp(compiled.execcomp_src, **{n: {"val": values.get(n, 0.0)} for n in compiled.inputs}),
            promotes=["*"],
        )
        sub.setup()
        sub.run_model()
        totals = sub.compute_totals(of=["obj"], wrt=list(values))
        return {sources[name]: float(np.asarray(totals["obj", name]).ravel()[0]) for name in values}
    except Exception:
        return None


def _fd_noise(prob, cfg, data, progress, geometry_paths):
    """``{(of, wrt, k, i): smallest |adjoint - FD| this run's FD resolves}``.

    From ``Progress.fd_resolution``: each perturbed primal's drift over its
    last iterations, divided by the step. Rows without a recorded drift (no
    progress counter, a relative step, an output with no history column) get
    no entry and are judged against their band alone.
    """
    if progress is None:
        return {}
    v = cfg.verification
    if v.step_calc != "abs":
        return {}
    weights = None

    def noise_or_nan(value):
        return np.nan if value is None else value

    def resolution(group, index, scenario, output, step):
        prefix = prob.model._scenario_prefix
        point = scenario[len(prefix) :] if prefix and scenario.startswith(prefix) else scenario
        for column in _HISTORY_COLUMNS.get(output, (output,)):
            value = progress.fd_resolution(group, index, point, column, step, v.form)
            if value is not None:
                return value
        return None

    # A linear constraint's FD noise is the coefficient-weighted noise of its
    # terms, as the objective's is.
    linear = {c.path: compiled for c, compiled in getattr(cfg, "linear_compiled", ())}
    noise = {}
    for (of, wrt), d in data.items():
        if of in geometry_paths:
            continue
        if wrt.startswith("alpha_"):
            group, step, fixed = "alpha", v.alpha_step, int(wrt.split("_", 1)[1])
        else:
            group, fixed = wrt, None
            step = v.twist_step if wrt == "twist" else v.shape_step
        scenario, _, output = of.rpartition(".")
        n_dv = np.atleast_2d(d["J_fd"]).shape[1]
        for i in range(n_dv):
            index = fixed if fixed is not None else i
            if of in linear:
                compiled = linear[of]
                coeffs = compiled.partials({n: 0.0 for n in compiled.inputs})
                prefix = prob.model._scenario_prefix
                parts = [
                    abs(coeffs[n]) * noise_or_nan(resolution(group, index, f"{prefix}{pid}", out, step))
                    for n, (pid, out) in compiled.sources.items()
                    if coeffs[n] != 0.0
                ]
                value = float(sum(parts)) if parts and np.all(np.isfinite(parts)) else None
            elif output in ("obj", "obj_out"):
                if weights is None:
                    weights = _objective_weights(prob, cfg) or {}
                parts = [
                    abs(w) * noise_or_nan(resolution(group, index, src, out, step))
                    for (src, out), w in weights.items()
                    if w != 0.0
                ]
                value = float(sum(parts)) if parts and np.all(np.isfinite(parts)) else None
            else:
                value = resolution(group, index, scenario, output, step)
            if value is not None:
                noise[(of, wrt, 0, i)] = value
    return noise


#: OpenMDAO's own check_totals report, kept beside the run's other logs.
OPENMDAO_REPORT = "check_totals_openmdao.txt"


@contextmanager
def _openmdao_report(rundir, rank0):
    """Rank 0's stream for OpenMDAO's report: ``logs/<OPENMDAO_REPORT>``, or None.

    The table this task prints carries every entry of that report (adjoint,
    FD, absolute and relative difference), so the report leaves the terminal
    and stays on disk. Without a run ``logs/`` it is dropped.
    """
    logs = getattr(rundir, "logs", None)
    if not rank0 or logs is None:
        yield None
        return
    os.makedirs(logs, exist_ok=True)
    with open(os.path.join(logs, OPENMDAO_REPORT), "w") as stream:
        yield stream
