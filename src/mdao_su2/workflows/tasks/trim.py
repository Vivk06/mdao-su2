"""The ``trim`` task and the secant alpha trim to the lift target."""

import numpy as np

from ...records.output.results import build_result
from ...records.output.tables import Table, fmt_residual, fmt_time
from ..model.problem import gather_coeffs, gather_diagnostics, gather_point_responses, log_diagnostics
from .run_model import response_lines


def trim(prob, cfg, rank0, console=None, rundir=None, progress=None):
    """Secant-trim alpha to the lift target and report the coefficients there."""
    alphas, cls, cds = alpha_trim(prob, cfg, rank0, progress)
    extras = gather_point_responses(prob, cfg)  # collective: ALL ranks
    checks = gather_diagnostics(prob, cfg)  # collective: ALL ranks
    obj = float(prob.get_val("obj_comb.obj")[0])  # serial comp: local
    if rank0:
        log_diagnostics(console, cfg, checks)
        print("\n".join(trim_result_lines(cfg, alphas, cls, cds, obj, extras)))
    result = build_result(cfg, cls, cds, alphas, responses=extras)
    result["diagnostics"] = checks
    return result


def trim_result_lines(cfg, alphas, cls, cds, objective, extras=None):
    """The closing lines of a trim: one per point, then the objective and the extension outputs."""
    targets = trim_targets(cfg)
    pad = " " * len("[trim] ")
    lines = []
    for i, p in enumerate(cfg.points):
        if not np.isfinite(targets[i]):
            what = "fixed alpha"
        elif abs(cls[i] - targets[i]) <= cfg.trim.tol:
            what = "trimmed"
        else:
            what = f"stopped at the step limit, dC_L {cls[i] - targets[i]:+.2e}"
        lines.append(f"[trim] {p.id} {what}: alpha {alphas[i]:.4f} deg, C_L {cls[i]:.6f}, C_D {cds[i]:.6f}")
    lines.append(f"{pad}objective {cfg.objective.expression} {objective:.6f}")
    lines += response_lines(cfg, extras or [{}] * len(cfg.points), indent=pad)
    return lines


def trim_targets(cfg):
    """Per-point trim target: ``target_cl``, else ``start_cl``, else the run-level
    ``[constraints.lift]`` trim target (read only for a point that needs it).
    A fixed-alpha point is not trimmed and gets NaN.
    """
    out = []
    for p in cfg.points:
        if getattr(p, "alpha", "design") != "design":
            out.append(np.nan)
            continue
        target = getattr(p, "target_cl", None)
        if target is None:
            target = getattr(p, "start_cl", None)
        if target is None:
            target = cfg.constraints.lift.trim_target
        out.append(float(target))
    return np.array(out)


def _step_table(cfg, progress, targets):
    """The step table and its heading lines, which name each point's Mach and target."""
    many = cfg.n_points > 1
    columns = [("step", ">")] + ([("point", "<")] if many else [])
    columns += [("alpha", ">"), ("C_L", ">"), ("dC_L", ">"), ("C_D", ">"), ("iter", ">"), ("res", ">"), ("time", ">")]
    iters = progress.plan.iter_width if progress is not None else 5
    widths = [4] + ([max(len(p.id) for p in cfg.points)] if many else []) + [8, 8, 9, 8, iters, 6, 7]
    limit = f"secant, up to {cfg.trim.max_iter} primal solves" + (" per point" if many else "")
    heads = []
    for p, target in zip(cfg.points, targets):
        goal = f"target C_L {target:g}" if np.isfinite(target) else "fixed alpha, not trimmed"
        heads.append(f"[trim] {p.id}   M {p.mach:.2f}   {goal}" + ("" if many else f"   {limit}"))
    if many:
        heads.append(f"[trim] {limit}")
    return Table(columns, widths), heads


def alpha_trim(prob, cfg, rank0=False, progress=None):
    """Secant-trim all per-point alphas to lift target. Returns (alphas, cls, cds) in degrees.

    Rank 0 prints one table row per solve of each point: step, alpha, C_L, its
    distance from the target, C_D and the solve's iterations, residual and time.
    """
    t = cfg.trim
    targets = trim_targets(cfg)
    active = np.array([getattr(p, "alpha", "design") == "design" for p in cfg.points], dtype=bool)
    lo, hi = t.alpha_clip
    n = cfg.n_points
    table, heads = _step_table(cfg, progress, targets)
    if rank0:
        print("\n".join(["", *heads, *table.header()]), flush=True)

    alphas = np.array([float(prob.get_val(f"alpha_{i}")[0]) for i in range(n)])

    prob.run_model()
    cls, cds = (np.array(x) for x in gather_coeffs(prob, cfg))
    if progress is not None:
        progress.drain()
    step = 1
    _report(cfg, table, step, alphas, cls, cds, targets, progress, rank0)

    if not np.any(active) or np.all(np.abs(cls[active] - targets[active]) <= t.tol):
        _end_table(rank0)
        return alphas, cls, cds

    dcl_da = np.full(n, t.dcl_da_init)

    for _ in range(t.max_iter - 1):
        old_alphas, old_cls = alphas.copy(), cls.copy()
        alphas = old_alphas.copy()
        alphas[active] = np.clip(old_alphas[active] - (old_cls[active] - targets[active]) / dcl_da[active], lo, hi)

        for i in range(n):
            prob.set_val(f"alpha_{i}", alphas[i])

        prob.run_model()
        cls, cds = (np.array(x) for x in gather_coeffs(prob, cfg))
        if progress is not None:
            progress.drain()

        # Update each point's local lift slope from its own last two iterates.
        # Guarded on both differences: a clipped alpha gives da == 0, and a
        da, dcl = alphas - old_alphas, cls - old_cls
        for i in range(n):
            if abs(da[i]) > 1e-10 and abs(dcl[i]) > 1e-10:
                dcl_da[i] = dcl[i] / da[i]

        step += 1
        _report(cfg, table, step, alphas, cls, cds, targets, progress, rank0)
        if np.all(np.abs(cls[active] - targets[active]) <= t.tol):
            break

    _end_table(rank0)
    return alphas, cls, cds


def _end_table(rank0):
    if rank0:
        print(flush=True)


def _report(cfg, table, step, alphas, cls, cds, targets, progress, rank0):
    """Print one row per point for the secant step just solved."""
    if not rank0:
        return
    many = cfg.n_points > 1
    for i, p in enumerate(cfg.points):
        solve = progress.last_solve(p.id) if progress is not None else None
        solve = solve or {}
        delta = f"{cls[i] - targets[i]:+.2e}" if np.isfinite(targets[i]) else "-"
        cells = [str(step)] + ([p.id] if many else [])
        cells += [
            f"{alphas[i]:.4f}",
            f"{cls[i]:.6f}",
            delta,
            f"{cds[i]:.6f}",
            "-" if solve.get("iterations") is None else str(solve["iterations"]),
            fmt_residual(solve.get("residual")),
            fmt_time(solve.get("elapsed")),
        ]
        print(table.row(cells), flush=True)
