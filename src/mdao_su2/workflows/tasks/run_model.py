"""The ``run_model`` task: one primal solve per point."""

from ...records.output.results import build_result
from ...records.output.solve_progress import drain_progress
from ..model.problem import gather_coeffs, gather_diagnostics, gather_point_responses, log_diagnostics


def response_lines(cfg, extras, indent=""):
    """``<name>@<point> <value>`` for each extension output of each point."""
    return [
        f"{indent}{name}@{p.id} {value:.6f}" for p, extra in zip(cfg.points, extras) for name, value in extra.items()
    ]


def run_model(prob, cfg, rank0, console=None, rundir=None, progress=None):
    """One primal solve per point at the configured alpha; no derivatives."""
    prob.run_model()
    cls, cds = gather_coeffs(prob, cfg)  # collective: ALL ranks
    drain_progress(progress)
    extras = gather_point_responses(prob, cfg)  # collective: ALL ranks
    checks = gather_diagnostics(prob, cfg)  # collective: ALL ranks
    obj = float(prob.get_val("obj_comb.obj")[0])  # serial comp: local
    if rank0:
        if progress is not None:
            progress.end_table()
        log_diagnostics(console, cfg, checks)
        print(f"objective {cfg.objective.expression} {obj:.6f}")
        for line in response_lines(cfg, extras):
            print(line)
    result = build_result(
        cfg, cls, cds, [float(prob.get_val(f"alpha_{i}")[0]) for i in range(cfg.n_points)], responses=extras
    )
    result["diagnostics"] = checks
    return result
