"""Analytic totals and their cost report, without an FD verdict."""

import time

import numpy as np

from ...base.mpi import get_peak_rss_mb
from ...records.output.solve_progress import drain_progress
from ...records.output.tables import readable_response, render_table
from ..model.adjoint_cache import reuse_adjoints
from ..model.problem import gather_diagnostics, log_diagnostics


def totals_summary(totals, prefix=""):
    """The ``[totals]`` summary of ``{(of, wrt): matrix}``: a header line and one table row per (of, wrt group).

    A group is ``shape``, ``twist`` or ``alpha`` (every ``alpha_<i>``). Each
    row gives the entry of largest magnitude, where it sits, and the 2-norm
    of the block.
    """
    ofs, sizes, blocks = [], {}, {}
    for (of, wrt), value in totals.items():
        name = readable_response(of, prefix)
        group = "alpha" if wrt.startswith("alpha_") else wrt
        if name not in ofs:
            ofs.append(name)
        matrix = np.atleast_2d(np.asarray(value, dtype=float))
        labels = [wrt] * matrix.shape[1] if group == "alpha" else [f"{wrt}[{i}]" for i in range(matrix.shape[1])]
        sizes.setdefault(group, {})[wrt] = matrix.shape[1]
        entry = blocks.setdefault((name, group), {"values": [], "labels": []})
        entry["values"].append(matrix)
        entry["labels"].append(labels)
    rows = []
    for (name, group), entry in blocks.items():
        columns = np.concatenate(entry["values"], axis=1)
        labels = [label for part in entry["labels"] for label in part]
        magnitude = np.abs(columns).max(axis=0)
        k = int(np.argmax(magnitude)) if magnitude.size else 0
        rows.append(
            [
                name,
                group,
                f"{magnitude[k]:.2e}" if magnitude.size else "-",
                labels[k] if magnitude.size else "-",
                f"{np.linalg.norm(columns):.2e}",
            ]
        )
    head = f"[totals] {', '.join(ofs)}  x  {', '.join(f'{group} {sum(n.values())}' for group, n in sizes.items())}"
    columns = [("of", "<"), ("wrt", "<"), ("max|d|", ">"), ("at", "<"), ("||d||", ">")]
    return [head, *render_table(columns, rows, indent=2)]


def compute_totals(prob, cfg, rank0, console=None, rundir=None, progress=None):
    """The gradient the optimizer receives, and its cost -- no FD, no verdict."""
    comm = prob.comm
    t0 = time.time()
    prob.run_model()
    t_primal = time.time() - t0
    rss_primal = get_peak_rss_mb(comm)
    checks = gather_diagnostics(prob, cfg)  # collective: ALL ranks
    if rank0:
        log_diagnostics(console, cfg, checks)

    wrt = list(cfg.geometry_dvs) + [f"alpha_{i}" for i in range(cfg.n_points)]
    of = [path for path, _, _ in prob.model.driver_responses]
    t1 = time.time()
    with reuse_adjoints(prob.model) as reuse_counts:
        totals = prob.compute_totals(of=of, wrt=wrt)
    drain_progress(progress)
    t_totals = time.time() - t1
    rss_totals = get_peak_rss_mb(comm)

    # Adjoint solves under rev, forward solves under fwd.
    kind = "adjoint" if prob._metadata["mode"] == "rev" else "forward"
    cost = {
        "n_points": cfg.n_points,
        "n_ranks": comm.size,
        "primal": {"wall_s": t_primal, "peak_rss_mb": rss_primal},
        kind: {"wall_s": t_totals, "peak_rss_mb": rss_totals},
    }
    by_name = {}
    for (output, dv), value in totals.items():
        by_name.setdefault(output, {})[dv] = np.asarray(value).tolist()
    if rank0:
        if progress is not None:
            progress.end_table()
        print("\n".join(totals_summary(totals, prob.model._scenario_prefix)))
        print("  full matrix: results_compute_totals.json")
    return {"totals": by_name, "cost": cost, "adjoint_reuse": dict(reuse_counts), "diagnostics": checks}
