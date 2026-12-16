#!/usr/bin/env python
"""Process entry point for a configured optimization run. No logic lives here."""

import argparse
import json
import os
import sys

# Suppress OpenMDAO's auto-generated {problem}_out/reports/ trees. Must precede
# the openmdao import, which happens inside mdao_su2.workflows.tasks.
os.environ.setdefault("OPENMDAO_REPORTS", "0")


def build_parser():
    # Choices from the schema, never hardcoded.
    from mdao_su2.config.execution_settings import TASKS
    from mdao_su2.config.optimization_settings import OPTIMIZERS

    p = argparse.ArgumentParser(
        description="Run a configured analysis, derivative check or optimization.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Tasks:\n  run_model: evaluate once\n  trim: match lift targets\n"
        "  compute_totals: evaluate total derivatives\n  check_totals: compare totals with FD\n"
        "  run_driver: optimize\n  polar: sweep angles\n\n"
        "Examples:\n  python run/task.py --config cases/adodg1_naca0012_euler/input/configs/opt_hh_even.toml --print-config\n"
        "  python run/task.py --config cases/adodg1_naca0012_euler/input/configs/opt_hh_even.toml --task run_model --run-id baseline",
    )
    p.add_argument("--config", required=True, help="path to a run TOML")
    p.add_argument("--task", choices=list(TASKS), help="task to execute (see task summaries below)")
    p.add_argument("--optimizer", choices=list(OPTIMIZERS), help="optimizer implementation")
    p.add_argument("--cl-target", type=float, help="lift equality target")
    p.add_argument("--ffd", help="geometry.ffd key, e.g. ffd10 / ffd20 / ffd30")
    p.add_argument("--run-id", help="output directory name under the case output root")
    p.add_argument(
        "--on-exists", choices=["fail", "resume", "overwrite"], help="what to do if the run directory already exists"
    )
    p.add_argument(
        "--seed-from",
        metavar="RUN_ID",
        help="seed the flow and adjoint restarts of every point from "
        "that run's final/: one flow and one adjoint "
        "[[restart.seed]] entry",
    )
    # Concurrent points: requires np % n_points == 0, changes model topology.
    p.add_argument("--parallel-points", action="store_true", default=None, help="solve operating points concurrently")
    p.add_argument("--no-trim", action="store_true", help="disable the initial lift trim")
    p.add_argument("--no-constraints", action="store_true", help="disable geometry constraints")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any config key, repeatable (e.g. --set dv.shape.n_dv=30)",
    )
    p.add_argument(
        "--band",
        dest="bands",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="state an acceptance band for check_totals, repeatable: "
        "alpha, shape (the flat band) or moment_pivot; applied "
        "as a --set of its [verification] key",
    )
    p.add_argument(
        "--print-config", action="store_true", help="dump the resolved config as JSON and exit (no solver, no MPI)"
    )
    return p


# Named flag -> the dotted config key it sets.  A flag is only sugar for a
# --set, so there is exactly one override mechanism to reason about.
_FLAG_KEYS = {
    "task": "execution.task",
    "optimizer": "optimizer.name",
    "cl_target": "constraints.lift.equals",  # sets the equality; no-op under kind='min'/'range'
    "ffd": "geometry.ffd",
    "run_id": "output.run_id",
    "on_exists": "output.on_exists",
    "parallel_points": "execution.parallel_points",
}


def collect_overrides(args):
    """Named flags first, then --band, then --set, so --set always wins."""
    from mdao_su2.config.toml_processor import parse_band_override, parse_set_override

    overrides = {}
    for flag, key in _FLAG_KEYS.items():
        value = getattr(args, flag)
        if value is not None:
            overrides[key] = value
    if args.seed_from is not None:
        overrides["restart.seed"] = [{"kind": kind, "from": args.seed_from} for kind in ("flow", "adjoint")]
    if args.no_trim:
        overrides["trim.enabled"] = False
    if args.no_constraints:
        overrides["constraints.geometry"] = False
    for item in args.bands:
        key, value = parse_band_override(item)
        overrides[key] = value
    for item in args.overrides:
        key, value = parse_set_override(item)
        overrides[key] = value
    return overrides


def main(argv=None):
    args = build_parser().parse_args(argv)

    from mdao_su2.base.errors import ConfigError
    from mdao_su2.config.toml_processor import load_config

    overrides = collect_overrides(args)

    if args.print_config:
        # No MPI, no solver: the fast path for checking what a sweep will run.
        from mdao_su2.config.feature_switches import report
        from mdao_su2.config.toml_processor import resolve_dict

        cfg = load_config(args.config, overrides, check_files=False)
        resolved = cfg.to_dict()
        resolved["toggles"] = report(resolve_dict(args.config, overrides), cfg.overrides)
        resolved["formulation"] = cfg.objective_formulation
        from mdao_su2.config.dv_settings import build_design_variable_table

        resolved["design_variables"] = build_design_variable_table(cfg)
        json.dump(resolved, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return 0

    from mpi4py import MPI

    from mdao_su2.records.output.console import show_warnings_once
    from mdao_su2.workflows.tasks.runner import execute

    comm = MPI.COMM_WORLD
    show_warnings_once(comm)
    try:
        cfg = load_config(args.config, overrides, comm=comm)
    except ConfigError as exc:
        # Every rank raises the same error; only one should print it.
        if comm.rank == 0:
            print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    # argv goes into provenance.json for reproducibility.
    try:
        execute(cfg, comm=comm, argv=sys.argv if argv is None else ["run/task.py", *argv])
    except ConfigError as exc:
        if comm.rank == 0:
            print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        # A gate, a stopped driver or a failed task printed its own report (the
        # traceback is in logs/solver.log); exit 1 = failed, 3 = inconclusive.
        if not (getattr(exc, "reported", False) or getattr(exc, "console_reported", False)):
            raise
        return getattr(exc, "exit_code", 1)

    return 0


if __name__ == "__main__":
    sys.exit(main())
