"""Shared command line of the verification tools: load a run TOML, run ``compute_totals`` under an instrument.

Each tool script in this directory builds its own parser on ``add_common_arguments``, chooses the
instrument and calls ``run_instrument``. Run the scripts by path; this directory is not a package.
"""

import sys

COMMON_EXIT = {"config": 2, "failed": 1, "ok": 0}


def add_common_arguments(parser):
    """Add ``--config``, repeatable ``--set`` and ``--run-id`` to ``parser``."""
    parser.add_argument("--config", required=True, help="path to a run TOML")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any config key, repeatable (execution.task is fixed to compute_totals)",
    )
    parser.add_argument("--run-id", help="output directory name under the case output root")


def collect_overrides(args):
    """Return the override dict: ``--run-id``, then ``--set``; the task is forced to ``compute_totals``.

    Raises ``ConfigError`` when ``--set`` names ``execution.task``.
    """
    from mdao_su2.base.errors import ConfigError
    from mdao_su2.config.toml_processor import parse_set_override

    overrides = {}
    if args.run_id is not None:
        overrides["output.run_id"] = args.run_id
    for item in args.overrides:
        key, value = parse_set_override(item)
        if key == "execution.task":
            raise ConfigError("this tool runs task compute_totals; remove --set execution.task=...")
        overrides[key] = value
    overrides["execution.task"] = "compute_totals"
    return overrides


def run_instrument(args, make_instrument, passed_key, program):
    """Load the config, check the instrument's preconditions, run the task and return the exit code.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments from a parser built on ``add_common_arguments``.
    make_instrument : callable
        ``make_instrument(cfg)`` returns ``(instrument, errors)``; ``errors`` lists the
        precondition messages, empty when the run may start.
    passed_key : str
        Key of the instrument record that is true when the instrument passes.
    program : str
        Script path stored in ``provenance.json``.
    """
    from mpi4py import MPI

    from mdao_su2.base.errors import ConfigError
    from mdao_su2.config.toml_processor import load_config
    from mdao_su2.records.output.console import show_warnings_once
    from mdao_su2.workflows.tasks.runner import execute

    comm = MPI.COMM_WORLD
    show_warnings_once(comm)
    try:
        cfg = load_config(args.config, collect_overrides(args), comm=comm)
        instrument, errors = make_instrument(cfg)
        if errors:
            raise ConfigError("; ".join(errors))
    except ConfigError as exc:
        # Every rank raises the same error; only one should print it.
        if comm.rank == 0:
            print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return COMMON_EXIT["config"]

    argv = [program, *sys.argv[1:]]
    try:
        result, _ = execute(cfg, comm=comm, argv=argv, instrument=instrument)
    except ConfigError as exc:
        if comm.rank == 0:
            print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return COMMON_EXIT["config"]
    except Exception as exc:
        # The task printed its own report or failure line; the traceback is in logs/solver.log.
        if not (getattr(exc, "reported", False) or getattr(exc, "console_reported", False)):
            raise
        return getattr(exc, "exit_code", 1)

    record = (result or {}).get(instrument.name, {})
    return COMMON_EXIT["ok"] if record.get(passed_key) else COMMON_EXIT["failed"]
