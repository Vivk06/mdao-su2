#!/usr/bin/env python
"""Archive the shape sensitivity fields of a ``compute_totals`` run and check their contraction.

Runs ``execution.task = "compute_totals"`` under ``mdao_su2.workflows.verification.shape_sensitivity::shape_sensitivities``.
Exit 0 when every captured contraction matches the analytic shape totals, 1 when one does not,
2 on a configuration error or unmet precondition.

Example::

    $(bash tools/bind_cores.sh <np>) python tools/diagnostics/verification/shape_sensitivity.py --config cases/<case>/input/configs/<file>.toml --run-id <id>
"""

import argparse
import os
import sys

# Suppress OpenMDAO's auto-generated {problem}_out/reports/ trees; must precede the openmdao import.
os.environ.setdefault("OPENMDAO_REPORTS", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from instrument_cli import add_common_arguments, run_instrument  # noqa: E402


def make_instrument(cfg):
    from mdao_su2.workflows.verification.shape_sensitivity import check_preconditions, shape_sensitivities

    return shape_sensitivities, check_preconditions(cfg)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    add_common_arguments(parser)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return run_instrument(
        args, make_instrument, "contraction_pass", "tools/diagnostics/verification/shape_sensitivity.py"
    )


if __name__ == "__main__":
    sys.exit(main())
