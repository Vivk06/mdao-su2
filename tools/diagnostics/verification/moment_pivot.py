#!/usr/bin/env python
"""Judge the two-pivot moment-transfer identity of dC_M/dalpha after a ``compute_totals`` run.

Runs ``execution.task = "compute_totals"`` under ``mdao_su2.workflows.verification.moment_pivot::MomentPivot``.
The reference-run measurements come from the flags (one per ``MomentPivotConfig`` field). The run
must integrate the moment about a pivot other than ``--reference-pivot-x`` and list C_M in
``[verification] alpha_outputs``. Exit 0 when the identity holds within ``--band-pivot``, 1 when it
does not, 2 on a configuration error or unmet precondition.

Example::

    $(bash tools/bind_cores.sh <np>) python tools/diagnostics/verification/moment_pivot.py --config cases/<case>/input/configs/<file>.toml --run-id <id> --dcm-dalpha-ref <v> --dcl-dalpha <v> --dcd-dalpha <v> --cl <v> --cd <v> --alpha-deg <v>
"""

import argparse
import dataclasses
import os
import sys

# Suppress OpenMDAO's auto-generated {problem}_out/reports/ trees; must precede the openmdao import.
os.environ.setdefault("OPENMDAO_REPORTS", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from instrument_cli import add_common_arguments, run_instrument  # noqa: E402

from mdao_su2.workflows.verification.moment_pivot import MomentPivotConfig  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    add_common_arguments(parser)
    for field in dataclasses.fields(MomentPivotConfig):
        parser.add_argument(
            "--" + field.name.replace("_", "-"),
            dest=field.name,
            type=type(field.default),
            default=field.default,
            help=f"MomentPivotConfig.{field.name} (default {field.default!r})",
        )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = MomentPivotConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(MomentPivotConfig)})

    def make_instrument(cfg):
        from mdao_su2.workflows.verification.moment_pivot import MomentPivot, check_preconditions

        return MomentPivot(config), check_preconditions(cfg, config)

    return run_instrument(args, make_instrument, "pass", "tools/diagnostics/verification/moment_pivot.py")


if __name__ == "__main__":
    sys.exit(main())
