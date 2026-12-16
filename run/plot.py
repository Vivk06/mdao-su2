#!/usr/bin/env python
"""Design-variable mapping, optimization diagnostics and span-load figures.

General CFD field, shape and tabular plots are provided by ``su2plot``.
Each parent command writes to the directory given by ``-o``.
"""

import argparse
import os
import sys

os.environ.setdefault("OPENMDAO_REPORTS", "0")


class UsageError(Exception):
    """A command-line value that cannot be used (exit 2)."""


def _list(value):
    """``'a,b'`` as ``['a', 'b']``, or None."""
    items = [v.strip() for v in value.split(",") if v.strip()] if value else []
    return items or None


def _floats(value, what):
    try:
        return [float(v) for v in _list(value) or []] or None
    except ValueError:
        raise UsageError(f"{what} takes comma-separated numbers, got {value!r}") from None


def _pair(value, what):
    numbers = _floats(value, what)
    if numbers is None or len(numbers) != 2:
        raise UsageError(f"{what} takes two numbers, lo,hi")
    return tuple(numbers)


def _scalar_or_list(numbers):
    return numbers[0] if numbers and len(numbers) == 1 else numbers


def _labels(args, count):
    labels = args.label or None
    if labels and len(labels) != count:
        raise UsageError(f"{count} inputs but {len(labels)} --label values")
    return labels


def _shared(p):
    g = p.add_argument_group("output and style")
    g.add_argument("-o", "--out", required=True, metavar="DIR", help="output directory (created)")
    g.add_argument("--format", dest="fmt", choices=["png", "pdf"], default="png", help="image format (default png)")
    g.add_argument("--dpi", type=int, help="resolution (default the package DPI)")
    g.add_argument("--figsize", metavar="WxH", help="figure size in inches, e.g. 8x4 (default the figure's own)")
    g.add_argument("--colors", metavar="LIST", help="comma-separated colours, one per entry")
    g.add_argument("--styles", metavar="LIST", help="comma-separated linestyles, one per entry; write --styles=-,--")
    g.add_argument(
        "--palette",
        choices=["default", "categorical"],
        default="default",
        help="colour sequence when --colors is not given",
    )
    g.add_argument("--legend-out", action="store_true", help="also write legend.<fmt>")
    g.add_argument("--xlim", metavar="LO,HI", help="x limits of every panel; write --xlim=LO,HI")
    g.add_argument("--ylim", metavar="LO,HI", help="y limits of a one-panel figure; write --ylim=LO,HI")
    g.add_argument(
        "--no-footer",
        action="store_true",
        help="leave the provenance footer off the images (manifest.json keeps the command)",
    )
    g.add_argument(
        "--legend-below", action="store_true", help="one legend below the panels in place of the per-axes legends"
    )
    g.add_argument(
        "--font-scale",
        type=float,
        default=1.0,
        metavar="K",
        help="multiply every text size by K, e.g. 1.4 for slides (default 1)",
    )


def _inputs(p, what):
    p.add_argument("files", nargs="*", metavar="FILE", help=f"{what} (N files = N entries)")
    p.add_argument(
        "--file",
        action="append",
        default=[],
        metavar="FILE",
        dest="more_files",
        help="one more input file (repeatable)",
    )
    p.add_argument(
        "--label",
        action="append",
        default=[],
        metavar="TEXT",
        help="entry label, repeated, order-matched to the files (default file stem)",
    )


def _view_angles(p, what):
    g = p.add_argument_group("3D view")
    g.add_argument("--elev", type=float, metavar="DEG", help=f"view elevation of {what}")
    g.add_argument("--azim", type=float, metavar="DEG", help=f"view azimuth of {what}")


class _Group(argparse.Action):
    """Place each sample in the most recent named iteration group."""

    def __call__(self, parser, namespace, values, option_string=None):
        if self.dest == "curve":
            namespace.groups.append({"label": values, "samples": []})
        else:
            if not namespace.groups:
                namespace.groups.append({"label": None, "samples": []})
            namespace.groups[-1]["samples"].append(values)


def _groups(p):
    p.add_argument("--curve", action=_Group, metavar="LABEL", help="start a named iteration group")
    p.add_argument(
        "--sample",
        action=_Group,
        metavar="CSV|HST[:row=N]",
        help="numeric CSV rows or one pyOptSparse .hst major iteration",
    )
    p.add_argument(
        "--row", type=int, default=-1, help="selected row of each sample (default: all CSV rows, last .hst iteration)"
    )
    p.set_defaults(groups=[])


def _sample_specs(args):
    """Ordered optimizer or CSV samples for each iteration group."""
    from mdao_su2.records.plotting.plot_data import SampleSpec

    groups = []
    for group in args.groups:
        specs = []
        for text in group["samples"]:
            path, separator, selector = text.rpartition(":row=")
            if separator:
                try:
                    row = int(selector)
                except ValueError:
                    raise UsageError(f"--sample {text!r}: row must be an integer") from None
            else:
                path, row = text, args.row
            if not path:
                raise UsageError("--sample needs a file path")
            specs.append(SampleSpec(path=path, row=row))
        if not specs:
            raise UsageError("an iteration group has no --sample")
        groups.append((group["label"], specs))
    if not groups:
        raise UsageError("give at least one --sample")
    return groups


def _group_labels(args, groups):
    labels = args.label or None
    if labels:
        if len(labels) != len(groups):
            raise UsageError(f"{len(groups)} curves but {len(labels)} --label values")
        return labels
    named = [g[0] for g in groups]
    return [n or f"series {i + 1}" for i, n in enumerate(named)]


def _options(args, argv):
    from mdao_su2.records.plotting.figure_sheet import PlotOptions

    figsize = None
    if args.figsize:
        try:
            w, h = args.figsize.lower().split("x")
            figsize = (float(w), float(h))
        except ValueError:
            raise UsageError("--figsize takes WxH in inches, e.g. 8x4") from None
    if args.font_scale <= 0:
        raise UsageError("--font-scale takes a positive number, e.g. 1.4")
    return PlotOptions(
        fmt=args.fmt,
        dpi=args.dpi,
        figsize=figsize,
        colors=_list(args.colors),
        styles=_list(args.styles),
        palette=args.palette,
        xlim=_pair(args.xlim, "--xlim") if args.xlim else None,
        ylim=_pair(args.ylim, "--ylim") if args.ylim else None,
        legend_out=args.legend_out,
        cmd="plot.py " + " ".join(argv),
        footer=not args.no_footer,
        font_scale=args.font_scale,
        legend_below=args.legend_below,
    )


def _files(args):
    files = list(getattr(args, "files", [])) + list(getattr(args, "more_files", []))
    if not files:
        raise UsageError("give at least one input file")
    return files


def _constraints(text):
    """``{name: {'target', 'kind'}}`` of ``NAME[=TARGET][:eq|ineq]`` items."""
    if not text:
        return None
    specs = {}
    for item in _list(text):
        name, explicit = item, None
        head, sep, tail = item.rpartition(":")
        if sep and tail in ("eq", "ineq"):
            name, explicit = head, tail
        target = None
        if "=" in name:
            name, _, value = name.partition("=")
            try:
                target = float(value)
            except ValueError:
                raise UsageError(f"--constraints target {value!r} is not a number") from None
        kind = explicit or ("eq" if target is not None else "ineq")
        specs[name] = {"target": target, "kind": kind}
    return specs


def _crest(args):
    if args.crest:
        return _floats(args.crest, "--crest")
    if args.n_dv or args.distribution:
        if not (args.n_dv and args.distribution):
            raise UsageError("--n-dv and --distribution go together")
        from mdao_su2.geometry.hicks_henne import compute_bump_locations

        return [float(v) for v in compute_bump_locations(args.n_dv, args.distribution)]
    return None


def _dv_scale(items):
    out = {}
    for item in items:
        name, _, value = item.partition("=")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            raise UsageError(f"--dv-scale takes NAME=S, e.g. shape=88, not {item!r}") from None
        if not name.strip() or out[name.strip()] == 0:
            raise UsageError(f"--dv-scale takes NAME=S with S non-zero, not {item!r}")
    return out


def _margin_rows(items):
    """Rows for ``plot_iterations`` from ``EXPR>=VAL`` / ``<=`` / ``==`` strings."""
    from mdao_su2.records.plotting.plot_data import PlotDataError, linear_terms

    rows = []
    for text in items:
        for op, op_key in ((">=", "lower"), ("<=", "upper"), ("==", "equals")):
            if op in text:
                expr, _, value = text.partition(op)
                key = op_key
                break
        else:
            raise UsageError(f"--margin {text!r} needs >=, <= or ==")
        try:
            bound = float(value)
        except ValueError:
            raise UsageError(f"--margin {text!r}: {value!r} is not a number") from None
        try:
            terms, offset = linear_terms(expr)
        except PlotDataError as exc:
            raise UsageError(f"--margin {text!r}: {exc}") from exc
        rows.append({"name": text.strip(), "terms": terms, "offset": offset, key: bound})
    return rows


def build_parser():
    root = argparse.ArgumentParser(prog="run/plot.py", description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)

    def add(name, help_text):
        parser = sub.add_parser(name, help=help_text)
        _shared(parser)
        if name in ("optimizer", "dv-map"):
            parser.add_argument("--figures", help="comma-separated figure names")
        return parser

    p = add("dv-map", "Hicks-Henne, CST and FFD design-variable maps")
    p.add_argument("--config", required=True, metavar="TOML")
    p.add_argument("--wall", metavar="VTU")
    p.add_argument("--dvs", metavar="NPY")
    _view_angles(p, "ffd_box_3d")

    p = add("optimizer", "objective, constraint and DV histories from pyOptSparse .hst")
    _inputs(p, "pyOptSparse .hst")
    p.add_argument("--constraints", help="NAME[=TARGET][:eq|ineq], comma-separated")
    p.add_argument("--dv", help="design variable of dv_profile")
    p.add_argument("--dv-scale", action="append", default=[], metavar="NAME=S")
    p.add_argument("--crest", help="bump crest positions, comma-separated")
    p.add_argument("--n-dv", type=int, help="Hicks-Henne bumps per surface")
    p.add_argument("--distribution", choices=["even", "1-cos"])
    p.add_argument("--bounds", help="DV lower and upper bounds: LO,HI")
    p.add_argument("--unit", type=float, default=1e-3)
    p.add_argument("--iteration", type=int, default=-1)

    p = add("iterations", "objective changes and linear-constraint margins")
    _groups(p)
    p.add_argument("--label", action="append", default=[])
    p.add_argument("--expr", action="append", default=[])
    p.add_argument("--margin", action="append", default=[])
    p.add_argument("--absolute", action="store_true")
    p.add_argument("--y-label", action="append", default=[])

    p = add("span-load", "sectional lift and elliptic-load comparison")
    _inputs(p, "surface .vtu")
    p.add_argument("--aoa", help="AOA in degrees, one or one per surface")
    p.add_argument("--ref-area", help="modelled-wing reference area, one or one per surface")
    p.add_argument("--su2-cfg", action="append", default=[], metavar="CFG")
    p.add_argument("--semispan", required=True, type=float)
    p.add_argument("--n-stations", type=int, default=60)
    p.add_argument("--span-axis", choices=["x", "y", "z"], default="y")
    p.add_argument("--lift-axis", choices=["x", "y", "z"], default="z")
    p.add_argument("--no-ratio", action="store_true")
    return root


def run(args, argv):
    from mdao_su2.records.plotting import run_figures

    options = _options(args, argv)
    if args.command == "dv-map":
        from mdao_su2.base.errors import ConfigError
        from mdao_su2.config.toml_processor import load_config

        try:
            cfg = load_config(args.config, overrides={}, check_files=False)
        except ConfigError as exc:
            raise UsageError(f"configuration: {exc}") from exc
        return run_figures.plot_dv_map(
            cfg,
            args.out,
            figures=_list(args.figures),
            wall=args.wall,
            dvs=args.dvs,
            options=options,
            elev=args.elev,
            azim=args.azim,
        )
    if args.command == "optimizer":
        files = _files(args)
        return run_figures.plot_optimizer(
            files,
            args.out,
            labels=_labels(args, len(files)),
            figures=_list(args.figures),
            constraints=_constraints(args.constraints),
            dv=args.dv,
            crest=_crest(args),
            bounds=_pair(args.bounds, "--bounds") if args.bounds else (None, None),
            unit=args.unit,
            iteration=args.iteration,
            options=options,
            dv_scale=_dv_scale(args.dv_scale),
        )
    if args.command == "iterations":
        groups = _sample_specs(args)
        if not (args.expr or args.margin):
            raise UsageError("give --expr or --margin")
        return run_figures.plot_iterations(
            [g[1] for g in groups],
            args.out,
            exprs=args.expr,
            rows=_margin_rows(args.margin),
            labels=_group_labels(args, groups),
            percent=not args.absolute,
            options=options,
            y_labels=dict(zip(args.expr, args.y_label)) if args.y_label else None,
        )
    files = _files(args)
    return run_figures.plot_span_load(
        files,
        args.out,
        labels=_labels(args, len(files)),
        alpha=_scalar_or_list(_floats(args.aoa, "--aoa")),
        ref_area=_scalar_or_list(_floats(args.ref_area, "--ref-area")),
        cfgs=args.su2_cfg or None,
        semispan=args.semispan,
        n_stations=args.n_stations,
        span_axis=args.span_axis,
        lift_axis=args.lift_axis,
        ratio=not args.no_ratio,
        options=options,
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    try:
        written = run(args, argv)
    except UsageError as exc:
        print(f"USAGE ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"PLOT ERROR: {exc}", file=sys.stderr)
        return 1
    for name, path in written.items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
