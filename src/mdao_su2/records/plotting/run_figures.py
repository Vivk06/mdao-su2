"""Design-variable mapping and optimization diagnostic figures."""

import os

import numpy as np
from su2plot.vtu import VtuFormatError, read_su2_vtu

from ...geometry.parameterizations import figure_kinds, has
from .figure_sheet import (
    COMPARE_DEFAULT,
    GRID,
    TEXT,
    PlotOptions,
    PlotsError,
    Sheet,
    legend_below,
    require_value,
    resolve_labels,
    resolve_option_styles,
    resolve_paths,
    resolve_per_input,
    resolve_styles,
    sequential,
    series_kwargs,
    series_styles,
    style_axes,
)
from .geometry_figures import (
    basis_functions,
    cst_classification,
    dv_influence,
    dv_map,
    dv_map_panels,
    ffd_box,
    ffd_box_3d,
    section_setup,
)
from .plot_data import PlotDataError, alias, evaluate, linear_row_margin, load_dvs, load_groups, read_hst, read_inputs

RATIO_FLOOR = 0.25


def read_surface(path):
    """Read a surface VTU for the span-load or FFD-box figure."""
    if not os.path.isfile(path):
        raise PlotDataError(f"Surface file not found: {path}")
    if os.path.splitext(path)[1].lower() != ".vtu":
        raise PlotDataError(f"Surface file {path}: expected .vtu")
    try:
        return read_su2_vtu(path)
    except (VtuFormatError, KeyError, ValueError) as exc:
        raise PlotDataError(f"Surface file {path} is not a readable VTU file: {exc}") from exc


def _finish_history(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT)
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT)
    ax.grid(True, alpha=0.25, color=GRID)
    ax.tick_params(labelsize=8, colors=TEXT)


def optimizer_history(ax, entries, colors=None, styles=None):
    """Every objective of each ``.hst`` against major iteration, N entries."""
    colors, styles = resolve_styles(len(entries), colors, styles)
    for i, (label, hst) in enumerate(entries):
        names = list(hst["objectives"])
        for name in names:
            ax.plot(
                hst["iterations"],
                hst["objectives"][name],
                color=colors[i],
                ls=styles[i],
                lw=1.2,
                marker="o",
                markersize=2.5,
                markeredgewidth=0,
                label=label if len(names) == 1 else f"{label} {name}",
            )
    _finish_history(ax, "Major iteration", "Objective")
    ax.legend(fontsize=7, framealpha=0.9)


def constraint_history(axes, entries, constraints, colors=None, styles=None):
    """Constraint values against major iteration, one axes per constraint, N entries.

    ``constraints`` is ``{'C_L': {'target': 0.824, 'kind': 'eq'}, ...}``; a
    key matches the first ``.hst`` constraint whose name contains it, and
    ``target`` (when not None) is a dashed (``eq``) or dotted line.
    """
    colors, styles = resolve_styles(len(entries), colors, styles)
    for ax, (name, spec) in zip(axes, constraints.items()):
        for i, (label, hst) in enumerate(entries):
            hit = next(((k, v) for k, v in hst["constraints"].items() if name in k), None)
            if hit is None:
                ax.text(
                    0.5,
                    0.5 - 0.1 * i,
                    f"{label}: {name} not in history",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=8,
                    color=TEXT,
                )
                continue
            key, values = hit
            values = np.asarray(values)
            if values.ndim > 1:
                values = values[:, 0]
            ax.plot(
                hst["iterations"][: len(values)],
                values,
                color=colors[i],
                ls=styles[i],
                lw=1.2,
                marker="o",
                markersize=2.5,
                markeredgewidth=0,
                label=f"{label} {key}",
            )
        target = spec.get("target")
        if target is not None:
            ax.axhline(
                target,
                color="black",
                ls="--" if spec.get("kind", "eq") == "eq" else ":",
                lw=0.9,
                label=f"target = {target}",
            )
        _finish_history(ax, "Major iteration", name)
        ax.ticklabel_format(useOffset=False)
        ax.legend(fontsize=7, framealpha=0.9)


def _grid(fig, count, width=4.2, height=3.0, max_cols=3):
    """``count`` panels in rows of at most ``max_cols``; returns the used axes."""
    cols = min(count, 2 if count == 4 else max_cols)
    rows = -(-count // cols)
    fig.set_size_inches(width * cols, height * rows)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    for ax in axes[count:]:
        ax.axis("off")
    return axes[:count]


def _finish_comparison(fig, axes):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if len(labels) > 1:
        legend_below(fig, handles, labels)


def _iterations(data):
    """The x values of an iteration table: its ``iteration`` column, else the row index."""
    if "iteration" in data:
        return np.asarray(data["iteration"], dtype=float)
    return np.arange(len(next(iter(data.values()))), dtype=float)


def iteration_change(fig, entries, exprs, colors=None, styles=None, percent=True, y_labels=None):
    """Change of each expression from its first row, one panel per expression, N entries.

    ``entries`` are ``[(label, columns)]`` with ``columns`` a ``{name: array}``
    iteration table (one value per iteration; an ``iteration`` column is the
    x axis, else the row index). The change is a percentage of the first value
    when ``percent`` else the difference. ``y_labels`` maps an expression to
    its y axis label (default ``change from iteration 0``, with ``(%)`` for
    a percentage).
    """
    colors, styles = resolve_styles(len(entries), colors, styles)
    axes = _grid(fig, len(exprs))
    for index, (label, columns) in enumerate(entries):
        kw = series_kwargs(colors, styles, index)
        x = _iterations(columns)
        for ax, expr in zip(axes, exprs):
            y = evaluate(expr, columns) * np.ones(len(x))
            ax.plot(x, 100.0 * (y / y[0] - 1.0) if percent else y - y[0], label=label, **kw)
    for ax, expr in zip(axes, exprs):
        ax.axhline(0.0, color="black", lw=0.8)
        style_axes(
            ax,
            xlabel="iteration",
            title=expr,
            ylabel=(y_labels or {}).get(expr)
            or ("change from iteration 0 (%)" if percent else "change from iteration 0"),
        )
    _finish_comparison(fig, axes)


def linear_margins(fig, entries, rows, colors=None, styles=None):
    """Margin of each linear constraint row by iteration (%), one panel per row, N entries.

    ``entries`` are ``[(label, columns)]`` as for :func:`iteration_change`.
    ``rows`` are dicts with ``name``, ``terms`` (``(column, coeff)``),
    ``offset`` and the bounds ``lower``, ``upper``, ``equals``. The margin is
    the distance to the bound over the magnitude of the terms working against
    it (``series.linear_row_margin``); zero is the bound and positive is met.
    """
    colors, styles = resolve_styles(len(entries), colors, styles)
    axes = _grid(fig, len(rows), width=4.6)
    for ax, row in zip(axes, rows):
        for index, (label, columns) in enumerate(entries):
            margin = linear_row_margin(
                columns, row["terms"], row.get("offset", 0.0), row.get("lower"), row.get("upper"), row.get("equals")
            )
            ax.plot(_iterations(columns), margin, label=label, **series_kwargs(colors, styles, index))
        ax.axhline(0.0, color="black", lw=1.0)
        style_axes(ax, xlabel="iteration", title=row["name"], ylabel="margin to the bound (%)")
    _finish_comparison(fig, axes)


def dv_profile(
    fig,
    entries,
    crest,
    colors=None,
    styles=None,
    lower=None,
    upper=None,
    unit=1e-3,
    groups=("upper surface", "lower surface"),
    unit_label=r"$10^{-3}\,c$",
):
    """Design-variable values against bump crest, one panel per group, N entries.

    ``entries`` are ``[(label, vector)]``; each vector holds ``len(groups)``
    consecutive blocks of ``len(crest)`` values (upper surface then lower).
    Values and the dotted ``lower``/``upper`` bounds are divided by ``unit``.
    """
    colors, styles = resolve_styles(len(entries), colors, styles)
    n = len(crest)
    axes = fig.subplots(1, len(groups), sharey=True, squeeze=False)[0]
    fig.set_size_inches(4.5 * len(groups), 3.4)
    for index, (label, vector) in enumerate(entries):
        vector = np.asarray(vector, dtype=float).ravel()
        if vector.size != n * len(groups):
            raise ValueError(f"{label}: {vector.size} design variables, expected {len(groups)} x {n}")
        kw = series_kwargs(colors, styles, index)
        for g, ax in enumerate(axes):
            ax.plot(crest, vector[g * n : (g + 1) * n] / unit, label=label, **kw)
    for ax, name in zip(axes, groups):
        for bound in (lower, upper):
            if bound is not None:
                ax.axhline(bound / unit, color="black", ls=":", lw=1.0)
        ax.axhline(0.0, color="0.5", lw=0.6)
        style_axes(ax, xlabel="bump crest x/c", title=name)
    axes[0].set_ylabel(f"amplitude ({unit_label}); dotted: bounds", fontsize=8)
    _finish_comparison(fig, axes)


def _dv_columns(hst):
    """``[(name, values per major iteration)]``: one per design-variable element, ``name[i]``."""
    columns = []
    for name, table in hst["dvs"].items():
        table = np.asarray(table, dtype=float)
        if table.ndim == 1:
            columns.append((name, table))
        else:
            columns += [(f"{name}[{j}]", table[:, j]) for j in range(table.shape[1])]
    return columns


def dv_history(ax, entries, lower=None, upper=None):
    """Every design-variable element against major iteration, one line each, N entries.

    ``entries`` are ``[(label, hst)]`` (``readers.read_hst``); a vector design
    variable draws one line per element, named ``name[i]``. Colour is per
    element: the default palette up to its length, else ``style.sequential``
    by element index with a colour bar in place of the per-element legend.
    The entries are solid, dashed, dash-dotted and dotted in turn (more than
    four raise). ``lower`` and ``upper`` (when not None) are dotted lines.
    """
    dashes = ["-", "--", "-.", ":"]
    if len(entries) > len(dashes):
        raise ValueError(f"dv_history draws at most {len(dashes)} entries")
    count = len(_dv_columns(entries[0][1]))
    many = count > len(COMPARE_DEFAULT)
    colors = sequential(count) if many else series_styles(count)[0]
    for i, (label, hst) in enumerate(entries):
        for j, (name, values) in enumerate(_dv_columns(hst)):
            ax.plot(
                hst["iterations"],
                values,
                color=colors[j % len(colors)],
                ls=dashes[i],
                lw=1.0 if many else 1.2,
                marker="o",
                ms=2.5,
                mew=0,
                label=name if len(entries) == 1 else f"{label} {name}",
            )
    for bound in (lower, upper):
        if bound is not None:
            ax.axhline(bound, color="black", ls=":", lw=0.9)
    style_axes(ax, xlabel="Major iteration", ylabel="Design variable value")
    if not many:
        ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
        return
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    bar = ax.figure.colorbar(ScalarMappable(Normalize(0, count - 1), sequential()), ax=ax, pad=0.02)
    bar.set_label(f"element index (0 to {count - 1})", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    if len(entries) > 1:
        ax.legend(
            handles=[Line2D([], [], color="black", ls=dashes[i], label=label) for i, (label, _) in enumerate(entries)],
            fontsize=7,
            frameon=False,
            loc="best",
        )


def span_load_figure(fig, entries, semispan, colors=None, styles=None, ratio=True):
    """Sectional load ``l'(y)`` and its ratio to the elliptic load of the same lift.

    ``entries`` are ``[(label, load_record)]``. The top panel draws each load
    solid and its elliptic distribution dotted in the same colour, with the
    Trefftz efficiency ``e`` of the sine fit in the legend; the bottom panel
    draws ``l' / l'_elliptic`` where the elliptic load exceeds
    ``RATIO_FLOOR`` of its peak, with 1 as the reference line. With
    ``ratio=False`` only the load panel is drawn.
    """
    colors, styles = resolve_styles(len(entries), colors, styles)
    if ratio:
        top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    else:
        top, bottom = fig.subplots(), None
    for i, (label, rec) in enumerate(entries):
        top.plot(
            rec["y"],
            rec["lprime"],
            color=colors[i],
            ls=styles[i],
            lw=1.4,
            label=f"{label}: $C_L$ = {rec['CL']:.4f}, $e$ = {rec['e_trefftz']:.4f}",
        )
        top.plot(rec["y"], rec["elliptic"], color=colors[i], ls=":", lw=1.0)
        if bottom is not None:
            keep = rec["elliptic"] > RATIO_FLOOR * rec["elliptic"].max()
            bottom.plot(
                rec["y"][keep], rec["lprime"][keep] / rec["elliptic"][keep], color=colors[i], ls=styles[i], lw=1.4
            )
    top.plot([], [], color="grey", ls=":", lw=1.0, label="elliptic, same $C_L$")
    style_axes(
        top,
        ylabel="sectional lift $l' = c_l c$ (per unit $q$)",
        xlabel=None if bottom is not None else "span coordinate",
    )
    if bottom is not None:
        bottom.axhline(1.0, color="black", lw=0.8)
        style_axes(bottom, xlabel="span coordinate", ylabel="$l' / l'_{elliptic}$")
    top.set_xlim(0.0, semispan)
    top.legend(fontsize=7, framealpha=0.9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))


def _req(entry, inputs, ndim=None, parameterization=None, default=True):
    """The input contract for a parent figure.

    ``entry`` is the entry-point function (``plotting/run_figures.py``) that draws it and
    ``inputs`` the input kinds it accepts (``hst``, ``series``, ``config``);
    ``default`` says whether the entry point draws it when no figure is named.
    """
    return {
        "entry": entry,
        "inputs": tuple(inputs),
        "ndim": ndim,
        "parameterization": parameterization,
        "default": default,
    }


FIGURES = {
    "optimizer_history": (optimizer_history, _req("plot_optimizer", ("hst",))),
    "constraint_history": (constraint_history, _req("plot_optimizer", ("hst",))),
    "dv_history": (dv_history, _req("plot_optimizer", ("hst",))),
    "dv_profile": (dv_profile, _req("plot_optimizer", ("hst",), default=False)),
    "iteration_change": (iteration_change, _req("plot_iterations", ("series",), default=False)),
    "linear_margins": (linear_margins, _req("plot_iterations", ("series",), default=False)),
    "dv_map": (dv_map, _req("plot_dv_map", ("config",))),
    "ffd_box_3d": (ffd_box_3d, _req("plot_dv_map", ("config",), 3, figure_kinds("ffd_box_3d"), default=False)),
    "ffd_box": (ffd_box, _req("plot_dv_map", ("config",), parameterization=figure_kinds("ffd_box"), default=False)),
    "dv_influence": (
        dv_influence,
        _req("plot_dv_map", ("config",), parameterization=figure_kinds("dv_influence"), default=False),
    ),
    "basis_functions": (
        basis_functions,
        _req("plot_dv_map", ("config",), parameterization=figure_kinds("basis_functions"), default=False),
    ),
    "cst_basis_functions": (
        basis_functions,
        _req("plot_dv_map", ("config",), 2, figure_kinds("cst_basis_functions"), default=False),
    ),
    "cst_dv_influence": (
        dv_influence,
        _req("plot_dv_map", ("config",), 2, figure_kinds("cst_dv_influence"), default=False),
    ),
    "cst_classification": (
        cst_classification,
        _req("plot_dv_map", ("config",), 2, figure_kinds("cst_classification"), default=False),
    ),
    "hh_basis_functions": (
        basis_functions,
        _req("plot_dv_map", ("config",), 2, figure_kinds("hh_basis_functions"), default=False),
    ),
    "hh_dv_influence": (
        dv_influence,
        _req("plot_dv_map", ("config",), 2, figure_kinds("hh_dv_influence"), default=False),
    ),
    "section_setup": (section_setup, _req("plot_dv_map", ("config",), 2, figure_kinds("section_setup"), default=False)),
}


def plot_dv_map(cfg, out_dir, figures=None, wall=None, dvs=None, options=None, elev=None, azim=None):
    """The design-variable figures of a run config: the DV map and the basis figures.

    Default ``dv_map``. ``wall`` is an optional surface file drawn with the
    FFD box; ``dvs`` (an array or ``.npy`` path) the shape design variables the
    FFD influence panel uses (unit values when None). ``ffd_box_3d`` (3D FFD,
    named) draws the undeformed lattice edges and control points around the
    ``wall`` surface, shaded grey, in an isometric view at ``elev``/``azim``
    (default 20 and 35 degrees).
    """
    options = options or PlotOptions()

    param = cfg.geometry.parameterization
    wall_points = wall_surface = None
    extra = {}
    inputs = []
    if getattr(cfg, "source", None) and os.path.isfile(cfg.source):
        inputs.append(("config", cfg.source))
    if wall:
        wall_surface = read_inputs(read_surface, [wall], "surface")[0]
        wall_points = wall_surface["points"].astype(float)
        inputs.append(("surface", wall))
    values, dv_inputs = load_dvs(dvs)
    inputs += dv_inputs
    ctx = {"kind": "config", "n_inputs": 1, "ndim": cfg.case.ndim, "parameterization": param}
    sheet = Sheet(out_dir, options, inputs, "plot_dv_map", ctx)
    lattice = cfg.ffd_lattice if has(param, "ffd_lattice") else None
    for name in sheet.select(figures):
        fn = FIGURES[name][0]
        if name == "dv_map":
            sheet.draw(name, lambda fig: dv_map_panels(fig, cfg, lattice, dvs=values, wall=wall_points))
        elif name == "ffd_box":
            sheet.axes(name, lambda ax, fn=fn: fn(ax, lattice, wall=wall_points))
        elif name == "section_setup":

            def build_setup(ax, fn=fn):
                extra["section_setup"] = fn(ax, cfg, lattice=lattice, wall=wall_points)

            sheet.axes(name, build_setup)
        elif name == "ffd_box_3d":
            view = {"elev": 20.0 if elev is None else elev, "azim": 35.0 if azim is None else azim}

            def build(fig, fn=fn, view=view):
                extra["ffd_box_3d"] = dict(
                    view, **fn(fig.add_subplot(111, projection="3d"), lattice, wall=wall_surface, **view)
                )

            sheet.draw(name, build, size=(10.0, 7.0))
        elif name in ("dv_influence", "cst_dv_influence", "hh_dv_influence"):
            use = values if has(param, "ffd_lattice") else None
            sheet.axes(name, lambda ax, fn=fn, use=use: fn(ax, cfg, lattice, use))
        else:
            sheet.axes(name, lambda ax, fn=fn: fn(ax, cfg))
    return sheet.finish(extra or None)


def plot_optimizer(
    paths,
    out_dir,
    labels=None,
    figures=None,
    constraints=None,
    dv=None,
    crest=None,
    bounds=(None, None),
    unit=1e-3,
    iteration=-1,
    options=None,
    dv_scale=None,
):
    """Optimizer figures of N pyOptSparse ``.hst`` files.

    Default: ``optimizer_history`` (objective by major iteration),
    ``constraint_history`` and ``dv_history`` (every design-variable element
    by major iteration, ``bounds`` dotted). ``constraints`` is ``{name: {'target': value or
    None, 'kind': 'eq' or 'ineq'}}`` (default: every scalar constraint of the
    first file, no target line). ``dv_profile`` (drawn when ``crest`` is given
    or it is named) plots design variable ``dv`` (default the only one) of
    major iteration ``iteration`` against the bump ``crest`` positions, with
    ``bounds`` ``(lower, upper)`` dotted, in units of ``unit``.

    ``dv_scale`` ``{name: scaler}`` divides the stored values of those design
    variables: an OpenMDAO driver scaler (``[dv.shape] scaler``) is applied
    before pyOptSparse, so the ``.hst`` holds scaled values and records no
    scale of its own.
    """
    options = options or PlotOptions()
    paths = resolve_paths(paths)
    labels = resolve_labels(paths, labels)
    hsts = read_inputs(read_hst, paths, "hst")
    for name, scaler in (dv_scale or {}).items():
        if not scaler:
            raise PlotsError(f"dv_scale of {name!r} must be non-zero")
        for path, hst in zip(paths, hsts):
            if name not in hst["dvs"]:
                raise PlotsError(f"{path}: no design variable {name!r} (has {sorted(hst['dvs'])})")
            hst["dvs"][name] = np.asarray(hst["dvs"][name], dtype=float) / scaler
    ctx = {"kind": "hst", "n_inputs": len(paths)}
    sheet = Sheet(out_dir, options, [("hst", p) for p in paths], "plot_optimizer", ctx)
    colors, styles = resolve_option_styles(len(paths), options)
    entries = list(zip(labels, hsts))

    wanted = sheet.select(figures, extra_default=("dv_profile",) if crest is not None else ())
    for name in wanted:
        fn = FIGURES[name][0]
        if name == "optimizer_history":
            sheet.axes(name, lambda ax, fn=fn: fn(ax, entries, colors, styles))
        elif name == "constraint_history":
            specs = constraints or {k: {"target": None} for k, v in hsts[0]["constraints"].items() if np.ndim(v) == 1}
            if not specs:
                skip = "no scalar constraint in the history"
                sheet.skipped[name] = skip
                print(f"  skip {name}: {skip}")
                continue

            def build(fig, specs=specs, fn=fn):
                axes = fig.subplots(len(specs), 1, squeeze=False)[:, 0]
                fig.set_size_inches(8, 2.5 * len(specs))
                fn(axes, entries, specs, colors, styles)

            sheet.draw(name, build)
        elif name == "dv_history":
            if not any(h["dvs"] for h in hsts):
                skip = "no design variable in the history"
                sheet.skipped[name] = skip
                print(f"  skip {name}: {skip}")
                continue

            def build(fig, fn=fn):
                ax = fig.subplots()
                fig.subplots_adjust(bottom=0.2)
                fn(ax, entries, *bounds)

            sheet.draw(name, build, size=(8.0, 4.5))
        elif name == "dv_profile":
            if crest is None:
                raise PlotsError("dv_profile needs the bump crest positions (crest)")
            vectors = []
            for label, hst in entries:
                names = list(hst["dvs"])
                key = dv or (names[0] if len(names) == 1 else None)
                if key not in hst["dvs"]:
                    raise PlotsError(f"{label}: name the design variable (dv) from {names}")
                table = np.asarray(hst["dvs"][key])
                vectors.append((label, table.reshape(len(table), -1)[iteration]))
            lower, upper = bounds
            sheet.draw(
                name,
                lambda fig, fn=fn, vectors=vectors, lower=lower, upper=upper: fn(
                    fig, vectors, np.asarray(crest, dtype=float), colors, styles, lower=lower, upper=upper, unit=unit
                ),
            )
    sheet.legend(labels, colors)
    return sheet.finish()


def plot_iterations(groups, out_dir, exprs=(), rows=(), labels=None, percent=True, options=None, y_labels=None):
    """Per-iteration change and constraint-margin figures of N groups of sample files.

    Each group is a list of ``series.SampleSpec``, one per iteration in order
    (an ``iteration`` value in the samples, if any, is the x axis). ``exprs``
    gives ``iteration_change`` (one panel per expression, change from the
    first iteration); ``rows`` gives ``linear_margins`` (dicts ``name``,
    ``terms`` = ``[(column, coeff)]``, ``offset``, ``lower``/``upper``/``equals``;
    ``series.linear_terms`` makes the terms of a linear expression). Columns
    are addressed by name or by ``series.alias`` (``x[3]`` is ``x_3``).
    ``y_labels`` maps an expression of ``exprs`` to its y axis label.
    """

    options = options or PlotOptions()
    groups = list(groups)
    sample_sets, inputs = load_groups(groups)
    labels = labels or [f"series {i + 1}" for i in range(len(groups))]
    if len(labels) != len(groups):
        raise PlotsError(f"{len(groups)} groups but {len(labels)} labels")
    tables = []
    for samples in sample_sets:
        names = [n for n in samples[0] if all(n in s for s in samples)]
        table = {n: np.array([s[n] for s in samples], dtype=float) for n in names}
        for n in names:
            table.setdefault(alias(n), table[n])
        tables.append(table)
    entries = list(zip(labels, tables))
    ctx = {"kind": "series", "n_inputs": len(groups)}
    sheet = Sheet(out_dir, options, inputs, "plot_iterations", ctx)
    colors, styles = resolve_option_styles(len(groups), options)

    names = (["iteration_change"] if exprs else []) + (["linear_margins"] if rows else [])
    sheet.select(names)
    try:
        for name in names:
            fn = FIGURES[name][0]
            if name == "iteration_change":
                sheet.draw(
                    name,
                    lambda fig, fn=fn: fn(
                        fig, entries, list(exprs), colors, styles, percent=percent, y_labels=y_labels
                    ),
                )
            else:
                sheet.draw(name, lambda fig, fn=fn: fn(fig, entries, list(rows), colors, styles))
    except PlotDataError as exc:
        raise PlotsError(str(exc)) from exc
    sheet.legend(labels, colors)
    return sheet.finish()


def plot_span_load(
    paths,
    out_dir,
    labels=None,
    alpha=None,
    ref_area=None,
    cfgs=None,
    semispan=None,
    n_stations=60,
    span_axis="y",
    lift_axis="z",
    ratio=True,
    options=None,
):
    """Compute and draw the span-load record of each explicit surface VTU."""
    from extensions.span_load import load_record

    options = options or PlotOptions()
    paths = resolve_paths(paths)
    labels = resolve_labels(paths, labels)
    entries = list(zip(labels, read_inputs(read_surface, paths, "surface")))
    count = len(entries)
    alphas = require_value(
        resolve_per_input(alpha, cfgs, "AOA", count),
        "the angle of attack: give --aoa or --su2-cfg with AOA",
    )
    areas = require_value(
        resolve_per_input(ref_area, cfgs, "REF_AREA", count),
        "the reference area: give --ref-area or --su2-cfg with REF_AREA",
    )
    semispan = require_value(semispan, "the semispan: give --semispan")
    if semispan <= 0 or n_stations < 4 or span_axis == lift_axis:
        raise PlotsError("span-load needs positive semispan, at least four stations and distinct axes")
    records = []
    for (label, surface), aoa, area in zip(entries, alphas, areas):
        if "Pressure_Coefficient" not in surface["point_data"]:
            raise PlotsError(f"span-load: {label} has no Pressure_Coefficient")
        records.append((label, load_record(surface, aoa, area, semispan, n_stations, span_axis, lift_axis)))
    inputs = [("surface", path) for path in paths]
    inputs += [("cfg", path) for path in (cfgs or [])]
    sheet = Sheet(out_dir, options, inputs, "plot_span_load", {"kind": "surface", "n_inputs": count})
    colors, styles = resolve_option_styles(count, options)
    sheet.draw(
        "span_load",
        lambda fig: span_load_figure(fig, records, semispan, colors, styles, ratio=ratio),
        size=(7.0, 6.0) if ratio else (7.0, 4.2),
    )
    return sheet.finish()
