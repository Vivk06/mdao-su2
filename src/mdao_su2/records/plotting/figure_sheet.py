"""Shared plotting infrastructure: options, styles and the per-call figure sheet.

:class:`Sheet` draws, saves and records the figures of one entry-point call and
writes its ``manifest.json``. The retained entry points live in ``plot.py`` and take a
:class:`PlotOptions`. A figure that
fails raises :class:`PlotsError`.
"""

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ...solver.cfg_file import cfg_number
from .plot_data import read_cfg


class PlotsError(Exception):
    """A post-processing operation failed."""


@dataclass(frozen=True)
class PlotOptions:
    """Output and style options shared by every entry point.

    ``figsize`` is inches ``(w, h)`` (None: the figure's own size); ``colors``
    and ``styles`` are per input in input order (``style.series_styles``, more
    inputs than colours raises); ``xlim`` applies to every panel and ``ylim``
    to a figure with one panel; ``legend_out`` also writes a standalone legend
    image; ``cmd`` is stamped in the figure footer and the manifest.
    ``footer`` False leaves the stamp off the image (the manifest keeps it);
    ``font_scale`` multiplies the size of every text in the figure after it
    is drawn (axis labels, ticks, legends, annotations); ``legend_below``
    gathers the axes legends into one figure legend below the panels.
    """

    fmt: str = "png"
    dpi: int = None
    figsize: tuple = None
    colors: tuple = None
    styles: tuple = None
    palette: str = "default"
    xlim: tuple = None
    ylim: tuple = None
    legend_out: bool = False
    cmd: str = None
    footer: bool = True
    font_scale: float = 1.0
    legend_below: bool = False


# ---- provenance ----------------------------------------------------------


def _git_sha():
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            or None
        )
    except Exception:
        return None


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_manifest(out_dir, inputs, figures, skipped, options, extra=None):
    """Merge this call into ``out_dir/manifest.json``: inputs with SHA-256, figures, skips."""
    path = os.path.join(out_dir, "manifest.json")
    manifest = {"inputs": [], "figures": {}, "skipped": {}}
    if os.path.isfile(path):
        with open(path) as stream:
            manifest.update(json.load(stream))
    seen = {(i["role"], i["path"]) for i in manifest["inputs"]}
    for role, file in inputs:
        file = os.path.abspath(file)
        if (role, file) not in seen:
            seen.add((role, file))
            manifest["inputs"].append({"role": role, "path": file, "sha256": _sha256(file)})
    manifest["figures"].update({k: os.path.basename(v) for k, v in figures.items()})
    manifest["skipped"].update(skipped)
    manifest["git"] = _git_sha()
    if options.cmd:
        manifest["command"] = options.cmd
    manifest.update(extra or {})
    with open(path, "w") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


# ---- requirements --------------------------------------------------------


def unmet(requires, ctx):
    """Why a figure cannot be drawn from these inputs, or None.

    ``ctx`` holds the input ``kind`` and, for DV mapping, ``ndim`` and
    ``parameterization``.
    """
    if ctx["kind"] not in requires["inputs"]:
        return f"needs {' or '.join(requires['inputs'])} inputs, got {ctx['kind']}"
    if requires["ndim"] is not None and ctx.get("ndim") is not None and requires["ndim"] != ctx["ndim"]:
        return f"needs ndim = {requires['ndim']}"
    if requires["parameterization"] and ctx.get("parameterization") not in requires["parameterization"]:
        return f"needs parameterization in {list(requires['parameterization'])}"
    return None


# ---- drawing -------------------------------------------------------------


class Sheet:
    """Figures of one entry-point call: draws, saves, records skips, writes the manifest."""

    def __init__(self, out_dir, options, inputs, entry, ctx):
        import matplotlib

        matplotlib.use("Agg")

        if out_dir is None:
            raise PlotsError("give an output directory (out_dir)")
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.options, self.inputs = out_dir, options, list(inputs)
        self.entry, self.ctx = entry, ctx
        self.dpi = options.dpi or DPI
        self.sha = _git_sha()
        self.written, self.skipped = {}, {}

    def select(self, figures, extra_default=()):
        """The figure names to draw: the named ones (unmet raises) or the defaults."""
        from .run_figures import FIGURES

        if figures:
            for name in figures:
                if name not in FIGURES or FIGURES[name][1]["entry"] != self.entry:
                    mine = sorted(n for n, (_, r) in FIGURES.items() if r["entry"] == self.entry)
                    raise PlotsError(f"{name!r} is not a {self.entry} figure. Available: {', '.join(mine)}")
                reason = unmet(FIGURES[name][1], self.ctx)
                if reason:
                    raise PlotsError(f"{name}: {reason}")
            return list(figures)
        names = []
        for name, (_, req) in FIGURES.items():
            if req["entry"] != self.entry or not (req["default"] or name in extra_default):
                continue
            reason = unmet(req, self.ctx)
            if reason:
                self.skipped[name] = reason
                print(f"  skip {name}: {reason}")
            else:
                names.append(name)
        return names

    def draw(self, stem, build, size=(8.0, 6.0)):
        """Save ``stem.<fmt>``; ``build(fig)`` draws (and may resize) the figure."""
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=self.options.figsize or size)
        try:
            build(fig)
            _apply_limits(fig, stem, self.options.xlim, self.options.ylim)
            if self.options.legend_below:
                _legend_below(fig)
            _scale_fonts(fig, self.options.font_scale)
            if self.options.footer:
                footer(fig, sha=self.sha, cmd=self.options.cmd)
            path = os.path.join(self.out_dir, f"{stem}.{self.options.fmt}")
            fig.savefig(path, dpi=self.dpi, bbox_inches="tight", facecolor="white")
        except Exception as exc:
            raise PlotsError(f"Figure {stem!r} failed to render: {exc}") from exc
        finally:
            plt.close(fig)
        self.written[stem] = path
        return path

    def axes(self, stem, build, size=(8.0, 6.0)):
        """Like :meth:`draw` with one Axes: ``build(ax)``."""
        return self.draw(stem, lambda fig: build(fig.subplots()), size)

    def legend(self, labels, colors):
        if self.options.legend_out:
            path = os.path.join(self.out_dir, f"legend.{self.options.fmt}")
            save_legend(labels, path, dpi=self.dpi, colors=colors)
            self.written["legend"] = path

    def finish(self, extra=None):
        _write_manifest(self.out_dir, self.inputs, self.written, self.skipped, self.options, extra)
        return dict(self.written)


def _legend_below(fig):
    """Replace every axes legend and figure legend by one legend below the figure, labels once each."""
    handles, labels = [], []
    legends = [ax.get_legend() for ax in fig.axes] + list(fig.legends)
    for legend in (lg for lg in legends if lg is not None):
        for handle, text in zip(legend.legend_handles, legend.get_texts()):
            if text.get_text() not in labels:
                handles.append(handle)
                labels.append(text.get_text())
        legend.remove()
    if handles:
        legend = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(4, len(labels)),
            frameon=False,
            fontsize=8,
        )
        # thin series stay identifiable: every line sample is at least 2 pt wide
        for line in legend.get_lines():
            line.set_linewidth(max(line.get_linewidth(), 2.0))


def _scale_fonts(fig, scale):
    """Multiply the size of every text of ``fig`` by ``scale`` (1 leaves it unchanged)."""
    if scale == 1.0:
        return
    from matplotlib.text import Text

    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize() * scale)


def _apply_limits(fig, name, xlim=None, ylim=None):
    """``xlim`` on every panel; ``ylim`` only on a figure with a single axes.

    An inverted axis stays inverted.
    """
    axes = [ax for ax in fig.axes if ax.axison and ax.get_label() != "<colorbar>"]
    for ax in axes if xlim else ():
        ax.set_xlim(*(sorted(xlim, reverse=ax.xaxis_inverted())))
    if ylim:
        if len(axes) == 1:
            axes[0].set_ylim(*sorted(ylim, reverse=axes[0].yaxis_inverted()))
        else:
            print(f"  note: ylim not applied to {name} (it has {len(axes)} panels)")


# ---- input helpers -------------------------------------------------------


def resolve_labels(paths, labels):
    """One label per path: the given ones, else the file names (parent folder when they repeat)."""
    if labels:
        if len(labels) != len(paths):
            raise PlotsError(f"{len(paths)} inputs but {len(labels)} labels")
        return list(labels)
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    if len(set(stems)) == len(stems):
        return stems
    return [os.path.join(os.path.basename(os.path.dirname(os.path.abspath(p))), s) for p, s in zip(paths, stems)]


def resolve_option_styles(count, options):

    try:
        return series_styles(count, options.palette, options.colors, options.styles)
    except ValueError as exc:
        raise PlotsError(str(exc)) from exc


def resolve_paths(paths):
    out = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    if not out:
        raise PlotsError("no input files")
    return [os.fspath(p) for p in out]


def resolve_per_input(value, cfgs, key, count, default=None):
    """A per-input scalar: ``value`` (one number or one per input), else the cfgs' ``key``."""
    if value is not None:
        values = [value] * count if np.isscalar(value) else list(value)
        if len(values) != count:
            raise PlotsError(f"{count} inputs but {len(values)} values for {key}")
        return [float(v) for v in values]
    if cfgs:
        cfgs = [cfgs] if isinstance(cfgs, (str, os.PathLike)) else list(cfgs)
        cfgs = cfgs * count if len(cfgs) == 1 else cfgs
        if len(cfgs) != count:
            raise PlotsError(f"{count} inputs but {len(cfgs)} cfg files")
        out = [cfg_number(read_cfg(c), key, default) for c in cfgs]
        if None in out:
            raise PlotsError(f"{key} is not in every cfg file")
        return out
    return None


def require_value(value, what):
    if value is None:
        raise PlotsError(f"span_load needs {what}")
    return value


BASELINE = "#2563eb"

OPTIMIZED = "#dc2626"

GRID = "#d1d5db"

TEXT = "#1f2937"

LATTICE = "#d0d4d8"

EDGE = "#4a4a4a"

FROZEN = "#943126"

FROZEN_DARK = "#5b1d16"

INACTIVE = "#c8ccce"

INACTIVE_EDGE = "#8a8f94"

LABEL = "#3c4043"

COMPARE_DEFAULT = ("#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#7c3aed", "#0891b2", "#db2777", "#4b5563")

COMPARE_CATEGORICAL = (
    "#52514e",
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)

_PALETTES = {"default": COMPARE_DEFAULT, "categorical": COMPARE_CATEGORICAL}

DPI = 150

_DIV_ANCHORS = ["#1b4f72", "#5499c7", "#c8ccce", "#e59866", "#943126"]

_SEQ_ANCHORS = ["#c8ccce", "#5499c7", "#1b4f72"]


def diverging():
    """Two hues through a neutral grey midpoint (never a rainbow colourmap)."""
    return LinearSegmentedColormap.from_list("signed", _DIV_ANCHORS)


def sequential(count=None):
    """One hue from light grey to dark blue: the colourmap, or ``count`` colours from it.

    For many ordered lines (design-variable elements by index) where the
    categorical palettes run out; never a rainbow.
    """
    import numpy as np

    cmap = LinearSegmentedColormap.from_list("ordered", _SEQ_ANCHORS)
    if count is None:
        return cmap
    return [cmap(v) for v in np.linspace(0.15, 1.0, count)]


def footer(fig, sha=None, cmd=None):
    """Stamp provenance on a figure so two runs never produce identical PNGs."""
    parts = []
    if sha:
        parts.append(f"git:{sha[:8]}")
    if cmd:
        # N-file commands run to kilobytes; the full command is in manifest.json.
        parts.append(cmd if len(cmd) <= 100 else cmd[:99] + "… (full command: manifest.json)")
    if parts:
        # Below everything the figure draws (labels, legends), outside the axes area.
        box = fig.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        fig.text(
            0.01,
            min(box.y0, 0.0) - 0.04 / fig.get_figheight(),
            "  |  ".join(parts),
            fontsize=6,
            color=TEXT,
            alpha=0.6,
            va="top",
            ha="left",
            family="monospace",
            wrap=True,
        )


def series_styles(count, palette="default", colors=None, styles=None):
    """``(colors, linestyles)`` for ``count`` comparison entries, in entry order.

    ``colors`` (hex or matplotlib names) replace the palette; ``styles`` are
    matplotlib linestyles and default to solid. Nothing cycles: fewer colours
    or styles than entries, or an unknown name, raises ``ValueError``.
    """
    from matplotlib.colors import is_color_like
    from matplotlib.lines import Line2D

    if palette not in _PALETTES:
        raise ValueError(f"palette {palette!r} must be one of {sorted(_PALETTES)}")
    source = list(colors) if colors else list(_PALETTES[palette])
    where = "--colors" if colors else f"the {palette!r} palette"
    if count > len(source):
        raise ValueError(f"{count} entries but {where} has {len(source)} colours; give --colors with at least {count}")
    bad = [c for c in source[:count] if not is_color_like(c)]
    if bad:
        raise ValueError(f"not colours: {bad}")
    if styles:
        if count > len(styles):
            raise ValueError(f"{count} entries but --styles has {len(styles)} entries")
        for item in styles[:count]:
            try:
                Line2D([], []).set_linestyle(item)
            except ValueError:
                raise ValueError(f"not a matplotlib linestyle: {item!r}") from None
        lines = list(styles[:count])
    else:
        lines = ["-"] * count
    return source[:count], lines


def save_legend(labels, path, dpi=100, figsize=(4.0, 0.4), colors=None):
    """Save a legend image of ``labels`` in entry order."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()
    colors = colors or series_styles(len(labels))[0]
    handles = [mpatches.Patch(color=colors[i], label=label) for i, label in enumerate(labels)]
    ax.legend(handles=handles, loc="center", ncol=len(labels), fontsize=7, frameon=False)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white", pad_inches=0.02)
    plt.close(fig)


def style_axes(ax, xlabel=None, ylabel=None, title=None):
    """Grid, tick size and optional labels in the comparison style."""
    ax.grid(True, alpha=0.25, color=GRID)
    ax.tick_params(labelsize=7, colors=TEXT)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=TEXT)
    if title:
        ax.set_title(title, fontsize=8, color=TEXT)


def series_kwargs(colors, styles, index, marker="o", lw=1.3):
    """Line keywords of the ``index``-th entry."""
    return {
        "color": colors[index],
        "ls": styles[index],
        "lw": lw,
        "marker": marker,
        "ms": 3.5,
        "mec": "white",
        "mew": 0.4,
    }


def legend_below(fig, handles, labels, ncol=None):
    """One legend under the whole figure (saved with ``bbox_inches='tight'``)."""
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=ncol or min(len(labels), 4),
        fontsize=7,
        frameon=False,
    )


def resolve_styles(count, colors=None, styles=None):
    """``(colors, styles)`` for ``count`` entries: the given ones, else the default palette.

    The default palette is consulted only for what the caller did not supply, so a caller
    that resolved ``--palette``/``--colors`` upstream (``plot_sheet.resolve_styles``) is not limited by
    the default palette's length.
    """
    if colors and styles:
        return colors, styles
    default_colors, default_styles = series_styles(count, colors=colors or None, styles=styles or None)
    return colors or default_colors, styles or default_styles
