"""Console tables and the number formats the terminal output shares.

A table is a header row, a dashed rule the width of the header, aligned rows,
and a blank line before and after. Nothing is shortened: a column is as wide
as its longest entry. ``Table`` serves tables printed row by row while a task
runs, where widths come from what the plan allows; ``render_table`` sizes
every column from the finished rows.
"""

__all__ = [
    "GAP",
    "Table",
    "render_table",
    "fmt_time",
    "fmt_left",
    "fmt_elapsed",
    "fmt_residual",
    "fmt_number",
    "readable_response",
    "state_word",
]

#: Spaces between two columns.
GAP = 2


def fmt_time(seconds):
    """Duration of one solve: ``12.4 s`` below a minute, else ``9.4 m``."""
    if seconds is None:
        return "-"
    return f"{seconds:.1f} s" if seconds < 60 else f"{seconds / 60.0:.1f} m"


def fmt_left(seconds):
    """Estimated time left: ``~52 m``, ``~2.0 h``, ``0 s`` when nothing is left, ``-`` when unknown."""
    if seconds is None:
        return "-"
    if seconds <= 0:
        return "0 s"
    if seconds < 60:
        return f"~{seconds:.0f} s"
    if seconds < 3600:
        return f"~{seconds / 60.0:.0f} m"
    return f"~{seconds / 3600.0:.1f} h"


def fmt_elapsed(seconds):
    """Time since the run started: ``41.0 s``, ``12.3 m`` or ``61.2 h``."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60.0:.1f} m"
    return f"{seconds / 3600.0:.1f} h"


def fmt_residual(value):
    """A residual in log10 as ``-12.50``; ``-`` when unknown."""
    return "-" if value is None else f"{value:.2f}"


def fmt_number(value, spec=".6f"):
    """``value`` in ``spec``; ``-`` when it is None."""
    return "-" if value is None else format(value, spec)


def state_word(ok, capped=False):
    """The status word of a solve: ``ok``, ``cap`` or ``failed``."""
    if capped:
        return "cap"
    return "ok" if ok else "failed"


class Table:
    """Columns of a table: ``columns`` are ``(header, align)``, ``align`` being ``"<"`` or ``">"``.

    ``widths`` gives each column's width, at least its header's. ``rows``
    returns a table body from finished rows, widening a column for any longer
    entry; ``row`` formats one row at the fixed widths (an entry longer than
    its column pushes the later ones right and is never cut).
    """

    def __init__(self, columns, widths=None):
        self.columns = list(columns)
        widths = list(widths) if widths is not None else [0] * len(self.columns)
        self.widths = [max(len(header), width) for (header, _), width in zip(self.columns, widths)]

    def _cells(self, cells):
        parts = []
        for (_, align), width, cell in zip(self.columns, self.widths, cells):
            parts.append(format(str(cell), f"{align}{width}"))
        return (" " * GAP).join(parts).rstrip()

    def header(self):
        """The header row and its dashed rule."""
        head = self._cells([header for header, _ in self.columns])
        return [head, "-" * len(head)]

    def row(self, cells):
        return self._cells(cells)

    def fit(self, rows):
        """Widen every column to its longest entry in ``rows`` (a list of cell lists)."""
        for row in rows:
            for k, cell in enumerate(row):
                if cell is not None:
                    self.widths[k] = max(self.widths[k], len(str(cell)))
        return self


def render_table(columns, rows, indent=0):
    """Header, rule and rows sized to their longest entries; a ``None`` row is a blank line."""
    table = Table(columns).fit([row for row in rows if row is not None])
    pad = " " * indent
    lines = [pad + line for line in table.header()]
    for row in rows:
        lines.append("" if row is None else pad + table.row(row))
    return lines


def readable_response(path, prefix=""):
    """A readable response name for an OpenMDAO path.

    The objective is ``objective``; ``<prefix><point>.<output>`` is
    ``<output>@<point>``; any other path (a geometry constraint) is its last
    component.
    """
    leaf = path.rsplit(".", 1)[-1]
    if path.startswith("linear_") and leaf == "value":
        return path[len("linear_") : -len(".value")]
    if path.startswith("adj_warmstart.") or leaf in ("obj", "obj_out"):
        return "objective"
    owner = path[len(prefix) :] if prefix and path.startswith(prefix) else path
    if "." in owner and owner.count(".") == 1 and not owner.startswith(("geometry.", "geomcon.")):
        point, output = owner.split(".")
        return f"{output}@{point}"
    return leaf
