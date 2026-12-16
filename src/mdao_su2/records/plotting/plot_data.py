"""Plot inputs: numeric iteration samples, expressions, linear bound margins and file readers.

A sample comes from one pyOptSparse major iteration or one numeric CSV row.
Expressions use arithmetic, pi, e, sqrt, log, log10, exp, abs, sin, cos,
tan, min and max. Punctuation in a column name is replaced by an underscore.
"""

import ast
import csv
import math
import operator
import os
import re
from dataclasses import dataclass

import numpy as np

from ...solver.cfg_file import parse_cfg


class PlotDataError(Exception):
    """A plot input is missing, unreadable, or an iteration sample or expression cannot be evaluated."""


def alias(name):
    """The identifier form of a column name: runs of non-word characters become ``_``."""
    return re.sub(r"\W+", "_", name).strip("_")


def sample_from_hst(path, iteration=-1):
    """One major iteration of a pyOptSparse ``.hst`` as a sample.

    ``iteration`` indexes the major iterations (default the last). The sample
    holds ``iteration`` (its number), each objective and constraint under its
    name, and each design variable under its name (``name[i]`` per element when
    the variable has several).
    """
    hst = read_hst(path)
    n = len(hst["iterations"])
    if n == 0:
        raise PlotDataError(f"{path} has no major iterations")
    try:
        k = range(n)[iteration]
    except IndexError:
        raise PlotDataError(f"{path} has {n} major iterations, not {iteration}") from None
    sample = {"iteration": float(hst["iterations"][k])}
    for group in ("objectives", "constraints", "dvs"):
        for name, values in hst[group].items():
            row = np.atleast_1d(values[k])
            if row.size == 1:
                sample[name] = float(row[0])
            else:
                sample.update({f"{name}[{i}]": float(v) for i, v in enumerate(row)})
    return sample


def _reduce(many, one):
    def apply(*args):
        if len(args) == 1:
            return one(args[0])
        out = args[0]
        for arg in args[1:]:
            out = many(out, arg)
        return out

    return apply


_FUNCTIONS = {
    "sqrt": np.sqrt,
    "log": np.log,
    "log10": np.log10,
    "exp": np.exp,
    "abs": np.abs,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "min": _reduce(np.minimum, np.min),
    "max": _reduce(np.maximum, np.max),
}


_CONSTANTS = {"pi": math.pi, "e": math.e}


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _parse(expr):
    try:
        return ast.parse(expr.strip(), mode="eval").body
    except SyntaxError as exc:
        raise PlotDataError(f"cannot parse expression {expr!r}: {exc.msg}") from None


def _lookup_table(columns):
    """Names an expression may use: identifier columns as they are, others by alias."""
    owners = {}
    for name in columns:
        key = alias(name)
        if name.isidentifier() or not key:
            continue
        if owners.setdefault(key, name) != name:
            raise PlotDataError(f"columns {owners[key]!r} and {name!r} share the alias {key!r}")
    table = {key: columns[name] for key, name in owners.items()}
    table.update({name: value for name, value in columns.items() if name.isidentifier()})
    return table


def evaluate(expr, columns):
    """The value of ``expr`` over ``columns`` (``{name: array or float}``) as a float array.

    See the module docstring for the allowed syntax and the alias rule for
    names such as ``rms[Rho]``. Anything outside the whitelist raises
    :class:`PlotDataError`.
    """
    table = _lookup_table(columns)

    def walk(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise PlotDataError(f"{expr!r}: only numbers are allowed as constants")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in table:
                return np.asarray(table[node.id], dtype=float)
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            raise PlotDataError(f"{expr!r}: no column {node.id!r}; available {sorted(set(table))}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](walk(node.operand))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS
            and not node.keywords
            and node.args
        ):
            return _FUNCTIONS[node.func.id](*[walk(a) for a in node.args])
        raise PlotDataError(f"{expr!r}: {type(node).__name__} is not allowed in an expression")

    with np.errstate(all="ignore"):
        return np.asarray(walk(_parse(expr)), dtype=float)


def evaluate_linear_row(columns, terms, offset=0.0):
    """``sum(coeff * columns[name]) + offset`` for ``terms`` of ``(column, coeff)``.

    ``columns`` maps a column name to an array (one value per iteration); every
    column has the same length.
    """
    value = 0.0
    for name, coeff in terms:
        if name not in columns:
            raise PlotDataError(f"no column {name!r}; available {sorted(columns)}")
        value = value + coeff * np.asarray(columns[name], dtype=float)
    return value + float(offset)


def linear_row_margin(columns, terms, offset=0.0, lower=None, upper=None, equals=None):
    """Margin of a linear constraint row per element of the columns, in percent.

    ``terms`` are ``(column, coeff)``. The margin is the signed distance to the
    bound (positive: met), divided by the sum of the ``|coeff * value|`` of the
    terms that work against the bound (the negative terms for a lower bound,
    the positive terms for an upper bound, all terms for ``equals``). With both
    bounds the smaller margin is taken.
    """
    contributions = np.array([coeff * evaluate_linear_row(columns, [(name, 1.0)]) for name, coeff in terms])
    value = contributions.sum(axis=0) + float(offset)
    margins = []

    def percent(distance, against):
        scale = np.abs(contributions * against).sum(axis=0)
        total = np.abs(contributions).sum(axis=0)
        return 100.0 * distance / np.where(scale > 0.0, scale, total)

    if lower is not None:
        margins.append(percent(value - lower, (contributions < 0.0).astype(float)))
    if upper is not None:
        margins.append(percent(upper - value, (contributions > 0.0).astype(float)))
    if equals is not None:
        margins.append(percent(-np.abs(value - equals), np.ones_like(contributions)))
    if not margins:
        raise PlotDataError("A linear row needs a bound: lower, upper or equals")
    return np.min(margins, axis=0)


def linear_terms(expr):
    """``(terms, offset)`` of a linear expression: ``'2*x_1 - x_2 + 3'`` is
    ``([('x_1', 2.0), ('x_2', -1.0)], 3.0)``.

    Allowed: names, numbers, ``+ -``, a product or quotient with a number, and
    parentheses. Anything non-linear raises :class:`PlotDataError`. The terms are
    the ``terms`` and ``offset`` of :func:`linear_row_margin`.
    """

    def walk(node):
        """``({name: coeff}, constant)`` of a node."""
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return {}, float(node.value)
        if isinstance(node, ast.Name):
            return {node.id: 1.0}, 0.0
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            coeffs, const = walk(node.operand)
            sign = -1.0 if isinstance(node.op, ast.USub) else 1.0
            return {k: sign * v for k, v in coeffs.items()}, sign * const
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            (ca, ka), (cb, kb) = walk(node.left), walk(node.right)
            sign = 1.0 if isinstance(node.op, ast.Add) else -1.0
            out = dict(ca)
            for k, v in cb.items():
                out[k] = out.get(k, 0.0) + sign * v
            return out, ka + sign * kb
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            (ca, ka), (cb, kb) = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Div):
                if cb or kb == 0.0:
                    raise PlotDataError(f"{expr!r}: divide only by a non-zero number")
                return {k: v / kb for k, v in ca.items()}, ka / kb
            if ca and cb:
                raise PlotDataError(f"{expr!r} is not linear: it multiplies two names")
            coeffs, const, scale = (cb, kb, ka) if cb else (ca, ka, kb)
            return {k: v * scale for k, v in coeffs.items()}, const * scale
        raise PlotDataError(f"{expr!r} is not a linear expression of names and numbers")

    coeffs, const = walk(_parse(expr))
    return [(name, c) for name, c in coeffs.items()], const


@dataclass(frozen=True)
class SampleSpec:
    """One optimizer history iteration or numeric CSV table row."""

    path: str
    row: int = -1
    kind: str | None = None

    def inputs(self):
        return [(self.kind or _sample_kind(self.path), self.path)]


def _sample_kind(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".hst":
        return "hst"
    if ext == ".csv":
        return "table"
    raise PlotDataError(f"{path}: expected a pyOptSparse .hst or numeric .csv")


def load_samples(spec):
    """Read samples in file order; a CSV gives all rows unless one is selected."""
    kind = spec.kind or _sample_kind(spec.path)
    if kind == "hst":
        return [sample_from_hst(spec.path, spec.row)]
    if kind == "table":
        samples = read_table(spec.path)
        if spec.row == -1:
            return samples
        try:
            return [samples[spec.row]]
        except IndexError:
            raise PlotDataError(f"{spec.path} has {len(samples)} rows, not row {spec.row}") from None
    raise PlotDataError(f"{spec.path}: expected kind=hst or kind=table")


def _require_file(path, what):
    if not os.path.isfile(path):
        raise PlotDataError(f"{what} not found: {path}")


def read_hst(path):
    """A pyOptSparse ``.hst`` file at its major iterations.

    Returns ``{'iterations': int array, 'objectives': {name: array},
    'constraints': {name: array}, 'dvs': {name: array (n_iter, size)}}``. A
    constraint or design variable of size 1 keeps one column.
    """
    _require_file(path, "Optimizer history")
    try:
        from pyoptsparse import History
    except ImportError as exc:
        raise PlotDataError("pyoptsparse is not available: cannot read .hst files") from exc
    hist = History(path, flag="r")
    iters = hist.getValues(names="iter", major=True)
    iterations = np.asarray(iters["iter"], dtype=int).ravel()
    n = len(iterations)

    def column(name):
        values = hist.getValues(names=name, major=True)[name]
        return np.asarray(values)

    result = {"iterations": iterations, "objectives": {}, "constraints": {}, "dvs": {}}
    for name in hist.getObjNames():
        result["objectives"][name] = column(name).ravel()
    for name in hist.getConNames():
        result["constraints"][name] = column(name).reshape(n, -1) if n else column(name)
    for name in hist.getDVNames():
        result["dvs"][name] = column(name).reshape(n, -1) if n else column(name)
    result["constraints"] = {
        k: (v[:, 0] if v.ndim == 2 and v.shape[1] == 1 else v) for k, v in result["constraints"].items()
    }
    result["dvs"] = {k: (v[:, 0] if v.ndim == 2 and v.shape[1] == 1 else v) for k, v in result["dvs"].items()}
    return result


def _read_rows(path, what):
    """``(header, [dict of str])`` of a CSV file with a header row."""
    _require_file(path, what)
    with open(path, newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        header = reader.fieldnames
    if not header or not rows:
        raise PlotDataError(f"{what} {path} has no data rows")
    return [h.strip() for h in header], [{k.strip(): v for k, v in r.items() if k} for r in rows]


def _number(text):
    """The finite float of a cell, else None (empty, text, NaN)."""
    try:
        value = float(text)
    except TypeError, ValueError:
        return None
    return value if np.isfinite(value) else None


def read_table(path):
    """A plain CSV as one ``{column: float}`` per data row.

    Cells that are empty, not a number or not finite are left out of that
    row's dict, so rows may hold different columns.
    """
    _, rows = _read_rows(path, "Table file")
    return [{k: v for k, v in ((k, _number(c)) for k, c in row.items()) if v is not None} for row in rows]


def read_inputs(reader, paths, what):
    """``reader`` applied to each path, in order."""
    return [reader(p) for p in paths]


def read_cfg(path):
    if not os.path.isfile(path):
        raise PlotDataError(f"SU2 cfg not found: {path}")
    return parse_cfg(path)


def load_dvs(dvs):
    """``(array or None, [(role, path)])`` of design variables given as an array or ``.npy`` path."""
    if dvs is None:
        return None, []
    if isinstance(dvs, (str, os.PathLike)):
        if not os.path.isfile(dvs):
            raise PlotDataError(f"Design-variable file not found: {dvs}")
        return np.load(dvs), [("design_variables", os.fspath(dvs))]
    return np.asarray(dvs, dtype=float), []


def load_groups(groups):
    """``[[sample dict]]`` and the ``(role, path)`` inputs of N groups of ``SampleSpec``.

    An optimizer spec gives one major iteration; a numeric CSV spec gives
    one selected row or every row. A group preserves the declared order.
    """
    samples, inputs = [], []
    for group in groups:
        specs = [group] if isinstance(group, SampleSpec) else list(group)
        samples.append([sample for spec in specs for sample in load_samples(spec)])
        for spec in specs:
            inputs += spec.inputs()
    return samples, inputs
