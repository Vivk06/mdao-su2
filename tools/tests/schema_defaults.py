"""Make a synthetic run config state every default-on switch and assumed value.

Under the implicit-default schema several blocks were on when absent (``[trim]``, the
volume, LE-radius and thickness constraints, and shape DVs, which had no switch)
and every enabled block took unset values from Python defaults. Now a block is
off when absent, and an enabled block states every value it reads
(``config/feature_switches.py``). :func:`explicit_data` and :func:`explicit_file` write
the implicit-default values into a synthetic config so it resolves to the same
effective settings.
"""

import copy
import os
import re
import tomllib

from mdao_su2.base.repository import REPO
from mdao_su2.config import feature_switches as toggles

_HEADER = re.compile(r"^\s*(\[\[?)\s*([^\]]+?)\s*\]\]?\s*(#.*)?$")


def _rel(path):
    return os.path.relpath(path, REPO)


def is_run_toml(path):
    return path.endswith(".toml")


def sections(lines):
    heads = []
    for index, line in enumerate(lines):
        match = _HEADER.match(line)
        if match and not line.lstrip().startswith("#"):
            heads.append((match.group(2), match.group(1) == "[[", index))
    return [
        (name, array, start, heads[pos + 1][2] if pos + 1 < len(heads) else len(lines))
        for pos, (name, array, start) in enumerate(heads)
    ]


# The implicit-default schema values, known only here.
BASE_ON_WHEN_ABSENT = (
    "trim",
    "constraints.geometry",
    "constraints.volume",
    "constraints.le_radius",
    "constraints.thickness",
)
BASE_DEFAULTS = {
    "trim.max_iter": 6,
    "trim.tol": 1.0e-4,
    "trim.dcl_da_init": 0.11,
    "trim.alpha_clip": [0.0, 5.0],
    "constraints.volume.le_x": 0.01,
    "constraints.volume.te_x": 0.99,
    "constraints.volume.n_span": 2,
    "constraints.volume.n_chord": 10,
    "constraints.volume.lower": 1.0,
    "constraints.le_radius.le_x": 0.01,
    "constraints.le_radius.n_span": 2,
    "constraints.le_radius.lower": 0.8,
    "constraints.le_radius.axis": [0.0, 1.0, 0.0],
    "constraints.le_radius.chord_dir": [-1.0, 0.0, 0.0],
    "constraints.thickness.axes": "chord_zspan",
    "constraints.thickness.n_span": 2,
    "constraints.thickness.n_chord": 2,
    "constraints.thickness.scaled": False,
    "constraints.thickness.te_offset": 0.05,
    "constraints.thickness.stations": [[0.35, 0.1204], [0.96, 0.0050], [0.99, 0.0012]],
    "constraints.thickness.probe_x": [],
    "constraints.thickness.span_offsets": [0.001, 0.006],
    "constraints.curvature.start_x": 0.01,
    "constraints.curvature.end_x": 0.16,
    "constraints.curvature.n_pts": 17,
    "constraints.curvature.upper": 3.0,
    "constraints.curvature.scaler": 1.2e-3,
    "constraints.curvature.curvature_type": "mean",
    "constraints.curvature.ks_coeff": 1.0,
    "constraints.lift.scaler": 1.0,
    "constraints.moment.kind": "min",
    "constraints.moment.scaler": 1.0,
    "constraints.moment.axis": "z",
    "geometry.ffd": "ffd10",
    "geometry.n_cst": 8,
    "geometry.dat_file": "",
    "restart.warm_start.adjoint": True,
    "restart.warm_start.primal": True,
}
SHAPE_DEFAULTS = {
    "ffd": {
        "pattern": "control_point_2d",
        "bound": 0.05,
        "scaler": "auto",
        "n_basis": 0,
        "degree": 3,
        "direction": "y",
    },
    "hicks_henne": {"n_dv": 20, "distribution": "even", "bump_width": 3, "bound": 0.05, "scaler": "auto"},
}
SHAPE_DEFAULTS["cst"] = SHAPE_DEFAULTS["ffd"]
#: Point keys whose default changed with explicit blocks.
POINT_DEFAULTS = {"aoa_init": 2.70, "aoa_upper": 5.0}
#: Required without a toggle.
ALWAYS_REQUIRED = ("restart.warm_start.adjoint", "restart.warm_start.primal")
HEADER_NOTE = "# explicit: an enabled block states every value it uses\n"


class Tree:
    """File texts with an overlay of planned edits; resolves like config.toml_processor."""

    def __init__(self, overlay=None):
        self.overlay = overlay or {}

    def text(self, path):
        if path in self.overlay:
            return self.overlay[path]
        with open(path) as fh:
            return fh.read()

    def raw(self, path):
        return tomllib.loads(self.text(path))

    def includes(self, path):
        inc = self.raw(path).get("include", [])
        inc = [inc] if isinstance(inc, str) else list(inc)
        out = []
        for item in inc:
            cand = item if os.path.isabs(item) else os.path.join(REPO, item)
            if not os.path.isfile(cand):
                cand = os.path.join(os.path.dirname(path), item)
            if os.path.isfile(cand):  # as migrate_objective_toml does
                out.append(os.path.abspath(cand))
        return out

    def order(self, path, depth=0):
        """Files in merge order, ``path`` last."""
        out = []
        for inc in self.includes(path):
            if depth < 8:
                out += self.order(inc, depth + 1)
        return out + [os.path.abspath(path)]

    def resolved(self, path, depth=0):
        merged = {}
        for inc in self.includes(path):
            if depth < 8:
                merged = _merge(merged, self.resolved(inc, depth + 1))
        data = {k: v for k, v in self.raw(path).items() if k != "include"}
        return _merge(merged, data)


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _get(data, dotted):
    return toggles.find_value(data, dotted)


def _set(data, dotted, value):
    parts = dotted.split(".")
    node = data
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


# ------------------------------------------------------------ base semantics


def base_view(data):
    """``data`` with the implicit default-on switches filled in where absent."""
    view = copy.deepcopy(data)
    for block in BASE_ON_WHEN_ABSENT:
        path = toggles.BY_BLOCK[block].path
        found, value = _get(view, path)
        if not found:
            _set(view, path, True)
        elif isinstance(value, dict) and "enabled" not in value:  # geometry = {}
            value["enabled"] = True
    _set(view, "dv.shape.enabled", True)  # shape DVs had no switch
    return view


def base_value(data, dotted):
    """The implicit-default effective value at ``dotted`` for resolved ``data``."""
    found, value = _get(data, dotted)
    if found:
        return value
    block, _, key = dotted.rpartition(".")
    if block == "dv.shape":
        param = _get(data, "geometry.parameterization")
        return SHAPE_DEFAULTS[param[1] if param[0] else "ffd"][key]
    return BASE_DEFAULTS[dotted]


def needed(data):
    """Keys (with implicit-default values) the loader needs and ``data`` leaves unset."""
    base = base_view(data)
    out = {}
    for t in toggles.REGISTRY:
        if not toggles.state(base, t):
            continue
        if not t.own_state(data):
            out[t.path] = True
        for key in t.requires(base, t.block):
            if not _get(data, key)[0]:
                try:
                    out[key] = base_value(data, key)
                except KeyError:  # no implicit default either
                    pass
    for key in ALWAYS_REQUIRED:
        if not _get(data, key)[0]:
            out[key] = BASE_DEFAULTS[key]
    return out


def needed_points(data):
    """``{point index: {key: value}}`` for the point defaults that changed."""
    out = {}
    for i, point in enumerate(data.get("points", [])):
        keys = {k: v for k, v in POINT_DEFAULTS.items() if k not in point}
        if keys:
            out[i] = keys
    return out


# ------------------------------------------------------------------ render


def render(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(render(v) for v in value) + "]"
    raise TypeError(f"cannot render {value!r}")


# ------------------------------------------------------------------- plan


def _owner(tree, chain, table, leaf_only=False):
    """The least-derived chain file holding ``table``; else the first run_configs file."""
    if leaf_only:
        return chain[-1]
    for path in chain:
        found, value = _get(tree.raw(path), table)
        if found:
            if not isinstance(value, dict):
                raise SystemExit(f"{_rel(path)}: {table} is not a table")
            return path
    for path in chain:
        if os.path.relpath(path, REPO).startswith(("run_configs", "results_archive")):
            return path
    return chain[-1]


def plan(paths, tree=None, leaf_only=False):
    """``({file: {table: {key: value}}}, {file: {point index: {key: value}}}, per-leaf log)``."""
    tree = tree or Tree()
    edits, point_edits, log = {}, {}, {}
    leaves = [p for p in paths if is_run_toml(p)]
    for leaf in leaves:
        data = tree.resolved(leaf)
        if "points" not in data:
            continue
        chain = tree.order(leaf)
        keys = needed(data)
        for dotted, value in keys.items():
            table, _, key = dotted.rpartition(".")
            owner = _owner(tree, chain, table, leaf_only)
            slot = edits.setdefault(owner, {}).setdefault(table, {})
            if key in slot and slot[key] != value:
                raise SystemExit(f"{_rel(owner)}: {dotted} would get two values ({slot[key]!r}, {value!r})")
            slot[key] = value
        pts = needed_points(data)
        if pts:
            owner = next(p for p in reversed(chain) if "points" in tree.raw(p))
            if leaf_only and owner != chain[-1]:
                raise SystemExit(f"{_rel(leaf)}: [[points]] come from an include; state aoa_init/aoa_upper by hand")
            for i, kv in pts.items():
                point_edits.setdefault(owner, {}).setdefault(i, {}).update(kv)
        if keys or pts:
            log[leaf] = (sorted(keys), {i: sorted(kv) for i, kv in pts.items()})
    return edits, point_edits, log


def _after_last_key(lines, start, end):
    """Index after the section's last key line, before comments that lead the next table."""
    last = start
    for i in range(start + 1, end):
        text = lines[i].strip()
        if text and not text.startswith("#"):
            last = i
    return last + 1


def _extend_inline(lines, table, kv, path):
    """Add ``kv`` to a one-line inline table ``name = { ... }``; False if there is none."""
    parent, _, name = table.rpartition(".")
    secs = [s for s in sections(lines) if s[0] == parent and not s[1]]
    pat = re.compile(rf"^(\s*{re.escape(name)}\s*=\s*\{{.*)\}}(\s*(#.*)?)$")
    for _, _, start, end in secs:
        for i in range(start + 1, end):
            m = pat.match(lines[i].rstrip("\n"))
            if m:
                body = m.group(1).rstrip()
                sep = " " if body.endswith("{") else ", "
                extra = ", ".join(f"{k} = {render(v)}" for k, v in kv.items())
                lines[i] = f"{body}{sep}{extra} }}{m.group(2)}\n"
                return True
    return False


def apply_text(text, tables, points, path):
    """Insert the planned keys into ``text``; returns the new text."""
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    raw = tomllib.loads(text)
    appended = []
    # Work bottom-up so earlier insertions do not shift later sections.
    targets = []
    for table, kv in tables.items():
        sec = next((s for s in sections(lines) if s[0] == table and not s[1]), None)
        if sec is None:
            if _get(raw, table)[0] and _extend_inline(lines, table, kv, path):
                continue
            # Absent, or created only implicitly by a [table.sub] header: TOML
            # allows the super-table header later. The final parse checks it.
            appended.append((table, kv))
            continue
        targets.append((_after_last_key(lines, sec[2], sec[3]), kv))
    point_secs = [s for s in sections(lines) if s[0] == "points" and s[1]]
    if points and len(point_secs) != len(raw.get("points", [])):
        raise SystemExit(f"{_rel(path)}: [[points]] are not all written as array-of-table headers; edit by hand")
    for i, kv in points.items():
        sec = point_secs[i]
        targets.append((_after_last_key(lines, sec[2], sec[3]), kv))
    for at, kv in sorted(targets, key=lambda t: -t[0]):
        block = [HEADER_NOTE] + [f"{k} = {render(v)}\n" for k, v in kv.items()]
        lines[at:at] = block
    for table, kv in appended:
        if lines and lines[-1].strip():
            lines.append("\n")
        lines += [f"[{table}]\n", HEADER_NOTE]
        lines += [f"{k} = {render(v)}\n" for k, v in kv.items()]
    new = "".join(lines)
    try:
        tomllib.loads(new)
    except tomllib.TOMLDecodeError as exc:
        raise SystemExit(
            f"{_rel(path)}: the planned edit does not parse ({exc}); add {sorted(tables)} by hand"
        ) from None
    return new


def explicit_file(path):
    """Rewrite one run TOML in place with the keys it needs, all in that file.

    For synthetic test configs that include shipped files: the includes are
    never edited. Returns the keys written.
    """
    path = os.path.abspath(path)
    edits, point_edits, _ = plan([path], leaf_only=True)
    if path in edits or path in point_edits:
        with open(path) as fh:
            old = fh.read()
        with open(path, "w") as fh:
            fh.write(apply_text(old, edits.get(path, {}), point_edits.get(path, {}), path))
    return edits.get(path, {}), point_edits.get(path, {})


def explicit_data(data):
    """A copy of a raw run-config dict with the keys it needs set (for tests)."""
    out = copy.deepcopy(data)
    for key, value in needed(data).items():
        _set(out, key, copy.deepcopy(value))
    for i, kv in needed_points(data).items():
        out["points"][i].update(kv)
    return out
