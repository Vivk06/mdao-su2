"""The run-toggle registry: which blocks a TOML switches on and which keys each requires."""

from dataclasses import dataclass
from typing import Callable

from ..base.errors import ConfigError


def find_value(data, dotted):
    """``(found, value)`` for a dotted path in the raw TOML dict."""
    node = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _flag(data, dotted):
    found, value = find_value(data, dotted)
    return found and value is True


def _geometry_master(data):
    """``[constraints] geometry``: a bool or ``{ enabled = ... }``; off when absent."""
    found, value = find_value(data, "constraints.geometry")
    if not found:
        return False
    if isinstance(value, dict):
        return value.get("enabled") is True
    return value is True


def _fixed(*keys):
    return lambda data, block: tuple(f"{block}.{k}" for k in keys)


def _bound_keys(kind):
    return {"equals": ("equals",), "min": ("lower",), "max": ("upper",), "range": ("lower", "upper")}.get(kind, ())


def _lift_requires(data, block):
    kind = find_value(data, f"{block}.kind")[1]
    return tuple(f"{block}.{k}" for k in ("kind", *_bound_keys(kind), "scaler"))


def _moment_requires(data, block):
    kind = find_value(data, f"{block}.kind")[1]
    return tuple(f"{block}.{k}" for k in ("kind", *_bound_keys(kind), "scaler", "axis"))


def _thickness_requires(data, block):
    keys = ["axes", "n_span", "n_chord", "scaled", "te_offset", "stations"]
    if find_value(data, f"{block}.axes")[1] == "span_y":
        keys += ["probe_x", "span_offsets"]
    return tuple(f"{block}.{k}" for k in keys)


def _shape_requires(data, block):
    from .parameterization_hooks import HOOKS

    param = find_value(data, "geometry.parameterization")
    param = param[1] if param[0] else "ffd"
    return (HOOKS.get(param) or HOOKS["ffd"]).required_keys(data, block)


def _polar_requires(data, block):
    keys = ["alpha", "run_urans"]
    if find_value(data, f"{block}.run_urans")[1] is True:
        keys += ["cl_band", "urans_max_angles", "urans_min_cycles", "urans"]
    if len(data.get("points") or ()) > 1:
        keys.append("mach_floor")
    return tuple(f"{block}.{k}" for k in keys)


@dataclass(frozen=True)
class Toggle:
    """One switch. ``block`` is the TOML table; the switch is ``<block>.enabled``."""

    block: str
    owner: str
    switches: str
    #: ``(raw data, block) -> dotted paths`` required while the toggle is on.
    requires: Callable
    #: Another toggle that must also be on for this one to act.
    parent: str | None = None

    @property
    def path(self):
        return self.block if self.block == "constraints.geometry" else f"{self.block}.enabled"

    def own_state(self, data):
        if self.block == "constraints.geometry":
            return _geometry_master(data)
        return _flag(data, self.path)


REGISTRY: tuple[Toggle, ...] = (
    Toggle(
        "dv.shape",
        "workflows/model/problem.py",
        "shape design variables of the selected parameterization",
        _shape_requires,
    ),
    Toggle(
        "dv.twist",
        "geometry/ffd.py",
        "trailing-edge twist DVs of the wing FFD sections (degrees, nose-up positive)",
        lambda data, block: (
            _fixed("n", "lower_deg", "upper_deg", "scaler", "include_root", "axis_x_fraction", "init_deg")(data, block)
            + ("geometry.ffd",)
        ),
    ),
    Toggle(
        "trim",
        "workflows/tasks/trim.py",
        "secant alpha trim to the lift target before the driver",
        _fixed("max_iter", "tol", "dcl_da_init", "alpha_clip"),
    ),
    Toggle(
        "polar",
        "workflows/tasks/polar.py",
        "the lift curve of the polar task, with URANS where the steady solve does not converge",
        _polar_requires,
    ),
    Toggle(
        "constraints.geometry",
        "workflows/model/problem.py",
        "the geometric constraints below (master switch)",
        _fixed(),
    ),
    Toggle(
        "constraints.volume",
        "geometry/ffd.py",
        "volume constraint",
        _fixed("le_x", "te_x", "n_span", "n_chord", "lower"),
        parent="constraints.geometry",
    ),
    Toggle(
        "constraints.le_radius",
        "geometry/ffd.py",
        "leading-edge radius constraint",
        _fixed("le_x", "n_span", "lower", "axis", "chord_dir"),
        parent="constraints.geometry",
    ),
    Toggle(
        "constraints.thickness",
        "geometry/ffd.py",
        "thickness rails",
        _thickness_requires,
        parent="constraints.geometry",
    ),
    Toggle(
        "constraints.curvature",
        "geometry/ffd.py",
        "curvature rail",
        _fixed("start_x", "end_x", "n_pts", "upper", "scaler", "curvature_type", "ks_coeff"),
        parent="constraints.geometry",
    ),
    Toggle("constraints.lift", "workflows/model/problem.py", "lift constraint", _lift_requires),
    Toggle("constraints.moment", "workflows/model/problem.py", "moment constraint", _moment_requires),
)

BY_BLOCK = {t.block: t for t in REGISTRY}
RUN = REGISTRY


def state(data, toggle):
    """Whether ``toggle`` acts: its own switch and its parent's are on."""
    if not toggle.own_state(data):
        return False
    return toggle.parent is None or state(data, BY_BLOCK[toggle.parent])


def states(data):
    """``{path: bool}`` for every run toggle, from the raw run-TOML dict."""
    return {t.path: state(data, t) for t in RUN}


def states_of(cfg):
    """``{path: bool}`` from a built ``RunConfig`` (what ``formulation.json`` records)."""

    def own(t):
        node = cfg
        for part in t.path.split("."):
            node = getattr(node, part)
        return bool(node)

    def acts(t):
        return own(t) and (t.parent is None or acts(BY_BLOCK[t.parent]))

    return {t.path: acts(t) for t in RUN}


def report(data, overrides=()):
    """``{path: {'on', 'source'}}`` for ``--print-config``; source is toml, override or absent."""
    overridden = {o.split("=", 1)[0] for o in overrides}
    out = {}
    for t in RUN:
        if t.path in overridden:
            source = "override"
        else:
            source = "toml" if find_value(data, t.path)[0] else "absent"
        out[t.path] = {"on": state(data, t), "source": source}
    return out


def missing(data):
    """``[(toggle path, dotted key)]`` an enabled toggle reads but the TOML leaves unset."""
    out = []
    for t in RUN:
        if state(data, t):
            out += [(t.path, key) for key in t.requires(data, t.block) if not find_value(data, key)[0]]
    return out


def check(data):
    """Raise ``ConfigError`` naming every value an enabled toggle leaves unset."""
    gaps = missing(data)
    if gaps:
        lines = "\n".join(f"  {key}  (needed by {path} = true)" for path, key in gaps)
        raise ConfigError("an enabled block must state every value it uses; no default is assumed. Unset:\n" + lines)


def markdown():
    """The registry as the table in control_reference.md."""
    rows = ["| Switch | Switches on | Required when on | Owner |", "|---|---|---|---|"]
    for t in REGISTRY:
        probe = {}
        needs = ", ".join(f"`{k.split(t.block + '.', 1)[-1]}`" for k in t.requires(probe, t.block)) or "—"
        if t.requires in (_lift_requires, _moment_requires):
            needs += ", and the bound(s) its `kind` uses"
        elif t.requires is _thickness_requires:
            needs += '; `probe_x`, `span_offsets` under `axes = "span_y"`'
        elif t.requires is _shape_requires:
            needs = (
                "`bound`, `scaler`; Hicks–Henne: `n_dv`, `distribution`, "
                "`bump_width`; CST: `geometry.n_cst`, `geometry.dat_file`; "
                "FFD: `pattern`, `geometry.ffd`, `direction` (or "
                "`directions`), and `n_basis`, `degree` for `bspline`"
            )
        switches = t.switches + (f" (needs `{BY_BLOCK[t.parent].path}`)" if t.parent else "")
        rows.append(f"| `{t.path}` | {switches} | {needs} | `{t.owner}` |")
    return "\n".join(rows)
