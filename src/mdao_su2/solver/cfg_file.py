"""Raw SU2 cfg I/O and per-point cfg generation from RunConfig."""

import os
import re
import tempfile

from . import option_registry as reg

_CFG_IO_EXPORTS = [
    "parse_cfg",
    "parse_cfg_content",
    "cfg_value",
    "cfg_values",
    "cfg_number",
    "substitute",
    "write_cfg",
    "rewrite_cfg",
    "edit_cfg",
    "derive_cfg",
    "changed_keys",
    "PARITY_KEYS",
    "PARITY_PREFIXES",
    "cfg_parity_diff",
    "assert_cfg_parity",
    "CfgParityError",
]


class CfgParityError(AssertionError):
    """A primal/adjoint cfg pair disagrees on a physics key."""


# --------------------------------------------------------------------- read


def parse_cfg_content(content):
    """Return ``{KEY: value}`` for SU2 cfg TEXT, comments stripped."""
    values = {}
    for line in content.splitlines():
        line = line.split("%")[0].strip()
        head, sep, val = line.partition("=")
        if sep:
            values.setdefault(head.strip(), val.strip())
    return values


def parse_cfg(cfg_path):
    """``{KEY: value}`` for the SU2 cfg at `cfg_path`.  See parse_cfg_content."""
    with open(cfg_path) as f:
        return parse_cfg_content(f.read())


def cfg_value(cfg_path, key, default=None):
    """Return the comment-stripped value string of `key` in a SU2 cfg, or None."""
    with open(cfg_path) as f:
        for line in f:
            line = line.split("%")[0].strip()
            head, sep, val = line.partition("=")
            if sep and head.strip() == key:
                return val.strip()
    return default


def cfg_number(values, key, default=None):
    """``values[key]`` (a :func:`parse_cfg` dict) as a float, else `default`.

    The first token counts, with any ``(`` ``)`` around it stripped; a value that
    is absent or whose first token is not a number gives `default`.
    """
    text = values.get(key)
    if text is None:
        return default
    try:
        return float(text.split()[0].strip("()"))
    except ValueError, IndexError:
        return default


def cfg_values(cfg_path, keys):
    """``{key: value-or-None}`` for `keys`, in one pass over the file."""
    parsed = parse_cfg(cfg_path)
    return {k: parsed.get(k) for k in keys}


# -------------------------------------------------------------------- write


def substitute(content, replacements):
    """Return `content` with each ``KEY= value`` line replaced, appending any"""
    for key, value in replacements.items():
        content, n = re.subn(rf"^{key}\s*=[^\n]*", f"{key}= {value}", content, flags=re.MULTILINE)
        if n == 0:
            content += f"\n{key}= {value}\n"
    return content


def write_cfg(path, content):
    """Write cfg text to `path` (parent directory must exist).  Returns `path`."""
    with open(path, "w") as f:
        f.write(content)
    return path


def rewrite_cfg(cfg_path, replacements, dir=None, prefix="su2comp_"):
    """Write a temp copy of the cfg with `KEY= value` lines replaced; return its path."""
    with open(cfg_path) as f:
        content = f.read()
    content = substitute(content, replacements)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".cfg", dir=dir or os.path.dirname(cfg_path) or ".", delete=False, prefix=prefix
    )
    tmp.write(content)
    tmp.close()
    return tmp.name


def edit_cfg(cfg_path, replacements):
    """In-place key-value override on a SU2 cfg file.  Returns `cfg_path`."""
    with open(cfg_path) as f:
        content = f.read()
    return write_cfg(cfg_path, substitute(content, replacements))


def derive_cfg(src_cfg, dst_cfg, replacements):
    """Write a NEW cfg at `dst_cfg` derived from `src_cfg`.  Returns `dst_cfg`."""
    with open(src_cfg) as f:
        content = f.read()
    return write_cfg(dst_cfg, substitute(content, replacements))


# ------------------------------------------------------------------- verify


def changed_keys(reference_cfg, generated_cfg):
    """Keys whose value differs between two cfgs (including keys present in only"""
    a, b = parse_cfg(reference_cfg), parse_cfg(generated_cfg)
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


# Primal/adjoint parity: a pair must describe the SAME problem.  A mismatch
# here does not crash -- it silently produces sensitivities of a different flow
PARITY_KEYS = (
    "MESH_FILENAME",
    "MESH_FORMAT",
    "MACH_NUMBER",
    "AOA",
    "SIDESLIP_ANGLE",
    "REYNOLDS_NUMBER",
    "REYNOLDS_LENGTH",
    "FREESTREAM_TEMPERATURE",
    "FREESTREAM_PRESSURE",
    "FREESTREAM_DENSITY",
    "FREESTREAM_TURBULENCEINTENSITY",
    "FREESTREAM_TURB2LAMVISCRATIO",
    "FLUID_MODEL",
    "GAMMA_VALUE",
    "GAS_CONSTANT",
    "SOLVER",
    "KIND_TURB_MODEL",
    "SA_OPTIONS",
    # The discrete adjoint differentiates the PRIMAL discretisation, so a
    # scheme that differs between the pair linearises a flow nobody solved.
    "CONV_NUM_METHOD_FLOW",
    "SLOPE_LIMITER_FLOW",
    "VENKAT_LIMITER_COEFF",
    "JST_SENSOR_COEFF",
    "NUM_METHOD_GRAD",
    "CONV_NUM_METHOD_TURB",
    "SLOPE_LIMITER_TURB",
)
# Every key starting with one of these is compared as well -- MARKER_* and REF_*
# are open-ended sets and enumerating them would silently miss a new one.
PARITY_PREFIXES = ("MARKER_", "REF_")


def cfg_parity_diff(primal_cfg, adjoint_cfg, keys=PARITY_KEYS, prefixes=PARITY_PREFIXES, as_text=False):
    """``{key: (primal_value, adjoint_value)}`` for every parity key that differs."""
    read = parse_cfg_content if as_text else parse_cfg
    p, a = read(primal_cfg), read(adjoint_cfg)
    watched = set(keys)
    watched.update(k for k in set(p) | set(a) if k.startswith(prefixes))
    return {k: (p.get(k), a.get(k)) for k in sorted(watched) if p.get(k) != a.get(k)}


def assert_cfg_parity(primal_cfg, adjoint_cfg, keys=PARITY_KEYS, prefixes=PARITY_PREFIXES, as_text=False):
    """Raise CfgParityError unless the pair agrees on mesh, markers, references,
    freestream and turbulence: the primal and adjoint must solve the same problem.
    """
    diff = cfg_parity_diff(primal_cfg, adjoint_cfg, keys, prefixes, as_text)
    if diff:
        lines = "\n".join(f"  {k}: primal={p!r}  adjoint={a!r}" for k, (p, a) in diff.items())
        named = ("<generated primal>", "<generated adjoint>") if as_text else (primal_cfg, adjoint_cfg)
        raise CfgParityError(
            f"primal/adjoint cfg parity violated\n  primal : {named[0]}\n  adjoint: {named[1]}\n{lines}"
        )


# Per-point cfg emission uses the same file owner as raw cfg I/O.

TOML_REACHABLE_KEYS = reg.TOML_REACHABLE_KEYS


def intentional_differences(cfg):
    """Keys allowed to differ between a primal/adjoint ``cfg`` pair."""
    extra = cfg.solver.su2_extra
    return reg.intentional_differences(extra["primal"], extra["adjoint"])


def _boundary_lines(cfg):
    """``(key, value)`` for every bc family and role key, in declaration order."""
    case = cfg.case
    lines = []
    for name, family in reg.BC_FAMILIES.items():
        entries = [b for b in case.boundaries if b.bc == name]
        if entries:
            lines.append((family.key, reg.bc_line(family, entries)))
    for role, key in reg.ROLE_KEYS.items():
        names = case.markers_with(role)
        if key and names:
            lines.append((key, reg.marker_tuple(names)))
    return lines


def generate_cfg_content(cfg, point, is_adjoint):
    """Complete SU2 cfg text for one point and side. Keys whose predicate is off
    are omitted, so SU2's own default applies.
    """
    primal_block, adjoint_block = cfg.solver_blocks
    block = adjoint_block if is_adjoint else primal_block
    ctx = reg.Ctx(
        cfg=cfg, point=point, block=block, is_adjoint=is_adjoint, n_levels=max(primal_block.mglevel, block.mglevel)
    )
    L = [
        "%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%",
        f"% SU2 configuration -- GENERATED from {cfg.source or 'a RunConfig'}",
        f"% case={cfg.case.name}  point={point.id}  side={'DISCRETE_ADJOINT' if is_adjoint else 'DIRECT'}",
        "% Do not edit: every value here comes from the TOML. Edit that.",
        "%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%",
    ]
    extra = cfg.solver.su2_extra
    passthrough = {**extra["both"], **extra["adjoint" if is_adjoint else "primal"]}
    for section in reg.SECTIONS:
        if section == "BOUNDARY CONDITIONS":
            lines = [(k, v, 0) for k, v in _boundary_lines(cfg)]
        elif section == "PASSTHROUGH":
            lines = [(k, reg.fmt_passthrough(v), 0) for k, v in passthrough.items()]
        else:
            lines = [
                (o.key, o.fmt(o.value(ctx)), o.group) for o in reg.REGISTRY if o.section == section and o.applies(ctx)
            ]
        if not lines:
            continue
        L += ["", f"% -------------------- {section} --------------------"]
        group = lines[0][2]
        for key, value, g in lines:
            if g != group:
                L.append("")
                group = g
            L.append(f"{key}= {value}")
    return "\n".join(L) + "\n"


def generate_point_cfgs(cfg, out_dir, comm=None, relative_to=None):
    """Write primal/adjoint cfgs for all points. Returns [(primal, adjoint), ...] relative paths."""
    relative_to = relative_to or out_dir

    def _write_all():
        os.makedirs(out_dir, exist_ok=True)
        for point in cfg.resolved_points:
            for is_adjoint in (False, True):
                out = os.path.join(out_dir, cfg_name(cfg, point, is_adjoint))
                write_cfg(out, generate_cfg_content(cfg, point, is_adjoint))

    if comm is not None:
        from ..base.mpi import on_root

        on_root(comm, _write_all, what="generate point cfgs")
    else:
        _write_all()

    # Paths are deterministic — every rank computes the same list.
    return [
        tuple(
            os.path.relpath(os.path.join(out_dir, cfg_name(cfg, point, is_adjoint)), relative_to)
            for is_adjoint in (False, True)
        )
        for point in cfg.resolved_points
    ]


def write_unsuffixed_pair(cfg, out_dir, names=None):
    """Write cfg pair for first point with suffix stripped. Returns (primal_path, adjoint_path)."""
    if names is None:
        names = (f"{cfg.case.name}_primal.cfg", f"{cfg.case.name}_adjoint.cfg")
    point = cfg.resolved_points[0]
    suffix = f"_{point.id}"
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for name, is_adjoint in zip(names, (False, True)):
        text = generate_cfg_content(cfg, point, is_adjoint)
        for key, value in parse_cfg_content(text).items():
            if key.endswith("FILENAME") and value.endswith(suffix):
                text = text.replace(f"{key}= {value}", f"{key}= {value[: -len(suffix)]}")
        written.append(write_cfg(os.path.join(out_dir, name), text))
    return tuple(written)


def cfg_name(cfg, point, is_adjoint):
    """Generated cfg basename."""
    side = "adjoint" if is_adjoint else "primal"
    return f"{cfg.case.name}_{side}_{point.id}.cfg"


def emitted_keys(cfg, point=None, is_adjoint=False):
    """The key SET of a generated cfg, without touching the filesystem."""
    point = point or cfg.points[0]
    return set(parse_cfg_content(generate_cfg_content(cfg, point, is_adjoint)))


def unreachable_keys(cfg):
    """Emitted keys that trace to no registry, runtime, bc, role, or passthrough key."""
    extra = cfg.solver.su2_extra
    known = set(reg.TOML_REACHABLE_KEYS) | reg.RUNTIME_KEYS | {k for table in extra.values() for k in table}
    return sorted((emitted_keys(cfg, is_adjoint=False) | emitted_keys(cfg, is_adjoint=True)) - known)


__all__ = _CFG_IO_EXPORTS + [
    "TOML_REACHABLE_KEYS",
    "intentional_differences",
    "generate_point_cfgs",
    "cfg_name",
    "write_unsuffixed_pair",
    "generate_cfg_content",
    "emitted_keys",
    "unreachable_keys",
]
