#!/usr/bin/env python
"""Import an SU2 cfg into a run TOML through the option registry.

Typed keys land on their TOML paths, ``MARKER_*`` keys become ``[[case.boundary]]``
entries, and every other key SU2 v8.5 defines goes under ``[solver.su2_extra]``.
Runtime keys (filenames, ``MATH_PROBLEM``, ``RESTART_SOL``, ...) are dropped: the
pipeline owns them. Exits non-zero on any key SU2 v8.5 does not define, or on a
value the schema cannot hold.

Wall markers (``euler``, ``heatflux``, ``isothermal``, ``heattransfer``) always get
roles ``design`` and ``deform``, plus ``monitor`` and ``plot`` when the cfg names
no ``MARKER_MONITORING`` or ``MARKER_PLOTTING``. ``FIXED_CL_MODE= YES`` with
``TARGET_CL`` becomes ``[constraints.lift] equals`` plus ``[trim] enabled``; the
other fixed-lift keys are dropped with a note. An SU2 flow cfg describes no
design geometry, so ``[geometry]`` and ``[dv]`` must be added before the TOML loads.

    python -m mdao_su2.config.cfg_importer \\
        --cfg <reference>.cfg \\
        --out /tmp/<case>.toml
"""

import argparse
import json
import os
import re
import sys

from mdao_su2.base.repository import REPO
from mdao_su2.solver import option_inventory_v85 as v85
from mdao_su2.solver import option_registry as reg
from mdao_su2.solver.cfg_file import parse_cfg


class CfgImportError(ValueError):
    """A cfg key or value the framework cannot represent."""


def tokens(value):
    """``'( a, b ,c )'`` -> ``['a', 'b', 'c']``."""
    return [t for t in re.split(r"[\s,()]+", value) if t]


def _yes(value):
    v = value.strip().upper()
    if v not in ("YES", "NO", "TRUE", "FALSE"):
        raise CfgImportError(f"{value!r} is not a YES/NO value")
    return v in ("YES", "TRUE")


def _num(value):
    f = float(value)
    return int(f) if f.is_integer() and re.fullmatch(r"[+-]?\d+", value.strip()) else f


def _put(d, dotted, value):
    node = d
    parts = dotted.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def _schema_default(dotted):
    """The schema's default value at a TOML path; its type decides the conversion."""
    from dataclasses import fields

    from mdao_su2.config.case_settings import FreestreamConfig
    from mdao_su2.config.flow_settings import PointConfig
    from mdao_su2.config.run_settings import RunConfig

    if dotted.startswith("points[]."):
        name = dotted.split(".", 1)[1]
        if name.startswith("freestream."):
            return getattr(FreestreamConfig(), name.split(".", 1)[1])
        return next(f.default for f in fields(PointConfig) if f.name == name)
    node = RunConfig()
    for part in dotted.split("."):
        node = getattr(node, part)
    return node


def _converter(option, dotted):
    """Cfg string -> TOML value for one registry record."""
    if option.parse is not None:
        return option.parse
    default = _schema_default(dotted)
    kind = v85.OPTION_KEYS[option.key]
    if isinstance(default, bool):
        return _yes
    if isinstance(default, int):

        def to_int(v):
            counts = {int(float(t)) for t in tokens(v)}
            if len(counts) != 1:
                raise CfgImportError(f"the schema holds one count for every level, got {v!r}")
            return counts.pop()

        return to_int
    if isinstance(default, float):
        return float
    if kind == "StringList":
        return lambda v: ", ".join(tokens(v))
    return lambda v: v.strip()


def _typed_rule(key, side):
    """``(dotted path, index or None, converter)`` for a registry key, or None."""
    option = next((o for o in reg.REGISTRY if o.key == key and o.toml_path), None)
    if option is None:
        return None
    dotted, index = option.toml_path.format(side=side), None
    m = re.fullmatch(r"(.*)\[(\d)\]", dotted)
    if m:
        dotted, index = m.group(1), int(m.group(2))
    conv = float if index is not None else _converter(option, dotted)
    return dotted, index, conv


def _boundaries(cfg_keys):
    """``[[case.boundary]]`` entries from the cfg's bc-family and role keys."""
    family_of = {f.key: (name, f) for name, f in reg.BC_FAMILIES.items()}
    entries, index = [], {}
    for key, value in cfg_keys.items():
        if key not in family_of or [t.upper() for t in tokens(value)] == ["NONE"]:
            continue
        name, fam = family_of[key]
        toks = tokens(value)
        width = (2 if fam.paired else 1) + sum(p.n for p in fam.params)
        if len(toks) % width:
            raise CfgImportError(f"{key}= {value}: expected groups of {width} items")
        for i in range(0, len(toks), width):
            group = toks[i : i + width]
            n_mark = 2 if fam.paired else 1
            entry = {"markers": group[:n_mark], "bc": name, "roles": []}
            pos = n_mark
            for p in fam.params:
                vals = group[pos : pos + p.n]
                entry[p.name] = vals[0] if p.enum else ([_num(v) for v in vals] if p.n > 1 else _num(vals[0]))
                pos += p.n
            for m in entry["markers"]:
                index[m] = entry
            entries.append(entry)
    for role, key in reg.ROLE_KEYS.items():
        if not key or key not in cfg_keys:
            continue
        for m in tokens(cfg_keys[key]):
            if m.upper() == "NONE":
                continue
            if m not in index:
                raise CfgImportError(f"{key} names {m!r}, which no bc key declares")
            index[m]["roles"].append(role)
    notes = []
    for e in entries:
        if reg.BC_FAMILIES[e["bc"]].wall:
            added = [r for r in ("design", "deform") if r not in e["roles"]]
            for role, key in (("monitor", "MARKER_MONITORING"), ("plot", "MARKER_PLOTTING")):
                if key not in cfg_keys and role not in e["roles"]:
                    added.append(role)
            e["roles"] += added
            if added:
                notes.append(f"{e['markers']}: added roles {added}")
    return entries, notes


#: ``[trim]`` values written with a converted fixed-lift cfg (schema values).
TRIM_VALUES = {"max_iter": 6, "tol": 1.0e-4, "dcl_da_init": 0.11, "alpha_clip": [0.0, 5.0]}


def import_cfg(path, case_root=None, mesh=None):
    """``(toml dict, notes)`` for the SU2 cfg at ``path``."""
    cfg_keys = parse_cfg(path)
    unknown = sorted(k for k in cfg_keys if k not in v85.OPTION_KEYS)
    if unknown:
        raise CfgImportError(f"not SU2 v8.5 options (commit {v85.SU2_COMMIT[:10]}): {unknown}")
    side = "adjoint" if cfg_keys.get("MATH_PROBLEM", "DIRECT") == "DISCRETE_ADJOINT" else "primal"
    if case_root is None:
        rel = os.path.relpath(os.path.abspath(path), REPO).split(os.sep)
        if rel[0] != "cases" or len(rel) < 3:
            raise CfgImportError("pass --case-root: the cfg is not under cases/<case>/")
        case_root = os.path.join(*rel[:2])
    name = os.path.basename(case_root)
    mesh = mesh or os.path.join("input", "mesh", os.path.basename(cfg_keys.get("MESH_FILENAME", "mesh.su2")))
    notes = []
    if not os.path.isfile(os.path.join(REPO, case_root, mesh)):
        notes.append(f"mesh {mesh} not found under {case_root}; pass --mesh")

    out = {
        "schema_version": 1,
        "name": os.path.splitext(os.path.basename(path))[0],
        "case": {"name": name, "root": case_root, "mesh": mesh},
        "points": [{"id": "pt0"}],
    }
    extra = {}
    for key, value in cfg_keys.items():
        if key in reg.RUNTIME_KEYS or key in reg.BOUNDARY_KEYS:
            continue
        if key == "KIND_TURB_MODEL" and value.strip().upper() == "NONE":
            continue  # the writer omits it under Euler
        if key in reg.FIXED_CL_KEYS:
            continue  # converted below
        try:
            rule = _typed_rule(key, side)
            if rule is not None:
                dotted, index, conv = rule
                if dotted.startswith("points[]."):
                    _put(out["points"][0], dotted.split(".", 1)[1], conv(value))
                elif index is not None:
                    node = out
                    for part in dotted.split(".")[:-1]:
                        node = node.setdefault(part, {})
                    vec = node.setdefault(dotted.rsplit(".", 1)[1], [0.0, 0.0, 0.0])
                    vec[index] = conv(value)
                else:
                    _put(out, dotted, conv(value))
            elif key in reg.TYPED_KEYS:
                raise CfgImportError(f"{key} is typed but has no import rule")
            else:
                toks = tokens(value)
                if v85.OPTION_KEYS[key] == "Bool":
                    extra[key] = _yes(value)
                elif len(toks) > 1 or value.strip().startswith("("):
                    extra[key] = [_scalar(t) for t in toks]
                else:
                    extra[key] = _scalar(value.strip())
        except (KeyError, ValueError) as exc:
            raise CfgImportError(f"{key}= {value}: {exc}") from None
    if cfg_keys.get("FIXED_CL_MODE", "NO").strip().upper() in ("YES", "TRUE"):
        if "TARGET_CL" not in cfg_keys:
            raise CfgImportError("FIXED_CL_MODE= YES without TARGET_CL")
        _put(out, "constraints.lift.enabled", True)
        _put(out, "constraints.lift.kind", "equals")
        _put(out, "constraints.lift.equals", float(cfg_keys["TARGET_CL"]))
        _put(out, "constraints.lift.scaler", 1.0)
        _put(out, "trim.enabled", True)
        # An enabled block states every value; SU2 has no equivalent,
        # so these are the schema values, for the user to review.
        for key, value in TRIM_VALUES.items():
            _put(out, f"trim.{key}", value)
        notes.append(
            f"FIXED_CL_MODE -> [constraints.lift] equals = "
            f"{float(cfg_keys['TARGET_CL'])} with [trim] enabled; "
            f"[trim] values and lift scaler 1.0 are review-me placeholders"
        )
    dropped = sorted(k for k in cfg_keys if k in reg.FIXED_CL_KEYS and k not in ("FIXED_CL_MODE", "TARGET_CL"))
    if dropped:
        notes.append(f"dropped SU2 fixed-lift keys {dropped}")
    point = out["points"][0]
    alpha_deg = point.get("aoa_init", 0.0)
    if out.get("trim", {}).get("enabled"):
        # Alpha is a design variable for the trim; the bounds match alpha_clip.
        point["aoa_lower"], point["aoa_upper"] = TRIM_VALUES["alpha_clip"]
        notes.append("point AoA bounds [0.0, 5.0] are review-me placeholders")
    else:
        # A flow cfg fixes AOA; the point says so rather than assume bounds
        # .
        point.update(alpha="fixed", aoa_init=alpha_deg, aoa_lower=alpha_deg, aoa_upper=alpha_deg)
    # RESTART_SOL is a runtime key and is dropped; a new run starts cold
    # .
    _put(out, "restart.warm_start.adjoint", False)
    _put(out, "restart.warm_start.primal", False)
    notes.append("restart.warm_start.adjoint = false and restart.warm_start.primal = false: cold starts")
    boundaries, bnotes = _boundaries(cfg_keys)
    out["case"]["boundary"] = boundaries
    if extra:
        _put(out, "solver.su2_extra", extra)
    return out, notes + bnotes


def _scalar(token):
    try:
        return _num(token)
    except ValueError:
        return token


# ---------------------------------------------------------------- TOML writer


def _val(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_val(x) for x in v) + "]"
    return json.dumps(str(v))


def _key(k):
    """A bare TOML key when it can be one, else a quoted key (``"Print file"``)."""
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", str(k)) else json.dumps(str(k))


def to_toml(d, prefix=""):
    """TOML text for a dict of scalars, lists, tables, and arrays of tables."""
    lines, tables = [], []
    for k, v in d.items():
        if isinstance(v, dict):
            tables.append((k, v))
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            tables.append((k, v))
        else:
            lines.append(f"{_key(k)} = {_val(v)}")
    for k, v in tables:
        path = f"{prefix}{_key(k)}"
        if isinstance(v, list):
            for item in v:
                lines += ["", f"[[{path}]]", to_toml(item, path + ".").rstrip("\n")]
        else:
            body = to_toml(v, path + ".").rstrip("\n")
            lines += ["", f"[{path}]"] + ([body] if body else [])
    return "\n".join(line for line in lines if line is not None) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cfg", required=True, help="SU2 cfg to import")
    ap.add_argument("--out", required=True, help="TOML to write")
    ap.add_argument("--case-root", help="repo-relative case root (default: from --cfg path)")
    ap.add_argument("--mesh", help="case-root-relative mesh (default: MESH_FILENAME basename under input/mesh/)")
    args = ap.parse_args(argv)
    try:
        data, notes = import_cfg(args.cfg, args.case_root, args.mesh)
    except CfgImportError as exc:
        print(f"[cfg_importer] FAILED: {exc}", file=sys.stderr)
        return 1
    header = (
        f"# Imported from {os.path.relpath(os.path.abspath(args.cfg), REPO)} by "
        f"python -m mdao_su2.config.cfg_importer (SU2 {v85.SU2_COMMIT[:10]}).\n"
    )
    with open(args.out, "w") as fh:
        fh.write(header + to_toml(data))
    for n in notes:
        print(f"[cfg_importer] note: {n}")
    print(f"[cfg_importer] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
