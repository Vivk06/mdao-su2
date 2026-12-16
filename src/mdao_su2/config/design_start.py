"""Reader of ``[dv] start``: the recorded design a run starts from.

A source is a run id, whose ``results_run_driver.json`` holds
``optimizer.final_design`` (unscaled, by DV name), or an evaluation folder
``<run>/evaluations/<name>/`` with its ``geometry/design_variables.npy`` and
``call_summary.json``. Both resolve under the case's output root only. The
source run's ``run.toml`` must describe the same parameterization, so a vector
of the right length from another basis is rejected. Shape and twist values
enter the model unchanged; alpha maps by point id. The pyOptSparse history is
scaled and is not a source.
"""

import glob
import hashlib
import json
import os
import re
import shutil
import tomllib
from dataclasses import asdict, dataclass, field

import numpy as np

from ..base.errors import ConfigError, RunLayoutError
from ..base.mpi import on_root
from ..base.repository import REPO
from ..geometry.parameterizations import REGISTRY
from ..solver.cfg_file import cfg_value
from .dv_settings import shape_dv_bounds

__all__ = [
    "ARTIFACTS",
    "FINAL_PRIMAL",
    "RESTART_TAG",
    "DesignStart",
    "read_start",
    "start_record",
    "start_lines",
    "check_shape_start",
    "seed_plan",
    "seed_lines",
    "seed_solutions",
    "source_path",
    "restart_points",
    "final_artifact",
    "restart_tag",
    "tag_objective",
    "seed_files",
    "output_root",
    "history_path",
]

#: ``[dv.shape]`` keys that bound or scale the DVs; every other key defines the basis.
_BOUND_KEYS = ("bound", "bounds", "scaler", "outward_only")
#: ``[dv.twist]`` keys that define the twist basis.
_TWIST_BASIS = ("n", "include_root", "axis_x_fraction")
_ALPHA_DV = re.compile(r"alpha_\d+$")


@dataclass(frozen=True)
class DesignStart:
    """One resolved ``[dv] start``."""

    source: str
    files: tuple[str, ...]  # absolute paths read for the values
    values: dict[str, np.ndarray]  # geometry DV name -> unscaled values
    alphas: dict[str, tuple[str, float]]  # destination id -> (source id, degrees)
    kept: tuple[str, ...]  # design points keeping aoa_init
    fixed: tuple[str, ...] = field(default=())  # fixed-alpha points, never mapped


def _resolve(cfg, source):
    """``(run root, evaluation folder or None)`` of ``source`` under the output root."""
    path = source_path(cfg, source, "[dv] start")
    root = os.path.realpath(cfg.abs_path(cfg.output.root))
    parts = os.path.relpath(path, root).split(os.sep)
    run_root = os.path.join(root, parts[0])
    if len(parts) == 1:
        return run_root, None
    if len(parts) >= 3 and parts[1] == "evaluations":
        return run_root, path
    raise ConfigError(
        f"[dv] start={source!r} names neither a run id nor an evaluation folder <run>/evaluations/<name>/"
    )


def _source_config(run_root, source):
    """The source run's configuration, read from its ``run.toml``."""
    from .run_settings import RunConfig

    path = os.path.join(run_root, "run.toml")
    if not os.path.isfile(path):
        raise ConfigError(f"[dv] start={source!r}: {path} is missing, so the source parameterization cannot be checked")
    try:
        with open(path, "rb") as stream:
            data = tomllib.load(stream)
        data.pop("mesh", None)  # run.toml files written before the recipe left the run TOML carry the merged [mesh]
        return RunConfig.from_dict(data)
    except (ConfigError, tomllib.TOMLDecodeError, TypeError, ValueError) as exc:
        raise ConfigError(f"[dv] start={source!r}: {path} does not load: {exc}") from None


def _basis(shape_cfg):
    return {k: v for k, v in asdict(shape_cfg).items() if k not in _BOUND_KEYS}


def _describe_input(value):
    """A short name for a design-start input: a repository path or an inline box's counts."""
    if isinstance(value, str):
        return os.path.relpath(value, REPO)
    return "inline box " + "x".join(str(n) for n in value[1])


def _parameterization_errors(cfg, src):
    """Why ``src``'s design cannot be applied to ``cfg``; empty when it can."""
    errors = []
    if src.geometry_dvs != cfg.geometry_dvs:
        errors.append(f"geometry DVs {list(src.geometry_dvs)} in the source, {list(cfg.geometry_dvs)} here")
    kind = cfg.geometry.parameterization
    if "shape" in cfg.geometry_dvs:
        if src.geometry.parameterization != kind:
            errors.append(f"shape kind {src.geometry.parameterization!r} in the source, {kind!r} here")
        elif _basis(src.dv.shape) != _basis(cfg.dv.shape):
            diff = sorted(k for k, v in _basis(cfg.dv.shape).items() if _basis(src.dv.shape).get(k) != v)
            errors.append(f"[dv.shape] {diff} differ from the source")
        spec = REGISTRY.get(kind)
        basis_keys = spec.geometry_basis_keys if spec else ()
        diff = [k for k in basis_keys if getattr(src.geometry, k) != getattr(cfg.geometry, k)]
        if diff and src.geometry.parameterization == kind:
            errors.append(f"[geometry] {diff} differ from the source")
        if spec and spec.input_file and src.geometry.parameterization == kind:
            label, attr = spec.input_file
            mine, theirs = getattr(cfg, attr), getattr(src, attr)
            if not (isinstance(mine, str) and isinstance(theirs, str)):
                # An inline FFD box is its definition (corners, counts, stations), compared by value.
                if mine != theirs:
                    errors.append(f"{label} definition differs from the source ({_describe_input(theirs)} there)")
            elif not (os.path.isfile(mine) and os.path.isfile(theirs)):
                errors.append(f"{label} missing: {theirs if os.path.isfile(mine) else mine}")
            else:
                with open(mine, "rb") as mine_stream, open(theirs, "rb") as theirs_stream:
                    same = (
                        hashlib.file_digest(mine_stream, "sha256").digest()
                        == hashlib.file_digest(theirs_stream, "sha256").digest()
                    )
                if not same:
                    errors.append(
                        f"{label} {os.path.relpath(theirs, REPO)} differs from {os.path.relpath(mine, REPO)} (SHA-256)"
                    )
    if "twist" in cfg.geometry_dvs and "twist" in src.geometry_dvs:
        diff = [k for k in _TWIST_BASIS if getattr(src.dv.twist, k) != getattr(cfg.dv.twist, k)]
        if diff:
            errors.append(f"[dv.twist] {diff} differ from the source")
    return errors


def _from_run(run_root, cfg, source):
    path = os.path.join(run_root, "results_run_driver.json")
    if not os.path.isfile(path):
        raise ConfigError(
            f"[dv] start={source!r}: the run has no "
            f"results_run_driver.json; name an evaluation folder "
            f"<run>/evaluations/<name>/ instead"
        )
    with open(path) as stream:
        data = json.load(stream)
    design = (data.get("optimizer") or {}).get("final_design")
    if not isinstance(design, dict):
        raise ConfigError(f"[dv] start={source!r}: {path} has no optimizer.final_design")
    extra = sorted(k for k in design if k not in cfg.geometry_dvs and not _ALPHA_DV.match(k))
    missing = sorted(set(cfg.geometry_dvs) - set(design))
    if extra or missing:
        raise ConfigError(
            f"[dv] start={source!r}: final_design names {sorted(design)}; missing {missing}, unknown {extra}"
        )
    values = {name: design[name] for name in cfg.geometry_dvs}
    alphas = {p.get("id"): p.get("alpha") for p in data.get("points") or []}
    return (path,), values, alphas


def _from_evaluation(folder, cfg, source):
    summary_path = os.path.join(folder, "call_summary.json")
    if not os.path.isfile(summary_path):
        raise ConfigError(f"[dv] start={source!r}: {summary_path} is missing")
    with open(summary_path) as stream:
        summary = json.load(stream)
    if summary.get("status") == "failed":
        raise ConfigError(f"[dv] start={source!r}: the evaluation failed ({summary.get('failure')})")
    files, values = [summary_path], {}
    if "shape" in cfg.geometry_dvs:
        path = os.path.join(folder, "geometry", "design_variables.npy")
        if not os.path.isfile(path):
            raise ConfigError(f"[dv] start={source!r}: {path} is missing")
        try:
            values["shape"] = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"[dv] start={source!r}: {path} is not a numeric .npy: {exc}") from None
        files.append(path)
    if "twist" in cfg.geometry_dvs:
        record = ((summary.get("geometry_constraints") or {}).get("design_variables") or {}).get("twist") or {}
        if "value" not in record:
            raise ConfigError(f"[dv] start={source!r}: {summary_path} records no twist")
        values["twist"] = record["value"]
    alphas = {p.get("id"): p.get("alpha") for p in summary.get("points") or []}
    return tuple(files), values, alphas


def _outside(value, lower, upper):
    """Indices of ``value`` outside ``[lower, upper]`` (scalar or per entry)."""
    lo = np.broadcast_to(np.asarray(lower, dtype=float), value.shape)
    hi = np.broadcast_to(np.asarray(upper, dtype=float), value.shape)
    tol = 1e-12 * np.maximum(1.0, np.abs(hi - lo))
    return np.nonzero((value < lo - tol) | (value > hi + tol))[0].tolist()


def check_shape_start(cfg, value, counts=None):
    """Errors for a start shape vector against this configuration's bounds.

    Without ``counts`` a multi-direction pattern cannot be bounded yet; the
    model repeats the check with the embedded geometry's counts.
    """
    bounds = shape_dv_bounds(cfg.dv.shape, cfg.geometry.parameterization, value.size, counts)
    if bounds is None:
        return []
    out = _outside(value, *bounds)
    return [f"shape DVs {out} lie outside their bounds"] if out else []


def read_start(cfg):
    """The resolved ``[dv] start`` of ``cfg``, or None when unset.

    Raises ``ConfigError`` listing every problem: another parameterization,
    missing or extra DVs, a wrong twist count, a non-finite value, or a value
    outside this configuration's bounds.
    """
    source = cfg.dv.start
    if not source:
        return None
    run_root, folder = _resolve(cfg, source)
    problems = _parameterization_errors(cfg, _source_config(run_root, source))
    if problems:
        raise ConfigError(f"[dv] start={source!r} has another parameterization: " + "; ".join(problems))
    files, raw, source_alphas = (
        _from_run(run_root, cfg, source) if folder is None else _from_evaluation(folder, cfg, source)
    )
    errors, values = [], {}
    for name, value in raw.items():
        array = np.asarray(value, dtype=float).ravel()
        if not np.all(np.isfinite(array)):
            errors.append(f"{name} holds non-finite values")
        values[name] = array
    if "twist" in values:
        twist = cfg.dv.twist
        if values["twist"].size != twist.n_dv:
            errors.append(f"twist has {values['twist'].size} values; this configuration has {twist.n_dv}")
        else:
            out = _outside(values["twist"], twist.lower_deg, twist.upper_deg)
            if out:
                errors.append(f"twist DVs {out} lie outside [{twist.lower_deg}, {twist.upper_deg}] deg")
    if "shape" in values and not errors:
        errors += check_shape_start(cfg, values["shape"])
    alphas, kept, fixed = {}, [], []
    for point in cfg.points:
        if point.alpha != "design":
            fixed.append(point.id)
            continue
        value = source_alphas.get(point.id)
        if value is None:
            kept.append(point.id)
            continue
        value = float(value)
        if not np.isfinite(value):
            errors.append(f"alpha of point {point.id!r} is not finite")
        elif not point.aoa_lower - 1e-12 <= value <= point.aoa_upper + 1e-12:
            errors.append(f"alpha of point {point.id!r} is {value} deg, outside [{point.aoa_lower}, {point.aoa_upper}]")
        alphas[point.id] = (point.id, value)
    if errors:
        raise ConfigError(f"[dv] start={source!r}: " + "; ".join(errors))
    return DesignStart(source=source, files=files, values=values, alphas=alphas, kept=tuple(kept), fixed=tuple(fixed))


def start_record(start):
    """The ``design_start`` block of ``resolved_config.json``."""
    files = []
    for path in start.files:
        with open(path, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files.append({"path": os.path.relpath(path, REPO), "sha256": digest})
    return {
        "source": start.source,
        "files": files,
        "values": {name: value.tolist() for name, value in start.values.items()},
        "alpha": {dst: {"from": src, "deg": value} for dst, (src, value) in start.alphas.items()},
        "alpha_kept": list(start.kept),
        "alpha_fixed": list(start.fixed),
    }


def start_lines(start):
    """Banner lines naming the source and the alpha mapping."""
    sizes = ", ".join(f"{name} {value.size}" for name, value in start.values.items())
    lines = [f"[start] design from {start.source} ({sizes or 'no geometry DVs'})"]
    if start.alphas:
        lines.append(
            "[start] alpha from the source: "
            + ", ".join(f"{dst} {value:.4f} deg" for dst, (_, value) in start.alphas.items())
        )
    if start.kept:
        lines.append(f"[start] alpha kept at aoa_init: {', '.join(start.kept)}")
    return lines


def source_path(cfg, name, ctx):
    """``name`` resolved under the output root; anything else is a ``ConfigError``.

    Sources are run ids and paths inside them, never absolute paths or paths
    that leave the root, so every input still enters through the case.
    """
    root = os.path.realpath(cfg.abs_path(cfg.output.root))
    path = os.path.realpath(os.path.join(root, name))
    if os.path.isabs(name) or not path.startswith(root + os.sep):
        raise ConfigError(f"{ctx}={name!r} must name a path under the output root {root}, such as a run id")
    if not os.path.isdir(path):
        raise ConfigError(f"{ctx}={name!r}: {path} is not a directory")
    return path


#: Leading int32 words of an SU2 binary restart: magic, fields, points.
_BINARY_RESTART = 535532


def restart_points(path):
    """The number of points in an SU2 restart file, binary or ASCII."""
    import struct

    with open(path, "rb") as stream:
        head = stream.read(12)
        if len(head) == 12:
            magic, _, n_points = struct.unpack("<3i", head)
            if magic == _BINARY_RESTART:
                return n_points
        stream.seek(0)
        # ASCII: one header line, then one row per point.
        return sum(1 for line in stream if line.strip()) - 1


def seed_plan(cfg):
    """Every seed file as ``{kind, from, point, source_point, path, name}``.

    Raises ``ConfigError`` listing every problem: a source outside the output
    root, a listed point with no file, a restart whose point count differs
    from this mesh, a flow seed with ``[restart] warm_start.primal = false``
    or an adjoint seed with ``[restart] warm_start.adjoint = false``.
    """
    from ..solver.mesh import read_mesh_header

    errors, plan = [], []
    ids = set(cfg.point_ids)
    n_mesh = read_mesh_header(cfg.mesh_path)["npoin"] if os.path.isfile(cfg.mesh_path) else None
    for index, seed in enumerate(cfg.restart.seed):
        ctx = f"[[restart.seed]] {index} ({seed.kind})"
        if seed.kind == "flow" and not cfg.restart.warm_start.primal:
            errors.append(f"{ctx}: [restart] warm_start.primal = false never reads a flow seed")
        if seed.kind == "adjoint" and not cfg.restart.warm_start.adjoint:
            errors.append(f"{ctx}: [restart] warm_start.adjoint = false never reads an adjoint seed")
        try:
            directory = source_path(cfg, seed.source, f"{ctx} from")
        except ConfigError as exc:
            errors.append(str(exc))
            continue
        if os.sep not in os.path.relpath(directory, os.path.realpath(cfg.abs_path(cfg.output.root))):
            # A run id seeds from the run's final/; a failed run has none.
            if not os.path.isdir(os.path.join(directory, "final")):
                errors.append(
                    f"{ctx}: run {seed.source!r} has no final/; name its solver directory, {seed.source}/su2_workdir"
                )
                continue
            directory = os.path.join(directory, "final")
        pairs = seed.points or tuple((pid, pid) for pid in cfg.point_ids)
        for destination, source in pairs:
            if destination not in ids:
                errors.append(f"{ctx}: point {destination!r} is not a point of this configuration")
                continue
            files = seed_files(directory, cfg, seed.kind, destination, source)
            if not files:
                errors.append(f"{ctx}: no {seed.kind} restart for point {source!r} in {directory}")
            for path, name in files:
                n = restart_points(path)
                if n_mesh is not None and n != n_mesh:
                    errors.append(f"{ctx}: {path} has {n} points; the mesh {cfg.case.mesh} has {n_mesh}")
                plan.append(
                    {
                        "kind": seed.kind,
                        "from": seed.source,
                        "point": destination,
                        "source_point": source,
                        "path": path,
                        "name": name,
                    }
                )
    if errors:
        raise ConfigError("; ".join(errors))
    return plan


def seed_lines(plan):
    """Banner lines: one per seed kind and source, with its point mapping."""
    groups = {}
    for entry in plan:
        pairs = groups.setdefault((entry["kind"], entry["from"]), {})
        pairs[entry["point"]] = entry["source_point"]
    return [
        f"[seed] {kind} from {source}: "
        + ", ".join(dst if dst == src else f"{dst} <- {src}" for dst, src in pairs.items())
        for (kind, source), pairs in groups.items()
    ]


def seed_solutions(cfg, rd, comm=None):
    """Copy the ``[[restart.seed]]`` restarts into ``su2_workdir/``; returns the plan.

    Called after ``clean_solver_files`` has cleared the solver directory, so a
    seeded ``run_driver`` starts warm.
    """
    plan = seed_plan(cfg)

    def copy():
        for entry in plan:
            shutil.copy2(entry["path"], os.path.join(rd.workdir, entry["name"]))

    if comm is None:
        copy()
    else:
        on_root(comm, copy, what="seed solutions", error=ConfigError)
    return plan


# ---- layout of a recorded run: names a start or seed reads ----


#: File of each artifact kind inside an evaluation stage folder
#: (``evaluations/<name>/<stage>[_<point>]/``).
ARTIFACTS = {
    "history": "history.csv",
    "surface": "surface.vtu",
    "volume": "volume.vtu",
    "restart": "restart.dat",
    "config": "config.cfg",
}

FINAL_PRIMAL = {
    "history": "primal_history.csv",
    "surface": "surface.vtu",
    "volume": "volume.vtu",
    "restart": "restart.dat",
    "config": "primal.cfg",
}


def final_artifact(stage, kind):
    """File of an artifact kind in the run-root ``final/<point>/`` folder.

    ``primal`` keeps the stage-folder names except ``primal_history.csv`` and
    ``primal.cfg``; an adjoint stage prefixes them (``adjoint_C_D_history.csv``,
    ``adjoint_C_D.cfg``).
    """
    if kind not in ARTIFACTS:
        raise RunLayoutError(f"unknown artifact kind {kind!r}; known: {sorted(ARTIFACTS)}")
    if stage == "primal":
        return FINAL_PRIMAL[kind]
    return f"{stage}.cfg" if kind == "config" else f"{stage}_{ARTIFACTS[kind]}"


#: SU2 objective -> the suffix SU2 appends to its adjoint restart name
#: (``CConfig::GetObjFunc_Extension``, SU2 v8.5).
RESTART_TAG = {
    "DRAG": "cd",
    "LIFT": "cl",
    "SIDEFORCE": "csf",
    "EFFICIENCY": "eff",
    "MOMENT_X": "cmx",
    "MOMENT_Y": "cmy",
    "MOMENT_Z": "cmz",
    "FORCE_X": "cfx",
    "FORCE_Y": "cfy",
    "FORCE_Z": "cfz",
    "INVERSE_DESIGN_PRESSURE": "invpress",
    "INVERSE_DESIGN_HEATFLUX": "invheat",
    "EQUIVALENT_AREA": "ea",
    "NEARFIELD_PRESSURE": "nfp",
    "THRUST": "ct",
    "TORQUE": "cq",
    "TOTAL_HEATFLUX": "totheat",
    "MAXIMUM_HEATFLUX": "maxheat",
    "AVG_TEMPERATURE": "avtp",
    "FIGURE_OF_MERIT": "merit",
    "BUFFET": "buffet",
}


def tag_objective(registry=None):
    """SU2 restart tag -> functional (``cd`` -> ``DRAG``), with the run's extension tags."""
    return {tag: objective for objective, tag in restart_tag(registry).items()}


def restart_tag(registry=None):
    return {**RESTART_TAG, **registry.restart_tags} if registry is not None else RESTART_TAG


def output_root(cfg):
    return cfg.abs_path(cfg.output.root)


def history_path(cfg):
    """The ``.hst`` file the run writes, or ``None`` while its run id is ``auto``."""
    run_id = cfg.output.run_id
    if run_id == "auto":
        return None
    return os.path.join(output_root(cfg), run_id, "opt_hst", os.path.basename(cfg.optimizer.resolved_hist_file()))


def seed_files(directory, cfg, kind, destination, source):
    """``[(path, su2_workdir name)]`` of one seed ``kind`` for one point pair.

    ``directory`` is a run's ``final/`` or a solver directory; ``source`` is
    the point id there and ``destination`` the point id here. A flow seed is
    the primal restart, renamed ``solution_flow_<destination>.dat``; an
    adjoint seed is every adjoint restart, renamed
    ``restart_adj_<destination>_<tag>.dat`` with the tag of its functional.
    """
    folder = os.path.join(directory, source)
    if os.path.isdir(folder):
        if kind == "flow":
            restart = os.path.join(folder, final_artifact("primal", "restart"))
            return [(restart, f"solution_flow_{destination}.dat")] if os.path.isfile(restart) else []
        files = []
        for adjoint_cfg in sorted(glob.glob(os.path.join(folder, "adjoint_*.cfg"))):
            stem = os.path.splitext(adjoint_cfg)[0]
            objective = cfg_value(adjoint_cfg, "OBJECTIVE_FUNCTION")
            restart_name = cfg_value(adjoint_cfg, "RESTART_ADJ_FILENAME") or ""
            for suffix, response in cfg.registry.stem_suffixes.items():
                if restart_name.endswith(suffix):
                    objective = cfg.registry.response(response).functional_id
            restart = f"{stem}_restart.dat"
            if objective and os.path.isfile(restart):
                tag = restart_tag(cfg.registry).get(objective.upper(), objective.lower())
                files.append((restart, f"restart_adj_{destination}_{tag}.dat"))
        return files
    # A solver directory keeps SU2's point-suffixed names.
    if kind == "flow":
        for name in (f"{cfg.output.su2.restart_basename}_{source}.dat", f"solution_flow_{source}.dat"):
            path = os.path.join(directory, name)
            if os.path.isfile(path):
                return [(path, f"solution_flow_{destination}.dat")]
        return []
    prefix = os.path.join(directory, f"restart_adj_{source}_")
    return [
        (path, f"restart_adj_{destination}_{path[len(prefix) : -len('.dat')]}.dat")
        for path in sorted(glob.glob(f"{prefix}*.dat"))
        if path[len(prefix) : -len(".dat")] in tag_objective(cfg.registry)
    ]
