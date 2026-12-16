"""Per-run output directories. Rank 0 creates them; all ranks synchronize."""

import ast
import glob
import gzip
import hashlib
import json
import os
import shutil
import socket
import sys
import time
import tomllib
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from ...base.errors import ConfigError, RunLayoutError
from ...base.mpi import on_root
from ...base.repository import REPO, git_head
from ...config.design_start import (
    ARTIFACTS,
    final_artifact,
    output_root,
    read_start,
    seed_plan,
    start_record,
    tag_objective,
)
from ...config.flow_settings import resolved_points_dict
from ...geometry.ffd_lattice import write_plot3d
from ...solver.cfg_file import derive_cfg
from ...solver.response_catalog import adjoint_overrides
from .solve_progress import adjoint_label

__all__ = [
    "RunDir",
    "make_run_dir",
    "finish",
    "resolve_run_id",
    "resolved_config",
    "Run",
    "find_run",
    "read_status",
    "mark_stopped",
    "keep_final",
    "clear_stale_solutions",
]


@dataclass(frozen=True)
class RunDir:
    """Absolute paths for one run; ``root`` owns the layout contract."""

    run_id: str
    root: str
    #: Id of this start of the run, the same on every rank; records of an
    #: earlier attempt in a resumed directory carry another id.
    attempt: str = ""

    @property
    def workdir(self):
        return os.path.join(self.root, "su2_workdir")

    @property
    def su2_cfg(self):
        return self.workdir

    @property
    def mesh(self):
        return os.path.join(self.workdir, "mesh")

    @property
    def ffd(self):
        """The selected inline FFD box, written as Plot3D for pyGeo (``[geometry.ffd_box]``)."""
        return os.path.join(self.root, "ffd")

    @property
    def opt(self):
        return os.path.join(self.root, "opt_hst")

    @property
    def evaluations(self):
        return os.path.join(self.root, "evaluations")

    @property
    def final(self):
        """Each point's last solver artifacts, kept when ``su2_workdir/`` goes."""
        return os.path.join(self.root, "final")

    @property
    def polar(self):
        """The ``polar`` task's per-point, per-angle solver artifacts."""
        return os.path.join(self.root, "polar")

    @property
    def logs(self):
        """Solver output, progress lines and per-solve histories."""
        return os.path.join(self.root, "logs")

    @property
    def run_toml(self):
        return os.path.join(self.root, "run.toml")

    def enter(self):
        os.chdir(self.workdir)
        return self.workdir


def resolve_run_id(cfg, now=None):
    run_id = cfg.output.run_id
    if run_id != "auto":
        return run_id
    now = now or datetime.now(timezone.utc)
    return f"{now.strftime('%Y%m%dT%H%M')}_{cfg.name}"


def resolved_config(cfg):
    """What the run was set up to solve: each resolved point once, then the formulation.

    ``resolved_config.json``. The formulation's per-point
    weight records repeat the resolved points, so only their index is kept.
    A run with ``[dv] start`` or ``[[restart.seed]]`` also records the design
    source and every seed file with its SHA-256; ``[restart] hot_start``
    records its file the same way.
    """
    formulation = dict(cfg.objective_formulation)
    index = {entry["id"]: entry["index"] for entry in formulation.pop("points")}
    points = [{**point, "index": index.get(point["id"])} for point in resolved_points_dict(cfg.resolved_points)]
    extensions = {"modules": list(cfg.extensions.modules), "paths": list(cfg.extensions.paths)}
    extensions.update({name: asdict(value) for name, value in cfg.extensions.settings.items()})
    out = {"schema_version": 1, "points": points, "formulation": formulation, "extensions": extensions}
    start = read_start(cfg)
    if start is not None:
        out["design_start"] = start_record(start)
    if cfg.restart.hot_start:
        with open(cfg.hot_start_path, "rb") as stream:
            hot_start_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        out["hot_start"] = {
            "path": os.path.relpath(cfg.hot_start_path, REPO),
            "sha256": hot_start_hash,
        }
    if cfg.restart.seed:
        seeds = []
        for entry in seed_plan(cfg):
            with open(entry["path"], "rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            seeds.append({**entry, "path": os.path.relpath(entry["path"], REPO), "sha256": digest})
        out["seeds"] = seeds
    return out


def make_run_dir(cfg, comm=None, argv=None, now=None):
    """Create or resume a run tree without entering its solver directory."""
    rank0 = comm is None or comm.rank == 0
    run_id = resolve_run_id(cfg, now) if rank0 else None
    attempt = datetime.now(timezone.utc).isoformat() if rank0 else None
    if comm is not None:
        run_id, attempt = comm.bcast((run_id, attempt), root=0)
    rd = RunDir(run_id=run_id, root=os.path.join(output_root(cfg), run_id), attempt=attempt)

    def create():
        _prepare_tree(cfg, rd)
        _write_ffd_box(cfg, rd)
        _write_run_toml(cfg, rd, comm, argv)
        with open(os.path.join(rd.root, "resolved_config.json"), "w") as stream:
            json.dump(resolved_config(cfg), stream, indent=2)
            stream.write("\n")
        _set_status(rd, "RUNNING")

    if comm is not None:
        on_root(comm, create, what="create run directory", error=ConfigError)
    elif rank0:
        create()
    return rd


def _prepare_tree(cfg, rd):
    mode = cfg.output.on_exists
    if os.path.isdir(rd.root):
        if mode == "fail":
            raise ConfigError(f"run directory already exists: {rd.root}")
        if mode == "overwrite":
            shutil.rmtree(rd.root)
    driver = cfg.execution.task == "run_driver"
    for subdir in SUBDIRS + (DRIVER_SUBDIRS if driver else ()):
        os.makedirs(os.path.join(rd.root, subdir), exist_ok=True)


def _write_ffd_box(cfg, rd):
    """Write the selected ``[geometry.ffd_box]`` as ``ffd/<name>.xyz``; the pyGeo component reads it."""
    if cfg.geometry.parameterization == "ffd" and cfg.geometry.ffd in cfg.geometry.ffd_box:
        write_plot3d(cfg.ffd_lattice, os.path.join(rd.ffd, f"{cfg.geometry.ffd}.xyz"))


def _set_status(rd, status):
    with open(os.path.join(rd.root, "STATUS"), "w") as stream:
        stream.write(f"{status}\n")


def mark_stopped(rd, reason):
    """Write ``STOPPED:<reason>`` into the run's STATUS (a stop signal reached rank 0)."""
    _set_status(rd, f"STOPPED:{reason}")


def _provenance(cfg, rd, comm, argv):
    from ...base.repository import REPO

    sha, dirty = git_head(REPO)
    return {
        "run_id": rd.run_id,
        "config_source": cfg.source,
        "overrides": list(cfg.overrides),
        "git_sha": sha,
        "git_dirty": dirty,
        "np": 1 if comm is None else comm.size,
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "su2_run": os.environ.get("SU2_RUN", ""),
        "argv": list(argv if argv is not None else sys.argv),
        "start_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "start_monotonic": time.monotonic(),
    }


def _header(provenance):
    return "".join(f"# provenance: {key}={value!r}\n" for key, value in provenance.items())


def _source_path(cfg):
    from ...base.repository import REPO

    if not cfg.source:
        return None
    return cfg.source if os.path.isabs(cfg.source) else os.path.join(REPO, cfg.source)


def _override(text):
    """``'a.b=1.5'`` (a ``cfg.overrides`` entry, ``key=repr(value)``) -> ``('a.b', 1.5)``."""
    key, _, value = text.partition("=")
    return key, ast.literal_eval(value)


def effective_toml(cfg):
    """The TOML the run solved: includes merged, ``--set`` overrides applied.

    Returns None when the text does not read back through ``tomllib`` as the
    same tables (a value TOML cannot hold, such as a mixed list).
    """
    from ...config.cfg_importer import to_toml
    from ...config.toml_processor import resolve_dict

    path = _source_path(cfg)
    if path is None or not os.path.isfile(path):
        return None
    try:
        data = resolve_dict(path, dict(_override(item) for item in cfg.overrides))
        text = to_toml(data)
        if tomllib.loads(text) != data:
            return None
    except ValueError, SyntaxError, tomllib.TOMLDecodeError, ConfigError:
        return None
    return text


def _write_run_toml(cfg, rd, comm, argv):
    """The merged effective TOML under a comment-only provenance header.

    When the merged tables do not round-trip, the source file is written
    instead, with a warning.
    """
    body = effective_toml(cfg)
    note = f"# The effective TOML of {cfg.source}: includes merged, overrides applied.\n"
    if body is None:
        warnings.warn(
            f"run.toml: the merged config of {cfg.source} does not read back "
            f"as the same tables; the source file is written instead",
            stacklevel=2,
        )
        path = _source_path(cfg)
        body = ""
        if path is not None and os.path.isfile(path):
            with open(path) as stream:
                body = stream.read()
        note = f"# The source file {cfg.source}, not merged.\n"
    with open(rd.run_toml, "w") as stream:
        stream.write(_header(_provenance(cfg, rd, comm, argv)))
        stream.write(note)
        stream.write(body)


def _read_run_toml(rd):
    provenance, body = {}, []
    with open(rd.run_toml) as stream:
        for line in stream:
            if line.startswith("# provenance: ") and "=" in line:
                key, value = line[len("# provenance: ") :].split("=", 1)
                provenance[key] = ast.literal_eval(value)
            else:
                body.append(line)
    return provenance, body


def _rewrite_run_toml(rd, provenance, body):
    with open(rd.run_toml, "w") as stream:
        stream.write(_header(provenance))
        stream.writelines(body)


def _compress_logs(rd):
    """Gzip ``logs/solver.log``, each ``logs/solves/*.csv`` and each
    ``logs/points/*.solver.log``, one file each; ``logs/points/*.jsonl`` stays plain.

    Appends a gzip member when the ``.gz`` exists (a resumed run), so the
    earlier attempt's output is kept; ``zcat`` reads both members in order.
    """
    paths = [os.path.join(rd.logs, "solver.log")]
    paths += sorted(glob.glob(os.path.join(rd.logs, "solves", "*.csv")))
    paths += sorted(glob.glob(os.path.join(rd.logs, "points", "*.solver.log")))
    for path in paths:
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as source, gzip.open(f"{path}.gz", "ab") as target:
            shutil.copyfileobj(source, target)
        os.remove(path)


def finish(rd, status="DONE", reason="", comm=None, remove_workdir=False):
    """Record the end state, gzip the logs; ``remove_workdir`` once ``final/`` is kept.

    Rank 0 only. ``su2_workdir/`` is removed only on ``DONE``; a failed run
    keeps it.
    """
    if comm is not None and comm.rank != 0:
        return
    _set_status(rd, f"{status}:{reason}" if reason else status)
    _compress_logs(rd)
    if remove_workdir and status == "DONE" and os.path.isdir(rd.workdir):
        shutil.rmtree(rd.workdir)
    if not os.path.isfile(rd.run_toml):
        return
    old, body = _read_run_toml(rd)
    old["end_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    old["wall_seconds"] = round(time.monotonic() - old.pop("start_monotonic"), 1)
    old["status"] = status
    _rewrite_run_toml(rd, old, body)


#: Created for every task; ``run_driver`` also gets ``DRIVER_SUBDIRS``.
SUBDIRS = ("su2_workdir", "logs")
DRIVER_SUBDIRS = ("opt_hst", "evaluations")


def stage_dir(folder, stage, point=None):
    """Return a stage directory (``primal``, ``adjoint_C_D``) inside an evaluation folder."""
    suffix = f"_{point}" if point is not None else ""
    return os.path.join(folder, f"{stage}{suffix}")


def keep_volume(snapshots):
    """Return whether snapshot settings retain volume fields."""
    return snapshots.mode == "volume" or snapshots.keep_volume in ("all", "baseline_latest")


def find_run(root, run_id=None):
    """Resolve an explicit run directory, or the newest run below ``root``."""
    if run_id is not None:
        path = os.path.join(root, run_id)
        if os.path.isdir(path):
            return path
        raise RunLayoutError(f"Run directory not found: {path}")
    runs = [os.path.join(root, name) for name in os.listdir(root) if os.path.isdir(os.path.join(root, name))]
    if not runs:
        raise RunLayoutError(f"No run directories found in {root}")
    return max(runs, key=os.path.getmtime)


def read_status(path):
    """Read a run STATUS file, returning ``None`` when it is absent."""
    status = os.path.join(path, "STATUS")
    if not os.path.isfile(status):
        return None
    with open(status) as stream:
        return stream.read().strip()


class Run:
    """Wraps ``cases/<case>/output/<run_id>/`` or an archived run.

    Two layouts: ``evaluations`` (``run_driver``: ``evaluations/<name>/<stage>/``)
    and ``final`` (other tasks: only ``final/<point>/``, file names from
    :func:`final_artifact`). Evaluation names: ``baseline``, ``final``,
    ``call_NNNN`` (under ``evaluations/calls/``), ``iter_NNN`` (under
    ``evaluations/iterations/``), and ``latest`` (``final``, else the last major
    iteration, else ``baseline``); a ``final`` layout knows ``final`` and
    ``latest`` only. A run with several points needs ``point``.
    """

    def __init__(self, path):
        self.path = os.path.abspath(path)
        if not os.path.isdir(self.path):
            raise RunLayoutError(f"Run directory not found: {self.path}")
        if os.path.isdir(os.path.join(self.path, "evaluations")):
            self.layout = "evaluations"
        elif os.path.isdir(os.path.join(self.path, "final")):
            self.layout = "final"
        else:
            raise RunLayoutError(f"{self.path} has neither evaluations/ nor final/")

    def _final_points(self):
        root = os.path.join(self.path, "final")
        return sorted(n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n)))

    def _final_point(self, point):
        names = self._final_points()
        if point is None:
            if len(names) != 1:
                raise RunLayoutError(f"{self.path} has points {names}: name one with --point")
            return names[0]
        if point not in names:
            raise RunLayoutError(f"point {point!r} not in {self.path}/final: {names}")
        return point

    def _listing(self, sub, prefix):
        root = os.path.join(self.path, "evaluations", sub)
        if not os.path.isdir(root):
            return []
        return sorted(
            name for name in os.listdir(root) if name.startswith(prefix) and os.path.isdir(os.path.join(root, name))
        )

    def evaluations(self):
        """Every evaluation folder once: baseline, each call, final.

        Iteration folders repeat their call folders and are listed by
        ``iterations()``.
        """
        root = os.path.join(self.path, "evaluations")
        names = [name for name in ("baseline",) if os.path.isdir(os.path.join(root, name))]
        names += self._listing("calls", "call_")
        if os.path.isdir(os.path.join(root, "final")):
            names.append("final")
        return names

    def iterations(self):
        """The major-iteration folders, ``iter_000`` first."""
        return self._listing("iterations", "iter_")

    def optimization_summary(self):
        """The run-root ``optimization_summary.json`` (``run_driver`` runs)."""
        path = os.path.join(self.path, "optimization_summary.json")
        if not os.path.isfile(path):
            raise RunLayoutError(f"No optimization_summary.json in run {self.path}")
        with open(path) as stream:
            return json.load(stream)

    def summary(self, snapshot=None):
        """Load an evaluation's ``call_summary.json``."""
        path = os.path.join(self._resolve_snap_dir(snapshot or "latest"), "call_summary.json")
        if not os.path.isfile(path):
            raise RunLayoutError(f"No call_summary.json found in run {self.path} (snapshot={snapshot!r})")
        with open(path) as stream:
            return json.load(stream)

    def points(self):
        """Return the list of operating-point ids."""
        if self.layout == "final":
            return self._final_points()
        try:
            return [point["id"] for point in self.summary().get("points", [])]
        except RunLayoutError:
            return []

    def config(self):
        """Return the run's ``run.toml`` text, or None."""
        root_toml = os.path.join(self.path, "run.toml")
        if not os.path.isfile(root_toml):
            return None
        with open(root_toml) as f:
            return f.read()

    def status(self):
        """Return the run's STATUS string, or None."""
        return read_status(self.path)

    # ---- path resolvers ----

    def _stage(self, snapshot, stage, point=None):
        """``<folder>/<stage>[_<point>]``; the point suffix only when multipoint."""
        folder = self._resolve_snap_dir(snapshot)
        if point is not None:
            pointed = stage_dir(folder, stage, point)
            if os.path.isdir(pointed):
                return pointed
        plain = stage_dir(folder, stage)
        if os.path.isdir(plain):
            return plain
        candidates = sorted(glob.glob(stage_dir(folder, stage) + "_*"))
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            names = [os.path.basename(c)[len(stage) + 1 :] for c in candidates]
            raise RunLayoutError(f"{folder} has {stage} stages for points {names}: name one with --point")
        raise RunLayoutError(f"No {stage} stage in {folder}")

    def _file(self, snapshot, stage, name, point=None):
        if self.layout == "final":
            if snapshot not in ("final", "latest"):
                raise RunLayoutError(f"{self.path} keeps only final/; snapshot {snapshot!r} does not exist")
            kind = {v: k for k, v in ARTIFACTS.items()}.get(name)
            if kind is None or stage == "geometry":
                raise RunLayoutError(f"{name} ({stage}) is not kept in final/<point>/")
            path = os.path.join(self.path, "final", self._final_point(point), final_artifact(stage, kind))
            if not os.path.isfile(path):
                raise RunLayoutError(f"No {os.path.basename(path)} in {os.path.dirname(path)}")
            return path
        path = os.path.join(self._stage(snapshot, stage, point), name)
        if not os.path.isfile(path):
            raise RunLayoutError(
                f'No {name} in {os.path.dirname(path)}. Volume fields are pruned under keep_volume = "baseline_latest".'
            )
        return path

    def artifact_path(self, snapshot, stage, kind, point=None):
        """Any stage's artifact (``kind`` a key of :data:`ARTIFACTS`) in either layout."""
        return self._file(snapshot, stage, ARTIFACTS[kind], point)

    def surface_path(self, snapshot, point=None):
        """The primal surface VTU. No default filename."""
        return self._file(snapshot, "primal", ARTIFACTS["surface"], point)

    def volume_path(self, snapshot, point=None):
        """The primal volume VTU. No default filename."""
        return self._file(snapshot, "primal", ARTIFACTS["volume"], point)

    def history_path(self, snapshot, point=None, stage="primal", objective=None):
        """A stage's SU2 history CSV; ``stage='adjoint'`` needs ``objective``."""
        if stage == "adjoint":
            stage = adjoint_stage_name(objective)
        return self._file(snapshot, stage, ARTIFACTS["history"], point)

    def mesh_vtu_path(self, snapshot):
        """The evaluation's volume mesh VTU in ``geometry/``."""
        return self._file(snapshot, "geometry", "mesh.vtu")

    def gradient_path(self, snapshot, point=None, objective=None):
        """The surface sensitivity CSV of a functional's adjoint."""
        return self._file(snapshot, adjoint_stage_name(objective), "sensitivity.csv", point)

    def design_variables_path(self, snapshot):
        """The evaluation's shape DVs, ``geometry/design_variables.npy``."""
        return self._file(snapshot, "geometry", "design_variables.npy")

    def _resolve_snap_dir(self, snapshot):
        """Resolve an evaluation name to its folder."""
        if snapshot == "latest":
            snapshot = self._latest_name()
        root = os.path.join(self.path, "evaluations")
        if snapshot.startswith("call_"):
            folder = os.path.join(root, "calls", snapshot)
            if not os.path.isdir(folder):
                folder = self._mapped_call(snapshot) or folder
        elif snapshot.startswith("iter_"):
            folder = os.path.join(root, "iterations", snapshot)
        else:
            folder = os.path.join(root, snapshot)
        if os.path.isdir(folder):
            return folder
        raise RunLayoutError(f"Evaluation not found: {snapshot!r} in run {self.path}")

    def _mapped_call(self, snapshot):
        """A call with no ``calls/`` folder of its own (call 0 is ``baseline/``)."""
        try:
            calls = self.optimization_summary()["calls"]
        except RunLayoutError, KeyError:
            return None
        number = int(snapshot.split("_")[1])
        for entry in calls:
            if entry["call"] == number and entry.get("folder"):
                return os.path.join(self.path, entry["folder"])
        return None

    def _latest_name(self):
        if os.path.isdir(os.path.join(self.path, "evaluations", "final")):
            return "final"
        iterations = self.iterations()
        return iterations[-1] if iterations else "baseline"


def adjoint_stage_name(objective):
    """``DRAG``/``drag``/``C_D`` -> ``adjoint_C_D``; a moment -> ``adjoint_C_M``."""
    if objective is None:
        raise RunLayoutError("An adjoint stage needs its functional")
    return f"adjoint_{adjoint_label(objective)}"


# ── Final solver artifacts ──
# ``<run>/final/``: each point's last solver artifacts with plain names.
#
# On ``DONE`` rank 0 copies what ``su2_workdir/`` holds for every point into
# ``final/<point>/`` and moves ``run_driver``'s surface and DV arrays into
# ``final/``; ``rundir.finish`` then removes ``su2_workdir/``. A failed run keeps
# ``su2_workdir/`` and gets no ``final/``.
#
# SU2 overwrites one adjoint history, surface and volume file per point, so
# those belong to the functional solved last (the newest adjoint restart);
# every functional keeps its restart and its cfg.


#: ``run_driver``'s arrays in ``su2_workdir/``, moved to ``final/``.
DRIVER_ARRAYS = ("baseline_surface.npy", "optimized_*.npy")


def _copy(source, target):
    if source is None or not os.path.isfile(source):
        return False
    shutil.copy2(source, target)
    return True


def _source(work, stem, point, extension):
    """The point-suffixed SU2 file, else its bare form (a single-point cfg)."""
    for name in (f"{stem}_{point.id}{extension}", f"{stem}{extension}"):
        path = os.path.join(work, name)
        if os.path.isfile(path):
            return path
    return None


def _cfg_path(cfg_dir, cfg, point, is_adjoint):
    """The generated cfg of ``point``, or None when its name cannot be formed."""
    from ...solver.cfg_file import cfg_name

    try:
        return os.path.join(cfg_dir, cfg_name(cfg, point, is_adjoint))
    except AttributeError, TypeError:
        return None


def _primal(work, cfg_dir, cfg, point, target):
    _copy(_cfg_path(cfg_dir, cfg, point, False), os.path.join(target, final_artifact("primal", "config")))
    su2 = cfg.output.su2
    for stem, kind in (
        ("history", "history"),
        (su2.restart_basename, "restart"),
        (su2.volume_basename, "volume"),
        (su2.surface_basename, "surface"),
    ):
        name = final_artifact("primal", kind)
        extension = os.path.splitext(name)[1]
        _copy(_source(work, stem, point, extension), os.path.join(target, name))


def _adjoints(work, cfg_dir, cfg, point, target):
    """Per functional: the cfg and the restart; the last one also its history and fields."""
    adjoint_cfg = _cfg_path(cfg_dir, cfg, point, True)
    prefix = os.path.join(work, f"restart_adj_{point.id}_")
    restarts = sorted(glob.glob(f"{prefix}*.dat"), key=os.path.getmtime)
    # Only SU2's own suffixes: another point whose ID starts with this one's
    # (``a`` and ``a_b``) also matches the glob.
    tag_by_restart = tag_objective(cfg.registry)
    restarts = [path for path in restarts if path[len(prefix) : -len(".dat")] in tag_by_restart]
    for index, restart in enumerate(restarts):
        tag = restart[len(prefix) : -len(".dat")]
        objective = tag_by_restart[tag]
        stem = f"adjoint_{adjoint_label(objective)}"
        if adjoint_cfg is not None and os.path.isfile(adjoint_cfg):
            derive_cfg(
                adjoint_cfg,
                os.path.join(target, final_artifact(stem, "config")),
                adjoint_overrides(objective, adjoint_cfg, cfg.registry),
            )
        _copy(restart, os.path.join(target, final_artifact(stem, "restart")))
        if index == len(restarts) - 1:
            for source, kind in (
                (f"history_adj_{point.id}.csv", "history"),
                (f"surface_adjoint_{point.id}.vtu", "surface"),
                (f"adjoint_{point.id}.vtu", "volume"),
            ):
                _copy(os.path.join(work, source), os.path.join(target, final_artifact(stem, kind)))
            if cfg.registry.by_functional(objective) is not None:
                _copy(os.path.join(work, f"adjoint_nodes_{point.id}.csv"), os.path.join(target, f"{stem}_nodes.csv"))


def _write(cfg, rd):
    work = rd.workdir
    for point in cfg.points:
        target = os.path.join(rd.final, point.id)
        os.makedirs(target, exist_ok=True)
        _primal(work, rd.su2_cfg, cfg, point, target)
        _adjoints(work, rd.su2_cfg, cfg, point, target)
        if not os.listdir(target):
            os.rmdir(target)
    for pattern in DRIVER_ARRAYS:
        for path in sorted(glob.glob(os.path.join(work, pattern))):
            os.makedirs(rd.final, exist_ok=True)
            shutil.move(path, os.path.join(rd.final, os.path.basename(path)))
    return True


def keep_final(cfg, rd, comm=None):
    """Write ``final/`` on rank 0; collective when ``comm`` spans several ranks."""
    if comm is None or getattr(comm, "size", 1) == 1:
        return _write(cfg, rd)
    return on_root(comm, _write, cfg, rd, what="keep final artifacts")


def clear_stale_solutions(cfg, comm):
    """Drop per-point solution/restart files from an earlier run."""

    def _do_clear():
        for p in cfg.points:
            for pattern in (
                f"solution_flow_{p.id}.dat",
                f"{cfg.output.su2.restart_basename}_{p.id}.dat",
                f"solution_adj_{p.id}_*.dat",
                f"restart_adj_{p.id}_*.dat",
            ):
                for f in glob.glob(pattern):
                    os.remove(f)

    if comm is not None:
        on_root(comm, _do_clear, what="clear stale solutions")
    elif comm is None:
        _do_clear()
