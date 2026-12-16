"""Time-domain (URANS) primal solves: the cfg, the restart levels, the deformed-mesh solve and the run.

Primal only, and no OpenMDAO: the ``polar`` task calls these functions after a
steady sweep, one angle at a time, on a point whose steady solve did not
converge. The frozen ``SU2AeroComp`` stays the steady component; it never sees
a time-domain cfg (its acceptance compares the final residual with
``CONV_RESIDUAL_MINVAL``, which does not describe a time average).

A run reads ``TAVG_LIFT``, ``TAVG_DRAG`` and the moment's time average from the
driver after ``StartSolver()``, and the ``C_L`` range over the averaging window
from the history file, with the cycles of ``C_L`` and the inner-loop misses over it.
"""

import math
import os
import re
import shutil
from contextlib import contextmanager
from dataclasses import dataclass

from su2live.history import read_history_rows

from .cfg_file import parse_cfg, parse_cfg_content, substitute, write_cfg
from .mesh import build_design_mesh, scan_mesh
from .option_registry import fmt_passthrough

__all__ = [
    "UnsteadyResult",
    "write_urans_cfg",
    "seed_time_levels",
    "RESTART_SUFFIX",
    "write_deformed_mesh",
    "run_urans",
    "window_cl_range",
    "window_cycles",
    "window_inner_miss",
    "HISTORY_GROUPS",
]

#: History groups a URANS cfg requests besides the coefficients: the iteration counters,
#: the residuals and the time averages (``TAVG_*`` fields). ``AERO_COEFF`` (the ``CL``
#: column) is added only when the steady cfg lists no ``LIFT``/``DRAG`` field.
HISTORY_GROUPS = ("ITER", "RMS_RES", "TAVG_AERO_COEFF")

#: Individual coefficient fields whose presence makes ``AERO_COEFF`` a duplicate.
_AERO_FIELDS = ("LIFT", "DRAG")

#: Output stems the URANS cfg names relative to the working directory.
_STEM_KEYS = ("SOLUTION_FILENAME", "RESTART_FILENAME", "CONV_FILENAME", "SURFACE_FILENAME", "VOLUME_FILENAME")

#: SU2 copies a restart path into ``char fname[100]`` (``CSolver::Read_SU2_Restart_Binary``,
#: ``CSolver.cpp:2973-2974``), so a name of this length or more overruns the buffer.
SU2_RESTART_NAME_LIMIT = 100

#: Extension of the restart files a URANS run reads. SU2 picks the read format from
#: ``READ_BINARY_RESTART`` (default YES; ``CTurbSolver.cpp:114-120``,
#: ``CFVMFlowSolverBase.inl:889-896``), and the seeded steady restart is binary.
RESTART_SUFFIX = ".dat"

#: The first time level SU2 opens: ``<SOLUTION_FILENAME>_00000<suffix>``.
_LEVEL_TAG = "_00000"


# ------------------------------------------------------------------- cfg


def _with_history_groups(value):
    """``HISTORY_OUTPUT`` text with every group of ``HISTORY_GROUPS`` present."""
    tokens = [t.strip() for t in (value or "").strip("() ").split(",") if t.strip()]
    groups = HISTORY_GROUPS
    if not any(field in tokens for field in _AERO_FIELDS):
        groups = ("ITER", "RMS_RES", "AERO_COEFF", "TAVG_AERO_COEFF")
    tokens += [group for group in groups if group not in tokens]
    return ", ".join(tokens)


def write_urans_cfg(steady_cfg_path, out_path, keys, alpha, mesh_path, workdir):
    """Write the time-domain cfg of one angle, derived from a steady point primal cfg.

    ``ITER`` is dropped (SU2 rejects it in a time-domain run); ``TIME_DOMAIN``,
    ``RESTART_SOL``, ``DEFORM_MESH``, ``AOA``, ``MESH_FILENAME`` and
    ``WINDOW_CAUCHY_CRIT= NO`` are set (a URANS run is a fixed length that ends on ``TIME_ITER``);
    ``keys`` (the ``[polar.urans]`` table) is applied on top; ``MAX_TIME`` is set
    to twice ``TIME_ITER * TIME_STEP`` so SU2's 1 s default never ends the run;
    the solution, restart, history, surface and volume stems are bare file names
    that SU2 resolves in its working directory, ``workdir``; and ``HISTORY_OUTPUT``
    carries ``HISTORY_GROUPS``. ``MESH_FILENAME`` stays as given (an absolute
    path). Raises ``ValueError`` when a restart file name reaches SU2's 100-character
    buffer. Returns ``out_path``.
    """
    with open(steady_cfg_path) as stream:
        text = stream.read()
    text = re.sub(r"^ITER\s*=[^\n]*\n?", "", text, flags=re.MULTILINE)
    fixed = {
        "TIME_DOMAIN": "YES",
        "RESTART_SOL": "YES",
        "DEFORM_MESH": "NO",
        "AOA": repr(float(alpha)),
        "MESH_FILENAME": mesh_path,
        "WINDOW_CAUCHY_CRIT": "NO",
    }
    stems = {key: os.path.basename(value) for key, value in parse_cfg_content(text).items() if key in _STEM_KEYS}
    text = substitute(text, {**fixed, **stems})
    text = substitute(text, {key: fmt_passthrough(value) for key, value in keys.items()})
    values = parse_cfg_content(text)
    span = float(values["TIME_ITER"]) * float(values["TIME_STEP"])
    text = substitute(
        text, {"MAX_TIME": repr(2.0 * span), "HISTORY_OUTPUT": _with_history_groups(values.get("HISTORY_OUTPUT"))}
    )
    _check_restart_names(parse_cfg_content(text), workdir)
    note = f"% Time-domain (URANS) cfg derived from {os.path.basename(steady_cfg_path)} at AOA= {float(alpha):g}\n"
    return write_cfg(out_path, note + text)


def _check_restart_names(values, workdir):
    """Raise when a restart file name SU2 opens is too long for its ``fname`` buffer."""
    suffix = RESTART_SUFFIX
    for key in ("SOLUTION_FILENAME", "RESTART_FILENAME"):
        stem = values.get(key)
        if stem is None:
            continue
        name = f"{stem}{_LEVEL_TAG}{suffix}"
        if len(name) >= SU2_RESTART_NAME_LIMIT:
            raise ValueError(
                f"{key} {stem!r} gives the restart file name {name!r} of {len(name)} "
                f"characters; SU2 copies it into a {SU2_RESTART_NAME_LIMIT}-character "
                f"buffer (char fname[100] in CSolver::Read_SU2_Restart_Binary) and "
                f"aborts with signal 6 at {SU2_RESTART_NAME_LIMIT} or more. Keep the "
                f"stem short and relative to the working directory {workdir!r}."
            )


def seed_time_levels(steady_restart, workdir, solution_stem, levels, suffix=RESTART_SUFFIX):
    """Copy a steady restart to the ``levels`` time-level files a dual-time restart reads.

    SU2 reads ``<SOLUTION_FILENAME>_00000<suffix>`` ... ``_0000<levels-1><suffix>``
    for ``RESTART_ITER = levels`` (``CDriver.cpp:1109-1132`` loads the iteration
    ``RESTART_ITER - 1 - (second order)``, and a second-order run the one after
    it, ``CFVMFlowSolverBase.inl:1147``). A relative
    ``solution_stem`` is taken inside ``workdir`` (the directory SU2 runs in). Returns the paths written.
    """
    stem = solution_stem if os.path.isabs(solution_stem) else os.path.join(workdir, solution_stem)
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    paths = []
    for level in range(levels):
        path = f"{stem}_{level:05d}{suffix}"
        shutil.copy2(steady_restart, path)
        paths.append(path)
    return paths


# ------------------------------------------------------------------ mesh

#: Name of the deformed mesh inside the working directory.
DESIGN_MESH_NAME = "deformed_mesh.su2"


def write_deformed_mesh(steady_cfg_path, workdir, x_aero, x_ref, gid_order, wall_markers, comm):
    """Write the mesh of a design shape: the case mesh with the wall at ``x_aero``.

    One fresh steady iteration with the displacement ``x_aero - x_ref`` (always
    from the reference surface) applied through ``wall_seam.apply_displacements``,
    writing only the ASCII restart (``OUTPUT_FILES= (RESTART_ASCII)``; SU2's native
    mesh writer needs a ``boundary.dat`` only SU2_DEF writes). Rank 0 then
    copies the case mesh text (``MESH_FILENAME`` of the steady cfg) with the NPOIN
    coordinates replaced by the restart's, checks it (``check_design_mesh``) and
    writes ``<workdir>/deformed_mesh.su2`` atomically. Collective on ``comm``: every
    rank returns the path or raises the same error. The area-sign check covers 2D
    only. ``ValueError`` for a case mesh the text path cannot handle (multizone, no
    NPOIN); ``RuntimeError`` for a failed build or check.
    """
    import pysu2

    from ..base.mpi import on_root, raise_together
    from . import wall_seam

    workdir = os.path.abspath(workdir)
    out_path = os.path.join(workdir, DESIGN_MESH_NAME)
    cfg_path = os.path.join(workdir, "deformed_mesh.cfg")
    restart_stem = "deformed_mesh_restart"

    def prepare():
        os.makedirs(workdir, exist_ok=True)
        for stale in (out_path, out_path + ".tmp", os.path.join(workdir, restart_stem + ".csv")):
            if os.path.exists(stale):
                os.remove(stale)
        with open(steady_cfg_path) as stream:
            text = stream.read()
        case_mesh = parse_cfg_content(text)["MESH_FILENAME"]
        scan_mesh(case_mesh)  # a mesh the text path cannot handle fails before the solve
        text = substitute(
            text,
            {
                "ITER": 1,
                "RESTART_SOL": "NO",
                "OUTPUT_FILES": "( RESTART_ASCII )",
                "VOLUME_FILENAME": "deformed_mesh",
                "SOLUTION_FILENAME": "deformed_mesh_solution",
                "RESTART_FILENAME": restart_stem,
                "CONV_FILENAME": "deformed_mesh_history",
                "SURFACE_FILENAME": "deformed_mesh_surface",
            },
        )
        write_cfg(cfg_path, text)
        return case_mesh

    case_mesh = on_root(comm, prepare, what="prepare the design mesh run", error=ValueError)
    with _working_directory(workdir):
        driver = pysu2.CSinglezoneDriver(cfg_path, 1, comm)
        try:
            failure = None
            try:
                markers = wall_seam.local_markers(driver, wall_markers)
                gid_pos = {gid: i for i, gid in enumerate(gid_order)}
                wall_seam.apply_displacements(driver, markers, x_aero, x_ref, gid_pos, driver.GetNumberDimensions())
            except Exception as exc:  # noqa: BLE001 -- agreed across ranks below
                failure = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
            raise_together(comm, failure)  # no rank enters StartSolver alone
            driver.StartSolver()
        finally:
            driver.Finalize()
    comm.Barrier()

    outcome = None
    if comm.rank == 0:
        try:
            outcome = (
                True,
                build_design_mesh(
                    case_mesh, os.path.join(workdir, restart_stem + ".csv"), out_path, x_aero, gid_order, wall_markers
                ),
            )
        except Exception as exc:  # noqa: BLE001 -- broadcast, then every rank raises
            outcome = (False, f"{type(exc).__name__}: {exc}")
    ok, value = comm.bcast(outcome, root=0)
    if not ok:
        raise RuntimeError(value)
    return value


# --------------------------------------------------------------- history


def window_cl_range(rows, column="CL", first=None, last=None):
    """``max - min`` of ``column`` over a row selection, or None when it is empty.

    ``first``/``last`` select by position (``rows[-last:]``) or ``Time_Iter``
    (``first`` is a minimum ``Time_Iter``); a row with a NaN value is skipped.
    """
    if first is not None:
        rows = [row for row in rows if row.get("Time_Iter", -1) >= first]
    if last is not None:
        rows = rows[-last:]
    values = [row[column] for row in rows if column in row and math.isfinite(row[column])]
    return (max(values) - min(values)) if values else None


def window_cycles(rows, column="CL", first=None):
    """Oscillation cycles of ``column`` over the rows from ``Time_Iter >= first``.

    The number of up-crossings of the window's mean, minus one (the first crossing
    opens a cycle and does not close one), floored at 0. NaN rows are skipped.
    """
    if first is not None:
        rows = [row for row in rows if row.get("Time_Iter", -1) >= first]
    values = [row[column] for row in rows if column in row and math.isfinite(row[column])]
    if len(values) < 2:
        return 0
    mean = sum(values) / len(values)
    ups = sum(1 for a, b in zip(values, values[1:]) if a < mean <= b)
    return max(ups - 1, 0)


def window_inner_miss(rows, floor, first=None):
    """Fraction of the rows from ``Time_Iter >= first`` whose residual exceeds ``floor``.

    The residual is the first ``rms[`` column, the one ``read_history_tail`` reads.
    A row with no finite residual counts as a miss. None when no row qualifies.
    """
    if first is not None:
        rows = [row for row in rows if row.get("Time_Iter", -1) >= first]
    if not rows:
        return None
    column = next((name for name in rows[0] if name.startswith("rms[")), None)
    if column is None:
        return None
    missed = sum(1 for row in rows if not (math.isfinite(row.get(column, math.nan)) and row[column] <= floor))
    return missed / len(rows)


# ------------------------------------------------------------------- run


@dataclass
class UnsteadyResult:
    """What one URANS run measured."""

    tavg_cl: float
    tavg_cd: float
    tavg_cm: float
    #: Time average of the buffet sensor, None when the solver does not expose it.
    tavg_buffet: float | None
    #: ``C_L`` range over the rows from ``WINDOW_START_ITER`` on.
    cl_range: float | None
    #: Rows of the history from ``WINDOW_START_ITER`` on.
    window_steps: int
    #: Oscillation cycles of ``C_L`` in those rows (``window_cycles``).
    window_cycles: int
    #: Fraction of those rows whose inner loop ended above ``inner_floor``; a diagnostic.
    inner_miss: float | None
    #: ``CONV_RESIDUAL_MINVAL`` of the cfg (SU2's per-step inner target), None when the cfg omits it.
    inner_floor: float | None
    #: Last time iteration the run executed.
    time_iter: int
    #: ``TIME_ITER - WINDOW_START_ITER``: the time steps the average may span.
    averaging_length: int
    history: str = ""

    def reached_time_iter(self, time_iter_limit):
        return self.time_iter >= time_iter_limit - 1


@contextmanager
def _working_directory(path):
    previous = os.getcwd()
    os.makedirs(path, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _output(driver, name):
    """``GetOutputValue(name)``, or None when the cfg does not define the field."""
    try:
        return float(driver.GetOutputValue(name))
    except Exception:
        return None


def urans_history_path(cfg_path, workdir):
    """History file a restarted time-domain cfg writes, joined with ``workdir`` when relative.

    ``CConfig::GetHistory_FileName`` (``CConfig.hpp:5806-5832``) trims ``.dat``
    and ``.csv`` from ``CONV_FILENAME``, then, for a time-domain restart, appends
    ``_%05d`` of ``RESTART_ITER`` and the extension (``.csv``, or ``.dat`` for a
    TECPLOT ``TABULAR_FORMAT``).
    """
    cfg = parse_cfg(cfg_path)
    name = cfg["CONV_FILENAME"]
    for extension in (".dat", ".csv"):
        if name.endswith(extension):
            name = name[: -len(extension)]
    tecplot = cfg.get("TABULAR_FORMAT", "CSV").strip().upper() == "TECPLOT"
    name += f"_{int(float(cfg['RESTART_ITER'])):05d}" + (".dat" if tecplot else ".csv")
    return name if os.path.isabs(name) else os.path.join(workdir, name)


def run_urans(cfg_path, comm, workdir, moment_key="MOMENT_Z"):
    """Run the time-domain cfg to its end; return an ``UnsteadyResult``.

    A fresh ``pysu2.CSinglezoneDriver`` on ``comm`` (``StartSolver()`` runs the
    whole time loop). The time averages come from the driver; the ``C_L`` range and
    the inner-loop miss against the cfg's ``CONV_RESIDUAL_MINVAL`` from the
    history file the cfg names. Collective on
    ``comm``; the run executes inside ``workdir``.
    """
    import pysu2

    cfg_path = os.path.abspath(cfg_path)
    cfg = parse_cfg(cfg_path)
    limit = int(float(cfg["TIME_ITER"]))
    start = int(float(cfg["WINDOW_START_ITER"]))
    inner_floor = float(cfg["CONV_RESIDUAL_MINVAL"]) if "CONV_RESIDUAL_MINVAL" in cfg else None
    history = urans_history_path(cfg_path, workdir)

    with _working_directory(workdir):
        driver = pysu2.CSinglezoneDriver(cfg_path, 1, comm)
        try:
            driver.StartSolver()
            tavg = {name: _output(driver, f"TAVG_{name}") for name in ("LIFT", "DRAG", moment_key, "BUFFET")}
            time_iter = _output(driver, "TIME_ITER")
        finally:
            driver.Finalize()
    comm.Barrier()

    rows = read_history_rows(history) if os.path.isfile(history) else []
    if time_iter is None and rows:
        time_iter = rows[-1].get("Time_Iter")
    if time_iter is None or any(tavg[name] is None for name in ("LIFT", "DRAG", moment_key)):
        raise RuntimeError(f"URANS run of {cfg_path} exposed no time-averaged coefficients (TAVG fields {tavg})")
    time_iter = int(time_iter)
    inner_miss = window_inner_miss(rows, inner_floor, first=start) if inner_floor is not None else None
    return UnsteadyResult(
        tavg_cl=tavg["LIFT"],
        tavg_cd=tavg["DRAG"],
        tavg_cm=tavg[moment_key],
        tavg_buffet=tavg["BUFFET"],
        cl_range=window_cl_range(rows, first=start),
        window_steps=sum(1 for row in rows if row.get("Time_Iter", -1) >= start),
        window_cycles=window_cycles(rows, first=start),
        inner_miss=inner_miss,
        inner_floor=inner_floor,
        time_iter=time_iter,
        averaging_length=limit - start,
        history=history,
    )
