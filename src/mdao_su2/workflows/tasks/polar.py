"""The ``polar`` task: the lift curve through stall, URANS where steady stops converging.

A steady sweep over ``[polar] alpha`` runs every point at each angle with warm
starts. A point that misses its residual floor still leaves its last iterate as
the next angle's start, so a failed angle does not turn the rest of the sweep
into cold starts that measure nothing. Flagged angles (those that missed the floor
but left a finite solution), up to ``urans_max_angles``
per point, then run URANS from their steady restart (``solver/unsteady_primal.py``).

The derived values are pure functions of the per-angle records.
"""

import math
import os
import shutil
import time

import numpy as np
import openmdao.api as om
from mphys import MPhysVariables
from su2live.history import read_history_rows, read_history_tail

from ...base.mpi import on_root
from ...config.design_start import final_artifact
from ...records.output.results import write_results
from ...records.output.tables import Table, fmt_left, fmt_residual, fmt_time
from ...solver import cfg_file as cfggen
from ...solver import unsteady_primal as unsteady
from ...solver.cfg_file import cfg_value, substitute

_V = MPhysVariables.Aerodynamics.Surface

__all__ = [
    "polar",
    "steady_accepted",
    "missed_floor",
    "urans_rejection",
    "select_urans_angles",
    "parabola_peak",
    "summarise_point",
    "summarise_max",
    "read_steady",
    "carry_failed_restarts",
    "angle_folder",
]

#: Wall-coordinate difference (m, chord 1 m) below which a design shape counts as the case mesh.
SHAPE_ZERO = 1.0e-10

#: Mach difference below which two Mach numbers are the same.
MACH_TOL = 1.0e-9

_MOMENT_COLUMNS = ("CMz", "CMy", "CMx")


def _finite(value):
    """``float(value)`` when finite, else None (the results file holds no NaN)."""
    try:
        value = float(value)
    except TypeError, ValueError:
        return None
    return value if math.isfinite(value) else None


# ------------------------------------------------------------ pure rules


def steady_accepted(steady):
    """A steady angle counts when its final residual reached its floor."""
    residual, floor = steady.get("final_residual"), steady.get("floor")
    return residual is not None and (floor is None or residual <= floor)


def flag_angle(steady, accepted):
    """An angle goes to URANS when its steady solve is not accepted but left a finite solution."""
    return not accepted and steady.get("cl") is not None and steady.get("final_residual") is not None


def missed_floor(steady):
    """True when a finite final residual sits above the floor: the iterate is worth carrying."""
    residual, floor = steady.get("final_residual"), steady.get("floor")
    return residual is not None and floor is not None and residual > floor


def urans_rejection(reached_end, cl_range, cl_band, window_cycles, min_cycles):
    """Why a URANS run is not accepted, or None when it is.

    Two conditions hold together: the run reached ``TIME_ITER``; and the window is
    settled (``cl_range <= cl_band``) or spans at least ``min_cycles`` cycles of ``C_L``.
    """
    if not reached_end:
        return "the run stopped before TIME_ITER"
    unsteady_window = cl_range is None or cl_range > cl_band
    if unsteady_window and window_cycles < min_cycles:
        return f"unsteady window spans {window_cycles} C_L cycles, fewer than urans_min_cycles={min_cycles}"
    return None


def select_urans_angles(flagged, max_angles):
    """Indices of the first ``max_angles`` flagged angles, in alpha order."""
    return [i for i, flag in enumerate(flagged) if flag][:max_angles]


def parabola_peak(alphas, cls):
    """Vertex ``(alpha, C_l)`` of the parabola through three angles, or None.

    None when the parabola is not concave or its vertex lies outside the
    outer two angles.
    """
    a, b, c = np.polyfit(alphas, cls, 2)
    if a >= 0.0:
        return None
    vertex = -b / (2.0 * a)
    if not alphas[0] < vertex < alphas[2]:
        return None
    return float(vertex), float(np.polyval([a, b, c], vertex))


def summarise_point(angles):
    """Stall peak of one point from its angle records (``alpha``, ``accepted``, ``cl``).

    The maximum is the stall maximum: the first accepted angle, in sweep order,
    whose next accepted angle has a lower ``C_l``; when no accepted angle is
    followed by a lower one (the curve still rises) it is the largest accepted
    ``C_l``. A later, higher ``C_l`` (a post-stall URANS mean) does not replace it.
    ``cl_max_sampled`` is that angle's ``C_l``; ``cl_max`` and ``alpha_stall``
    are the vertex of the parabola through that angle and its two neighbours in
    the sweep when both are accepted and the vertex lies between them, else the
    sampled values. ``peaked`` means an accepted angle above the maximum has a
    lower ``C_l``. All None when no angle is accepted.
    """
    accepted = [i for i, angle in enumerate(angles) if angle["accepted"] and angle.get("cl") is not None]
    if not accepted:
        return {
            "cl_max": None,
            "alpha_stall": None,
            "cl_max_sampled": None,
            "alpha_at_max_sampled": None,
            "peaked": False,
        }
    order = sorted(accepted, key=lambda i: angles[i]["alpha"])
    top = next((i for i, nxt in zip(order, order[1:]) if angles[nxt]["cl"] < angles[i]["cl"]), None)
    if top is None:
        top = max(accepted, key=lambda i: angles[i]["cl"])
    cl_top, alpha_top = angles[top]["cl"], angles[top]["alpha"]
    peaked = any(angles[i]["alpha"] > alpha_top and angles[i]["cl"] < cl_top for i in accepted)
    out = {
        "cl_max": cl_top,
        "alpha_stall": alpha_top,
        "cl_max_sampled": cl_top,
        "alpha_at_max_sampled": alpha_top,
        "peaked": peaked,
    }
    if 0 < top < len(angles) - 1 and top - 1 in accepted and top + 1 in accepted:
        trio = angles[top - 1 : top + 2]
        vertex = parabola_peak([t["alpha"] for t in trio], [t["cl"] for t in trio])
        if vertex is not None:
            out["alpha_stall"], out["cl_max"] = vertex
    return out


def summarise_max(points, mach_floor=None):
    """The point with the largest ``cl_max`` and whether the Mach set fails to bracket it.

    ``points`` are records with ``id``, ``mach`` and ``cl_max``; ``mach_floor`` is
    the lowest Mach the sweep covers (the case's range bound). ``mach_edge`` is
    true when that point has the highest Mach of a set of several, or the lowest
    when that Mach is above ``mach_floor``: the maximum over Mach may then lie
    outside the set. ``range_bounded`` is true when the point sits at ``mach_floor``,
    where the range ends. With no ``mach_floor`` the lowest Mach counts as an edge.
    """
    valued = [p for p in points if p.get("cl_max") is not None]
    if not valued:
        return {
            "cl_max": None,
            "point": None,
            "mach": None,
            "alpha_stall": None,
            "mach_edge": False,
            "range_bounded": False,
        }
    best = max(valued, key=lambda p: p["cl_max"])
    machs = sorted({p["mach"] for p in points})
    at_floor = mach_floor is not None and abs(best["mach"] - mach_floor) <= MACH_TOL
    at_lowest = best["mach"] == machs[0] and not at_floor
    return {
        "cl_max": best["cl_max"],
        "point": best["id"],
        "mach": best["mach"],
        "alpha_stall": best["alpha_stall"],
        "mach_edge": len(machs) > 1 and (best["mach"] == machs[-1] or at_lowest),
        "range_bounded": at_floor,
    }


# --------------------------------------------------------- file helpers


class _Point:
    """One point's cfg, history and restart files, resolved from its generated primal cfg."""

    def __init__(self, cfg, point, workdir):
        self.id = point.id
        self.mach = float(point.mach)
        self.cfg_path = os.path.join(workdir, cfggen.cfg_name(cfg, point, False))
        self.workdir = workdir
        self.reynolds = _finite(cfg_value(self.cfg_path, "REYNOLDS_NUMBER"))
        self.floor = _finite(cfg_value(self.cfg_path, "CONV_RESIDUAL_MINVAL"))
        self.history = self._file("CONV_FILENAME", "history", ".csv")
        self.restart = self._file("RESTART_FILENAME", "restart_flow", ".dat")
        self.solution = self._file("SOLUTION_FILENAME", "solution_flow", ".dat")
        self.surface = self._file("SURFACE_FILENAME", "surface_flow", ".vtu")

    def _file(self, key, default, extension):
        stem = (cfg_value(self.cfg_path, key) or default).strip()
        name = stem if stem.endswith(extension) else stem + extension
        return name if os.path.isabs(name) else os.path.join(self.workdir, name)


def angle_folder(rundir, point_id, alpha):
    """``<run>/polar/<point>/a<alpha>``: the artifacts kept for one angle."""
    return os.path.join(rundir.polar, point_id, f"a{alpha:.2f}")


def read_steady(history, floor, since=None):
    """One steady solve's values from its history file, None-valued when it holds none.

    The coefficients are the last row's.
    A file last written before ``since`` (a clock time) belongs to an earlier solve.
    """
    out = {
        "final_residual": None,
        "floor": floor,
        "iterations": None,
        "cl": None,
        "cd": None,
        "cm": None,
        "buffet": None,
    }
    if not os.path.isfile(history) or (since is not None and os.path.getmtime(history) < since):
        return out
    tail = read_history_tail(history)
    if tail is not None:
        out["iterations"], _field, residual = tail
        out["final_residual"] = _finite(residual)
    rows = read_history_rows(history)
    if rows:
        last = rows[-1]
        moment = next((c for c in _MOMENT_COLUMNS if c in last), None)
        out.update(
            cl=_finite(last.get("CL")),
            cd=_finite(last.get("CD")),
            cm=_finite(last.get(moment)) if moment else None,
            buffet=_finite(last.get("Buffet")),
        )
    return out


def carry_failed_restarts(points, steady, comm=None):
    """Make the next angle start from the last iterate of every point that missed its floor.

    Copies the point's restart file over its solution file (rank 0, then
    every rank waits). A restart that holds no finite solve is not carried.
    ``steady`` maps point id to ``read_steady`` values. Returns the point ids carried.
    """

    def copy():
        carried = []
        for point in points:
            values = steady[point.id]
            if missed_floor(values) and values.get("cl") is not None and os.path.isfile(point.restart):
                shutil.copy2(point.restart, point.solution)
                carried.append(point.id)
        return carried

    return copy() if comm is None else on_root(comm, copy, what="carry failed restarts")


def _keep_steady(rundir, point, alpha, cfg_path):
    folder = angle_folder(rundir, point.id, alpha)
    os.makedirs(folder, exist_ok=True)
    for source, kind in (
        (cfg_path, "config"),
        (point.history, "history"),
        (point.restart, "restart"),
        (point.surface, "surface"),
    ):
        if os.path.isfile(source):
            shutil.copy2(source, os.path.join(folder, final_artifact("primal", kind)))
    return folder


# ----------------------------------------------------------------- tables


def _num(value, spec=".5f"):
    return "-" if value is None else format(value, spec)


def steady_state(steady, accepted, cap):
    """The status word of a steady angle: ``ok``, ``cap`` or ``failed``."""
    if accepted:
        return "ok"
    iterations, residual, floor = steady["iterations"], steady["final_residual"], steady["floor"]
    capped = iterations is not None and cap is not None and iterations >= cap
    if capped and (residual is None or floor is None or residual > floor):
        return "cap"
    return "failed"


def _steady_head(points, cap):
    """The line above the steady table: the points, their Mach, the floor and the cap."""
    floors = {p.floor for p in points}
    floor = f"   floor {floors.pop():g}" if len(floors) == 1 and None not in floors else ""
    if len(points) > 1:
        return f"[polar] points {' '.join(p.id for p in points)}   steady{floor}   cap {cap}"
    return f"[polar] {points[0].id}   M {points[0].mach:.2f}   steady{floor}   cap {cap}"


class _SteadyTable:
    """The steady sweep's table: one row per angle (and point), printed as the angles finish."""

    def __init__(self, points, cap, with_moment=True):
        self.points = points
        self.cap = cap
        self.many = len(points) > 1
        columns = [("alpha", ">")] + ([("point", "<")] if self.many else [])
        columns += [("status", "<"), ("iter", ">"), ("res", ">"), ("C_L", ">"), ("C_D", ">")]
        widths = [6] + ([max(len(p.id) for p in points)] if self.many else []) + [6, len(str(cap)), 6, 8, 8]
        if with_moment:
            columns.append(("C_M", ">"))
            widths.append(7)
        columns += [("time", ">"), ("left", ">")]
        widths += [7, 6]
        self.with_moment = with_moment
        self.table = Table(columns, widths)

    def row(self, alpha, point, steady, accepted, seconds, left):
        cells = [f"{alpha:.2f}"] + ([point.id] if self.many else [])
        cells += [
            steady_state(steady, accepted, self.cap),
            "-" if steady["iterations"] is None else str(steady["iterations"]),
            fmt_residual(steady["final_residual"]),
            _num(steady["cl"]),
            _num(steady["cd"]),
        ]
        if self.with_moment:
            cells.append(_num(steady["cm"], ".4f"))
        cells += [fmt_time(seconds), fmt_left(left)]
        return self.table.row(cells)


def _urans_table(point, spec):
    columns = [
        ("alpha", ">"),
        ("status", "<"),
        ("steps", ">"),
        ("cycles", ">"),
        ("tavg C_L", ">"),
        ("tavg C_D", ">"),
        ("inner miss", ">"),
        ("time", ">"),
    ]
    steps = int(float(spec.urans["TIME_ITER"]))
    return Table(
        columns, [6, 7, len(str(steps)), 6, 8, 8, 10, 7]
    ), f"[polar urans] {point.id}   M {point.mach:.2f}   {steps} time steps"


def _urans_row(table, alpha, record, seconds):
    ok = record["error"] is None and record["rejected"] is None
    return table.row(
        [
            f"{alpha:.2f}",
            "ok" if ok else "failed",
            "-" if record["time_iter"] is None else str(record["time_iter"]),
            "-" if record["window_cycles"] is None else str(record["window_cycles"]),
            _num(record["tavg_cl"]),
            _num(record["tavg_cd"]),
            _num(record["inner_miss"], ".3f"),
            fmt_time(seconds),
        ]
    )


# ------------------------------------------------------------------ task


def _record(point, alpha, steady, accepted, flagged):
    return {
        "alpha": alpha,
        "mode": "steady",
        "accepted": accepted,
        "flagged": flagged,
        "cl": steady["cl"],
        "cd": steady["cd"],
        "cm": steady["cm"],
        "buffet": steady["buffet"],
        "steady": {k: steady[k] for k in ("final_residual", "floor", "iterations")},
        "urans": None,
    }


def _design_mesh(prob, cfg, point, rundir, comm):
    """The URANS mesh of the current design: the case mesh, or a deformed copy of it."""
    case_mesh = cfg_value(point.cfg_path, "MESH_FILENAME")
    builder = prob.model._meta_builder
    surface = np.asarray(prob.get_val(f"{prob.model.geometry_name}.{_V.Geometry.COORDINATES_OUTPUT}", get_remote=True))
    x_aero = surface.reshape(builder.n_nodes, 3)[:, : builder.ndim].reshape(-1)
    if np.max(np.abs(x_aero - builder.x_ref)) <= SHAPE_ZERO:
        return case_mesh
    markers = getattr(builder, "wall_markers", None) or [builder.wall_marker]
    return unsteady.write_deformed_mesh(
        point.cfg_path,
        os.path.join(rundir.workdir, "polar", "design_mesh"),
        x_aero,
        builder.x_ref,
        builder.gid_order,
        markers,
        comm,
    )


def _reason(exc):
    """``Type: cause`` of an exception: its last non-empty line (the cause, which an
    ``on_root`` error carries after a ``failed on rank 0`` header), in full.
    """
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    name = type(exc).__name__
    text = last if last.startswith(name) else f"{name}: {last}"
    return text


def _urans_record(table, error=None):
    """An angle's ``urans`` record with no measurement; ``error`` marks a failed angle."""
    limit = int(float(table["TIME_ITER"]))
    return {
        "tavg_cl": None,
        "tavg_cd": None,
        "tavg_cm": None,
        "tavg_buffet": None,
        "cl_range": None,
        "time_iter": None,
        "averaging_length": limit - int(float(table["WINDOW_START_ITER"])),
        "window_steps": None,
        "window_cycles": None,
        "inner_miss": None,
        "inner_floor": None,
        "rejected": None,
        "error": error,
    }


def _run_urans_angle(prob, cfg, point, alpha, steady_folder, mesh, rundir, comm, kept_mesh=None):
    """URANS at one flagged angle; the angle's ``urans`` record.

    The kept ``urans.cfg`` names ``kept_mesh`` when given (``su2_workdir/`` is deleted at DONE).
    """
    polar = cfg.polar
    table = polar.urans
    work = os.path.join(rundir.workdir, "polar", point.id, f"a{alpha:.2f}")
    cfg_path = os.path.join(work, "urans.cfg")
    limit = int(float(table["TIME_ITER"]))
    record = _urans_record(table)

    def prepare():
        os.makedirs(work, exist_ok=True)
        unsteady.write_urans_cfg(point.cfg_path, cfg_path, table, alpha, mesh, work)
        folder = angle_folder(rundir, point.id, alpha)
        os.makedirs(folder, exist_ok=True)
        kept_cfg = os.path.join(folder, "urans.cfg")
        shutil.copy2(cfg_path, kept_cfg)
        if kept_mesh is not None:
            with open(cfg_path) as stream:
                text = substitute(stream.read(), {"MESH_FILENAME": kept_mesh})
            with open(kept_cfg, "w") as stream:
                stream.write(text)
        stem = cfg_value(cfg_path, "SOLUTION_FILENAME")
        unsteady.seed_time_levels(
            os.path.join(steady_folder, final_artifact("primal", "restart")),
            work,
            stem,
            int(float(table["RESTART_ITER"])),
        )

    on_root(comm, prepare, what=f"prepare URANS of {point.id} at {alpha:.2f}")
    result = None
    try:
        result = unsteady.run_urans(cfg_path, comm, work, cfg.constraints.moment.objective_key)
    except Exception as exc:  # noqa: BLE001 -- a failed angle is a record
        record["error"] = _reason(exc)

    def keep():
        source = result.history if result is not None else unsteady.urans_history_path(cfg_path, work)
        if os.path.isfile(source):
            shutil.copy2(source, os.path.join(angle_folder(rundir, point.id, alpha), "urans_history.csv"))

    on_root(comm, keep, what=f"keep URANS artifacts of {point.id} at {alpha:.2f}")
    if result is None:
        return record
    record.update(
        tavg_cl=_finite(result.tavg_cl),
        tavg_cd=_finite(result.tavg_cd),
        tavg_cm=_finite(result.tavg_cm),
        tavg_buffet=_finite(result.tavg_buffet),
        cl_range=_finite(result.cl_range),
        time_iter=result.time_iter,
        averaging_length=result.averaging_length,
        window_steps=result.window_steps,
        window_cycles=result.window_cycles,
        inner_miss=_finite(result.inner_miss),
        inner_floor=result.inner_floor,
    )
    record["rejected"] = urans_rejection(
        result.reached_time_iter(limit), record["cl_range"], polar.cl_band, result.window_cycles, polar.urans_min_cycles
    )
    return record


#: The polar table kept beside ``results_polar.json``.
TABLE_FILE = "polar_table.txt"


def polar(prob, cfg, rank0, console=None, rundir=None, progress=None):
    """Steady sweep with warm starts, then URANS at the flagged angles; the polar record."""
    comm = prob.comm
    spec = cfg.polar
    points = [_Point(cfg, p, rundir.workdir) for p in cfg.points]
    say = progress.say if progress is not None else print
    cap = int(cfg.solver_blocks[0].iter)
    shown = []  # every line printed, kept as polar_table.txt

    def tell(line):
        if rank0:
            shown.append(line)
            say(line)

    records = {p.id: [] for p in points}

    def save_partial():
        """Rank 0 writes the angles done so far, so a solver abort loses nothing already measured."""
        if rank0 and rundir is not None and all(records[p.id] for p in points):
            write_results(cfg, rundir, {**_payload(spec, points, records), "complete": False})
            _write_table(rundir, shown)

    saved = {p.id: {} for p in points}
    design = {"mesh": None, "kept": None, "error": None}

    def build_design_mesh():
        """Build the URANS mesh once, right after the first steady angle; a failure is recorded."""
        try:
            design["mesh"] = _design_mesh(prob, cfg, points[0], rundir, comm)
            if design["mesh"] != cfg_value(points[0].cfg_path, "MESH_FILENAME"):

                def keep_mesh():
                    path = os.path.join(rundir.polar, "design_mesh.su2")
                    os.makedirs(rundir.polar, exist_ok=True)
                    shutil.copy2(design["mesh"], path)
                    return path

                design["kept"] = on_root(comm, keep_mesh, what="keep the design mesh")
        except Exception as exc:  # noqa: BLE001 -- the sweep goes on; the URANS angles carry the error
            design["error"] = _reason(exc)

    tell("")
    tell(_steady_head(points, cap))
    table = None
    durations = []
    reasons = []
    states = set()
    for k, alpha in enumerate(spec.alpha):
        for i in range(cfg.n_points):
            prob.set_val(f"alpha_{i}", alpha)
        last_error = None
        since = time.time() - 2.0
        started = time.monotonic()
        try:
            prob.run_model()
        except om.AnalysisError as exc:
            last_error = str(exc).splitlines()[0] if str(exc) else "AnalysisError"
        seconds = time.monotonic() - started
        durations.append(seconds)
        left = (len(spec.alpha) - k - 1) * sum(durations) / len(durations)

        def read(since=since):
            return {p.id: read_steady(p.history, p.floor, since) for p in points}

        steady = on_root(comm, read, what="read the steady histories")
        if progress is not None:
            progress.drain()

        def keep(alpha=alpha):
            return {p.id: _keep_steady(rundir, p, alpha, p.cfg_path) for p in points}

        folders = on_root(comm, keep, what="keep the steady artifacts")
        carry_failed_restarts(points, steady, comm)

        if table is None:
            table = _SteadyTable(points, cap, with_moment=any(steady[p.id]["cm"] is not None for p in points))
            for line in table.table.header():
                tell(line)
        for p in points:
            accepted = steady_accepted(steady[p.id])
            record = _record(p, alpha, steady[p.id], accepted, flag_angle(steady[p.id], accepted))
            if last_error is not None and (missed_floor(steady[p.id]) or steady[p.id]["final_residual"] is None):
                record["steady"]["error"] = last_error
            records[p.id].append(record)
            saved[p.id][alpha] = folders[p.id]
            state = steady_state(steady[p.id], accepted, cap)
            states.add(state)
            if state == "failed" and record["steady"].get("error") and record["steady"]["error"] not in reasons:
                reasons.append(record["steady"]["error"])
            tell(table.row(alpha, p, steady[p.id], accepted, seconds, left))
        if spec.run_urans and alpha == spec.alpha[0]:
            save_partial()  # a SU2 abort in the mesh run cannot be caught
            build_design_mesh()

    tell("")
    if "cap" in states:
        tell("cap: the primal stopped at its iteration cap above its floor; the angle is not accepted.")
    if "failed" in states:
        why = "; ".join(reasons) if reasons else "the primal ended above its floor before its cap"
        tell(f"failed: {why}; the angle is not accepted.")
    if states & {"cap", "failed"}:
        tell("")
    save_partial()
    if spec.run_urans:
        _run_urans_tables(prob, cfg, spec, points, records, saved, design, rundir, comm, tell, save_partial)

    result = _payload(spec, points, records)
    for line in _summary_lines(result["polar"]["points"], result["max"]):
        tell(line)
    if rank0 and rundir is not None:
        _write_table(rundir, shown)
    return {**result, "complete": True}


def _run_urans_tables(prob, cfg, spec, points, records, saved, design, rundir, comm, tell, save_partial):
    """URANS at the flagged angles, one table per point; failures and skips are named under it."""
    if design["error"] is not None:
        tell(f"[polar urans] failed: design mesh: {design['error']}")
        tell("")
    for p in points:
        flagged = [r["flagged"] for r in records[p.id]]
        chosen = select_urans_angles(flagged, spec.urans_max_angles)
        skipped = [records[p.id][i]["alpha"] for i, flag in enumerate(flagged) if flag and i not in chosen]
        if not chosen and not skipped:
            continue
        table, head = _urans_table(p, spec)
        if chosen:
            tell(head)
            for line in table.header():
                tell(line)
        notes = []
        for index in chosen:
            record = records[p.id][index]
            alpha = record["alpha"]
            started = time.monotonic()
            if design["error"] is not None:
                result = _urans_record(spec.urans, design["error"])
            else:
                result = _run_urans_angle(
                    prob, cfg, p, alpha, saved[p.id][alpha], design["mesh"], rundir, comm, design["kept"]
                )
            tell(_urans_row(table, alpha, result, time.monotonic() - started))
            why = result["error"] or result["rejected"]
            if why:
                notes.append(f"failed at {alpha:.2f} deg: {why}; the angle is not accepted.")
            record["mode"] = "urans"
            record["urans"] = result
            record["accepted"] = result["error"] is None and result["rejected"] is None
            for key, source in (("cl", "tavg_cl"), ("cd", "tavg_cd"), ("cm", "tavg_cm"), ("buffet", "tavg_buffet")):
                record[key] = result[source]
            save_partial()
        if chosen:
            tell("")
        for note in notes:
            tell(note)
        if skipped:
            angles = ", ".join(f"{a:.2f}" for a in skipped)
            tell(f"skipped: {p.id} at {angles} deg, beyond urans_max_angles={spec.urans_max_angles}.")
        if notes or skipped:
            tell("")


def _write_table(rundir, lines):
    """Rank 0: write the printed polar tables to ``polar_table.txt`` beside ``results_polar.json``."""
    text = "\n".join(lines).strip("\n") + "\n"
    with open(os.path.join(rundir.root, TABLE_FILE), "w") as stream:
        stream.write(text)


def _payload(spec, points, records):
    """The polar record of the angles run so far (``complete`` is added by the caller)."""
    entries = []
    for p in points:
        entries.append(
            {
                "id": p.id,
                "mach": p.mach,
                "reynolds": p.reynolds,
                "angles": records[p.id],
                **summarise_point(records[p.id]),
            }
        )
    final = {p.id: records[p.id][-1] for p in points}
    return {
        "polar": {
            "alpha": list(spec.alpha),
            "cl_band": spec.cl_band,
            "run_urans": spec.run_urans,
            "urans_max_angles": spec.urans_max_angles,
            "urans_min_cycles": spec.urans_min_cycles,
            "mach_floor": spec.mach_floor,
            "points": entries,
        },
        "max": summarise_max(entries, spec.mach_floor),
        "points": [
            {"id": p.id, "alpha": final[p.id]["alpha"], "C_L": final[p.id]["cl"], "C_D": final[p.id]["cd"]}
            for p in points
        ],
    }


def _angle_range(angles):
    """``(a, b)`` of the lowest and highest accepted angle, or None."""
    accepted = [a["alpha"] for a in angles if a["accepted"]]
    return (min(accepted), max(accepted)) if accepted else None


def _summary_lines(entries, peak):
    """The closing lines: per point the accepted angles and the C_l,max statement, then the file names."""
    lines = []
    for e in entries:
        ok = sum(1 for a in e["angles"] if a["accepted"])
        span = _angle_range(e["angles"])
        where = f" ({span[0]:.2f} to {span[1]:.2f} deg)" if span else ""
        lines.append(f"[polar] {e['id']}   accepted {ok}/{len(e['angles'])}{where}")
        if e["cl_max"] is None:
            lines.append("        no accepted angle, so no C_l,max")
            continue
        bracket = (
            "the peak is bracketed: C_l is lower at a higher accepted angle"
            if e["peaked"]
            else "the last accepted angle: the peak is not bracketed"
        )
        vertex = ""
        if e["alpha_stall"] != e["alpha_at_max_sampled"]:
            vertex = (
                f" (parabola vertex; highest sampled {e['cl_max_sampled']:.4f} at {e['alpha_at_max_sampled']:.2f} deg)"
            )
            bracket = "the peak is bracketed: C_l is lower at a higher accepted angle"
        lines.append(f"        C_l,max {e['cl_max']:.4f} at {e['alpha_stall']:.2f} deg{vertex}, {bracket}")
    if peak["point"] is not None and len(entries) > 1:
        edge = ", the Mach set does not bracket the maximum" if peak["mach_edge"] else ""
        if peak["range_bounded"]:
            edge += ", the maximum is at the lower bound of the Mach range"
        lines.append(f"[polar] largest C_l,max {peak['cl_max']:.4f} at {peak['point']}{edge}")
    lines.append(f"        table: {TABLE_FILE}   data: results_polar.json")
    return lines
