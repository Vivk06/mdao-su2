"""Checks of ``[execution]``, ``[optimizer]``, ``[trim]`` and ``[polar]``, and the single
derivative-routing decision point.
"""

from ..execution_settings import TASKS
from ..optimization_settings import OPTIMIZERS
from .verification import (
    check_band_discriminating_power,
    check_cancellation_cr,
    check_verification_bands,
)

FD_FORMS = ("central", "forward", "backward")
_STANDARD_OUTPUTS = ("C_L", "C_D", "C_M")


def check_optimizer_and_task(cfg):
    errors = []
    task = cfg.execution.task
    if task not in TASKS:
        errors.append(f"[execution] task={task!r} unknown; choose from {list(TASKS)}")
    if cfg.restart.hot_start and task != "run_driver":
        errors.append(f'[restart] hot_start replays an optimizer history, so it needs task="run_driver", not {task!r}')
    if cfg.optimizer.name not in OPTIMIZERS:
        errors.append(f"[optimizer] name={cfg.optimizer.name!r} unknown; choose from {list(OPTIMIZERS)}")
    if cfg.verification.form not in FD_FORMS:
        errors.append(f"[verification] form={cfg.verification.form!r} unknown; choose from {list(FD_FORMS)}")
    for name in ("shape_step", "alpha_step"):
        if getattr(cfg.verification, name) <= 0.0:
            errors.append(f"[verification] {name} must be > 0")
    from ...solver.response_catalog import CATALOG

    allowed_alpha_outputs = (
        {"C_L", "C_D", "C_M"} | {r.output for r in CATALOG} | {s.output for s in cfg.registry.responses}
    )
    unknown_alpha_outputs = sorted(set(cfg.verification.alpha_outputs) - allowed_alpha_outputs)
    if unknown_alpha_outputs:
        errors.append(
            "[verification] alpha_outputs contains unknown scenario "
            f"output(s) {unknown_alpha_outputs}; allowed: "
            f"{sorted(allowed_alpha_outputs)}"
        )
    if len(set(cfg.verification.alpha_outputs)) != len(cfg.verification.alpha_outputs):
        errors.append("[verification] alpha_outputs must not contain duplicates")
    allowed_shape_outputs = allowed_alpha_outputs
    unknown_shape_outputs = sorted(set(cfg.verification.shape_outputs) - allowed_shape_outputs)
    if unknown_shape_outputs:
        errors.append(
            "[verification] shape_outputs contains unknown scenario "
            f"output(s) {unknown_shape_outputs}; allowed: "
            f"{sorted(allowed_shape_outputs)}"
        )
    if len(set(cfg.verification.shape_outputs)) != len(cfg.verification.shape_outputs):
        errors.append("[verification] shape_outputs must not contain duplicates")
    errors += check_cancellation_cr(cfg)
    errors += check_band_discriminating_power(cfg)
    errors += check_verification_bands(cfg)
    trim = cfg.trim
    if task == "trim":
        # Both are the task's whole content; without either it would run one
        # analysis and call it a trim.
        if not trim.enabled:
            errors.append('[execution] task="trim" needs [trim] enabled=true')
        if not _trim_has_targets(cfg):
            errors.append(
                '[execution] task="trim" needs [constraints.lift] '
                'enabled=true, or a start_cl on every alpha="design" '
                "point -- there is no target to trim to"
            )
    if trim.enabled:
        lo, hi = trim.alpha_clip
        if lo >= hi:
            errors.append(f"[trim] alpha_clip must be increasing, got {lo} >= {hi}")
        if trim.max_iter < 1:
            errors.append(f"[trim] max_iter must be >= 1, got {trim.max_iter}")
        if trim.tol <= 0.0:
            errors.append(f"[trim] tol must be > 0, got {trim.tol}")
        if trim.dcl_da_init == 0.0:
            errors.append("[trim] dcl_da_init must be non-zero (it is the secant seed and appears in a denominator)")
        if task == "run_driver" and not _trim_has_targets(cfg):
            # alpha_trim reads lift.trim_target unless every trimmed point has
            # its own start_cl; with neither there is no target to trim to.
            errors.append(
                "[trim] enabled=true with [constraints.lift] "
                "enabled=false: run_driver would trim alpha to a C_L "
                "target nothing asked for. Set [trim] enabled=false, "
                'or give every alpha="design" point a start_cl.'
            )
        fixed = [p.id for p in cfg.points if p.aoa_lower == p.aoa_upper]
        if fixed:
            errors.append(
                f"[trim] enabled=true but alpha is fixed "
                f"(aoa_lower == aoa_upper) at point(s) {fixed}: trim "
                f"clips to alpha_clip, not the point bounds. "
                f"Set [trim] enabled=false."
            )
    lift = cfg.constraints.lift
    if lift.enabled and lift.kind != "equals":
        for pt in cfg.points:
            if lift.applies(pt.id) and pt.alpha == "design" and pt.aoa_upper <= pt.aoa_init:
                errors.append(
                    f"[constraints.lift] kind={lift.kind!r} with point "
                    f"{pt.id!r}: aoa_upper ({pt.aoa_upper}) must be strictly "
                    f"above aoa_init ({pt.aoa_init}) -- under C_L >= x "
                    f"nothing bounds alpha from above except aoa_upper"
                )
    return errors


def _trim_has_targets(cfg):
    """True when the trim has a lift target: the lift constraint is enabled, or
    every alpha="design" point carries its own ``start_cl``.
    """
    if cfg.constraints.lift.enabled:
        return True
    design = [p for p in cfg.points if p.alpha == "design"]
    return bool(design) and all(p.start_cl is not None for p in design)


def _response_records(point, registry=None):
    from ...solver.response_catalog import lookup

    try:
        return tuple(lookup(name, registry=registry) for name in getattr(point, "responses", ()))
    except ValueError:
        # The points check owns the user-facing unknown-response error;
        # routing must remain best-effort so validation reports all errors.
        return ()


def _uses_response_path(cfg, point):
    """True when ``point`` needs the reverse-only seam: a multi-marker or 3D wall, or catalog responses.

    The frozen ``SU2Builder`` reads its wall as 2D line elements, so a 3D wall
    with one design marker also takes the seam.
    """
    case = getattr(cfg, "case", None)
    return (
        getattr(case, "is_multi_marker_wall", False)
        or getattr(case, "ndim", 2) != 2
        or any(
            record.output not in _STANDARD_OUTPUTS
            for record in _response_records(point, getattr(cfg, "registry", None))
        )
    )


def select_builder(cfg, point=None):
    """Return the solver builder class for ``point`` (the first point when omitted).

    Keeps imports lazy so neither component loads until it is chosen.
    """
    if point is None and cfg.points:
        point = cfg.points[0]
    if _uses_response_path(cfg, point):
        from ...solver.response_comp import ResponseSU2Builder

        return ResponseSU2Builder
    from ...solver.builder import SU2Builder

    return SU2Builder


# ── Parallel points and output ──
# Checks of ``[execution]`` parallel points and the ``[output]`` table.


def check_execution(cfg, comm):
    errors = []
    if cfg.execution.parallel_points:
        if cfg.n_points < 2:
            errors.append("[execution] parallel_points needs at least 2 points")
        if comm is not None and comm.size < cfg.n_points:
            errors.append(f"[execution] parallel_points requires np >= n_points ({cfg.n_points}), got np={comm.size}")
        if comm is not None and comm.size % cfg.n_points != 0:
            errors.append(
                f"[execution] parallel_points requires np divisible by "
                f"n_points ({cfg.n_points}); np={comm.size} gives "
                f"{comm.size % cfg.n_points} leftover rank(s) that would "
                f"IndexError in SolverConsole._log_path"
            )
    if cfg.output.on_exists not in ("fail", "resume", "overwrite"):
        errors.append(
            f'[output] on_exists={cfg.output.on_exists!r} unknown; choose from ["fail", "resume", "overwrite"]'
        )
    # [output.snapshots]: which surface and volume files each evaluation keeps.
    snaps = cfg.output.snapshots
    if snaps.mode not in ("off", "surface", "volume"):
        errors.append(f'[output.snapshots] mode={snaps.mode!r} unknown; choose from ["off", "surface", "volume"]')
    if snaps.keep_volume not in ("none", "baseline_latest", "all"):
        errors.append(
            f"[output.snapshots] keep_volume={snaps.keep_volume!r} unknown; "
            f'choose from ["none", "baseline_latest", "all"]'
        )
    if snaps.every_n < 1:
        errors.append(f"[output.snapshots] every_n={snaps.every_n} must be >= 1")
    return errors


# ── Polar ──
# Checks of ``[polar]`` and ``[polar.urans]``, and what the ``polar`` task needs.


#: Keys an enabled ``[polar.urans]`` states: the dual-time marching, its window and its output.
URANS_REQUIRED = (
    "TIME_MARCHING",
    "TIME_STEP",
    "TIME_ITER",
    "INNER_ITER",
    "RESTART_ITER",
    "WINDOW_START_ITER",
    "OUTPUT_WRT_FREQ",
    "CFL_NUMBER",
)

#: SU2's windowed convergence test; the run is a fixed length, so the task turns it off.
URANS_WINDOW_TEST = ("CONV_WINDOW_FIELD", "CONV_WINDOW_CAUCHY_EPS", "CONV_WINDOW_CAUCHY_ELEMS", "CONV_WINDOW_STARTITER")

#: Keys the task sets for each angle; a table that names one would be overridden silently.
URANS_TASK_OWNED = (
    "RESTART_SOL",
    "TIME_DOMAIN",
    "MESH_FILENAME",
    "SOLUTION_FILENAME",
    "RESTART_FILENAME",
    "CONV_FILENAME",
    "AOA",
    "DEFORM_MESH",
    "WINDOW_CAUCHY_CRIT",
)

#: Restart time levels each marching order reads (``RESTART_ITER``).
URANS_RESTART_LEVELS = {"DUAL_TIME_STEPPING-1ST_ORDER": 1, "DUAL_TIME_STEPPING-2ND_ORDER": 2}


def _number(table, key, kind, errors):
    """``table[key]`` as ``kind``, or None after an error when it is not one."""
    if key not in table:
        return None
    try:
        return kind(float(table[key])) if kind is int else kind(table[key])
    except TypeError, ValueError:
        errors.append(f"[polar.urans] {key}={table[key]!r} must be a number")
        return None


def check_urans_table(polar):
    """Problems of the ``[polar.urans]`` table of an enabled block."""
    from ...solver import option_inventory_v85 as v85
    from ...solver.option_registry import enum_violations, fmt_passthrough

    table = polar.urans
    errors = []
    for key, value in table.items():
        if key not in v85.OPTION_KEYS:
            errors.append(f"[polar.urans] {key} is not an SU2 v8.5 option (commit {v85.SU2_COMMIT[:10]})")
            continue
        bad = enum_violations(key, fmt_passthrough(value))
        if bad:
            errors.append(f"[polar.urans] {key}: {bad} not accepted by SU2 v8.5")
    missing = [key for key in URANS_REQUIRED if key not in table]
    if missing:
        errors.append(
            f"[polar.urans] must state {missing}: the URANS run takes no "
            f"value from the steady cfg for them (CFL_NUMBER: the steady CFL does not carry "
            f"over to a dual-time inner loop)"
        )
    if "ITER" in table:
        errors.append(
            "[polar.urans] ITER is rejected by SU2 in a time-domain run "
            "(CConfig.cpp:4349); the pseudo-time limit is INNER_ITER and "
            "the physical-time limit TIME_ITER"
        )
    if "MAX_TIME" in table:
        errors.append(
            "[polar.urans] MAX_TIME is set by the task to twice TIME_ITER * TIME_STEP, so the run ends on TIME_ITER"
        )
    for key in URANS_TASK_OWNED:
        if key in table:
            errors.append(f"[polar.urans] {key} is set by the task for each angle")
    for key in URANS_WINDOW_TEST:
        if key in table:
            errors.append(
                f"[polar.urans] {key} is not used: the run is a fixed length "
                f"that ends on TIME_ITER, and SU2's window test is off"
            )
    for key in ("WRT_RESTART_OVERWRITE", "WRT_SURFACE_OVERWRITE", "WRT_VOLUME_OVERWRITE"):
        if key in table and fmt_passthrough(table[key]).upper() == "NO":
            errors.append(f"[polar.urans] {key}= NO fails in a time-domain run (CConfig.cpp:4002)")

    files = table.get("OUTPUT_FILES")
    if files is not None:
        tokens = {t.strip() for t in fmt_passthrough(files).strip("() ").split(",") if t.strip()}
        if "MESH" in tokens:
            errors.append(
                "[polar.urans] OUTPUT_FILES may not hold MESH: SU2 v8.5's MESH writer needs an undeclared boundary.dat"
            )
        if not tokens & {"RESTART", "RESTART_BINARY"}:
            errors.append(
                "[polar.urans] OUTPUT_FILES must hold RESTART (or RESTART_BINARY): "
                "the run reads the binary steady restart as its time levels"
            )
    if "READ_BINARY_RESTART" in table and fmt_passthrough(table["READ_BINARY_RESTART"]).upper() == "NO":
        errors.append(
            "[polar.urans] READ_BINARY_RESTART= NO: the seeded time levels are "
            "the binary steady restart (CTurbSolver.cpp:114-120)"
        )

    marching = str(table.get("TIME_MARCHING", ""))
    if "TIME_MARCHING" in table and marching not in URANS_RESTART_LEVELS:
        errors.append(f"[polar.urans] TIME_MARCHING={marching!r} must be one of {list(URANS_RESTART_LEVELS)}")
    restart = _number(table, "RESTART_ITER", int, errors)
    start = _number(table, "WINDOW_START_ITER", int, errors)
    total = _number(table, "TIME_ITER", int, errors)
    step = _number(table, "TIME_STEP", float, errors)
    levels = URANS_RESTART_LEVELS.get(marching)
    if restart is not None and levels is not None and restart != levels:
        errors.append(
            f"[polar.urans] RESTART_ITER={restart} must be {levels} for "
            f"{marching}: the restart seeds that many time levels"
        )
    if restart is not None and start is not None and start < restart:
        errors.append(
            f"[polar.urans] WINDOW_START_ITER={start} must be at least RESTART_ITER={restart} (CConfig.cpp:3979)"
        )
    if start is not None and total is not None and total <= start:
        errors.append(f"[polar.urans] TIME_ITER={total} must exceed WINDOW_START_ITER={start}")
    if step is not None and step <= 0.0:
        errors.append(f"[polar.urans] TIME_STEP={step:g} must be > 0")
    return errors


def check_polar(cfg):
    errors = []
    polar = cfg.polar
    task = cfg.execution.task
    if task == "polar" and not polar.enabled:
        errors.append('[execution] task="polar" needs [polar] enabled=true')
    if polar.enabled:
        alpha = polar.alpha
        if len(alpha) < 2:
            errors.append(f"[polar] alpha needs at least 2 angles, got {len(alpha)}")
        if any(b <= a for a, b in zip(alpha, alpha[1:])):
            errors.append(f"[polar] alpha must be strictly increasing, got {list(alpha)}")
        if len(cfg.points) > 1 and polar.mach_floor <= 0.0:
            errors.append(f"[polar] mach_floor must be > 0, got {polar.mach_floor:g}")
        if polar.run_urans:
            if polar.cl_band <= 0.0:
                errors.append(f"[polar] cl_band must be > 0, got {polar.cl_band:g}")
            if polar.urans_max_angles < 1:
                errors.append(f"[polar] urans_max_angles must be >= 1, got {polar.urans_max_angles}")
            if polar.urans_min_cycles < 1:
                errors.append(f"[polar] urans_min_cycles must be >= 1, got {polar.urans_min_cycles}")
            errors += check_urans_table(polar)
    if task == "polar":
        free = [p.id for p in cfg.points if p.alpha != "fixed"]
        if free:
            errors.append(
                f'[execution] task="polar" needs alpha="fixed" at every '
                f"point; the task sets the angle. Design alpha at {free}"
            )
        if not cfg.restart.warm_start.primal:
            errors.append(
                '[execution] task="polar" needs [restart] warm_start.primal=true: each angle starts from the one before'
            )
        if cfg.n_points > 1 and not cfg.execution.parallel_points:
            errors.append(
                '[execution] task="polar" with several points needs '
                "[execution] parallel_points=true: the serial multipoint "
                "group stops at the first failed point, and the points after "
                "it would not run that angle"
            )
    return errors
