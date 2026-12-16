"""Checks of the parameterization, ``[dv.shape]``, ``[dv.twist]`` and the
curvature constraint.
"""

import os

from ...base.errors import ConfigError
from ...geometry.parameterizations import PARAMETERIZATIONS, REGISTRY, has
from ..optimization_settings import AXES_CHORD_ZSPAN

_FFD_ONLY_GEOMETRY_KEYS = frozenset(("ffd", "ffd_files", "ffd_box", "ffd_order"))


def cst_geometry_errors(cfg):
    """The CST arm of the parameterization checks."""
    errors = []
    if cfg.case.ndim != 2:
        errors.append(
            f'[geometry] parameterization="cst" requires ndim=2, got '
            f"ndim={cfg.case.ndim} (DVGeometryCST fits a single "
            f'airfoil section; use "ffd" for 3D cases)'
        )
    if not cfg.geometry.dat_file:
        errors.append(
            '[geometry] parameterization="cst" requires dat_file (Selig-format airfoil .dat, case-root-relative)'
        )
    thick = cfg.constraints.thickness
    if thick.enabled and thick.axes != AXES_CHORD_ZSPAN:
        errors.append(f'[constraints.thickness] CST requires axes="chord_zspan"; got axes={thick.axes!r}')
    own_keys = getattr(cfg, "_own_geometry_keys", frozenset())
    own_ffd = sorted(own_keys & _FFD_ONLY_GEOMETRY_KEYS)
    if own_ffd:
        errors.append(
            f'[geometry] parameterization="cst" but the run config sets '
            f"FFD-only key(s) {own_ffd}; remove them (inherited FFD keys "
            f"from the parent.toml include are ignored)"
        )
    return errors


def hicks_henne_geometry_errors(cfg):
    """The Hicks-Henne arm of the parameterization checks."""
    errors = []
    shape = cfg.dv.shape
    if cfg.case.ndim != 2:
        errors.append(f'[geometry] parameterization="hicks_henne" requires ndim=2, got ndim={cfg.case.ndim}')
    thick = cfg.constraints.thickness
    if thick.enabled and thick.axes != AXES_CHORD_ZSPAN:
        errors.append(f'[constraints.thickness] Hicks-Henne requires axes="chord_zspan"; got axes={thick.axes!r}')
    if shape.n_dv < 1:
        errors.append(f"[dv.shape] n_dv must be >= 1, got {shape.n_dv}")
    if shape.distribution not in shape.DISTRIBUTIONS:
        errors.append(f"[dv.shape] distribution={shape.distribution!r} must be one of {list(shape.DISTRIBUTIONS)}")
    if not 1 <= shape.bump_width <= 15:
        errors.append(f"[dv.shape] bump_width must be in [1, 15], got {shape.bump_width}")
    if shape.upper_only:
        inclined = [p.id for p in cfg.points if not p.aoa_lower == p.aoa_upper == 0.0]
        if inclined:
            errors.append(
                f"[dv.shape] upper_only = true needs aoa_lower == aoa_upper == 0.0 at every point; "
                f"point(s) {inclined} differ"
            )
    return errors


def check_shape(cfg):
    """The parameterization and [dv.shape] rules; run only when shape DVs are on."""
    errors = []
    parameterization = cfg.geometry.parameterization
    shape = cfg.dv.shape
    spec = REGISTRY.get(parameterization)
    if spec is None:
        return [
            f"[geometry] parameterization={parameterization!r} is not implemented; supported: {list(PARAMETERIZATIONS)}"
        ]
    supports = spec.supports
    from ..parameterization_hooks import HOOKS

    errors += HOOKS[parameterization].validate(cfg)
    if parameterization == "ffd" and shape.pattern == "grouped_shape":
        from ...geometry.ffd import shape_functions

        try:
            shape_functions(shape, cfg.ffd_shape)
        except ValueError as exc:
            errors.append(f"[dv.shape] {exc}")
    elif shape.bound <= 0.0:
        errors.append(f"[dv.shape] bound must be > 0, got {shape.bound}")
    else:
        try:
            _ = shape.resolved_scaler  # raises ConfigError when the scaler is invalid
        except ConfigError as exc:
            errors.append(str(exc))
    from ...geometry.ffd import FFD_PATTERN_CAPABILITIES, FFD_PATTERNS

    if "pattern" in supports and shape.pattern not in FFD_PATTERNS:
        errors.append(
            f"[dv.shape] pattern={shape.pattern!r} is not "
            f"implemented; allowed: {FFD_PATTERNS} "
            f"(geometry/ffd.add_ffd_shape_dvs)"
        )
    capability = FFD_PATTERN_CAPABILITIES.get(shape.pattern) if "pattern" in supports else None
    if capability is not None and capability.dimension == "2d" and cfg.case.ndim != 2:
        errors.append(f"[dv.shape] pattern={shape.pattern!r} requires a 2D case")
    if capability is not None and not capability.implicit_end_shapes and (shape.n_le or shape.free_te):
        errors.append(f"[dv.shape] pattern={shape.pattern!r} does not support n_le or free_te")
    if "pattern" in supports and shape.pattern == "bspline":
        if shape.degree < 1:
            errors.append(f"[dv.shape] degree must be >= 1, got {shape.degree}")
        if shape.n_basis < 0:
            errors.append(f"[dv.shape] n_basis must be >= 0 (0 = auto), got {shape.n_basis}")
    curv = cfg.constraints.curvature
    if curv.enabled:
        if curv.end_x <= curv.start_x:
            errors.append(f"[constraints.curvature] end_x must exceed start_x, got {curv.start_x} .. {curv.end_x}")
        if curv.n_pts < 5:
            errors.append(f"[constraints.curvature] pyGeo requires n_pts >= 5, got {curv.n_pts}")
        if curv.upper <= 1.0:
            errors.append(
                f"[constraints.curvature] upper={curv.upper} is a bound on "
                f"mean(kappa^2) scaled so the BASELINE is 1.0; <= 1.0 forbids "
                f"the starting shape"
            )
        if curv.scaler <= 0.0:
            errors.append(
                f"[constraints.curvature] scaler={curv.scaler} must be > 0: "
                f"pyOptSparse multiplies both the value and the bound by it, "
                f"so 0 deletes the constraint and a negative flips its sense"
            )
        if curv.curvature_type not in ("mean", "aggregated"):
            errors.append(
                f'[constraints.curvature] curvature_type must be "mean" or "aggregated", got {curv.curvature_type!r}'
            )
    dirs = shape.resolved_directions if "directions" in supports and shape.pattern != "grouped_shape" else ()
    if "directions" in supports and len(shape.bounds) not in (0, len(dirs)):
        errors.append(
            f"[dv.shape] bounds has {len(shape.bounds)} entries but "
            f"there are {len(dirs)} directions; must be 0 (broadcast "
            f"from bound) or {len(dirs)}"
        )
    for i, b in enumerate(
        shape.resolved_bounds if "directions" in supports and shape.pattern != "grouped_shape" else ()
    ):
        if b <= 0.0:
            errors.append(f"[dv.shape] bounds[{i}] must be > 0, got {b}")
    if len(dirs) > 1:
        if capability is None or capability.directions != "multiple":
            errors.append(f'[dv.shape] multiple directions require pattern="ffd3d", got {shape.pattern!r}')
        for i in range(len(dirs)):
            for j in range(i + 1, len(dirs)):
                dot = sum(a * b for a, b in zip(dirs[i], dirs[j]))
                if abs(dot) > 1 - 1e-12:
                    errors.append(
                        f"[dv.shape] directions[{i}] and [{j}] are parallel "
                        f"or duplicate — the Jacobian would be rank-deficient"
                    )
    if "directions" in supports and shape.n_le < 0:
        errors.append(f"[dv.shape] n_le must be >= 0 (0 = off), got {shape.n_le}")
    only_y = len(dirs) == 1 and all(abs(a - b) < 1e-12 for a, b in zip(dirs[0], (0.0, 1.0, 0.0)))
    if "pattern" in supports and shape.pattern == "thickness2d" and not only_y:
        errors.append('[dv.shape] pattern="thickness2d" moves control points in y only; set the single direction "y"')
    if getattr(shape, "outward_only", False):
        # A zero lower bound is only "outward" when a positive DV moves every
        # control point it touches away from the section.
        if "outward_only" not in supports or capability is None or not capability.outward_only:
            errors.append(
                '[dv.shape] outward_only needs parameterization="ffd" with '
                'pattern "thickness2d" or "ffd3d"; Hicks-Henne on a fixed-alpha '
                "case is already outward-only"
            )
        elif not only_y:
            errors.append('[dv.shape] outward_only needs the single direction "y"')
        elif shape.pattern == "ffd3d" and tuple(shape.freeze_j) != (0,):
            errors.append(
                '[dv.shape] outward_only with pattern="ffd3d" needs freeze_j = '
                "[0]: only the upper row may move, so that +y is outward"
            )
    return errors


def check_twist(cfg):
    """[dv.twist]: an FFD wing, sane bounds, a TE axis inside the box."""
    t = cfg.dv.twist
    if not t.enabled:
        return []
    errors = []
    if not has(cfg, "twist"):
        errors.append(
            '[dv.twist] needs [geometry] parameterization = "ffd" (pyGeo '
            f"reference axis); got {cfg.geometry.parameterization!r}"
        )
    if cfg.case.ndim != 3:
        errors.append(f"[dv.twist] needs a 3D case; [case] ndim = {cfg.case.ndim}")
    if t.n < 2:
        errors.append(f"[dv.twist] n = {t.n}: a twist axis needs >= 2 sections")
    if not t.lower_deg < t.upper_deg:
        errors.append(f"[dv.twist] lower_deg = {t.lower_deg} must be < upper_deg = {t.upper_deg}")
    elif not t.lower_deg <= t.init_deg <= t.upper_deg:
        errors.append(f"[dv.twist] init_deg = {t.init_deg} is outside [{t.lower_deg}, {t.upper_deg}]")
    if not t.scaler > 0.0:
        errors.append(f"[dv.twist] scaler must be > 0, got {t.scaler}")
    if not 0.0 < t.axis_x_fraction <= 1.0:
        errors.append(
            f"[dv.twist] axis_x_fraction = {t.axis_x_fraction} must be in (0, 1] (a fraction of the FFD box chord)"
        )
    if cfg.execution.task == "check_totals":
        step = cfg.verification.twist_step
        if step is None or not step > 0.0:
            errors.append(
                "[verification] twist_step (degrees) must be set > 0 for a "
                "check_totals run with [dv.twist] on; none is assumed"
            )
    return errors


REMESH_MODES = ("none", "gmsh")


def check_remesh(cfg):
    """A run reads one admitted mesh and deforms it in memory."""
    mode = cfg.remesh.mode
    if mode not in REMESH_MODES:
        return [f"[remesh] mode={mode!r} unknown; choose from {list(REMESH_MODES)}"]
    if not cfg.remesh.enabled:
        return []
    return [
        '[remesh] mode="gmsh" is retired from the run path: '
        "generate the mesh once before the run with airfoilmesh generate, "
        "inspect and admit that file, point [case] mesh at it, and run with "
        'su2_native deformation (remesh.mode = "none")'
    ]


#: CST surface-to-mesh wall tolerance, in reference lengths.
CST_SURFACE_TOL = 1e-6


def check_cst_surface(cfg):
    """The CST ``dat_file`` is the mesh wall: same node count, every node on it.

    Catches a surface from one mesh level paired with a mesh from another.
    """
    import numpy as np
    from airfoilmesh.airfoil import read_dat

    from ...solver.mesh import read_wall_surface

    try:
        rows = read_dat(cfg.dat_path)
    except ValueError as exc:
        return [f"[geometry] dat_file could not be read: {exc}"]
    if np.array_equal(rows[0], rows[-1]):
        rows = rows[:-1]  # closed Selig loop repeats its TE row
    try:
        points, faces = read_wall_surface(cfg.mesh_path, cfg.case.design_markers)
    except (KeyError, ValueError) as exc:
        return [f"[geometry] dat_file could not be compared with the mesh wall: {exc}"]
    wall = points[sorted({n for f in faces for n in f}), :2]
    name = (os.path.basename(cfg.dat_path), os.path.basename(cfg.mesh_path))
    if len(wall) != len(rows):
        return [
            f"[geometry] dat_file {name[0]} has {len(rows)} surface points but "
            f"{name[1]} has {len(wall)} wall nodes: pair the surface with the mesh "
            f"level it was meshed from"
        ]
    tol = CST_SURFACE_TOL * cfg.case.reference.length
    gap = max(float(np.min(np.hypot(*(rows - p).T))) for p in wall)
    if gap > tol:
        return [
            f"[geometry] dat_file {name[0]} is up to {gap:.3g} from the {name[1]} "
            f"wall (tolerance {tol:.3g}): pair the surface with the mesh it "
            f"was meshed from"
        ]
    return []


def check_symmetry_pin_mesh(cfg):
    """The pinned plane is axis-aligned and holds at least one wall node."""
    from ...geometry.symmetry_pins import pinned_wall_nodes

    wall, sym = cfg.case.design_markers, cfg.case.markers_of("sym")
    try:
        nodes, _axis = pinned_wall_nodes(cfg.mesh_path, wall, sym)
    except (KeyError, ValueError) as exc:
        return [f"[geometry] pin_symmetry: {exc}"]
    if not nodes:
        return [
            f"[geometry] pin_symmetry = true, but no {list(wall)} node lies "
            f"on {list(sym)} in {os.path.basename(cfg.mesh_path)}; a "
            f"pin that holds nothing is a mistake"
        ]
    return []
