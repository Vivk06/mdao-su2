"""Geometry artifacts of final and evaluation records: lattices, surfaces and wing description."""

import csv
import os

import numpy as np
from su2plot.vtu import read_su2_vtu, triangles, write_unstructured

from ...geometry.ffd import shape_functions
from ...geometry.parameterizations import PARAMETERIZATIONS, spec_for
from ...geometry.section_cut import section_cut


def _lines_for_lattice(shape):
    lines = []
    for axis in range(3):
        for index in np.ndindex(shape):
            if index[axis] + 1 < shape[axis]:
                other = list(index)
                other[axis] += 1
                a = np.ravel_multi_index(index, shape)
                b = np.ravel_multi_index(tuple(other), shape)
                lines.append([a, b])
    return lines


def ffd_lattice_pair(cfg, shape_dvs):
    """Return baseline and shape-function-deformed FFD control lattices."""
    base = cfg.ffd_lattice
    deformed = base.copy()
    dvs = np.asarray(shape_dvs if shape_dvs is not None else [], dtype=float)
    if not cfg.dv.shape.enabled or dvs.size == 0:
        # Twist moves the lattice through pyGeo's reference axis, not through
        # shape functions; the deformed lattice here shows shape DVs only.
        return base, deformed
    shapes = shape_functions(cfg.dv.shape, base.shape)
    if len(dvs) != len(shapes):
        raise ValueError(f"{len(dvs)} shape DVs for {len(shapes)} FFD shapes")
    for value, function in zip(dvs, shapes):
        for flat_index, direction in function.items():
            ijk = np.unravel_index(flat_index, base.shape[:3])
            deformed[ijk] += value * np.asarray(direction)
    return base, deformed


def write_lattice_vtu(path, lattice):
    """Write an FFD lattice ``(ni, nj, nk, 3)`` as VTK line cells along i, j and k."""
    _write_lines(path, lattice, _lines_for_lattice(lattice.shape[:3]))
    return path


def _write_lines(path, points, lines, point_data=None):
    write_unstructured(
        path, np.asarray(points).reshape(-1, 3), lines, np.full(len(lines), 3, dtype=int), point_data=point_data
    )


def write_parameterization_artifacts(cfg, geometry_dir, surface, shape_dvs, baseline_surface=None):
    """Write this design's control geometry, or a labelled visualization guide.

    One file per evaluation folder, drawn at that folder's design: the
    baseline folder holds the baseline indicator, every other folder its own.
    Returns the file name, or None.
    """
    return ARTIFACT_WRITERS[spec_for(cfg).kind](cfg, geometry_dir, surface, shape_dvs, baseline_surface)


def write_ffd_artifacts(cfg, geometry_dir, surface, shape_dvs, baseline_surface=None):
    """The deformed FFD lattice at this design."""
    _base, deformed = ffd_lattice_pair(cfg, shape_dvs)
    write_lattice_vtu(os.path.join(geometry_dir, "ffd_box.vtu"), deformed)
    return "ffd_box.vtu"


def _wall_points(surface):
    """The wall as the ``(n, 3)`` point set the geometry components receive."""
    points = np.asarray(surface, dtype=float)
    return np.column_stack([points, np.zeros(len(points))]) if points.shape[1] == 2 else points


def write_cst_artifacts(cfg, geometry_dir, surface, shape_dvs, baseline_surface=None):
    """CST coefficient stations on this design's surface.

    ``surface_side`` is pyGeo's own split of the baseline wall: 1 upper,
    0 lower, -1 closer to the blunt trailing-edge line than to either side.
    """
    # Lazy: the geometry module imports OpenMDAO and pyGeo, which snapshots do not otherwise need.
    from ...geometry.cst import classify_wall

    reference = _wall_points(baseline_surface if baseline_surface is not None else surface)
    cur = _wall_points(surface)
    side = classify_wall(cfg.dat_path, cfg.geometry.n_cst, reference)
    # Stations identify coefficient positions on this design's surface;
    # they are a guide, not a control mesh.
    order = np.argsort(reference[:, 0])
    lines = [[int(order[i]), int(order[i + 1])] for i in range(len(order) - 1)]
    station = (reference[:, 0] - reference[:, 0].min()) / max(np.ptp(reference[:, 0]), 1e-30)
    data = {"coefficient_station": station, "surface_side": side}
    _write_lines(os.path.join(geometry_dir, "cst_stations.vtu"), cur, lines, data)
    return "cst_stations.vtu"


def write_hicks_henne_artifacts(cfg, geometry_dir, surface, shape_dvs, baseline_surface=None):
    """Hicks-Henne bump segments from the baseline wall to this design's wall.

    The upper and lower branches are the component's own split of the baseline
    wall: ``geometry/hicks_henne.py::classify_wall`` on the wall nodes and the
    wall-marker connectivity read from the mesh.
    """
    # Lazy: the geometry module imports OpenMDAO and pyGeo, which snapshots do not otherwise need.
    from ...geometry.hicks_henne import classify_wall, compute_bump_locations
    from ...solver.mesh import wall_segments

    ref = _wall_points(baseline_surface if baseline_surface is not None else surface)
    cur = _wall_points(surface)
    segments = wall_segments(cfg.mesh_path, cfg.case.design_markers)
    _, upper = classify_wall(ref, ref, segments)
    # Each bump is a segment at its station from the baseline wall to this
    # design's wall, so a deformed design's file differs from the baseline's.
    loc = compute_bump_locations(cfg.dv.shape.n_dv, cfg.dv.shape.distribution)
    x0, chord = float(ref[:, 0].min()), max(float(np.ptp(ref[:, 0])), 1e-30)
    guide_points, lines, dv_index, side, width = [], [], [], [], []
    for is_upper, label in ((True, 1), (False, 0)):
        if not is_upper and cfg.dv.shape.upper_only:
            continue
        branch = upper if is_upper else ~upper
        for i, loc_i in enumerate(loc):
            x = x0 + loc_i * chord
            y_ref = np.interp(x, ref[branch, 0], ref[branch, 1])
            y_cur = np.interp(x, cur[branch, 0], cur[branch, 1])
            a = len(guide_points)
            guide_points.extend([[x, y_ref, 0.0], [x, y_cur, 0.0]])
            lines.append([a, a + 1])
            dv_index.extend([i, i])
            side.extend([label, label])
            width.extend([cfg.dv.shape.bump_width] * 2)
    pdata = {"dv_index": np.asarray(dv_index), "surface_side": np.asarray(side), "bump_width": np.asarray(width)}
    _write_lines(os.path.join(geometry_dir, "hicks_henne_bumps.vtu"), guide_points, lines, pdata)
    return "hicks_henne_bumps.vtu"


#: Writer of each kind's per-evaluation control geometry, keyed like ``PARAMETERIZATIONS``.
ARTIFACT_WRITERS = {
    "ffd": write_ffd_artifacts,
    "cst": write_cst_artifacts,
    "hicks_henne": write_hicks_henne_artifacts,
}

assert set(ARTIFACT_WRITERS) == set(PARAMETERIZATIONS), "ARTIFACT_WRITERS keys must equal PARAMETERIZATIONS"


def surface_metrics(surface, segments=None):
    """2-D surface metrics of the wall; 3-D-only quantities remain null.

    ``segments`` is the wall-marker connectivity as index pairs into the rows of
    ``surface`` (``solver/mesh.py::wall_segments``). The upper and lower
    branches are ``geometry/hicks_henne.py::classify_wall``'s split, the one the
    Hicks-Henne component uses; without ``segments`` the chord line decides,
    which misplaces points of a cambered wall. Each branch is sorted by x
    before the thickness is interpolated.
    """
    from ...geometry.hicks_henne import classify_wall

    empty = {"chord": None, "area": None, "maximum_thickness": None, "thickness_to_chord": None}
    if surface is None:
        return empty
    p = _wall_points(np.asarray(surface, dtype=float).reshape(-1, np.asarray(surface).shape[-1]))
    if np.ptp(p[:, 2]) > 1e-12:
        return {**empty, "chord": float(np.ptp(p[:, 0]))}
    _, upper = classify_wall(p, p, segments)
    if upper.all() or not upper.any():
        # A half-model wall has one branch; the symmetry plane is not on it.
        return {**empty, "chord": float(np.ptp(p[:, 0]))}
    x = np.unique(p[:, 0])

    def branch(mask):
        order = np.argsort(p[mask, 0], kind="stable")
        return p[mask, 0][order], p[mask, 1][order]

    thickness = np.interp(x, *branch(upper)) - np.interp(x, *branch(~upper))
    chord = float(np.ptp(x))
    return {
        "chord": chord,
        "area": float(np.trapezoid(thickness, x)),
        "maximum_thickness": float(np.max(thickness)),
        "thickness_to_chord": float(np.max(thickness) / chord) if chord else None,
    }


#: Geometry DVs recorded beside the constraints, with their units.
DESIGN_UNITS = {"twist": "deg"}


def geometry_record(constraints, surface, segments=None):
    """The ``geometry_constraints`` block of ``call_summary.json``.

    Surface metrics (``segments`` as in :func:`surface_metrics`), every
    registered geometric constraint value, and the non-shape geometry DVs with
    their units.
    """
    values, design = {}, {}
    for name, value in sorted((constraints or {}).items()):
        values_list = [float(v) for v in np.asarray(value).reshape(-1)]
        if name in DESIGN_UNITS:
            design[name] = {"value": values_list, "units": DESIGN_UNITS[name]}
        else:
            values[name] = values_list
    return {"surface": surface_metrics(surface, segments), "constraints": values, "design_variables": design}


def write_wing_description(path, surface_vtu, n_sections=11):
    """Cut a triangulated 3-D wall at span (y) stations for a compact report.

    The wings span y with lift along z. Twist is positive nose-up (LE toward
    +z), the twist DV's sign; thickness is measured normal to the chord line.
    """
    data = read_su2_vtu(surface_vtu)
    p = np.asarray(data["points"], dtype=float)
    faces = triangles(data)
    y0, y1 = float(np.min(p[:, 1])), float(np.max(p[:, 1]))
    # Inset the root plane: a root node a round-off above y0 (3e-42 on a
    # half-wing LE) is otherwise missed. A rounded tip stays a counted failure.
    ys = np.linspace(y0 + 1e-6 * (y1 - y0), y1, n_sections)
    rows, failures = [], 0
    for y in ys:
        try:
            cut = section_cut(p, faces, y)
        except ValueError:
            cut = np.empty((0, 2))
        if len(cut) < 3:
            rows.append([y] + [np.nan] * 8)
            failures += 1
            continue
        x, z = cut[:, 0], cut[:, 1]
        le, te = float(x.min()), float(x.max())
        le_z = float(np.mean(z[np.isclose(x, le)]))
        te_z = float(np.mean(z[np.isclose(x, te)]))
        chord = float(np.hypot(te - le, te_z - le_z))
        if not chord:
            rows.append([y] + [np.nan] * 8)
            failures += 1
            continue
        twist = float(np.degrees(np.arctan2(le_z - te_z, te - le)))
        # Chord-frame coordinates: s along the chord, h normal to it (+z side).
        cx, cz = (te - le) / chord, (te_z - le_z) / chord
        s = (x - le) * cx + (z - le_z) * cz
        h = (z - le_z) * cx - (x - le) * cz
        upper = h >= 0.0
        thickness = np.nan
        if upper.any() and (~upper).any():
            grid = np.linspace(0.0, float(s.max()), 201)
            iu, il = np.argsort(s[upper]), np.argsort(s[~upper])
            thickness = float(
                np.max(np.interp(grid, s[upper][iu], h[upper][iu]) - np.interp(grid, s[~upper][il], h[~upper][il]))
            )
        rows.append([y, np.nan, chord, thickness, thickness / chord, le, te, twist, np.nan])
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "span_location",
                "planform_area_contribution",
                "chord",
                "maximum_thickness",
                "thickness_to_chord",
                "le_x",
                "te_x",
                "twist_deg",
                "dihedral_deg",
            ]
        )
        writer.writerows(rows)
    return failures
