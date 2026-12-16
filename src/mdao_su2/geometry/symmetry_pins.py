"""Hold wall nodes that lie on a symmetry plane on that plane (``[geometry] pin_symmetry``).

On a half model the wall meets the symmetry plane at corner nodes (the
LE and TE on y = 0 of a 2D airfoil). A shape basis that does not vanish exactly there -- the paper's
control-point FFD box ends at x = 1.001 (Yang & Da Ronch 2018, Table 3), so its last
free column keeps a Bernstein weight of about 0.0099 at the TE -- lifts the corner
off the plane and kinks it. The MG3 primal then stalls on a residual floor that
scales with the lift.

The pin zeroes each such node's displacement normal to the plane, and the matching
derivative rows, inside the geometry component (``FFDGeoComp.nom_pin_points``,
``HicksHenneGeoComp.nom_pin_points``). Every consumer of the geometry output --
SU2, the snapshots, verification -- therefore sees the same surface. This module
finds the nodes and dispatches through the parameterization registry.
"""

import numpy as np

__all__ = ["pinned_wall_nodes", "symmetry_pinned_rows", "apply_symmetry_pin"]

#: SU2 boundary element VTK type -> node count (line, triangle, quadrilateral).
_BOUNDARY_NODES = {3: 2, 5: 3, 9: 4}
#: A symmetry plane is axis-aligned when its smallest coordinate extent is below
#: this fraction of its largest.
_PLANE_TOL = 1e-9


def _marker_nodes(markers, tags):
    nodes = set()
    for tag in tags:
        for element in markers[tag]:
            n = _BOUNDARY_NODES.get(element[0])
            if n is None:
                raise ValueError(f"{tag}: unsupported boundary element type {element[0]}")
            nodes.update(element[1 : 1 + n])
    return nodes


def pinned_wall_nodes(mesh_path, wall_markers, symmetry_markers):
    """``(sorted wall node ids on the plane, normal axis)``. The plane must be axis-aligned."""
    from ..solver.mesh import parse_su2_mesh

    points, _, markers = parse_su2_mesh(mesh_path)
    plane = _marker_nodes(markers, symmetry_markers)
    coords = np.array([points[g] for g in sorted(plane)], dtype=float)
    extent = np.ptp(coords, axis=0)
    axis = int(np.argmin(extent))
    if extent[axis] > _PLANE_TOL * max(1.0, float(np.max(extent))):
        raise ValueError(
            f"symmetry markers {list(symmetry_markers)} do not lie on one "
            f"axis-aligned plane (smallest coordinate extent {extent[axis]:.3e}); "
            f"[geometry] pin_symmetry supports x, y or z = const planes only"
        )
    wall = _marker_nodes(markers, wall_markers)
    return sorted(wall & plane), axis


def symmetry_pinned_rows(mesh_path, wall_markers, symmetry_markers, gid_order):
    """Rows of the gid-ordered wall surface that lie on the plane, and its normal axis."""
    nodes, axis = pinned_wall_nodes(mesh_path, wall_markers, symmetry_markers)
    nodes = set(nodes)
    rows = np.array([i for i, gid in enumerate(gid_order) if int(gid) in nodes], dtype=int)
    return rows, axis


def apply_symmetry_pin(geometry, builder, cfg):
    """Apply ``[geometry] pin_symmetry`` to the embedded wall point set.

    Call after the wall points are embedded. ``builder`` supplies the rank-local
    surface (``get_surface_points``) and the gid order of the whole wall
    (``gid_order``), as ``SU2Builder`` does. Returns the rank-local pinned row count.
    """
    if not cfg.geometry.pin_symmetry:
        return 0
    from mphys import MPhysVariables

    pt_name = MPhysVariables.Aerodynamics.Surface.Geometry.COORDINATES_OUTPUT

    wall, sym = cfg.case.design_markers, cfg.case.markers_of("sym")
    gid_order = np.asarray(builder.gid_order)
    rows, axis = symmetry_pinned_rows(cfg.mesh_path, wall, sym, gid_order)
    if rows.size == 0:
        raise ValueError(
            f"[geometry] pin_symmetry is on, but no {list(wall)} node lies "
            f"on {list(sym)}; a pin that holds nothing is a mistake"
        )
    reference = np.asarray(builder.get_surface_points(), dtype=float).reshape(-1, 3)
    if len(reference) == 0:
        rows = rows[:0]  # rank-0 surface partition: this rank embeds no points
    elif len(reference) != len(gid_order):
        raise ValueError(
            f"pin_symmetry needs the whole wall on one rank (SU2Builder partition); "
            f"this rank holds {len(reference)} of {len(gid_order)} points"
        )

    from .parameterizations import REGISTRY

    parameterization = cfg.geometry.parameterization
    spec = REGISTRY.get(parameterization)
    if spec is None or spec.pin is None:
        raise ValueError(f"[geometry] pin_symmetry does not support parameterization={parameterization!r}")
    spec.pin(geometry, pt_name, reference, rows, axis)
    return int(rows.size)
