#!/usr/bin/env python
"""SU2 solver mesh topology, coordinates and design-mesh artifacts."""

import os
import tempfile
from collections import Counter

import numpy as np


def read_mesh_header(mesh_path):
    """Dimensionality, sizes and marker inventory via header-only streaming (no full parse)."""
    header = {"ndim": None, "npoin": None, "nelem": None, "markers": {}}
    with open(mesh_path) as fh:

        def skip(n):
            for _ in range(n):
                next(fh, None)

        for line in fh:
            line = line.strip()
            if line.startswith("NDIME="):
                header["ndim"] = int(line.split("=")[1])
            elif line.startswith("NPOIN="):
                # NPOIN can carry trailing tokens in some writers; take the first.
                header["npoin"] = int(line.split("=")[1].split()[0])
                skip(header["npoin"])
            elif line.startswith("NELEM="):
                header["nelem"] = int(line.split("=")[1].split()[0])
                skip(header["nelem"])
            elif line.startswith("MARKER_TAG="):
                # Names are transcribed EXACTLY -- ONERA M6 ships a marker
                # spelled YNORMAL_FACE while its siblings are plural, and the
                tag = line.split("=", 1)[1].strip()
                nxt = next(fh, "")
                n = int(nxt.split("=")[1]) if "MARKER_ELEMS" in nxt else 0
                header["markers"][tag] = n
                skip(n)
            elif line.startswith("FFD_NBOX="):
                break  # the FFD tail: nothing past here is mesh
    return header


#: Node count of each SU2 element type (VTK numbering) in a ``.su2`` mesh.
NODES_OF_TYPE = {3: 2, 5: 3, 9: 4, 10: 4, 12: 8, 13: 6, 14: 5}


def scan_mesh(path, want_elements=False):
    """Header and sections of a ``.su2`` mesh: ``(ndim, npoin, markers, elements)``.

    ``markers`` is ``{name: node ids}``. ``elements`` is ``[(type, nodes)]`` when
    ``want_elements``, else ``[]``. Raises ``ValueError`` for a multizone mesh or one
    without an ``NPOIN`` block.
    """
    ndim = npoin = None
    markers, elements = {}, []
    with open(path) as stream:
        line = stream.readline()
        while line:
            key, _, rest = line.partition("=")
            key = key.strip()
            if key in ("NZONE", "IZONE"):
                raise ValueError(f"{path}: multizone mesh (NZONE) is not supported")
            if key == "NDIME":
                ndim = int(rest.split()[0])
            elif key == "NELEM":
                for _ in range(int(rest.split()[0])):
                    tokens = stream.readline().split()
                    if want_elements:
                        kind = int(tokens[0])
                        elements.append((kind, [int(t) for t in tokens[1 : 1 + NODES_OF_TYPE[kind]]]))
            elif key == "NPOIN":
                npoin = int(rest.split()[0])
                for _ in range(npoin):
                    stream.readline()
            elif key == "MARKER_TAG":
                name = rest.strip()
                count_key, _, count = stream.readline().partition("=")
                if count_key.strip() != "MARKER_ELEMS":
                    raise ValueError(f"{path}: MARKER_TAG {name} lacks MARKER_ELEMS")
                nodes = []
                for _ in range(int(count.split()[0])):
                    tokens = stream.readline().split()
                    nodes.extend(int(t) for t in tokens[1 : 1 + NODES_OF_TYPE[int(tokens[0])]])
                markers[name] = nodes
            line = stream.readline()
    if npoin is None or ndim is None:
        raise ValueError(f"{path}: no NDIME or NPOIN block")
    return ndim, npoin, markers, elements


def read_point_rows(path, ndim, npoin):
    """The ``(npoin, ndim)`` coordinates of a ``.su2`` mesh's NPOIN block."""
    with open(path) as stream:
        for line in stream:
            if line.partition("=")[0].strip() == "NPOIN":
                return np.array([[float(t) for t in stream.readline().split()[:ndim]] for _ in range(npoin)])
    raise ValueError(f"{path}: no NPOIN block")


def write_mesh_with_coordinates(case_mesh_path, coords, out_path):
    """Write the case mesh with the coordinates of its ``NPOIN`` block replaced.

    Every other line (elements, markers, each point's trailing global index) is
    copied verbatim; text only, no SU2. ``coords`` is ``(npoin, ndim)``. Raises
    ``ValueError`` for a multizone mesh or one without ``NPOIN``, ``RuntimeError``
    when ``coords`` does not match the block.
    """
    ndim, npoin, _, _ = scan_mesh(case_mesh_path)
    if tuple(coords.shape) != (npoin, ndim):
        raise RuntimeError(
            f"coordinates {tuple(coords.shape)} do not match the case mesh NPOIN {npoin} and NDIME {ndim}"
        )
    with open(case_mesh_path) as source, open(out_path, "w") as sink:
        for line in source:
            sink.write(line)
            if line.partition("=")[0].strip() == "NPOIN":
                for i in range(npoin):
                    tail = " ".join(source.readline().split()[ndim:])
                    sink.write(" ".join(repr(float(v)) for v in coords[i]) + (" " + tail if tail else "") + "\n")


def read_points(fh, npoin, ndim):
    """``(n, 3)`` coordinates of the next ``npoin`` rows of ``fh``, keyed by point ID.

    Each row's last token, the point ID, is its index; a 2D row may
    carry a zero z column before it, and a row without an ID takes its row
    index. IDs a non-contiguous mesh skips stay NaN, and 2D rows get
    z = 0.
    """
    ids = np.empty(npoin, dtype=int)
    xyz = np.zeros((npoin, 3))
    for row in range(npoin):
        parts = next(fh).split()
        xyz[row, :ndim] = [float(v) for v in parts[:ndim]]
        ids[row] = int(parts[-1]) if len(parts) > ndim else row
    points = np.full((int(ids.max()) + 1 if npoin else 0, 3), np.nan)
    points[ids] = xyz
    return points


def read_wall_surface(mesh_path, wall_markers):
    """``(points (n,3), faces list[tuple[int]])`` for the named markers. Streamed, skips volume elements.

    Faces are 2D lines (VTK 3), triangles (5) or quadrilaterals (9).
    """
    wanted = set(wall_markers)
    ndim = 3
    points = None
    faces = []
    found = set()
    with open(mesh_path) as fh:

        def skip(n):
            for _ in range(n):
                next(fh, None)

        for line in fh:
            line = line.strip()
            if line.startswith("NDIME="):
                ndim = int(line.split("=")[1])
            elif line.startswith("NPOIN="):
                points = read_points(fh, int(line.split("=")[1].split()[0]), ndim)
            elif line.startswith("NELEM="):
                skip(int(line.split("=")[1].split()[0]))
            elif line.startswith("MARKER_TAG="):
                tag = line.split("=", 1)[1].strip()
                nxt = next(fh, "")
                n = int(nxt.split("=")[1]) if "MARKER_ELEMS" in nxt else 0
                if tag in wanted:
                    found.add(tag)
                    for _ in range(n):
                        parts = next(fh).split()
                        # col 0 is the VTK element type (5 tri, 9 quad); the
                        # node ids follow.  Trailing element-id columns exist in
                        etype = int(parts[0])
                        nn = {3: 2, 5: 3, 9: 4}.get(etype)
                        if nn is None:
                            raise ValueError(f"{tag}: unsupported surface element type {etype}")
                        faces.append(tuple(int(p) for p in parts[1 : 1 + nn]))
                else:
                    skip(n)
            elif line.startswith("FFD_NBOX="):
                break
    missing = wanted - found
    if missing:
        raise KeyError(f"markers not in {mesh_path}: {sorted(missing)}")
    return points, faces


def parse_su2_mesh(mesh_path):
    """Parse an SU2 mesh file. Returns (points, elements, markers).

    ``points`` is ``{gid: (x, y)}`` for 2D or ``{gid: (x, y, z)}`` for 3D.
    ``elements`` is ``[(vtk_type, node0, node1, ..., eid), ...]``.
    ``markers``  is ``{tag: [(vtk_type, node0, ..., eid), ...]}``.
    """
    with open(mesh_path) as f:
        lines = f.readlines()

    ndim = 2
    points = {}
    elements = []
    markers = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("NDIME="):
            ndim = int(line.split("=")[1])
            i += 1
        elif line.startswith("NPOIN="):
            npoin = int(line.split("=")[1].split()[0])
            for j in range(npoin):
                parts = lines[i + 1 + j].split()
                gid = int(parts[-1])
                if ndim == 3:
                    points[gid] = (float(parts[0]), float(parts[1]), float(parts[2]))
                else:
                    points[gid] = (float(parts[0]), float(parts[1]))
            i += 1 + npoin
        elif line.startswith("NELEM="):
            nelem = int(line.split("=")[1].split()[0])
            for j in range(nelem):
                parts = lines[i + 1 + j].split()
                elements.append(tuple(int(p) for p in parts))
            i += 1 + nelem
        elif line.startswith("MARKER_TAG="):
            tag = line.split("=")[1].strip()
            nme = int(lines[i + 1].split("=")[1])
            elems = []
            for j in range(nme):
                parts = lines[i + 2 + j].split()
                elems.append(tuple(int(p) for p in parts))
            markers[tag] = elems
            i += 2 + nme
        else:
            i += 1
    return points, elements, markers


def list_marker_names(marker_name):
    """``marker_name`` (one ``str`` or a sequence of names) as a list of names."""
    return [marker_name] if isinstance(marker_name, str) else list(marker_name)


def collect_line_elements(markers, marker_name):
    """Line elements of one marker or of several joined (``str`` or sequence)."""
    names = list_marker_names(marker_name)
    missing = [n for n in names if n not in markers]
    if missing:
        raise KeyError(f"marker(s) {missing} not in mesh; it has {sorted(markers)}")
    return [e for n in names for e in markers[n]]


def wall_segments(mesh_path, marker_name):
    """Line elements of the wall as pairs of positions in the gid-sorted wall nodes.

    The positions index ``extract_baseline_surface`` rows, the layout the
    geometry components receive as the wall point set.
    """
    _, _, markers = parse_su2_mesh(mesh_path)
    elements = collect_line_elements(markers, marker_name)
    position = {node: i for i, node in enumerate(sorted({n for e in elements for n in e[1:3]}))}
    return [(position[e[1]], position[e[2]]) for e in elements]


def extract_baseline_surface(mesh_path, marker_name):
    """Extract baseline surface coordinates in gid-sorted order (x_aero layout).

    ``marker_name`` is one marker or a sequence of markers; none is assumed.
    """
    points, _, markers = parse_su2_mesh(mesh_path)
    nodes = set()
    for e in collect_line_elements(markers, marker_name):
        nodes.add(e[1])
        nodes.add(e[2])
    gid_sorted = sorted(nodes)
    return np.array([points[g] for g in gid_sorted])


# VTK element type → number of nodes (volume + surface types used by SU2)
_VTK_NODES = {
    3: 2,
    5: 3,
    9: 4,  # line, triangle, quad
    10: 4,
    12: 8,
    13: 6,
    14: 5,  # tet, hex, wedge, pyramid
}


def write_deformed_su2_from_vtu(reference_path, vtu_path, output_path):
    """Write a deformed SU2 mesh using a flow VTU's point coordinates.

    The reference supplies topology, marker metadata, and explicit point IDs.
    SU2's VTU writer keeps the mesh-row ordering but does not export those IDs,
    so this function replaces coordinates row by row and preserves every token
    after the coordinate columns.
    """
    from su2plot.vtu import read_su2_vtu

    with open(reference_path) as stream:
        lines = stream.readlines()
    data = read_su2_vtu(vtu_path)
    coordinates = np.asarray(data["points"])

    ndim = None
    point_start = None
    point_count = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("NDIME="):
            ndim = int(stripped.split("=", 1)[1])
        elif stripped.startswith("NPOIN="):
            if point_start is not None:
                raise ValueError(f"{reference_path}: multiple NPOIN sections are unsupported")
            point_count = int(stripped.split("=", 1)[1].split()[0])
            point_start = index + 1

    if ndim not in (2, 3) or point_start is None:
        raise ValueError(f"{reference_path}: missing valid NDIME/NPOIN header")
    if coordinates.ndim != 2 or coordinates.shape[0] != point_count or coordinates.shape[1] < ndim:
        raise ValueError(
            f"mesh point mismatch: {reference_path} has {point_count} {ndim}D points; "
            f"{vtu_path} has shape {coordinates.shape}"
        )

    rewritten = list(lines)
    point_ids = set()
    point_rows = {}
    for row in range(point_count):
        index = point_start + row
        tokens = lines[index].split()
        if len(tokens) < ndim + 1:
            raise ValueError(f"{reference_path}: point row {row} lacks an explicit point ID")
        # The ID is the last token: some 2D meshes (RAE 2822) carry a zero
        # third coordinate column before it, as parse_su2_mesh also assumes.
        try:
            point_id = int(tokens[-1])
        except ValueError as exc:
            raise ValueError(f"{reference_path}: invalid point ID on row {row}") from exc
        if point_id in point_ids:
            raise ValueError(f"{reference_path}: duplicate point ID {point_id}")
        point_ids.add(point_id)
        point_rows[point_id] = row
        coords = " ".join(f"{value:.17g}" for value in coordinates[row, :ndim])
        rewritten[index] = f"{coords} {' '.join(tokens[ndim:])}\n"

    _points, elements, _markers = parse_su2_mesh(reference_path)
    reference_cells = Counter()
    for element in elements:
        vtk_type = element[0]
        node_count = _VTK_NODES.get(vtk_type)
        if node_count is None:
            raise ValueError(f"{reference_path}: unsupported element type {vtk_type}")
        node_rows = tuple(sorted(point_rows[node] for node in element[1 : 1 + node_count]))
        reference_cells[(vtk_type, node_rows)] += 1
    if "cells" not in data or "cell_types" not in data:
        raise ValueError(f"{vtu_path}: volume topology is unavailable")
    vtu_cells = Counter(
        (int(vtk_type), tuple(sorted(int(node) for node in cell)))
        for vtk_type, cell in zip(data["cell_types"], data["cells"])
    )
    if vtu_cells != reference_cells:
        raise ValueError(f"mesh topology mismatch between {reference_path} and {vtu_path}")

    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=output_dir, delete=False) as stream:
            temporary = stream.name
            stream.writelines(rewritten)
        os.replace(temporary, output_path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.remove(temporary)


# ASCII restart coordinates and atomic design-mesh rewrite.


def read_restart_coordinates(path, ndim):
    """Coordinates ``(npoin, ndim)`` of an SU2 ASCII restart, ordered by ``PointID``.

    Columns are found by header name (``"PointID"``, ``"x"``, ``"y"``, ``"z"``).
    Raises ``RuntimeError`` when a name is missing or the PointIDs are not exactly
    ``0..npoin-1``.
    """
    with open(path) as stream:
        names = [n.strip().strip('"').strip() for n in stream.readline().split(",")]
    wanted = ["PointID", "x", "y", "z"][: ndim + 1]
    missing = [n for n in wanted if n not in names]
    if missing:
        raise RuntimeError(f"restart {path} lacks columns {missing}; header {names[:6]}")
    data = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=[names.index(n) for n in wanted], ndmin=2)
    data = data[np.argsort(data[:, 0], kind="stable")]
    if not np.array_equal(data[:, 0], np.arange(len(data))):
        raise RuntimeError(
            f"restart {path}: PointIDs are not exactly 0..{len(data) - 1} "
            f"({len(data)} rows, first {data[:3, 0]}, last {data[-3:, 0]})"
        )
    return data[:, 1:]


def build_design_mesh(case_mesh, restart_path, out_path, x_aero, gid_order, wall_markers):
    """Rank 0: case mesh text with the restart coordinates, checked, at ``out_path``."""
    ndim = scan_mesh(case_mesh)[0]
    if not os.path.isfile(restart_path):
        raise RuntimeError(f"SU2 wrote no ASCII restart at {restart_path}")
    coords = read_restart_coordinates(restart_path, ndim)
    temporary = out_path + ".tmp"
    try:
        write_mesh_with_coordinates(case_mesh, coords, temporary)
        check_design_mesh(temporary, case_mesh, x_aero, gid_order, wall_markers)
        os.replace(temporary, out_path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return out_path


WALL_NODE_TOLERANCE = 1.0e-8


def signed_areas(coords, elements):
    """Signed area of each 2D triangle or quad."""
    areas = np.zeros(len(elements))
    for k, (kind, nodes) in enumerate(elements):
        if kind in (5, 9):
            x, y = coords[nodes, 0], coords[nodes, 1]
            areas[k] = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return areas


def check_design_mesh(mesh_path, case_mesh_path, x_aero, gid_order, wall_markers):
    """Validate a design mesh on one rank; raise ``RuntimeError`` naming the failed check.

    Checks: NPOIN equals the case mesh's; all coordinates are finite; every node of the
    ``wall_markers`` (ids from the case mesh) equals ``x_aero`` mapped through
    ``gid_order`` within ``WALL_NODE_TOLERANCE``; in 2D no triangle or quad changes the
    sign of its signed area relative to the case mesh (the count of inverted cells is
    reported). The area check is skipped in 3D.
    """
    ndim, npoin, markers, _ = scan_mesh(case_mesh_path)
    ndim_new, npoin_new, _, _ = scan_mesh(mesh_path)
    if (ndim_new, npoin_new) != (ndim, npoin):
        raise RuntimeError(
            f'design mesh check "NPOIN": {npoin_new} points in {ndim_new}D, case mesh {npoin} in {ndim}D'
        )
    new = read_point_rows(mesh_path, ndim, npoin)
    if not np.all(np.isfinite(new)):
        raise RuntimeError(f'design mesh check "finite": {int(np.sum(~np.isfinite(new)))} non-finite coordinates')

    x_aero = np.asarray(x_aero).reshape(-1)
    gid_pos = {gid: i for i, gid in enumerate(gid_order)}
    worst, worst_node = 0.0, None
    for name in wall_markers:
        if name not in markers:
            raise RuntimeError(
                f'design mesh check "wall": marker {name!r} is not in the case mesh (markers {sorted(markers)})'
            )
        for node in set(markers[name]):
            if node not in gid_pos:
                raise RuntimeError(f'design mesh check "wall": node {node} of {name} is not in gid_order')
            pos = ndim * gid_pos[node]
            miss = float(np.max(np.abs(new[node] - x_aero[pos : pos + ndim])))
            if miss > worst:
                worst, worst_node = miss, node
    if worst > WALL_NODE_TOLERANCE:
        raise RuntimeError(
            f'design mesh check "wall": worst wall-node miss {worst:.3e} '
            f"at node {worst_node} exceeds {WALL_NODE_TOLERANCE:.0e}"
        )

    if ndim == 2:
        elements = scan_mesh(case_mesh_path, want_elements=True)[3]
        before = signed_areas(read_point_rows(case_mesh_path, ndim, npoin), elements)
        inverted = int(np.sum(before * signed_areas(new, elements) <= 0.0))
        if inverted:
            raise RuntimeError(
                f'design mesh check "cell orientation": {inverted} of '
                f"{len(elements)} cells changed the sign of their area"
            )
