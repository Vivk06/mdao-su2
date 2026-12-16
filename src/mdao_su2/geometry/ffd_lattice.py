"""FFD lattices: construction, reading from .su2 meshes, Plot3D files, and checks against the mesh.

See CSurfaceMovement.cpp ReadFFDInfo / CFreeFormDefBox SetControlPoints_Parallelepiped for the .su2 box format.
"""

import atexit
import functools
import os
import shutil
import tempfile
from dataclasses import dataclass, field

import numpy as np

SPACINGS = ("uniform", "cosine")


def _stations(n, lo, hi, spacing, le_te=None):
    if spacing == "uniform":
        return np.linspace(lo, hi, n)
    if spacing == "cosine":
        if le_te is None:
            raise ValueError("cosine spacing needs le_te = [x_le, x_te]; none is assumed")
        theta = np.linspace(0, np.pi, n - 2)
        interior = (1.0 - np.cos(theta)) / 2.0
        interior = le_te[0] + (le_te[1] - le_te[0]) * interior
        return np.concatenate([[lo], interior, [hi]])
    raise ValueError(f"spacing={spacing!r} must be one of {list(SPACINGS)}")


def airfoil_box(
    nx, spacing, zspan, x_bounds=None, y_bounds=None, x_margin=None, y_margin=None, coords=None, le_te=None
):
    if x_margin is not None or y_margin is not None:
        if coords is None or x_margin is None or y_margin is None:
            raise ValueError("margins need x_margin, y_margin and the section coords")
        c = np.asarray(coords, dtype=float)
        x_bounds = (c[:, 0].min() - x_margin, c[:, 0].max() + x_margin)
        y_bounds = (c[:, 1].min() - y_margin, c[:, 1].max() + y_margin)
    if x_bounds is None or y_bounds is None:
        raise ValueError("airfoil_box needs x_bounds and y_bounds, or margins")
    if nx < 2:
        raise ValueError("nx must be >= 2")
    xline = _stations(nx, x_bounds[0], x_bounds[1], spacing, le_te)
    X = np.zeros((nx, 2, 2))
    Y = np.zeros((nx, 2, 2))
    Z = np.zeros((nx, 2, 2))
    for i in range(nx):
        for j in range(2):
            for k in range(2):
                X[i, j, k] = xline[i]
                Y[i, j, k] = y_bounds[0] if j == 0 else y_bounds[1]
                Z[i, j, k] = -zspan if k == 0 else zspan
    return X, Y, Z


def wing_box(nx, n_span, nz, x_bounds, y_bounds, z_bounds, spacing="uniform"):
    if min(nx, n_span, nz) < 2:
        raise ValueError("nx, n_span and nz must each be >= 2")
    if spacing != "uniform":
        raise ValueError('wing_box supports spacing="uniform" only')
    xs = np.linspace(x_bounds[0], x_bounds[1], nx)
    ys = np.linspace(y_bounds[0], y_bounds[1], n_span)
    zs = np.linspace(z_bounds[0], z_bounds[1], nz)
    return np.meshgrid(xs, ys, zs, indexing="ij")


#: Plot3D corner order of an FFD box: ``i`` fastest, then ``j``, then ``k``.
BOX_CORNER_ORDER = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1))

#: Decimals kept when a box is printed as TOML (``box_toml``); far below the 1e-10 lattice check.
BOX_TOML_DECIMALS = 12


def validate_box(corners, counts, stations=None):
    """Check an inline FFD box definition; return ``(corners, counts, stations)``.

    ``corners`` are 8 points in ``BOX_CORNER_ORDER``, ``counts`` the control points
    per axis (each >= 2), ``stations`` an optional ``(s_i, s_j, s_k)`` of normalized
    positions (``None`` entries are uniform). The result holds the corners as an
    ``(8, 3)`` array and the stations as three tuples with the uniform ones
    expanded. Raises ``ValueError`` naming the first rule broken, including a
    hexahedron that is degenerate or twisted (its trilinear Jacobian must have one
    nonzero sign at all 8 corners; a left-handed box such as the SU2 tutorial's is
    accepted, as pyGeo reads it).
    """
    try:
        c = np.asarray(corners, dtype=float)
    except TypeError, ValueError:
        raise ValueError(f"corners must be 8 points of 3 numbers, got {corners!r}") from None
    if c.shape != (8, 3):
        raise ValueError(f"corners must be 8 points of 3 numbers (Plot3D corner order), got shape {list(c.shape)}")
    if not np.all(np.isfinite(c)):
        raise ValueError("corners must be finite")
    if not isinstance(counts, (list, tuple)) or len(counts) != 3:
        raise ValueError(f"counts must be [ni, nj, nk], got {counts!r}")
    if not all(isinstance(n, int) and not isinstance(n, bool) for n in counts):
        raise ValueError(f"counts must be integers, got {list(counts)!r}")
    if min(counts) < 2:
        raise ValueError(f"counts must each be >= 2, got {list(counts)}")
    counts = tuple(int(n) for n in counts)
    stations = tuple(stations) if stations is not None else (None, None, None)
    if len(stations) != 3:
        raise ValueError("stations must give one entry per axis (i, j, k)")
    out = []
    for axis, s, n in zip("ijk", stations, counts):
        if s is None:
            out.append(tuple(float(v) for v in np.linspace(0.0, 1.0, n)))
            continue
        try:
            arr = np.asarray(s, dtype=float)
        except TypeError, ValueError:
            raise ValueError(f"stations_{axis} must be a list of numbers, got {s!r}") from None
        if arr.shape != (n,):
            raise ValueError(f"stations_{axis} has {arr.size} entries but counts[{'ijk'.index(axis)}] = {n}")
        if arr[0] != 0.0 or arr[-1] != 1.0:
            raise ValueError(f"stations_{axis} must start at 0 and end at 1, got {arr[0]} .. {arr[-1]}")
        if not np.all(np.diff(arr) > 0.0):
            raise ValueError(f"stations_{axis} must be strictly increasing")
        out.append(tuple(float(v) for v in arr))
    dets = [np.linalg.det(_box_jacobian(c, u, v, w)) for u, v, w in BOX_CORNER_ORDER]
    if not (all(d > 0.0 for d in dets) or all(d < 0.0 for d in dets)):
        raise ValueError(
            "corners do not form a non-degenerate hexahedron in Plot3D corner order (i fastest, then j, then k): "
            f"the Jacobian determinant must have one sign at all 8 corners, got {[float(f'{d:.3g}') for d in dets]}"
        )
    return c, counts, tuple(out)


def _box_jacobian(c, u, v, w):
    """``d(point)/d(u, v, w)`` of the trilinear map of the corners, one edge direction per row."""
    q = c.reshape(2, 2, 2, 3, order="F")  # q[a, b, d] is corner (a, b, d)
    du = (1 - v) * (1 - w) * (q[1, 0, 0] - q[0, 0, 0]) + v * (1 - w) * (q[1, 1, 0] - q[0, 1, 0])
    du += (1 - v) * w * (q[1, 0, 1] - q[0, 0, 1]) + v * w * (q[1, 1, 1] - q[0, 1, 1])
    dv = (1 - u) * (1 - w) * (q[0, 1, 0] - q[0, 0, 0]) + u * (1 - w) * (q[1, 1, 0] - q[1, 0, 0])
    dv += (1 - u) * w * (q[0, 1, 1] - q[0, 0, 1]) + u * w * (q[1, 1, 1] - q[1, 0, 1])
    dw = (1 - u) * (1 - v) * (q[0, 0, 1] - q[0, 0, 0]) + u * (1 - v) * (q[1, 0, 1] - q[1, 0, 0])
    dw += (1 - u) * v * (q[0, 1, 1] - q[0, 1, 0]) + u * v * (q[1, 1, 1] - q[1, 1, 0])
    return np.array([du, dv, dw])


def box_lattice(corners, counts, stations=None):
    """Control points ``(ni, nj, nk, 3)`` of an inline box: the trilinear map of the corners at the station products."""
    c, counts, stations = validate_box(corners, counts, stations)
    q = c.reshape(2, 2, 2, 3, order="F")
    u, v, w = (np.asarray(s) for s in stations)
    U, V, W = np.meshgrid(u, v, w, indexing="ij")
    out = np.zeros(U.shape + (3,))
    for a, b, d in BOX_CORNER_ORDER:
        weight = (U if a else 1 - U) * (V if b else 1 - V) * (W if d else 1 - W)
        out += weight[..., None] * q[a, b, d]
    return out


def box_from_lattice(lattice, uniform_tol=1e-10):
    """``(corners, counts, stations)`` of an axis-aligned lattice ``(ni, nj, nk, 3)``, rounded for TOML.

    Stations are the normalized positions along each origin edge; an axis whose
    stations are uniform within ``uniform_tol`` gives ``None``. Values are rounded to
    ``BOX_TOML_DECIMALS``; the caller checks ``box_lattice`` against the lattice.
    """
    lat = np.asarray(lattice, dtype=float)
    counts = lat.shape[:3]
    last = [n - 1 for n in counts]
    corners = [lat[i * last[0], j * last[1], k * last[2]] for i, j, k in BOX_CORNER_ORDER]
    edges = (lat[:, 0, 0], lat[0, :, 0], lat[0, 0, :])
    stations = []
    for line, n in zip(edges, counts):
        d = line[-1] - line[0]
        s = (line - line[0]) @ d / (d @ d)
        stations.append(None if np.abs(s - np.linspace(0.0, 1.0, n)).max() < uniform_tol else s)
    return round_box(corners, counts, stations)


def round_box(corners, counts, stations):
    """``corners`` and ``stations`` rounded to ``BOX_TOML_DECIMALS`` (no ``-0.0``), as lists of floats."""

    def clean(values):
        return [float(v) + 0.0 for v in np.round(np.asarray(values, dtype=float), BOX_TOML_DECIMALS)]

    rounded = []
    for s in stations:
        if s is None:
            rounded.append(None)
        else:
            s = clean(s)
            s[0], s[-1] = 0.0, 1.0
            rounded.append(s)
    return [clean(p) for p in corners], tuple(int(n) for n in counts), tuple(rounded)


def box_toml(name, corners, counts, stations=None):
    """The ``[geometry.ffd_box.<name>]`` TOML table of a box, with ``repr`` floats."""
    stations = stations if stations is not None else (None, None, None)
    lines = [f"[geometry.ffd_box.{name}]", "corners = ["]
    lines += [f"    [{', '.join(repr(float(v)) for v in p)}]," for p in corners]
    lines += ["]", f"counts = [{', '.join(str(int(n)) for n in counts)}]"]
    for axis, s in zip("ijk", stations):
        if s is not None:
            values = [repr(float(v)) for v in s]
            if len(values) <= 8:
                lines.append(f"stations_{axis} = [{', '.join(values)}]")
            else:
                lines.append(f"stations_{axis} = [")
                lines += [f"    {', '.join(values[k : k + 6])}," for k in range(0, len(values), 6)]
                lines.append("]")
    return "\n".join(lines) + "\n"


def build_lattice_from_recipe(values, coords=None):
    """Build the lattice a recipe's ``[mesh.ffd]`` values describe.

    ``values`` holds ``name``, ``kind`` (``airfoil`` or ``wing``), ``nx``, ``spacing`` and the
    keys of that kind (``zspan``, ``x_bounds``, ``y_bounds``, ``z_bounds``, ``x_margin``,
    ``y_margin``, ``le_te``, ``n_span``, ``nz``); an absent key is ``None``. ``coords`` is the
    section surface the margins refer to. Returns ``(toml_text, shape, max_point_error)`` where
    ``toml_text`` is the ``[geometry.ffd_box.<name>]`` table.
    """
    if values["kind"] == "airfoil":
        xyz = airfoil_box(
            values["nx"],
            values["spacing"],
            values["zspan"],
            x_bounds=values["x_bounds"],
            y_bounds=values["y_bounds"],
            x_margin=values["x_margin"],
            y_margin=values["y_margin"],
            coords=coords,
            le_te=values["le_te"],
        )
    elif values["kind"] == "wing":
        xyz = wing_box(
            values["nx"],
            values["n_span"],
            values["nz"],
            values["x_bounds"],
            values["y_bounds"],
            values["z_bounds"],
            spacing=values["spacing"],
        )
    else:
        raise ValueError(f"unknown FFD kind {values['kind']!r}")
    lattice = np.stack(xyz, axis=-1)
    corners, counts, stations = box_from_lattice(lattice)
    error = float(np.abs(box_lattice(corners, counts, stations) - lattice).max())
    if error > 1e-10:
        raise ValueError(f"lattice table point error {error:.2e} exceeds 1e-10")
    return box_toml(values["name"], corners, counts, stations), xyz[0].shape, error


def axis_x_fraction(x_bounds, x_axis):
    return (x_axis - x_bounds[0]) / (x_bounds[1] - x_bounds[0])


#: 2D boxes put their k planes at z = -/+ ZSPAN (SU2's 2D FFD convention,
#: CSurfaceMovement.cpp:4504/4519); ``[geometry] zspan`` must agree with it.
ZSPAN = 0.5

# Corner-check tolerance: same arithmetic in two places, so above round-off = real disagreement.
CORNER_RECON_TOL = 1e-12

# Sentinel for FFD_CONTROL_POINTS=0 (derive from corners). Distinct from None (missing key = truncated file).
_DERIVE = object()


@dataclass
class FFDBox:
    """One ``FFD_NBOX`` group read out of a ``.su2`` tail."""

    tag: str
    level: int
    ndim: int
    degree: tuple  # (dI, dJ, dK) -- dK is 1 for a 2D box
    blending: str
    corner_points: np.ndarray  # (8, 3), VTK hexahedron order
    control_points: np.ndarray  # (nI, nJ, nK, 3), SU2 index order
    surface_points: list = field(default_factory=list)  # (marker, index, u, v, w)
    # False when lattice was DERIVED from corners (FFD_CONTROL_POINTS=0); the
    # corner check then reports INAPPLICABLE.
    control_points_stored: bool = True

    @property
    def shape(self):
        """Control-point lattice size ``(nI, nJ, nK)``."""
        return tuple(d + 1 for d in self.degree)

    @property
    def n_control_points(self):
        n_i, n_j, n_k = self.shape
        return n_i * n_j * n_k


def recommended_kmax(box):
    """Kmax for DVGeometry: order = nCtl, so pyGeo's B-spline basis is SU2's Bezier basis."""
    return int(max(box.shape))


# ── reading ────────────────────────────────────────────────


def _tail_lines(path):
    """Yield FFD tail lines starting at FFD_NBOX=. Streamed to avoid slurping large meshes."""
    with open(path) as fh:
        for line in fh:
            if line.startswith("FFD_NBOX="):
                yield line
                break
        else:
            raise ValueError(f"{path}: no FFD_NBOX block (mesh carries no embedded FFD)")
        yield from fh


def _kv(line):
    """Split ``KEY= value`` on the first ``=``. Returns (key, value-string)."""
    key, _, val = line.partition("=")
    return key.strip(), val.strip()


def read_ffd_boxes(path, with_surface_points=True):
    """Parse every FFD box embedded in the .su2 mesh."""
    lines = _tail_lines(path)

    key, val = _kv(next(lines))
    assert key == "FFD_NBOX", key
    n_box = int(val)

    key, val = _kv(next(lines))
    if key != "FFD_NLEVEL":
        raise ValueError(f"{path}: expected FFD_NLEVEL after FFD_NBOX, got {key!r}")

    boxes = []
    for _ in range(n_box):
        boxes.append(_read_one_box(lines, path, with_surface_points))
    return boxes


def _read_one_box(lines, path, with_surface_points):
    tag = level = blending = None
    degrees = {}
    corner_points = control_points = None
    surface_points = []
    ndim = 3

    for line in lines:
        line = line.strip()
        if not line:
            continue
        key, val = _kv(line)

        if key == "FFD_TAG":
            tag = val
        elif key == "FFD_LEVEL":
            level = int(val)
        elif key in ("FFD_DEGREE_I", "FFD_DEGREE_J", "FFD_DEGREE_K"):
            degrees[key[-1]] = int(val)
        elif key == "FFD_BLENDING":
            blending = val
        elif key in ("FFD_PARENTS", "FFD_CHILDREN"):
            for _ in range(int(val)):
                next(lines)
        elif key == "FFD_CORNER_POINTS":
            n_corner = int(val)
            # 4 corners => 2D box; SU2 duplicates them to 8 at z = -/+0.5.
            ndim = 2 if n_corner == 4 else 3
            corner_points = _read_corner_points(lines, n_corner, ndim)
        elif key == "FFD_CONTROL_POINTS":
            degrees.setdefault("K", 1)
            degree = (degrees["I"], degrees["J"], degrees["K"])
            if int(val) == 0:
                control_points = _DERIVE
            else:
                control_points = _read_control_points(lines, int(val), degree, path, tag)
        elif key == "FFD_SURFACE_POINTS":
            n_surf = int(val)
            if with_surface_points:
                surface_points = _read_surface_points(lines, n_surf)
            else:
                for _ in range(n_surf):
                    next(lines)
            break
        else:
            raise ValueError(f"{path}: unexpected key {key!r} in the FFD tail block")

    if corner_points is None:
        raise ValueError(f"{path}: FFD box {tag!r} is missing its corner points")
    if control_points is None:
        raise ValueError(
            f"{path}: FFD box {tag!r} declares no FFD_CONTROL_POINTS "
            f'key at all (0 is legal and means "derive from the '
            f'corners"; a missing key is a truncated tail block)'
        )

    degrees.setdefault("K", 1)
    stored = control_points is not _DERIVE
    if not stored:
        shape = tuple(degrees[a] + 1 for a in "IJK")
        control_points = corner_derived_control_points(corner_points, shape)

    return FFDBox(
        tag=tag,
        level=level,
        ndim=ndim,
        degree=(degrees["I"], degrees["J"], degrees["K"]),
        blending=blending or "BEZIER",  # SU2's default when the key is absent
        corner_points=corner_points,
        control_points=control_points,
        surface_points=surface_points,
        control_points_stored=stored,
    )


def _read_corner_points(lines, n_corner, ndim):
    """Return the eight corners in VTK hexahedron order, always as (8, 3)."""
    raw = []
    for _ in range(n_corner):
        raw.append([float(v) for v in next(lines).split()])
    raw = np.asarray(raw, dtype=float)

    if ndim == 3:
        return raw

    # 2D: 4 stored corners duplicated to 8 at z = -/+0.5 (CSurfaceMovement.cpp:4498-4513).
    lower = np.column_stack([raw, np.full(4, -ZSPAN)])
    upper = np.column_stack([raw, np.full(4, +ZSPAN)])
    return np.vstack([lower, upper])


def _read_control_points(lines, n_points, degree, path, tag):
    n_i, n_j, n_k = (d + 1 for d in degree)
    expected = n_i * n_j * n_k
    if n_points != expected:
        raise ValueError(
            f"{path}: FFD box {tag!r} declares {n_points} control points but "
            f"degree {degree} implies {n_i}x{n_j}x{n_k} = {expected}"
        )

    cps = np.full((n_i, n_j, n_k, 3), np.nan)
    for _ in range(n_points):
        parts = next(lines).split()
        i, j, k = int(parts[0]), int(parts[1]), int(parts[2])
        cps[i, j, k] = [float(parts[3]), float(parts[4]), float(parts[5])]

    if np.isnan(cps).any():
        missing = int(np.isnan(cps[..., 0]).sum())
        raise ValueError(f"{path}: FFD box {tag!r} left {missing} lattice slots unset")
    return cps


def _read_surface_points(lines, n_points):
    out = []
    for _ in range(n_points):
        marker, idx, u, v, w = next(lines).split()
        out.append((marker, int(idx), float(u), float(v), float(w)))
    return out


# ── corner check: corner-derived vs stored control points ───


def corner_derived_control_points(corner_points, shape):
    """Trilinear interpolation of VTK hex corners (CFreeFormDefBox.cpp:200-208)
    for the corner check.
    """
    n_i, n_j, n_k = shape
    p = np.asarray(corner_points, dtype=float)

    # Single-plane axis: clamp parametric coord to 0 to avoid div-by-zero.
    u = np.linspace(0.0, 1.0, n_i) if n_i > 1 else np.zeros(1)
    v = np.linspace(0.0, 1.0, n_j) if n_j > 1 else np.zeros(1)
    w = np.linspace(0.0, 1.0, n_k) if n_k > 1 else np.zeros(1)
    U, V, W = np.meshgrid(u, v, w, indexing="ij")

    weights = [
        ((1 - U) * (1 - V) * (1 - W), p[0]),
        (U * (1 - V) * (1 - W), p[1]),
        (U * V * (1 - W), p[2]),
        ((1 - U) * V * (1 - W), p[3]),
        ((1 - U) * (1 - V) * W, p[4]),
        (U * (1 - V) * W, p[5]),
        (U * V * W, p[6]),
        ((1 - U) * V * W, p[7]),
    ]
    out = np.zeros((n_i, n_j, n_k, 3))
    for coeff, corner in weights:
        out += coeff[..., None] * corner
    return out


def check_corner_reconstruction(box, tol=CORNER_RECON_TOL):
    """Corner check: (ok, max_abs_error). Returns None error on derived box."""
    if not box.control_points_stored:
        return True, None
    derived = corner_derived_control_points(box.corner_points, box.shape)
    err = float(np.abs(derived - box.control_points).max())
    return err <= tol, err


# ── writing ────────────────────────────────────────────────


def write_plot3d(control_points, path):
    """Write lattice as ASCII Plot3D (single block, Fortran order) for pyBlock._readPlot3D."""
    cps = np.asarray(control_points, dtype=float)
    n_i, n_j, n_k = cps.shape[:3]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("1\n")
        fh.write(f"{n_i} {n_j} {n_k}\n")
        for idim in range(3):
            arr = cps[..., idim]
            vals = [f"{arr[i, j, k]:.17g}" for k in range(n_k) for j in range(n_j) for i in range(n_i)]
            fh.write(" ".join(vals) + "\n")
    return path


def plot3d_shape(path):
    """``(ni, nj, nk)`` from the header of a single-block Plot3D file."""
    with open(path) as fh:
        tokens = fh.read(256).split()
    return tuple(int(t) for t in tokens[1:4])


@functools.cache
def scratch_directory():
    """A per-process directory for lattice files no run owns (tools, figures, tests); removed at exit."""
    path = tempfile.mkdtemp(prefix="mdao_su2_ffd_")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def read_plot3d(path):
    """Read back a single-block Plot3D lattice as ``(ni, nj, nk, 3)``."""
    with open(path) as fh:
        tokens = fh.read().split()
    n_vol = int(tokens[0])
    if n_vol != 1:
        raise ValueError(f"{path}: expected 1 block, found {n_vol}")
    n_i, n_j, n_k = (int(t) for t in tokens[1:4])
    vals = np.asarray(tokens[4 : 4 + 3 * n_i * n_j * n_k], dtype=float)
    out = np.zeros((n_i, n_j, n_k, 3))
    per = n_i * n_j * n_k
    for idim in range(3):
        out[..., idim] = vals[idim * per : (idim + 1) * per].reshape((n_i, n_j, n_k), order="F")
    return out


# ── Checks against the mesh ──
# FFD box checks against the mesh.
#
# The embedding check compares pyGeo's parametric coordinates of the wall nodes
# with SU2's FFD_SURFACE_POINTS, which holds only when pyGeo's basis order equals
# SU2's Bezier order (kmax = nCtl). The containment check proves only that every
# wall node lies inside the box; it is the fallback for a mesh with no
# FFD_SURFACE_POINTS block.


# Embedding-check tolerance: compares two independent Newton inversions, not stored digits.
PARAM_TOL = 1e-6

#: Containment-check tolerance: pyGeo clamps inversion to the box, so exterior nodes show up
#: as residual (not u>1). 1e-9 is below geometric features, above convergence.
ENCLOSURE_TOL = 1e-9


def read_point_coordinates(path):
    """NPOIN coordinate array as (npoin, 3). Reads NPOIN without a full topology parse."""
    coords = None
    with open(path) as fh:
        for line in fh:
            if not line.startswith("NPOIN="):
                continue
            npoin = int(line.split("=")[1].split()[0])
            coords = np.zeros((npoin, 3))
            for i in range(npoin):
                parts = next(fh).split()
                # 2D: "x y [idx]" -> 2 or 3 tokens; 3D: "x y z [idx]" -> 3 or 4.
                ndim = 2 if len(parts) <= 3 else 3
                coords[i, :ndim] = [float(v) for v in parts[:ndim]]
                if len(parts) == ndim + 1 and int(parts[ndim]) != i:
                    raise ValueError(
                        f"{path}: NPOIN node {i} carries index {parts[ndim]}; "
                        "this reader assumes file order is index order"
                    )
            break
    if coords is None:
        raise ValueError(f"{path}: no NPOIN block")
    return coords


def check_enclosure(mesh_path, wall_markers, ffd_path=None, box_tag=None, kmax=None):
    """Containment check: every wall node embeds inside the box. Weaker than the
    embedding check; the fallback when the mesh has no FFD_SURFACE_POINTS.
    """
    from pygeo import DVGeometry

    boxes = read_ffd_boxes(mesh_path, with_surface_points=False)
    if box_tag is not None:
        boxes = [b for b in boxes if b.tag == box_tag]
    if len(boxes) != 1:
        raise ValueError(f"{mesh_path}: expected exactly 1 FFD box, found {len(boxes)}")
    (box,) = boxes

    tmpdir = None
    if ffd_path is None:
        tmpdir = tempfile.TemporaryDirectory()
        ffd_path = os.path.join(tmpdir.name, f"{box.tag.lower()}.xyz")
        write_plot3d(box.control_points, ffd_path)
    if kmax is None:
        kmax = recommended_kmax(box)

    coords = read_point_coordinates(mesh_path)
    idx = read_marker_nodes(mesh_path, wall_markers)
    pts = coords[idx]

    dvgeo = DVGeometry(ffd_path, kmax=kmax)
    dvgeo.addPointSet(pts, "wall")
    emb = dvgeo.FFD.embeddedVolumes["wall"]
    uvw = np.column_stack([emb.u.ravel(), emb.v.ravel(), emb.w.ravel()])

    if tmpdir is not None:
        tmpdir.cleanup()

    # Exterior nodes show as projection residuals (pyGeo clamps to box boundary).
    back = dvgeo.update("wall")
    resid = np.linalg.norm(back - pts, axis=1)
    return {
        "tag": box.tag,
        "kmax": kmax,
        "n_points": len(idx),
        "uvw_min": tuple(float(v) for v in uvw.min(axis=0)),
        "uvw_max": tuple(float(v) for v in uvw.max(axis=0)),
        "max_residual": float(resid.max()),
        "lattice_stored": box.control_points_stored,
        "ok": bool(resid.max() <= ENCLOSURE_TOL),
        "tol": ENCLOSURE_TOL,
    }


#: VTK type -> node count. Must use TYPE, not line length — some writers append
#: a trailing element index that would be misread as an extra node.
_MARKER_ELEM_NODES = {3: 2, 5: 3, 9: 4}


def read_marker_nodes(path, markers):
    """Unique node indices carried by the named markers of a ``.su2`` mesh."""
    want = set(markers)
    out = set()
    seen = set()
    with open(path) as fh:
        for line in fh:
            if not line.startswith("MARKER_TAG="):
                continue
            tag = line.split("=")[1].strip()
            seen.add(tag)
            n = int(next(fh).split("=")[1])
            for _ in range(n):
                parts = next(fh).split()
                if tag not in want:
                    continue
                etype = int(parts[0])
                try:
                    nn = _MARKER_ELEM_NODES[etype]
                except KeyError:
                    raise ValueError(
                        f"{path}: marker {tag!r} holds element type {etype}, "
                        f"which is not a surface element "
                        f"({sorted(_MARKER_ELEM_NODES)})"
                    ) from None
                out.update(int(v) for v in parts[1 : 1 + nn])
    missing = sorted(want - seen)
    if missing:
        raise ValueError(f"{path}: no MARKER_TAG matched {missing}; the mesh holds {sorted(seen)}")
    return np.array(sorted(out))


def check_box(mesh_path, ffd_path=None, tol=PARAM_TOL, box_tag=None, kmax=None):
    """Embedding check: compare pyGeo parametric coords against FFD_SURFACE_POINTS."""
    from pygeo import DVGeometry

    boxes = read_ffd_boxes(mesh_path, with_surface_points=True)
    if box_tag is not None:
        boxes = [b for b in boxes if b.tag == box_tag]
    if len(boxes) != 1:
        raise ValueError(f"{mesh_path}: expected exactly 1 FFD box, found {len(boxes)}")
    (box,) = boxes

    if not box.surface_points:
        raise ValueError(f"{mesh_path}: FFD box {box.tag!r} has no FFD_SURFACE_POINTS block")

    tmpdir = None
    if ffd_path is None:
        tmpdir = tempfile.TemporaryDirectory()
        ffd_path = os.path.join(tmpdir.name, f"{box.tag.lower()}.xyz")
        write_plot3d(box.control_points, ffd_path)

    if kmax is None:
        kmax = recommended_kmax(box)

    coords = read_point_coordinates(mesh_path)
    idx = np.array([sp[1] for sp in box.surface_points])
    uvw_su2 = np.array([sp[2:] for sp in box.surface_points])
    pts = coords[idx]

    dvgeo = DVGeometry(ffd_path, kmax=kmax)
    dvgeo.addPointSet(pts, "surface")
    emb = dvgeo.FFD.embeddedVolumes["surface"]
    uvw_pygeo = np.column_stack([emb.u.ravel(), emb.v.ravel(), emb.w.ravel()])

    if tmpdir is not None:
        tmpdir.cleanup()

    err = np.abs(uvw_pygeo - uvw_su2)
    return {
        "tag": box.tag,
        "kmax": kmax,
        "order": tuple(min(kmax, n) for n in box.shape),
        "n_points": len(idx),
        "max_err": float(err.max()),
        "axis_max_err": tuple(float(e) for e in err.max(axis=0)),
        "ok": bool(err.max() <= tol),
        "tol": tol,
    }


# SU2-native freeze prediction; separate from runtime shape freezes and pins.
#: Moller-Trumbore parallel-ray cutoff, ``CGeometry::RayIntersectsTriangle``.
RAY_EPSILON = 1e-6

#: Planes frozen inward from an intersecting face for automatic modes.
#: ``2ND_DERIVATIVE`` is SU2's default (CConfig.cpp:2865).
CONTINUITY_DEPTH = {
    "USER_INPUT": 0,
    "NO_DERIVATIVE": 1,
    "1ST_DERIVATIVE": 2,
    "2ND_DERIVATIVE": 3,
}

#: SU2 element type -> node count, for the surface elements a 3D wall carries.
SURFACE_ELEMENT_NODES = {5: 3, 9: 4}

#: Face triangles from CSurfaceMovement.cpp:1087-1146 — copied, not derived
#: (second triangle of each face is not the obvious complement).
FACE_TRIANGLES = {
    "i0": ([(0, 0, 0), (0, 0, "N"), (0, "M", 0)], [(0, "M", "N"), (0, "M", 0), (0, 0, "N")]),
    "i1": ([("L", 0, 0), ("L", 0, "N"), ("L", "M", 0)], [("L", "M", "N"), ("L", "M", 0), ("L", 0, "N")]),
    "j0": ([(0, 0, 0), (0, 0, "N"), ("L", 0, 0)], [("L", 0, "N"), ("L", 0, 0), (0, 0, "N")]),
    "j1": ([(0, "M", 0), (0, "M", "N"), ("L", "M", 0)], [("L", "M", "N"), ("L", "M", 0), (0, "M", "N")]),
    "k0": ([(0, 0, 0), (0, "M", 0), ("L", 0, 0)], [("L", "M", 0), ("L", 0, 0), (0, "M", 0)]),
    "k1": ([(0, 0, "N"), (0, "M", "N"), ("L", 0, "N")], [("L", "M", "N"), ("L", 0, "N"), (0, "M", "N")]),
}


# ── mesh reading — wall element edges ──────────────────────


def read_wall_edges(mesh_path, wall_markers):
    """Node coords keyed by point ID and unique wall element edges. Includes quad diagonals (SU2 tests all node pairs)."""
    from ..solver.mesh import read_points

    wanted = set(wall_markers)
    found = set()
    ndim = 3
    coords = None
    segments = set()

    with open(mesh_path) as fh:

        def skip(n):
            for _ in range(n):
                next(fh, None)

        for line in fh:
            line = line.strip()
            if line.startswith("NDIME="):
                ndim = int(line.split("=")[1])
            elif line.startswith("NPOIN="):
                coords = read_points(fh, int(line.split("=")[1].split()[0]), ndim)
            elif line.startswith("NELEM="):
                skip(int(line.split("=")[1].split()[0]))
            elif line.startswith("MARKER_TAG="):
                tag = line.split("=", 1)[1].strip()
                n = int(next(fh).split("=")[1])
                if tag not in wanted:
                    skip(n)
                    continue
                found.add(tag)
                for _ in range(n):
                    parts = [int(v) for v in next(fh).split()]
                    n_nodes = SURFACE_ELEMENT_NODES.get(parts[0])
                    if n_nodes is None:
                        raise ValueError(
                            f"{mesh_path}: marker {tag!r} carries element type "
                            f"{parts[0]}, which is not a 3D surface element"
                        )
                    nodes = parts[1 : 1 + n_nodes]
                    for a_i, a in enumerate(nodes):
                        for b in nodes[a_i + 1 :]:
                            segments.add((min(a, b), max(a, b)))
            elif line.startswith("FFD_NBOX="):
                break

    if coords is None:
        raise ValueError(f"{mesh_path}: no NPOIN block")
    missing = wanted - found
    if missing:
        raise ValueError(f"{mesh_path}: markers {sorted(missing)} not found")
    return coords, np.array(sorted(segments))


# ── geometry — SU2's own intersection test, vectorized ─────


def segments_intersect_triangle(p0, p1, v0, v1, v2):
    """Vectorized Möller-Trumbore + SU2 segment containment check."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = p1 - p0

    edge1 = v1 - v0
    edge2 = v2 - v0
    pvec = np.cross(d, edge2)
    det = pvec @ edge1

    ok = np.abs(det) >= RAY_EPSILON
    if not ok.any():
        return ok
    inv_det = np.zeros_like(det)
    inv_det[ok] = 1.0 / det[ok]

    tvec = p0 - v0
    u = inv_det * np.einsum("ij,ij->i", tvec, pvec)
    ok &= (u >= 0.0) & (u <= 1.0)
    if not ok.any():
        return ok

    qvec = np.cross(tvec, edge1)
    v = inv_det * np.einsum("ij,ij->i", d, qvec)
    ok &= (v >= 0.0) & (u + v <= 1.0)
    if not ok.any():
        return ok

    t = inv_det * (qvec @ edge2)
    hit = p0 + t[:, None] * d

    normal = np.cross(edge1, edge2)
    uu = hit - p0
    vv = hit - p1
    # SU2 rejects when the product is strictly positive (both on one side).
    ok &= ((uu @ normal) * (vv @ normal)) <= 0.0
    return ok


def _face_vertices(control_points, selector):
    n_i, n_j, n_k = control_points.shape[:3]
    last = {"L": n_i - 1, "M": n_j - 1, "N": n_k - 1}
    out = []
    for i, j, k in selector:
        out.append(
            control_points[
                last.get(i, i) if isinstance(i, str) else i,
                last.get(j, j) if isinstance(j, str) else j,
                last.get(k, k) if isinstance(k, str) else k,
            ]
        )
    return out


def face_intersections(box, coords, segments, symmetry_plane=False):
    """Which box faces the design surface cuts. symmetry_plane skips J faces (CSurfaceMovement.cpp:1249/1261)."""
    p0 = coords[segments[:, 0]]
    p1 = coords[segments[:, 1]]

    out = {}
    for face, triangles in FACE_TRIANGLES.items():
        if symmetry_plane and face.startswith("j"):
            out[face] = False
            continue
        hit = False
        for selector in triangles:
            v0, v1, v2 = _face_vertices(box.control_points, selector)
            if segments_intersect_triangle(p0, p1, v0, v1, v2).any():
                hit = True
                break
        out[face] = hit
    return out


def fixed_planes(box, intersections, continuity="2ND_DERIVATIVE"):
    """Frozen lattice indices per axis for SU2's automatic continuity modes."""
    if continuity == "USER_INPUT":
        raise ValueError("USER_INPUT needs explicit FFD_FIX_I/J/K planes; this reporter does not accept them")
    try:
        depth = CONTINUITY_DEPTH[continuity]
    except KeyError:
        raise ValueError(f"unknown FFD_CONTINUITY {continuity!r}; choose from {sorted(CONTINUITY_DEPTH)}") from None

    out = {}
    for axis, (degree, lo_face, hi_face) in enumerate(zip(box.degree, ("i0", "j0", "k0"), ("i1", "j1", "k1"))):
        frozen = set()
        # SU2 guards only the second-order branch (CheckFFDIntersections:1480-1511).
        if continuity != "2ND_DERIVATIVE" or degree > 1:
            if intersections[lo_face]:
                frozen |= set(range(depth))
            if intersections[hi_face]:
                frozen |= set(range(degree, degree - depth, -1))
        out["ijk"[axis]] = sorted(frozen)
    return out


def compute(mesh_path, wall_markers, continuity="2ND_DERIVATIVE", symmetry_plane=False, box_tag=None):
    """``(box, intersections, frozen)`` for one mesh."""
    if continuity == "USER_INPUT":
        raise ValueError("USER_INPUT needs explicit FFD_FIX_I/J/K planes; this reporter does not accept them")
    boxes = read_ffd_boxes(mesh_path, with_surface_points=False)
    if box_tag is not None:
        boxes = [b for b in boxes if b.tag == box_tag]
    if len(boxes) != 1:
        raise ValueError(f"{mesh_path}: expected exactly 1 FFD box, found {len(boxes)}")
    (box,) = boxes
    if box.ndim != 3:
        # Only the 3D intersection branch is reproduced; 2D boxes take a separate code path.
        # Under-reporting intersections silently frees CPs SU2 would hold.
        raise NotImplementedError(
            f"{mesh_path}: FFD box {box.tag!r} is 2D. This tool reproduces only "
            f"SU2's 3D intersection branch; the 2D one is a separate code path."
        )
    coords, segments = read_wall_edges(mesh_path, wall_markers)
    inter = face_intersections(box, coords, segments, symmetry_plane)
    return box, inter, fixed_planes(box, inter, continuity), len(segments)
