"""FFD shape DVs, OpenMDAO adapter, twist and geometric constraints.

Shape and twist values come from RunConfig. The component preserves
the symmetry pin and its matching derivative rows.
"""

import warnings
from dataclasses import dataclass

import numpy as np

__all__ = [
    "AXES_SPAN_Y",
    "FFDGeoComp",  # noqa: F822 - defined lazily in this module to keep pure helpers pyGeo-free
    "TWIST_AXIS",
    "TWIST_DV_NAME",
    "TWIST_SIGN",
    "add_twist_axis",
    "twist_function",
    "add_ffd_shape_dvs",
    "add_geometry_constraints_from_config",
    "frozen_lattice_points",
    "shape_functions",
    "thickness_probe_lines",
]

# Case values live in the TOML, not here.

AXES_SPAN_Y = "span_y"  # 3D: station = absolute y plane, thickness in z


# FFD pattern capabilities are pyGeo-free so configuration can import this module.
@dataclass(frozen=True)
class FFDPatternCapability:
    """Movement and configuration capabilities of one FFD basis."""

    family: str
    movement_basis: str
    dimension: str
    directions: str
    linked_planes: bool
    freezes: bool
    outward_only: bool
    shape_builder: str
    implicit_end_shapes: bool = False


FFD_PATTERN_CAPABILITIES = {
    "control_point_2d": FFDPatternCapability(
        "ffd", "control_point", "2d", "y", True, False, False, "_control_point_2d_shapes", True
    ),
    "bspline": FFDPatternCapability("ffd", "bspline", "2d", "y", True, False, False, "_bspline_shapes", True),
    "ffd3d": FFDPatternCapability("ffd", "control_point", "2d_or_3d", "multiple", True, True, True, "_ffd3d_shapes"),
    "grouped_shape": FFDPatternCapability(
        "ffd", "grouped_shape", "2d_or_3d", "vectors", False, True, False, "_grouped_shapes"
    ),
    "thickness2d": FFDPatternCapability("ffd", "thickness", "2d", "y", True, True, True, "_thickness2d_shapes"),
}

FFD_PATTERNS = tuple(FFD_PATTERN_CAPABILITIES)


def _control_point_2d_shapes(li):
    """Identity shape functions: one DV per interior FFD point per j-row."""
    diry = np.array([0.0, 1.0, 0.0])
    shapes = []
    for i in range(1, li.shape[0] - 1):
        for j in range(li.shape[1]):
            shapes.append({li[i, j, 0]: diry, li[i, j, 1]: diry})
    return shapes


def _bspline_shapes(li, n_basis, degree):
    """B-spline basis shape functions: n_basis smooth DOFs per j-row."""
    from scipy.interpolate import BSpline

    ni = li.shape[0]
    n_int = ni - 2  # interior points (skip LE/TE)
    if n_basis <= 0:
        n_basis = n_int  # auto: same count as control_point_2d
    if n_basis > n_int:
        # Clamping silently would let a config asking for 40 basis
        # functions run with 28 and report neither, so warn.
        warnings.warn(
            f"n_basis={n_basis} exceeds the {n_int} interior FFD stations; "
            f"clamped to {n_int}. Use a larger FFD lattice for more DOFs.",
            stacklevel=2,
        )
        n_basis = n_int
    if n_basis < degree + 1:
        raise ValueError(f"n_basis={n_basis} must be >= degree+1={degree + 1}")

    n_knots = n_basis + degree + 1
    knots = np.concatenate(
        [
            np.zeros(degree + 1),
            np.linspace(0, 1, n_knots - 2 * (degree + 1) + 2)[1:-1],
            np.ones(degree + 1),
        ]
    )

    t = np.linspace(0, 1, n_int)
    diry = np.array([0.0, 1.0, 0.0])

    shapes = []
    for b in range(n_basis):
        coeffs = np.zeros(n_basis)
        coeffs[b] = 1.0
        weights = BSpline(knots, coeffs, degree)(t)

        for j in range(li.shape[1]):
            shape_dict = {}
            for k, i_ffd in enumerate(range(1, ni - 1)):
                if abs(weights[k]) > 1e-14:
                    shape_dict[li[i_ffd, j, 0]] = weights[k] * diry
                    shape_dict[li[i_ffd, j, 1]] = weights[k] * diry
            if shape_dict:
                shapes.append(shape_dict)
    return shapes


# Modified Gram-Schmidt tolerance; 0.1 fixes the n_le=4 conditioning issue.
_INDEPENDENCE_TOL = 0.1


def _independent_shapes(shapes, npts, tol=_INDEPENDENCE_TOL):
    """Drop near-redundant shapes by modified Gram-Schmidt. Priority order: first in wins."""
    kept, basis = [], []
    for shape in shapes:
        vec = np.zeros(npts)
        for idx, direction in shape.items():
            vec[idx] += direction[1]
        norm = np.linalg.norm(vec)
        if norm == 0.0:
            continue
        residual = vec.copy()
        for q in basis:
            residual -= (q @ residual) * q
        r_norm = np.linalg.norm(residual)
        if r_norm > tol * norm:
            basis.append(residual / r_norm)
            kept.append(shape)
    return kept


def _le_te_shapes(li, free_te=False):
    """Anti-symmetric LE/TE shapes. free_te adds symmetric TE translation (rear-loading)."""
    diry = np.array([0.0, 1.0, 0.0])
    shapes = []
    for i in [0, li.shape[0] - 1]:
        shapes.append({li[i, 0, 0]: diry, li[i, 0, 1]: diry, li[i, 1, 0]: -diry, li[i, 1, 1]: -diry})
    if free_te:
        i = li.shape[0] - 1
        shapes.append({li[i, 0, 0]: diry, li[i, 0, 1]: diry, li[i, 1, 0]: diry, li[i, 1, 1]: diry})
    return shapes


def _le_refine_shapes(li, n_le):
    """Local single-station DVs on n_le stations nearest the LE, additive with the global pattern."""
    ni = li.shape[0]
    n_int = ni - 2
    if n_le > n_int:
        warnings.warn(f"n_le={n_le} exceeds the {n_int} interior FFD stations; clamped to {n_int}.", stacklevel=2)
        n_le = n_int

    diry = np.array([0.0, 1.0, 0.0])
    shapes = []
    for i in range(1, 1 + n_le):
        for j in range(li.shape[1]):
            shapes.append({li[i, j, 0]: diry, li[i, j, 1]: diry})
    return shapes


def _ffd3d_shapes(li, directions, link_k, freeze, freeze_points=()):
    """One DV per free control point per direction. Direction-major order (contract: D5)."""
    ni, nj, nk = li.shape
    fi, fj, fk = (set(x % n for x in idx) for idx, n in zip(freeze, (ni, nj, nk)))
    fp = {(i % ni, j % nj, k % nk) for i, j, k in freeze_points}

    shapes = []
    for diry in (np.asarray(d, dtype=float) for d in directions):
        for i in range(ni):
            if i in fi:
                continue
            for j in range(nj):
                if j in fj:
                    continue
                if link_k:
                    free_k = [k for k in range(nk) if k not in fk and (i, j, k) not in fp]
                    if len(free_k) == nk - len(fk) and free_k:
                        shapes.append({li[i, j, k]: diry for k in free_k})
                else:
                    for k in range(nk):
                        if k not in fk and (i, j, k) not in fp:
                            shapes.append({li[i, j, k]: diry})
    return shapes


def _thickness2d_shapes(li, freeze_i=()):
    """Paired thickness DVs: per free column, upper row +y and lower row -y.

    The FFD thickness method of Yang & Da Ronch (2018, Fig 8b): a positive DV moves
    both surfaces outward by the same amount, so the section stays symmetric.
    """
    ni, nj, nk = li.shape
    if nj != 2:
        raise ValueError(f"thickness2d needs a 2-row FFD lattice, got {nj} rows")
    frozen = {i % ni for i in freeze_i}
    diry = np.array([0.0, 1.0, 0.0])
    shapes = []
    for i in range(ni):
        if i in frozen:
            continue
        shape = {li[i, 1, k]: diry for k in range(nk)}
        shape.update({li[i, 0, k]: -diry for k in range(nk)})
        shapes.append(shape)
    return shapes


def _grouped_shapes(li, shape_cfg):
    """Resolve ordered explicit groups against the viewer or pyGeo local indices."""
    ni, nj, nk = li.shape
    frozen_axes = (
        {i % ni for i in shape_cfg.freeze_i},
        {j % nj for j in shape_cfg.freeze_j},
        {k % nk for k in shape_cfg.freeze_k},
    )
    frozen_points = {(i % ni, j % nj, k % nk) for i, j, k in shape_cfg.freeze_points}
    if not shape_cfg.groups:
        raise ValueError("grouped_shape needs at least one group")
    shapes = []
    for number, group in enumerate(shape_cfg.groups):
        if not group.points:
            raise ValueError(f"grouped_shape group {number} is empty")
        shape = {}
        for point in sorted(group.points, key=lambda item: item.index):
            i, j, k = point.index
            if i >= ni or j >= nj or k >= nk or min(i, j, k) < 0:
                raise ValueError(f"grouped_shape group {number} point {(i, j, k)} is outside {(ni, nj, nk)}")
            if i in frozen_axes[0] or j in frozen_axes[1] or k in frozen_axes[2] or (i, j, k) in frozen_points:
                raise ValueError(f"grouped_shape group {number} point {(i, j, k)} is frozen")
            key = int(li[i, j, k])
            if key in shape:
                raise ValueError(f"grouped_shape group {number} repeats point {(i, j, k)}")
            shape[key] = np.asarray(point.vector, dtype=float)
        shapes.append(shape)
    return shapes


def shape_functions(shape_cfg, lattice_shape, control_point_indices=None):
    """Resolve FFD patterns in the catalog's order, without pyGeo or MPI."""
    if control_point_indices is None:
        ni, nj, nk = lattice_shape[:3]
        li = np.arange(ni * nj * nk).reshape(ni, nj, nk)
    else:
        li = np.asarray(control_point_indices)
    capability = FFD_PATTERN_CAPABILITIES.get(shape_cfg.pattern)
    if capability is None:
        raise ValueError(f"unknown FFD pattern {shape_cfg.pattern!r}")
    builder = globals()[capability.shape_builder]
    basis = capability.movement_basis
    if basis == "grouped_shape":
        return builder(li, shape_cfg)
    if basis == "thickness":
        return builder(li, shape_cfg.freeze_i)
    if capability.dimension == "2d_or_3d":
        return builder(
            li,
            shape_cfg.resolved_directions,
            shape_cfg.link_k,
            (shape_cfg.freeze_i, shape_cfg.freeze_j, shape_cfg.freeze_k),
            shape_cfg.freeze_points,
        )
    if basis == "bspline":
        shapes = builder(li, shape_cfg.n_basis, shape_cfg.degree)
    else:
        shapes = builder(li)
    if capability.implicit_end_shapes:
        free_te = shape_cfg.free_te
        if shape_cfg.n_le > 0:
            shapes = _independent_shapes(
                _le_refine_shapes(li, shape_cfg.n_le) + _le_te_shapes(li, free_te=free_te) + shapes,
                li.size,
            )
        else:
            shapes.extend(_le_te_shapes(li, free_te=free_te))
    return shapes


def embed_wall(geometry, builder):
    """Embed the wall points in the FFD (``nom_add_discipline_coords``)."""
    from mphys import MPhysVariables

    _V = MPhysVariables.Aerodynamics.Surface
    geometry.nom_add_discipline_coords(_V.Geometry, points=builder.get_surface_points())


def add_ffd_shape_dvs(geometry, builder, shape_cfg):
    """Embed wall points and add shape DVs. Returns (n_total, per_direction_counts)."""
    embed_wall(geometry, builder)
    return add_ffd_shapes(geometry, shape_cfg)


def add_ffd_shapes(geometry, shape_cfg):
    """Register the same resolved inventory used by configuration and viewing."""
    li = geometry.nom_getDVGeo().getLocalIndex(0)
    shapes = shape_functions(shape_cfg, li.shape, control_point_indices=li)
    n = _add_shapes(geometry, shapes)
    if shape_cfg.pattern == "ffd3d" and len(shape_cfg.resolved_directions) > 1:
        counts = tuple(
            len(
                _ffd3d_shapes(
                    li,
                    [direction],
                    shape_cfg.link_k,
                    (shape_cfg.freeze_i, shape_cfg.freeze_j, shape_cfg.freeze_k),
                    shape_cfg.freeze_points,
                )
            )
            for direction in shape_cfg.resolved_directions
        )
        return n, counts
    return n, (n,)


def frozen_lattice_points(shape_cfg, lattice_shape):
    """Lattice points untouched by the resolved shape inventory."""
    ni, nj, nk = lattice_shape[:3]
    li = np.arange(ni * nj * nk).reshape(ni, nj, nk)
    touched = {idx for shape in shape_functions(shape_cfg, lattice_shape) for idx in shape}
    return {(i, j, k) for i in range(ni) for j in range(nj) for k in range(nk) if li[i, j, k] not in touched}


def _add_shapes(geometry, shapes):
    if not shapes:
        raise ValueError(
            "the shape-DV pattern produced no design variables -- every control "
            "point is frozen. Check [dv.shape] freeze_i/freeze_j/freeze_k "
            "against the FFD lattice size."
        )
    geometry.nom_addShapeFunctionDV(dvName="shape", shapes=shapes)
    return len(shapes)


def thickness_probe_lines(t, zm):
    """Return (name, le_list, te_list, lower) per thickness station, axes-aware."""
    rows = []
    if t.axes == AXES_SPAN_Y:
        lo, hi = t.span_offsets
        for (y, tmin), px in zip(t.stations, t.probe_x):
            # Absolute y plane + absolute thickness bound; pyGeo projects +-z.
            name = f"thick_y{int(round(y * 100)):03d}"
            le_list = [[px, y + lo, 0.0], [px, y + hi, 0.0]]
            te_list = [[px + t.te_offset, y + lo, 0.0], [px + t.te_offset, y + hi, 0.0]]
            rows.append((name, le_list, te_list, tmin))
        return rows

    for x, tmin in t.stations:
        name = f"thick_{int(round(x * 100)):02d}c"
        # Flip TE-side near trailing edge to stay on airfoil.
        xte = x + t.te_offset if x + t.te_offset <= 0.999 else x - t.te_offset
        le_list = [[x, 0.0, -zm], [x, 0.0, zm]]
        te_list = [[xte, 0.0, -zm], [xte, 0.0, zm]]
        rows.append((name, le_list, te_list, tmin))
    return rows


def add_geometry_constraints_from_config(geometry, builder, cfg):
    """Add thickness/volume/LE-radius/curvature constraints from RunConfig. Returns (name, kwargs) list."""
    c = cfg.constraints
    zm = cfg.geometry.zspan / 2.0

    geometry.nom_setConstraintSurface(
        builder.get_triangulated_surface(zspan=cfg.geometry.zspan), surfFormat="point-point"
    )

    cons = []
    if c.thickness.enabled:
        for name, le_list, te_list, tmin in thickness_probe_lines(c.thickness, zm):
            geometry.nom_addThicknessConstraints2D(
                name, le_list, te_list, nSpan=c.thickness.n_span, nChord=c.thickness.n_chord, scaled=c.thickness.scaled
            )
            bound = "upper" if c.thickness.kind == "max" else "lower"
            cons.append((name, {bound: tmin, "scaler": 1.0}))

    if c.volume.enabled:
        v = c.volume
        le_list = [[v.le_x, 0.0, -zm], [v.le_x, 0.0, zm]]
        te_list = [[v.te_x, 0.0, -zm], [v.te_x, 0.0, zm]]
        geometry.nom_addVolumeConstraint("volcon", le_list, te_list, nSpan=v.n_span, nChord=v.n_chord)
        cons.append(("volcon", dict(lower=v.lower, scaler=1.0)))

    if c.curvature.enabled:
        k = c.curvature
        # Two constraints (upper/lower), probing +-y from the chord line.
        for name, axis in (("curv_upper", [0.0, 1.0, 0.0]), ("curv_lower", [0.0, -1.0, 0.0])):
            geometry.nom_addCurvatureConstraint1D(
                name,
                [k.start_x, 0.0, 0.0],
                [k.end_x, 0.0, 0.0],
                nPts=k.n_pts,
                axis=axis,
                curvatureType=k.curvature_type,
                scaled=True,
                KSCoeff=k.ks_coeff,
            )
            cons.append((name, dict(upper=k.upper, scaler=k.scaler)))

    if c.le_radius.enabled:
        r = c.le_radius
        le_list = [[r.le_x, 0.0, -zm], [r.le_x, 0.0, zm]]
        geometry.nom_addLERadiusConstraints("rcon", le_list, r.n_span, list(r.axis), list(r.chord_dir))
        cons.append(("rcon", dict(lower=r.lower, scaler=1.0)))

    return cons


# Twist and OpenMDAO geometry adapter.

TWIST_AXIS = "twist_axis"
TWIST_DV_NAME = "twist"
#: rot_y coefficient per degree of nose-up twist.
TWIST_SIGN = 1.0


def twist_function(n_axis, include_root):
    """The pyGeo global-DV callback: section ``i`` gets ``val[i - first]`` degrees."""
    first = 0 if include_root else 1

    def twist(val, geo):
        for i in range(first, n_axis):
            geo.rot_y[TWIST_AXIS].coef[i] = TWIST_SIGN * val[i - first]

    return twist


def add_twist_axis(dvgeo, twist_cfg):
    """Add the TE reference axis to a ``DVGeometry``; returns its point count."""
    n_axis = dvgeo.addRefAxis(TWIST_AXIS, xFraction=twist_cfg.axis_x_fraction, alignIndex="j")
    if n_axis != twist_cfg.n:
        from ..base.errors import ConfigError

        raise ConfigError(f"[dv.twist] n = {twist_cfg.n}, but the FFD has {n_axis} spanwise sections")
    return n_axis


def __getattr__(name):
    """Load the pyGeo component only when FFD execution requests it."""
    if name != "FFDGeoComp":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from pygeo.mphys import OM_DVGEOCOMP

    class FFDGeoComp(OM_DVGEOCOMP):
        """OM_DVGEOCOMP for every derivative mode, plus twist and the symmetry pin.

        Forward mode: ``DVGeometry.totalSensitivityProd`` returns ``np.zeros((0, 3))``
        on a rank whose point set is empty but a flat ``(3N,)`` array elsewhere, and
        OM_DVGEOCOMP adds it to the flat distributed output. The builder's rank-0
        surface partition leaves every other rank empty, so forward mode raised a
        broadcast error there and rank 0 hung in the next collective.
        ``compute_jacvec_product`` flattens the product on every rank. Reverse mode
        delegates to ``OM_DVGEOCOMP`` unchanged, which never calls the product.
        """

        def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode):
            if mode == "fwd":
                for dvgeo in self.DVGeos.values():
                    if "totalSensitivityProd" not in vars(dvgeo):
                        product = dvgeo.totalSensitivityProd
                        dvgeo.totalSensitivityProd = lambda vec, name, *args, _product=product, **kwargs: np.asarray(
                            _product(vec, name, *args, **kwargs)
                        ).reshape(-1)
            super().compute_jacvec_product(inputs, d_inputs, d_outputs, mode)

        def add_twist_dvs(self, twist_cfg):
            """Register the TE twist axis and global DV; returns the DV count."""
            n_axis = add_twist_axis(self.nom_getDVGeo(), twist_cfg)
            n_dv = twist_cfg.n_dv
            self.nom_addGlobalDV(
                TWIST_DV_NAME,
                value=np.full(n_dv, twist_cfg.init_deg),
                func=twist_function(n_axis, twist_cfg.include_root),
            )
            return n_dv

        def nom_pin_points(self, output_name, rows, axis, reference):
            """Keep ``rows`` of point set ``output_name`` on their ``reference`` ``axis`` value.

            Replaces the three DVGeometry calls ``OM_DVGEOCOMP`` makes for a point
            set: ``update`` (output), ``totalSensitivity`` (reverse) and
            ``totalSensitivityProd`` (forward). Other point sets, such as
            DVConstraints', pass through unchanged. The forward product is also
            flattened, which covers the empty-rank case ``compute_jacvec_product``
            patches and which that patch skips once ``totalSensitivityProd`` is an
            instance attribute.
            """
            dvgeo = self.nom_getDVGeo()
            reference = np.asarray(reference, dtype=float).reshape(-1, 3)
            rows = np.asarray(rows, dtype=int)
            flat = rows * 3 + axis
            update = dvgeo.update
            sensitivity = dvgeo.totalSensitivity
            product = dvgeo.totalSensitivityProd

            def pinned_update(ptSetName, *args, **kwargs):
                out = update(ptSetName, *args, **kwargs)
                if ptSetName != output_name or rows.size == 0:
                    return out
                out = np.array(out, dtype=float)  # a copy: never write into pyGeo's storage
                out.reshape(-1, 3)[rows, axis] = reference[rows, axis]
                return out

            def pinned_sensitivity(dIdpt, ptSetName, *args, **kwargs):
                if ptSetName == output_name and rows.size:
                    dIdpt = np.array(dIdpt, dtype=float)
                    dIdpt[..., rows, axis] = 0.0
                return sensitivity(dIdpt, ptSetName, *args, **kwargs)

            def pinned_product(vec, ptSetName, *args, **kwargs):
                out = np.asarray(product(vec, ptSetName, *args, **kwargs), dtype=float).reshape(-1)
                if ptSetName == output_name and rows.size:
                    out = out.copy()
                    out[flat] = 0.0
                return out

            dvgeo.update = pinned_update
            dvgeo.totalSensitivity = pinned_sensitivity
            dvgeo.totalSensitivityProd = pinned_product

    FFDGeoComp.__qualname__ = "FFDGeoComp"
    globals()[name] = FFDGeoComp
    return FFDGeoComp
