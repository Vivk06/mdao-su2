"""Geometry and design-variable tables of the run configuration."""

import re
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from ..base.errors import ConfigError
from ..geometry.ffd_lattice import box_lattice, validate_box
from ..geometry.parameterizations import spec_for
from .toml_processor import check_keys, parse_floats, sub_table


@dataclass(frozen=True)
class FFDBoxConfig:
    """``[geometry.ffd_box.<name>]``: an FFD lattice stated as 8 corners, counts and optional stations.

    The points are the trilinear map of the corners (Plot3D corner order, ``i``
    fastest) at the products of the stations; an omitted ``stations_*`` is uniform.
    """

    corners: tuple
    counts: tuple
    stations_i: tuple | None = None
    stations_j: tuple | None = None
    stations_k: tuple | None = None

    _NAME = re.compile(r"[A-Za-z0-9_-]+")

    @classmethod
    def from_dict(cls, data, name):
        ctx = f"[geometry.ffd_box.{name}]"
        if not cls._NAME.fullmatch(name):
            raise ConfigError(f"{ctx}: the box name must use letters, digits, '_' and '-' only (it names a file)")
        if not isinstance(data, dict):
            raise ConfigError(f"{ctx} must be a table, got {type(data).__name__}")
        check_keys(cls, data, ctx)
        missing = [k for k in ("corners", "counts") if k not in data]
        if missing:
            raise ConfigError(f"{ctx}: {missing} must be set")
        stations = [data.get(f"stations_{a}") for a in "ijk"]
        try:
            corners, counts, _ = validate_box(data["corners"], data["counts"], stations)
        except ValueError as exc:
            raise ConfigError(f"{ctx}: {exc}") from None
        return cls(
            corners=tuple(tuple(float(v) for v in p) for p in corners),
            counts=counts,
            **{f"stations_{a}": None if s is None else tuple(float(v) for v in s) for a, s in zip("ijk", stations)},
        )

    @property
    def stations(self):
        """The three station tuples with the uniform ones expanded."""
        return validate_box(self.corners, self.counts, (self.stations_i, self.stations_j, self.stations_k))[2]

    @property
    def definition(self):
        """The box as ``(corners, counts, stations)``, uniform stations expanded: equal boxes compare equal."""
        return (self.corners, self.counts, self.stations)

    @property
    def lattice(self):
        """Control points ``(ni, nj, nk, 3)``."""
        return box_lattice(self.corners, self.counts, (self.stations_i, self.stations_j, self.stations_k))


@dataclass(frozen=True)
class GeometryConfig:
    parameterization: str = "ffd"
    #: Name of an ``ffd_box`` or ``ffd_files`` entry; required when an FFD shape block is on.
    ffd: str = ""
    zspan: float = 0.5  # MUST match geometry/ffd_lattice.py ZSPAN
    #: Hand-built lattices (Plot3D files, case-root-relative); every other lattice is an ``ffd_box``.
    ffd_files: dict[str, str] = field(default_factory=dict)
    ffd_box: dict[str, FFDBoxConfig] = field(default_factory=dict)
    #: FFD spline basis: 'pygeo_default' (cubic), 'bezier' (order=nCtl), or explicit int kmax.
    ffd_order: Any = "pygeo_default"
    #: CST-only: Selig-format airfoil .dat (case-root-relative).
    dat_file: str = ""
    #: CST-only: number of CST coefficients per surface (int or [n_upper, n_lower]).
    n_cst: Any = 8
    #: Hold wall nodes that lie on a bc = "sym" plane on that plane:
    #: their normal displacement and its derivative rows are zeroed.
    pin_symmetry: bool = False

    FFD_ORDERS = ("pygeo_default", "bezier")

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[geometry]")
        d = dict(data)
        d["ffd_files"] = dict(sub_table(data, "ffd_files"))
        d["ffd_box"] = {name: FFDBoxConfig.from_dict(box, name) for name, box in sub_table(data, "ffd_box").items()}
        both = sorted(set(d["ffd_files"]) & set(d["ffd_box"]))
        if both:
            raise ConfigError(f"[geometry] {both} name both an ffd_files entry and an ffd_box; each name selects one")
        order = d.get("ffd_order", "pygeo_default")
        if isinstance(order, str):
            if order not in cls.FFD_ORDERS:
                raise ConfigError(
                    f"[geometry] ffd_order={order!r} must be one of {list(cls.FFD_ORDERS)} or an integer kmax"
                )
        else:
            d["ffd_order"] = int(order)
            if d["ffd_order"] < 2:
                raise ConfigError("[geometry] ffd_order (kmax) must be >= 2")
        if "n_cst" in d:
            n = d["n_cst"]
            if isinstance(n, list):
                if len(n) != 2:
                    raise ConfigError(f"[geometry] n_cst must be an integer or a [n_upper, n_lower] pair, got {n!r}")
                d["n_cst"] = [int(v) for v in n]
            else:
                d["n_cst"] = int(n)
        if "pin_symmetry" in d:
            if not isinstance(d["pin_symmetry"], bool):
                raise ConfigError(f"[geometry] pin_symmetry must be true or false, got {d['pin_symmetry']!r}")
        return cls(**d)

    def dvgeo_options(self, lattice_shape):
        """Kwargs for ``DVGeometry`` — ``{}`` or ``{'kmax': n}``; ``lattice_shape`` is ``(ni, nj, nk)``."""
        if self.ffd_order == "pygeo_default":
            return {}
        if self.ffd_order == "bezier":
            return {"kmax": max(int(n) for n in lattice_shape)}
        return {"kmax": int(self.ffd_order)}

    @property
    def ffd_names(self):
        """Every selectable lattice name: the union of ``ffd_box`` and ``ffd_files``."""
        return sorted(set(self.ffd_box) | set(self.ffd_files))

    @property
    def ffd_selected(self):
        """The selected lattice: an ``FFDBoxConfig``, or the case-root-relative path of an ``ffd_files`` entry."""
        if self.ffd in self.ffd_box:
            return self.ffd_box[self.ffd]
        if self.ffd in self.ffd_files:
            return self.ffd_files[self.ffd]
        raise ConfigError(
            f"[geometry] ffd={self.ffd!r} has no entry in [geometry.ffd_box] or [geometry.ffd_files]; "
            f"known: {self.ffd_names}"
        )


def _unit_vector(val, ctx="[dv.shape] direction"):
    """Resolve 'x'/'y'/'z' or [x,y,z] to a unit 3-vector tuple."""
    import math as _math

    directions_map = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    if isinstance(val, str):
        if val not in directions_map:
            raise ConfigError(f"{ctx}={val!r} must be one of {sorted(directions_map)} or an explicit [x, y, z]")
        return directions_map[val]
    vec = parse_floats(val, ctx, 3)
    norm = _math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        raise ConfigError(f"{ctx} must not be the zero vector")
    return tuple(v / norm for v in vec)


@dataclass(frozen=True)
class FFDShapePointConfig:
    index: tuple[int, int, int]
    vector: tuple[float, float, float]


@dataclass(frozen=True)
class FFDShapeGroupConfig:
    points: tuple[FFDShapePointConfig, ...]
    bound: float
    scaler: float

    @classmethod
    def from_dict(cls, data, number):
        ctx = f"[dv.shape] groups[{number}]"
        if not isinstance(data, dict) or set(data) != {"points", "bound", "scaler"}:
            raise ConfigError(f"{ctx} needs exactly points, bound, and scaler")
        try:
            bound, scaler = float(data["bound"]), float(data["scaler"])
        except TypeError, ValueError:
            raise ConfigError(f"{ctx} bound and scaler must be numeric") from None
        if not all(isfinite(v) and v > 0 for v in (bound, scaler)):
            raise ConfigError(f"{ctx} bound and scaler must be finite and positive")
        points = data["points"]
        if not isinstance(points, list) or not points:
            raise ConfigError(f"{ctx} points must be a nonempty list")
        parsed = []
        seen = set()
        for row in points:
            if not isinstance(row, dict) or set(row) != {"index", "vector"}:
                raise ConfigError(f"{ctx} point needs exactly index and vector")
            index = row["index"]
            if not isinstance(index, list) or len(index) != 3 or any(type(v) is not int or v < 0 for v in index):
                raise ConfigError(f"{ctx} point index must be a zero-based nonnegative (i,j,k) triple")
            index = tuple(index)
            if index in seen:
                raise ConfigError(f"{ctx} repeats point {index}")
            seen.add(index)
            try:
                vector = tuple(float(v) for v in row["vector"])
            except TypeError, ValueError:
                raise ConfigError(f"{ctx} point vector must be a 3-vector") from None
            if len(vector) != 3 or not all(isfinite(v) for v in vector) or not any(v != 0 for v in vector):
                raise ConfigError(f"{ctx} point vector must be finite and nonzero")
            parsed.append(FFDShapePointConfig(index, vector))
        return cls(tuple(sorted(parsed, key=lambda point: point.index)), bound, scaler)


@dataclass(frozen=True)
class ShapeDVConfig:
    enabled: bool = False  # toggle dv.shape (config/feature_switches.py)
    pattern: str = "control_point_2d"
    bound: float = 0.05  # singlepoint.py:63
    #: Lower bound 0 instead of -bound: every DV moves the surface outward when
    #: positive (thickness2d, or ffd3d on the upper row only).
    outward_only: bool = False
    scaler: Any = "auto"  # "auto" -> 1/bound (singlepoint.py:108)
    n_basis: int = 0  # bspline only: 0 -> auto (match control_point_2d count)
    degree: int = 3  # bspline only: cubic by default
    n_le: int = 0  # extra local DVs near LE; 0 = off
    free_te: bool = False  # free TE bodily y; see geometry/ffd._le_te_shapes

    direction: Any = "y"  # 'x'|'y'|'z' or explicit 3-vector
    link_k: bool = True  # link k=0/k=1 planes (2D pattern); False for 3D
    #: Lattice indices held fixed per axis. Stand-in for SU2's FFD_CONTINUITY.
    freeze_i: tuple[int, ...] = ()
    freeze_j: tuple[int, ...] = ()
    freeze_k: tuple[int, ...] = ()
    #: Individual fixed points as zero-based (i,j,k) triples. Use freeze_points_from_figure for 1-based.
    freeze_points: tuple[tuple[int, int, int], ...] = ()

    directions: tuple[Any, ...] = ()  # per-direction overrides; () → (direction,)
    bounds: tuple[float, ...] = ()  # per-direction step bounds; () → (bound,) broadcast
    groups: tuple[FFDShapeGroupConfig, ...] = ()  # ordered explicit shape functions

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[dv.shape]")
        d = dict(data)
        if "bound" in d:
            d["bound"] = float(d["bound"])
        for k in ("n_basis", "degree", "n_le"):
            if k in d:
                d[k] = int(d[k])
        if "link_k" in d:
            d["link_k"] = bool(d["link_k"])
        if "outward_only" in d:
            d["outward_only"] = bool(d["outward_only"])
        for k in ("freeze_i", "freeze_j", "freeze_k"):
            if k in d:
                try:
                    d[k] = tuple(int(v) for v in d[k])
                except TypeError, ValueError:
                    raise ConfigError(f"[dv.shape] {k} must be a list of lattice indices, got {d[k]!r}") from None
        if "freeze_points" in d:
            pts = []
            for row in d["freeze_points"]:
                try:
                    i, j, k = (int(v) for v in row)
                except TypeError, ValueError:
                    raise ConfigError(f"[dv.shape] freeze_points rows must be (i, j, k) triples, got {row!r}") from None
                pts.append((i, j, k))
            d["freeze_points"] = tuple(pts)
        if "directions" in d:
            try:
                d["directions"] = tuple(d["directions"])
            except TypeError:
                raise ConfigError(f"[dv.shape] directions must be a list, got {d['directions']!r}") from None
        if "bounds" in d:
            try:
                d["bounds"] = tuple(float(v) for v in d["bounds"])
            except TypeError, ValueError:
                raise ConfigError(f"[dv.shape] bounds must be a list of numbers, got {d['bounds']!r}") from None
        if d.get("pattern") == "grouped_shape":
            forbidden = sorted(
                set(d)
                & {
                    "direction",
                    "directions",
                    "bounds",
                    "n_basis",
                    "degree",
                    "n_le",
                    "free_te",
                    "link_k",
                    "outward_only",
                }
            )
            if forbidden:
                raise ConfigError(f"[dv.shape] grouped_shape uses explicit vectors; remove {forbidden}")
        if "groups" in d and d.get("pattern", "control_point_2d") != "grouped_shape":
            raise ConfigError('[dv.shape] groups requires pattern="grouped_shape"')
        if "groups" in d:
            if not isinstance(d["groups"], list):
                raise ConfigError("[dv.shape] groups must be a list")
            d["groups"] = tuple(FFDShapeGroupConfig.from_dict(row, i) for i, row in enumerate(d["groups"]))
        cfg = cls(**d)
        if cfg.enabled and cfg.pattern == "grouped_shape":
            if not cfg.groups:
                raise ConfigError("[dv.shape] grouped_shape needs at least one group")
            return cfg
        if not cfg.enabled:  # an off block is not range-checked
            return cfg
        _ = cfg.resolved_direction  # fail at load, not at model build
        _ = cfg.resolved_directions  # fail at load for multi-direction too
        _ = cfg.resolved_bounds
        _ = cfg.resolved_scalers
        return cfg

    @property
    def resolved_direction(self):
        """The movement direction as a unit 3-vector (plain tuple)."""
        return _unit_vector(self.direction, "[dv.shape] direction")

    @property
    def resolved_directions(self):
        """All movement directions as a tuple of unit 3-vectors."""
        if not self.directions:
            return (self.resolved_direction,)
        return tuple(_unit_vector(d, f"[dv.shape] directions[{i}]") for i, d in enumerate(self.directions))

    @property
    def resolved_bounds(self):
        """Per-direction step bounds; broadcasts scalar ``bound`` when empty."""
        dirs = self.resolved_directions
        if not self.bounds:
            return (self.bound,) * len(dirs)
        return tuple(self.bounds)

    @property
    def resolved_scalers(self):
        """Per-direction scalers; ``'auto'`` → ``1/bound_i`` per direction."""
        if isinstance(self.scaler, str):
            if self.scaler != "auto":
                raise ConfigError(f'[dv.shape] scaler must be a number or "auto", got {self.scaler!r}')
            return tuple(1.0 / b for b in self.resolved_bounds)
        s = float(self.scaler)
        return (s,) * len(self.resolved_directions)

    @property
    def resolved_scaler(self):
        if isinstance(self.scaler, str):
            if self.scaler != "auto":
                raise ConfigError(f'[dv.shape] scaler must be a number or "auto", got {self.scaler!r}')
            return 1.0 / self.bound
        return float(self.scaler)


@dataclass(frozen=True)
class HicksHenneDVConfig:
    """Hicks--Henne bump amplitudes configured under ``[dv.shape]``."""

    enabled: bool = False  # toggle dv.shape (config/feature_switches.py)
    n_dv: int = 20
    distribution: str = "even"
    bump_width: int = 3
    bound: float = 0.05
    scaler: Any = "auto"
    #: One-sided basis: only the upper amplitudes exist (fixed zero incidence).
    upper_only: bool = False

    DISTRIBUTIONS = ("even", "1-cos")

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[dv.shape]")
        d = dict(data)
        for key in ("n_dv", "bump_width"):
            if key in d:
                d[key] = int(d[key])
        if "bound" in d:
            d["bound"] = float(d["bound"])
        cfg = cls(**d)
        if cfg.enabled and cfg.bound > 0.0:
            _ = cfg.resolved_scaler
        return cfg

    @property
    def resolved_scaler(self):
        if isinstance(self.scaler, str):
            if self.scaler != "auto":
                raise ConfigError(f'[dv.shape] scaler must be a number or "auto", got {self.scaler!r}')
            return 1.0 / self.bound
        return float(self.scaler)


def freeze_points_from_figure(triples):
    """Convert 1-based (i,j,k) lattice labels to 0-based for freeze_points."""
    return tuple((int(i) - 1, int(j) - 1, int(k) - 1) for i, j, k in triples)


@dataclass(frozen=True)
class AlphaDVConfig:
    per_point: bool = True

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[dv.alpha]")
        return cls(**data)


@dataclass(frozen=True)
class TwistDVConfig:
    """``[dv.twist]``: TE twist of the wing FFD sections, in degrees, nose-up positive.

    Toggle ``dv.twist``. Off when absent; when on, every field
    below except ``enabled`` is required (``config/feature_switches.py``).
    """

    enabled: bool = False
    n: int | None = None  # FFD spanwise sections (reference-axis points)
    lower_deg: float | None = None
    upper_deg: float | None = None
    scaler: float | None = None
    include_root: bool | None = None  # twist the y = 0 section too (benchmark paper p. 23)
    axis_x_fraction: float | None = None  # pyGeo xFraction of the TE axis in the box
    init_deg: float | None = None

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[dv.twist]")
        d = dict(data)
        if "n" in d:
            d["n"] = int(d["n"])
        for k in ("lower_deg", "upper_deg", "scaler", "axis_x_fraction", "init_deg"):
            if k in d:
                d[k] = float(d[k])
        for k in ("enabled", "include_root"):
            if k in d and not isinstance(d[k], bool):
                raise ConfigError(f"[dv.twist] {k} must be true or false, got {d[k]!r}")
        return cls(**d)

    @property
    def n_dv(self):
        """Twist DVs: one per section, less the root when it is held."""
        return self.n if self.include_root else self.n - 1


def shape_dv_bounds(shape, parameterization, n_shape, counts=None):
    """Lower and upper bounds of the shape array, scalar or per DV.

    ``shape`` is the ``[dv.shape]`` table; ``counts`` are the per-direction DV
    counts of the embedded geometry. A multi-direction pattern needs them and
    gives None without.
    """
    if parameterization == "ffd" and shape.pattern == "grouped_shape":
        import numpy as np

        bounds = np.asarray([group.bound for group in shape.groups], dtype=float)
        if len(bounds) != n_shape:
            raise ConfigError(f"grouped_shape has {len(bounds)} groups but {n_shape} shape DVs")
        return -bounds, bounds
    return spec_for(parameterization).shape_bounds(shape, n_shape, counts)


@dataclass(frozen=True)
class DVConfig:
    shape: Any = field(default_factory=ShapeDVConfig)
    twist: TwistDVConfig = field(default_factory=TwistDVConfig)
    alpha: AlphaDVConfig = field(default_factory=AlphaDVConfig)
    #: A recorded design to start from: a run id or ``<run>/evaluations/<name>``
    #: under the output root (``config/design_start.py``).
    start: str = ""

    @classmethod
    def from_dict(cls, data, parameterization="ffd"):
        check_keys(cls, data, "[dv]")
        from .parameterization_hooks import HOOKS

        hooks = HOOKS.get(parameterization)
        shape_cls = hooks.shape_config if hooks else ShapeDVConfig
        start = data.get("start", "")
        if not isinstance(start, str):
            raise ConfigError(f"[dv] start must be a run id or an evaluation folder, got {start!r}")
        return cls(
            shape=shape_cls.from_dict(sub_table(data, "shape")),
            twist=TwistDVConfig.from_dict(sub_table(data, "twist")),
            alpha=AlphaDVConfig.from_dict(sub_table(data, "alpha")),
            start=start,
        )


def build_design_variable_table(cfg):
    """Resolved DV inventory in production order, with physical bounds and scaling."""
    import numpy as np

    from ..geometry.ffd import shape_functions
    from ..geometry.parameterizations import has

    counts_by_name = {}
    if cfg.dv.shape.enabled:
        if cfg.geometry.parameterization == "hicks_henne":
            n = cfg.dv.shape.n_dv * (1 if cfg.dv.shape.upper_only else 2)
            counts = (n,)
        elif cfg.geometry.parameterization == "cst":
            value = cfg.geometry.n_cst
            n = 2 * value if isinstance(value, int) else sum(value)
            counts = (n,)
        else:
            n = len(shape_functions(cfg.dv.shape, cfg.ffd_shape))
            from ..geometry.ffd import FFD_PATTERN_CAPABILITIES

            capability = FFD_PATTERN_CAPABILITIES[cfg.dv.shape.pattern]
            ndir = len(cfg.dv.shape.resolved_directions) if capability.directions == "multiple" else 1
            counts = (n // ndir,) * ndir
        counts_by_name["shape"] = (n, counts)
    if cfg.dv.twist.enabled:
        n = cfg.dv.twist.n_dv
        counts_by_name["twist"] = (n, (n,))
    rows = []
    for name, (n, counts) in counts_by_name.items():
        if name == "shape":
            shape = cfg.dv.shape
            lower, upper = shape_dv_bounds(shape, cfg.geometry.parameterization, n, counts)
            scaler = (
                np.asarray([group.scaler for group in shape.groups])
                if cfg.geometry.parameterization == "ffd" and shape.pattern == "grouped_shape"
                else np.repeat(shape.resolved_scalers, counts)
                if has(cfg, "directions") and len(counts) > 1
                else shape.resolved_scaler
            )
        else:
            lower, upper, scaler = cfg.dv.twist.lower_deg, cfg.dv.twist.upper_deg, cfg.dv.twist.scaler
        lo, hi, sc = (np.broadcast_to(v, (n,)) for v in (lower, upper, scaler))
        for i in range(n):
            hh = name == "shape" and cfg.geometry.parameterization == "hicks_henne"
            side = ("upper" if i < cfg.dv.shape.n_dv else "lower") if hh else "basis-defined"
            rows.append(
                dict(
                    order=len(rows),
                    name=name,
                    index=i,
                    side=side,
                    sign=("+y outward" if side == "upper" else "-y outward")
                    if hh
                    else "nose-up degrees"
                    if name == "twist"
                    else "configured basis direction",
                    lower=float(lo[i]),
                    upper=float(hi[i]),
                    scaler=float(sc[i]),
                    **(
                        {"label": f"group[{i}]"}
                        if name == "shape"
                        and cfg.geometry.parameterization == "ffd"
                        and cfg.dv.shape.pattern == "grouped_shape"
                        else {}
                    ),
                )
            )
    for i, point in enumerate(cfg.points):
        if point.alpha == "design":
            rows.append(
                dict(
                    order=len(rows),
                    name=f"alpha_{i}",
                    point_id=point.id,
                    index=0,
                    side="point",
                    sign="degrees",
                    lower=point.aoa_lower,
                    upper=point.aoa_upper,
                    scaler=point.aoa_scaler,
                )
            )
    return rows
