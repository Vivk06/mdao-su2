"""Solver controls and run-level operating points."""

from dataclasses import asdict, dataclass, field
from typing import Any

from ..base.errors import ConfigError
from .case_settings import FreestreamConfig
from .formulation_compiler import weight_total
from .toml_processor import check_keys, sub_table


@dataclass(frozen=True)
class SolverBlockConfig:
    """Per-side solver keys: iter cap, MG depth, CFL adapt, residual floor."""

    iter: int = 10000
    mglevel: int = 3
    cfl_adapt: bool = True  # multipoint.py:105
    cfl_adapt_param: str = "( 0.1, 2.0, 1.0, 100.0 )"
    conv_residual_minval: float = -9.0
    # Which keys the user actually wrote, as opposed to dataclass defaults.
    _explicit_keys: frozenset = field(default_factory=frozenset, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data, ctx, explicit=None):
        check_keys(cls, data, ctx)
        d = dict(data)
        d.pop("_explicit_keys", None)
        if "iter" in d:
            d["iter"] = int(d["iter"])
        if "mglevel" in d:
            d["mglevel"] = int(d["mglevel"])
        if "conv_residual_minval" in d:
            d["conv_residual_minval"] = float(d["conv_residual_minval"])
        return cls(_explicit_keys=frozenset(d if explicit is None else explicit), **d)


@dataclass(frozen=True)
class NumericsConfig:
    """Convective scheme/gradient reconstruction, shared by both sides: the discrete
    adjoint differentiates the primal discretization.
    """

    conv_method_flow: str = "JST"
    muscl_flow: str = "NO"
    slope_limiter_flow: str = "VENKATAKRISHNAN"
    venkat_limiter_coeff: float = 0.03
    jst_sensor_coeff: str = "( 0.5, 0.02 )"
    time_discre_flow: str = "EULER_IMPLICIT"
    conv_method_turb: str = "SCALAR_UPWIND"
    muscl_turb: str = "NO"
    slope_limiter_turb: str = "VENKATAKRISHNAN"
    time_discre_turb: str = "EULER_IMPLICIT"
    num_method_grad: str = "WEIGHTED_LEAST_SQUARES"
    cfl_number: float = 4.0

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[solver.numerics]")
        d = dict(data)
        for k in ("venkat_limiter_coeff", "cfl_number"):
            if k in d:
                d[k] = float(d[k])
        return cls(**d)


@dataclass(frozen=True)
class LinearSolverConfig:
    """LINEAR_SOLVER* on both paths. ``error`` is a string to preserve cfg format."""

    solver: str = "FGMRES"
    error: str = "1E-1"
    iter: int = 3
    prec: str = "ILU"  # SU2's default; emitted only when changed

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[solver.linear]")
        d = dict(data)
        if "error" in d:
            d["error"] = str(d["error"])
        if "iter" in d:
            d["iter"] = int(d["iter"])
        return cls(**d)


@dataclass(frozen=True)
class MultigridConfig:
    """Multigrid cycle/smoothing. Counts are per-level; MG_*_SMOOTH derived from mglevel."""

    cycle: str = "V_CYCLE"
    pre_smooth: int = 4
    post_smooth: int = 4
    correction_smooth: int = 1
    damp_restriction: float = 0.5
    damp_prolongation: float = 0.5

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[solver.multigrid]")
        d = dict(data)
        for k in ("pre_smooth", "post_smooth", "correction_smooth"):
            if k in d:
                d[k] = int(d[k])
        for k in ("damp_restriction", "damp_prolongation"):
            if k in d:
                d[k] = float(d[k])
        return cls(**d)


@dataclass(frozen=True)
class ConvergenceConfig:
    """Cauchy criterion and start iteration. Residual floor is per-side."""

    startiter: int = 10
    cauchy_elems: int = 100
    cauchy_eps: str = "1E-6"

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[solver.convergence]")
        d = dict(data)
        for k in ("startiter", "cauchy_elems"):
            if k in d:
                d[k] = int(d[k])
        if "cauchy_eps" in d:
            d["cauchy_eps"] = str(d["cauchy_eps"])
        return cls(**d)


@dataclass(frozen=True)
class AdjointConfig:
    """Discrete-adjoint-only keys. FROZEN_VISC_CONT deliberately excluded."""

    frozen_visc_disc: bool = False
    frozen_limiter_disc: bool = False
    relaxation_factor: float = 1.0  # RELAXATION_FACTOR_ADJOINT
    objective_function: str = "DRAG"  # the driver switches this to LIFT

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[solver.adjoint_settings]")
        d = dict(data)
        if "relaxation_factor" in d:
            d["relaxation_factor"] = float(d["relaxation_factor"])
        return cls(**d)


@dataclass(frozen=True)
class SolverConfig:
    primal: SolverBlockConfig = field(default_factory=SolverBlockConfig)
    # Adjoint: MGLEVEL 0 always, validate.py enforces.
    adjoint: SolverBlockConfig = field(
        default_factory=lambda: SolverBlockConfig(iter=20000, mglevel=0, conv_residual_minval=-8.0)
    )
    numerics: NumericsConfig = field(default_factory=NumericsConfig)
    linear: LinearSolverConfig = field(default_factory=LinearSolverConfig)
    multigrid: MultigridConfig = field(default_factory=MultigridConfig)
    convergence: ConvergenceConfig = field(default_factory=ConvergenceConfig)
    adjoint_settings: AdjointConfig = field(default_factory=AdjointConfig)
    #: ``[solver.su2_extra]`` passthrough: ``{'both'|'primal'|'adjoint':
    #: {SU2_KEY: value}}``. Keys are checked against the SU2 scan in validate.py.
    su2_extra: dict[str, dict[str, Any]] = field(default_factory=lambda: {"both": {}, "primal": {}, "adjoint": {}})

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[solver]")
        extra = dict(sub_table(data, "su2_extra"))
        sides = {"primal": dict(sub_table(extra, "primal")), "adjoint": dict(sub_table(extra, "adjoint"))}
        both = {k: v for k, v in extra.items() if k not in sides}
        for side, table in sides.items():
            clash = sorted(set(table) & set(both))
            if clash:
                raise ConfigError(f"[solver.su2_extra] {clash} set both shared and under .{side}; a key has one home")
        for table in (both, *sides.values()):
            for key, value in table.items():
                items = value if isinstance(value, list) else [value]
                if not all(isinstance(v, (str, int, float, bool)) for v in items):
                    raise ConfigError(
                        f"[solver.su2_extra] {key}: values must be strings, numbers, booleans, or lists of them"
                    )
        primal = SolverBlockConfig.from_dict(sub_table(data, "primal"), "[solver.primal]")
        adj_data = sub_table(data, "adjoint")
        check_keys(SolverBlockConfig, adj_data, "[solver.adjoint]")
        adj_defaults = SolverBlockConfig(iter=20000, mglevel=0, conv_residual_minval=-8.0)
        merged = {k: v for k, v in asdict(adj_defaults).items() if not k.startswith("_")}
        merged.update(adj_data)
        return cls(
            primal=primal,
            adjoint=SolverBlockConfig.from_dict(merged, "[solver.adjoint]", explicit=set(adj_data)),
            numerics=NumericsConfig.from_dict(sub_table(data, "numerics")),
            linear=LinearSolverConfig.from_dict(sub_table(data, "linear")),
            multigrid=MultigridConfig.from_dict(sub_table(data, "multigrid")),
            convergence=ConvergenceConfig.from_dict(sub_table(data, "convergence")),
            adjoint_settings=AdjointConfig.from_dict(sub_table(data, "adjoint_settings")),
            su2_extra={"both": both, **sides},
        )


# ------------------------------------------------------- mesh deformation


@dataclass(frozen=True)
class DeformConfig:
    """SU2 in-memory mesh deformation. Defaults match SU2 v8.5 CConfig.cpp."""

    linear_solver: str = "FGMRES"  # CConfig.cpp:2488
    linear_solver_prec: str = "ILU"  # CConfig.cpp:2490
    linear_solver_error: float = 1e-14  # CConfig.cpp:2492
    linear_solver_iter: int = 1000  # CConfig.cpp:2494
    stiffness_type: str = "WALL_DISTANCE"  # CConfig.cpp:2480 (SOLID_WALL_DISTANCE)
    nonlinear_iter: int = 1  # CConfig.cpp:2474
    console_output: bool = False  # CConfig.cpp:2472
    # Emitted only when user wrote [deform] in TOML.
    _explicit_keys: frozenset = field(default_factory=frozenset, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[deform]")
        d = dict(data)
        d.pop("_explicit_keys", None)
        if "linear_solver_error" in d:
            d["linear_solver_error"] = float(d["linear_solver_error"])
        for k in ("linear_solver_iter", "nonlinear_iter"):
            if k in d:
                d[k] = int(d[k])
        return cls(_explicit_keys=frozenset(d), **d)

    @property
    def emit(self):
        """True when [deform] was written in the TOML at all."""
        return bool(self._explicit_keys)


# --------------------------------------------------------------- remeshing


def _bl_thickness(first_cell_height, growth_ratio, n_layers):
    """Total BL depth: h1*(r**n - 1)/(r - 1)."""
    if growth_ratio == 1.0:
        return first_cell_height * n_layers
    return first_cell_height * (growth_ratio**n_layers - 1) / (growth_ratio - 1)


def _layers_for_thickness(first_cell_height, growth_ratio, thickness):
    """Fewest geometric layers reaching ``thickness``. Rounded UP (safe direction)."""
    import math

    if thickness <= first_cell_height:
        return 1
    if growth_ratio == 1.0:
        return max(1, math.ceil(thickness / first_cell_height))
    ratio = 1.0 + thickness * (growth_ratio - 1.0) / first_cell_height
    return max(1, math.ceil(math.log(ratio) / math.log(growth_ratio)))


@dataclass(frozen=True)
class RemeshQualityConfig:
    """Hard gates on generated mesh quality; violation raises om.AnalysisError."""

    min_first_cell_height_ratio: float = 0.5  # measured / requested
    max_first_cell_height_ratio: float = 2.0
    min_bl_thickness_ratio: float = 0.5
    max_bl_thickness_ratio: float = 2.0
    max_skewness: float = 0.85
    # Gated on p99 (not max) because BL cells are naturally high-AR. Baseline p99=1075.
    max_aspect_ratio_p99: float = 2000.0

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[remesh.quality]")
        return cls(**{k: float(v) for k, v in data.items()})


@dataclass(frozen=True)
class RemeshSolverConfig:
    """Overrides [solver] on remesh path: MG=0 (unstable on hybrid gmsh meshes)."""

    primal_iter: int = 50000
    primal_mglevel: int = 0
    adjoint_iter: int = 30000
    adjoint_mglevel: int = 0
    primal_conv_residual_minval: float = -9.0  # matches non-remesh path
    adjoint_conv_residual_minval: float = -6.0  # loose; adjoint accuracy bounded by field bias
    cfl_adapt_param: str = "( 0.1, 2.0, 1.0, 1000.0 )"
    adjoint_stall_delta: float = 0.1  # decades improvement threshold
    adjoint_stall_window: int = 2000  # sliding window for stall detection

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[remesh.solver]")
        d = dict(data)
        for k in ("primal_iter", "primal_mglevel", "adjoint_iter", "adjoint_mglevel", "adjoint_stall_window"):
            if k in d:
                d[k] = int(d[k])
        for k in ("primal_conv_residual_minval", "adjoint_conv_residual_minval", "adjoint_stall_delta"):
            if k in d:
                d[k] = float(d[k])
        return cls(**d)


@dataclass(frozen=True)
class RemeshConfig:
    """Gmsh remeshing parameters. Retained for reading older run configurations; generation belongs to airfoilmesh."""

    mode: str = "none"  # No remeshing. The steady driver deforms the mesh in memory.
    first_cell_height: float = 2.0e-6  # chord units, y+~1 at Re=9e6
    growth_ratio: float = 1.2
    n_bl_layers: int = 25
    # >0 overrides n_bl_layers: layer count derived to reach this thickness.
    # Gmsh's default 0.01 once governed silently; the value is now explicit.
    bl_thickness: float = 0.0
    # Fan BL at sharp vertices (TE cusp). 0.0 disables; 60 selects only the TE.
    fan_angle_deg: float = 60.0
    fan_elements: int = 7
    farfield_radius: float = 100.0
    # Ceiling on element size; the slope below governs actual sizes.
    farfield_meshsize: float = 15.0
    # Size field: min(farfield_meshsize, max(near_meshsize, slope * d)).
    # Proportional growth matches baseline mesh h/d profile.
    near_meshsize: float = 0.01
    far_growth_slope: float = 0.07
    wall_meshsize: float = 0.0  # 0.0 -> None (auto from point spacing)
    # Optional wake wedge in the size field (airfoilmesh.mesh2d::size_field_expression);
    # wake_length = 0 is off, and a positive length needs the other three.
    wake_length: float = 0.0
    wake_angles_deg: tuple = ()  # [lo, hi] ray angles from +x, lo < hi
    wake_meshsize: float = 0.0  # size at the TE apex
    wake_stream_slope: float = 0.0  # size growth per unit length along the bisector

    # Extra mesh formats for inspection: 'msh' (gmsh), 'vtk' (ParaView). Empty by default.
    viewable_mesh: tuple = ()
    verbose: bool = False
    mesh_output: str = "remesh/mesh_current_{id}.su2"
    solver: RemeshSolverConfig = field(default_factory=RemeshSolverConfig)
    quality: RemeshQualityConfig = field(default_factory=RemeshQualityConfig)

    @classmethod
    def from_dict(cls, data):
        plain = {k: v for k, v in data.items() if k not in ("solver", "quality")}
        check_keys(cls, plain, "[remesh]")
        for k in (
            "first_cell_height",
            "growth_ratio",
            "bl_thickness",
            "fan_angle_deg",
            "farfield_radius",
            "farfield_meshsize",
            "near_meshsize",
            "far_growth_slope",
            "wall_meshsize",
            "wake_length",
            "wake_meshsize",
            "wake_stream_slope",
        ):
            if k in plain:
                plain[k] = float(plain[k])
        if "wake_angles_deg" in plain:
            plain["wake_angles_deg"] = tuple(float(a) for a in plain["wake_angles_deg"])
        for k in ("n_bl_layers", "fan_elements"):
            if k in plain:
                plain[k] = int(plain[k])
        if "viewable_mesh" in plain:
            # TOML gives a list; the dataclass is frozen, so it must be hashable.
            v = plain["viewable_mesh"]
            plain["viewable_mesh"] = tuple([v] if isinstance(v, str) else v)
        return cls(
            solver=RemeshSolverConfig.from_dict(sub_table(data, "solver")),
            quality=RemeshQualityConfig.from_dict(sub_table(data, "quality")),
            **plain,
        )

    @property
    def enabled(self):
        return self.mode != "none"

    def resolved_bl(self):
        """Return consistent (h1, ratio, n_layers, thickness) quadruple."""
        h, r = self.first_cell_height, self.growth_ratio
        if self.bl_thickness > 0.0:
            # Snap UP to whole layers so gmsh and the quality gate agree.
            n = _layers_for_thickness(h, r, self.bl_thickness)
            return h, r, n, _bl_thickness(h, r, n)
        n = int(self.n_bl_layers)
        return h, r, n, _bl_thickness(h, r, n)

    def gmsh_kwargs(self):
        """Legacy gmsh option record; bl_thickness is explicit."""
        h, r, n, thickness = self.resolved_bl()
        wake = {}
        if self.wake_length > 0.0:
            wake = {
                "wake_length": self.wake_length,
                "wake_angles_deg": tuple(self.wake_angles_deg),
                "wake_meshsize": self.wake_meshsize,
                "wake_stream_slope": self.wake_stream_slope,
            }
        return {
            **wake,
            "first_cell_height": h,
            "growth_ratio": r,
            "n_bl_layers": n,
            "bl_thickness": thickness,
            "fan_angle_deg": self.fan_angle_deg,
            "fan_elements": self.fan_elements,
            "farfield_radius": self.farfield_radius,
            "farfield_meshsize": self.farfield_meshsize,
            "near_meshsize": self.near_meshsize,
            "far_growth_slope": self.far_growth_slope,
            "wall_meshsize": self.wall_meshsize or None,
            "viewable_formats": self.viewable_mesh,
            "verbose": self.verbose,
        }


@dataclass(frozen=True)
class PointConfig:
    """One operating point. ``weight`` is relative — objective divides by sum."""

    id: str
    mach: float
    weight: float = 1.0
    # DEGREES, always. 0 is a placeholder: a point that sets none of the
    # three has alpha fixed at 0.
    aoa_init: float = 0.0
    aoa_lower: float = 0.0
    aoa_upper: float = 0.0
    aoa_scaler: float = 1.0
    freestream: dict[str, Any] | None = None
    target_cl: float | None = None
    #: Lift coefficient the trim aims for at this point; not a constraint.
    start_cl: float | None = None
    alpha: str = "design"
    responses: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data, idx):
        ctx = f"[[points]] #{idx}"
        check_keys(cls, data, ctx)
        d = dict(data)
        raw_freestream = d.pop("freestream", None)
        for req in ("id", "mach"):
            if req not in d:
                raise ConfigError(f"{ctx}: missing required key {req!r}")
        d["id"] = str(d["id"])
        for k in ("mach", "weight", "aoa_init", "aoa_lower", "aoa_upper", "aoa_scaler", "target_cl", "start_cl"):
            if k in d:
                d[k] = float(d[k])
        if raw_freestream is not None:
            if not isinstance(raw_freestream, dict):
                raise ConfigError(f"{ctx}.freestream must be a table")
            parsed = FreestreamConfig.from_dict(raw_freestream, f"{ctx}.freestream")
            d["freestream"] = {key: getattr(parsed, key) for key in raw_freestream}
        if "responses" in d:
            if not isinstance(d["responses"], (list, tuple)):
                raise ConfigError(f"{ctx}.responses must be a list of catalog names")
            d["responses"] = tuple(str(name).lower() for name in d["responses"])
        return cls(**d)


@dataclass(frozen=True)
class ResolvedPoint:
    id: str
    mach: float
    weight: float
    weight_normalized: float
    alpha_mode: str
    aoa_init: float
    aoa_lower: float
    aoa_upper: float
    aoa_scaler: float
    freestream: object
    target_cl: object
    start_cl: object
    responses: tuple
    source: dict


def resolve_points(cfg):
    """Resolve point overrides against case defaults and normalize positive weights."""
    normalizer = weight_total(point for point in cfg.points if point.weight > 0.0)
    if not normalizer:
        return tuple()
    result = []
    for point in cfg.points:
        base = cfg.case.freestream
        freestream_values = {
            key: getattr(base, key)
            for key in ("temperature", "reynolds_number", "reynolds_length", "pressure", "dimensionalization")
        }
        freestream_values.update(point.freestream or {})
        freestream = type(base)(**freestream_values)
        source = {
            "mach": "points",
            "weight": "points",
            "alpha": "points",
            "aoa_init": "points",
            "aoa_lower": "points",
            "aoa_upper": "points",
            "aoa_scaler": "points",
            "target_cl": "points" if point.target_cl is not None else "constraints.lift",
            "start_cl": "points" if point.start_cl is not None else "none",
            "responses": "points",
            "freestream": {
                key: ("points.freestream" if key in (point.freestream or {}) else "case.freestream")
                for key in ("temperature", "reynolds_number", "reynolds_length", "pressure", "dimensionalization")
            },
        }
        result.append(
            ResolvedPoint(
                id=point.id,
                mach=point.mach,
                weight=point.weight,
                weight_normalized=point.weight / normalizer if point.weight > 0 else 0.0,
                alpha_mode=point.alpha,
                aoa_init=point.aoa_init,
                aoa_lower=point.aoa_lower,
                aoa_upper=point.aoa_upper,
                aoa_scaler=point.aoa_scaler,
                freestream=freestream,
                target_cl=(
                    point.target_cl
                    if point.target_cl is not None
                    else (cfg.constraints.lift.trim_target if cfg.constraints.lift.applies(point.id) else None)
                ),
                start_cl=point.start_cl,
                responses=point.responses,
                source=source,
            )
        )
    return tuple(result)


def resolved_points_dict(points):
    """JSON-ready resolved point records."""
    return [asdict(point) for point in points]
