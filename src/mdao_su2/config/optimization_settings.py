"""Objective, optimizer, trim and constraint declarations."""

from dataclasses import dataclass, field
from typing import Any

from ..base.errors import ConfigError
from ..geometry.ffd import AXES_SPAN_Y
from .toml_processor import MIGRATE_HINT, check_keys, parse_floats, sub_table

_RETIRED_OBJECTIVE_KEYS = ("kind", "omega_d", "omega_l", "cd_target", "cl_target")


@dataclass(frozen=True)
class ObjectiveConfig:
    """``[objective]``: an explicit expression and scaler."""

    expression: Any = None
    scaler: Any = None
    parameters: dict[str, float] = field(default_factory=dict)

    @property
    def effective_scaler(self):
        """Scaler for add_objective; validate.py guarantees it is set."""
        return float(self.scaler)

    @classmethod
    def from_dict(cls, data):
        retired = sorted(set(data) & set(_RETIRED_OBJECTIVE_KEYS))
        if retired:
            raise ConfigError(
                f"[objective] {retired} are no longer accepted: state "
                f"expression, scaler and [objective.parameters] instead "
                f"({MIGRATE_HINT})"
            )
        check_keys(cls, data, "[objective]")
        d = dict(data)
        if d.get("expression") is not None:
            d["expression"] = str(d["expression"])
        if d.get("scaler") is not None:
            d["scaler"] = float(d["scaler"])
        params = d.get("parameters") or {}
        if not isinstance(params, dict):
            raise ConfigError("[objective.parameters] must be a table")
        try:
            d["parameters"] = {str(k): float(v) for k, v in params.items()}
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"[objective.parameters]: {exc}") from None
        return cls(**d)


# ------------------------------------------------------------- optimizer

OPT_DEFAULTS = {
    "SLSQP": {"ACC": 1.0e-5, "MAXIT": 60, "IFILE": "opt_SLSQP.txt"},
    "IPOPT": {
        "tol": 1.0e-5,
        "constr_viol_tol": 1.0e-5,
        "max_iter": 100,
        "print_level": 5,
        "output_file": "opt_IPOPT.txt",
        "mu_strategy": "adaptive",
        "limited_memory_max_history": 10,
        "nlp_scaling_method": "none",
        "alpha_for_y": "full",
        "recalc_y": "yes",
    },
    "SNOPT": {
        "Major feasibility tolerance": 1.0e-5,
        "Major optimality tolerance": 1.0e-5,
        "Minor feasibility tolerance": 1.0e-5,
        "Verify level": -1,
        "Function precision": 1.0e-5,
        "Major iterations limit": 100,
        "Nonderivative linesearch": None,
        "Print file": "opt_SNOPT_print.txt",
        "Summary file": "opt_SNOPT_summary.txt",
    },
}
OPTIMIZERS = tuple(OPT_DEFAULTS)


@dataclass(frozen=True)
class OptimizerConfig:
    name: str = "SLSQP"
    debug_print: list[str] = field(default_factory=lambda: ["nl_cons", "objs", "desvars"])
    print_opt_prob: bool = True
    hist_file: str = ""  # '' -> opt_<NAME>.hst
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data):
        plain = {k: v for k, v in data.items() if k not in OPT_DEFAULTS}
        check_keys(cls, plain, "[optimizer]")
        settings = {}
        for opt in OPT_DEFAULTS:
            merged = dict(OPT_DEFAULTS[opt])
            merged.update(sub_table(data, opt))
            settings[opt] = merged
        plain.pop("settings", None)
        return cls(settings=settings, **plain)

    @property
    def opt_settings(self):
        try:
            return dict(self.settings[self.name])
        except KeyError:
            raise ConfigError(f"[optimizer] unknown optimizer {self.name!r}; known: {sorted(OPT_DEFAULTS)}") from None

    def resolved_hist_file(self):
        return self.hist_file or f"opt_{self.name}.hst"


# ------------------------------------------------------------------ trim


@dataclass(frozen=True)
class TrimConfig:
    """Secant trim on alpha for C_L = target, before the optimizer starts."""

    enabled: bool = False
    max_iter: int = 6  # multipoint.py:416
    tol: float = 1.0e-4
    dcl_da_init: float = 0.11  # deg^-1 seed, multipoint.py:439
    alpha_clip: tuple[float, float] = (0.0, 5.0)

    @classmethod
    def from_dict(cls, data):
        fixed = sorted(k for k in data if k.startswith("fixed_cl"))
        if fixed:
            raise ConfigError(
                f"[trim] {fixed}: SU2 FIXED_CL_MODE was removed. Its "
                f"primal-only alpha update left the adjoint linearizing at the input "
                f"alpha. Target lift with [constraints.lift] equals and [trim] "
                f"enabled = true (alpha as a design variable)."
            )
        check_keys(cls, data, "[trim]")
        d = dict(data)
        if "alpha_clip" in d:
            lo, hi = parse_floats(d["alpha_clip"], "[trim] alpha_clip", 2)
            d["alpha_clip"] = (lo, hi)
        return cls(**d)


LIFT_KINDS = ("equals", "min", "range")
MOMENT_KINDS = ("equals", "min", "max", "range")
MOMENT_AXES = ("x", "y", "z")


def _point_ids(value, ctx):
    """``points`` of a constraint table: a list of point ids, or None when absent."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{ctx} points must be a list of point ids, got {value!r}")
    return tuple(value)


@dataclass(frozen=True)
class LiftConstraintConfig:
    """``[constraints.lift]``: off unless the TOML enables it with a kind and bound.

    No target is assumed: ``kind`` and the bound(s) it uses must be
    written in the TOML. ``None`` means unset; ``0.0`` is a real value.
    """

    enabled: bool = False
    kind: str | None = None  # 'equals' | 'min' | 'range'  (D1)
    equals: float | None = None  # kind='equals'
    lower: float | None = None  # kind='min'/'range'
    upper: float | None = None  # kind='range'
    scaler: float = 1.0
    #: Point ids the constraint applies to; None (absent) means every point.
    points: tuple[str, ...] | None = None

    def applies(self, point_id):
        """True when the constraint is on and applies to ``point_id``."""
        return self.enabled and (self.points is None or point_id in self.points)

    def _need(self, key):
        val = getattr(self, key)
        if val is None:
            raise ConfigError(
                f"[constraints.lift] kind={self.kind!r} needs {key}; the lift constraint has no default target"
            )
        return float(val)

    @property
    def trim_target(self):
        """The C_L target for trimming: ``equals`` or ``lower`` depending on kind."""
        if self.kind == "equals":
            return self._need("equals")
        if self.kind in ("min", "range"):
            return self._need("lower")
        raise ConfigError(
            f"[constraints.lift] kind={self.kind!r} must be one of "
            f"{list(LIFT_KINDS)}; an enabled lift constraint states it"
        )

    @property
    def constraint_kwargs(self):
        """Keyword dict for ``add_constraint``. Raises ConfigError if bounds unset."""
        _ = self.trim_target  # unset kind or active bound fails here
        if self.kind == "equals":
            kw = {"equals": self._need("equals")}
        elif self.kind == "min":
            kw = {"lower": self._need("lower")}
        else:
            kw = {"lower": self._need("lower"), "upper": self._need("upper")}
        kw["scaler"] = float(self.scaler)
        return kw

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[constraints.lift]")
        d = dict(data)
        d["points"] = _point_ids(d.get("points"), "[constraints.lift]")
        if d.get("kind") is not None:
            d["kind"] = str(d["kind"])
        for k in ("equals", "lower", "upper", "scaler"):
            if k in d and d[k] is not None:
                d[k] = float(d[k])
        return cls(**d)


@dataclass(frozen=True)
class MomentConstraintConfig:
    """Moment constraint: axis, pivot, and bound mode (D11-D13)."""

    enabled: bool = False
    kind: str = "min"
    equals: float = 0.0
    lower: float = 0.0
    upper: float = 0.0
    scaler: float = 1.0
    axis: str = "z"
    pivot: Any = None
    #: Point ids the constraint applies to; None (absent) means every point.
    points: tuple[str, ...] | None = None
    _bound_keys_present: frozenset = field(default_factory=frozenset, repr=False, compare=False)

    def applies(self, point_id):
        """True when the constraint is on and applies to ``point_id``."""
        return self.enabled and (self.points is None or point_id in self.points)

    @property
    def objective_key(self):
        return f"MOMENT_{self.axis.upper()}"

    def resolved_pivot(self, case_origin):
        return tuple(case_origin if self.pivot is None else self.pivot)

    @property
    def constraint_kwargs(self):
        """Keyword dict for ``add_constraint``, mirroring the lift constraint."""
        present = self._bound_keys_present
        if self.kind == "equals":
            if self.equals == 0.0 and "equals" not in present:
                raise ConfigError(
                    "[constraints.moment] kind='equals' needs equals to be "
                    "set explicitly (C_M = 0 is valid, but must appear in the "
                    "TOML so 'unset' is distinguishable from 'zero')"
                )
            kw = {"equals": float(self.equals)}
        elif self.kind == "min":
            if self.lower == 0.0 and "lower" not in present:
                raise ConfigError("[constraints.moment] kind='min' needs lower to be set")
            kw = {"lower": float(self.lower)}
        elif self.kind == "max":
            if self.upper == 0.0 and "upper" not in present:
                raise ConfigError("[constraints.moment] kind='max' needs upper to be set")
            kw = {"upper": float(self.upper)}
        else:
            if self.lower == 0.0 and "lower" not in present:
                raise ConfigError("[constraints.moment] kind='range' needs lower to be set")
            if self.upper == 0.0 and "upper" not in present:
                raise ConfigError("[constraints.moment] kind='range' needs upper to be set")
            kw = {"lower": float(self.lower), "upper": float(self.upper)}
        kw["scaler"] = float(self.scaler)
        return kw

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[constraints.moment]")
        d = dict(data)
        d["points"] = _point_ids(d.get("points"), "[constraints.moment]")
        bound_keys = frozenset(k for k in ("equals", "lower", "upper") if k in d)
        for key in ("kind", "axis"):
            if key in d:
                d[key] = str(d[key]).lower()
        for key in ("equals", "lower", "upper", "scaler"):
            if key in d and d[key] is not None:
                d[key] = float(d[key])
        if d.get("pivot") is not None:
            d["pivot"] = tuple(parse_floats(d["pivot"], "[constraints.moment] pivot", 3))
        d.pop("_bound_keys_present", None)
        return cls(_bound_keys_present=bound_keys, **d)


@dataclass(frozen=True)
class VolumeConstraintConfig:
    enabled: bool = False
    le_x: float = 0.01  # geometry/ffd.py:96
    te_x: float = 0.99
    n_span: int = 2
    n_chord: int = 10
    lower: float = 1.0

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[constraints.volume]")
        return cls(**data)


@dataclass(frozen=True)
class LERadiusConstraintConfig:
    enabled: bool = False
    le_x: float = 0.01  # geometry/ffd.py:100
    n_span: int = 2
    lower: float = 0.8
    axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    chord_dir: tuple[float, float, float] = (-1.0, 0.0, 0.0)

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[constraints.le_radius]")
        d = dict(data)
        for k in ("axis", "chord_dir"):
            if k in d:
                d[k] = tuple(parse_floats(d[k], f"[constraints.le_radius] {k}", 3))
        return cls(**d)


@dataclass(frozen=True)
class CurvatureConstraintConfig:
    """Surface-regularity rail. scaler critical: curvature gradient ~1e4× others."""

    enabled: bool = False
    start_x: float = 0.01  # curvature is NOT evaluated at the two
    end_x: float = 0.16  # end points, so the window overhangs
    n_pts: int = 17  # spacing 0.009375: > mesh dx (0.0045),
    upper: float = 3.0  # < FFD station interval (~0.02)
    scaler: float = 1.2e-3  # 1/815, the measured gradient norm
    curvature_type: str = "mean"
    ks_coeff: float = 1.0

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[constraints.curvature]")
        d = dict(data)
        for k in ("start_x", "end_x", "upper", "scaler", "ks_coeff"):
            if k in d:
                d[k] = float(d[k])
        if "n_pts" in d:
            d["n_pts"] = int(d["n_pts"])
        return cls(**d)


AXES_CHORD_ZSPAN = "chord_zspan"  # 2D: station = chord fraction, thickness in y

_THICKNESS_AXES = (AXES_CHORD_ZSPAN, AXES_SPAN_Y)


@dataclass(frozen=True)
class ThicknessConstraintConfig:
    """Thickness rails. ``axes`` is explicit (not inferred from ndim) because the two modes measure in different directions."""

    enabled: bool = False
    #: "min": each station value is a lower bound; "max": an upper bound.
    kind: str = "min"
    axes: str = AXES_CHORD_ZSPAN
    n_span: int = 2
    n_chord: int = 2
    scaled: bool = False
    te_offset: float = 0.05
    #: span_y only: chordwise probe x per station. Take each from the wing geometry: the chordwise x of the section's maximum thickness.
    probe_x: list[float] = field(default_factory=list)
    #: span_y only: outboard band edges for pyGeo ruled surface (must avoid y=0 symmetry plane).
    span_offsets: tuple[float, float] = (0.001, 0.006)
    stations: list[tuple[float, float]] = field(
        default_factory=lambda: [(0.35, 0.1204), (0.96, 0.0050), (0.99, 0.0012)]
    )

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[constraints.thickness]")
        d = dict(data)
        if "stations" in d:
            rows = []
            for row in d["stations"]:
                pair = parse_floats(row, "[constraints.thickness] stations row", 2)
                rows.append((pair[0], pair[1]))
            d["stations"] = rows
        if "probe_x" in d:
            d["probe_x"] = [float(v) for v in d["probe_x"]]
        if "span_offsets" in d:
            pair = parse_floats(d["span_offsets"], "[constraints.thickness] span_offsets", 2)
            d["span_offsets"] = (pair[0], pair[1])
        cfg = cls(**d)
        if cfg.enabled:  # an off block is not range-checked
            cfg._validate()
        return cfg

    def _validate(self):
        if self.kind not in ("min", "max"):
            raise ConfigError(f"[constraints.thickness] kind={self.kind!r} is not one of ['min', 'max']")
        if self.axes not in _THICKNESS_AXES:
            raise ConfigError(f"[constraints.thickness] axes={self.axes!r} is not one of {list(_THICKNESS_AXES)}")
        if self.axes == AXES_SPAN_Y:
            if len(self.probe_x) != len(self.stations):
                raise ConfigError(
                    f'[constraints.thickness] axes="span_y" needs one probe_x '
                    f"per station: got {len(self.probe_x)} for "
                    f"{len(self.stations)} stations. Give the chordwise x of "
                    f"maximum thickness of each station, read from the wing geometry."
                )
            if self.span_offsets[0] >= self.span_offsets[1]:
                raise ConfigError(f"[constraints.thickness] span_offsets must be increasing; got {self.span_offsets}")
        elif self.probe_x:
            raise ConfigError(
                "[constraints.thickness] probe_x is meaningless under "
                f'axes="{AXES_CHORD_ZSPAN}" (the station IS the chord '
                'position); set axes="span_y" or drop probe_x.'
            )


#: Keys of a ``[[constraints.linear]]`` entry and of one of its terms.
LINEAR_KEYS = ("name", "terms", "offset", "equals", "lower", "upper", "scaler")
LINEAR_TERM_KEYS = ("point", "response", "coeff")


def _float_or_none(value, ctx):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ConfigError(f"{ctx} must be a number, got {value!r}")
    try:
        return float(value)
    except TypeError, ValueError:
        raise ConfigError(f"{ctx} must be a number, got {value!r}") from None


@dataclass(frozen=True)
class LinearTermConfig:
    """One term of a ``[[constraints.linear]]``: ``coeff * response(point)``."""

    point: str
    response: str
    coeff: float

    @classmethod
    def from_dict(cls, data, ctx):
        if not isinstance(data, dict):
            raise ConfigError(f"{ctx} must be a table {{point, response, coeff}}, got {data!r}")
        unknown = sorted(set(data) - set(LINEAR_TERM_KEYS))
        missing = [k for k in LINEAR_TERM_KEYS if k not in data]
        if unknown or missing:
            raise ConfigError(f"{ctx}: needs exactly {list(LINEAR_TERM_KEYS)}; unknown {unknown}, missing {missing}")
        for key in ("point", "response"):
            if not isinstance(data[key], str) or not data[key]:
                raise ConfigError(f"{ctx}: {key} must be a non-empty string, got {data[key]!r}")
        return cls(point=data["point"], response=data["response"], coeff=_float_or_none(data["coeff"], f"{ctx} coeff"))


@dataclass(frozen=True)
class LinearConstraintConfig:
    """One ``[[constraints.linear]]``: ``sum(coeff * response(point)) + offset``,
    bounded by ``equals`` or by ``lower``, ``upper`` or both.

    The load-time checks are ``config/checks/points.py::check_points``.
    """

    name: str = ""
    terms: tuple[LinearTermConfig, ...] = ()
    offset: float = 0.0
    equals: float | None = None
    lower: float | None = None
    upper: float | None = None
    scaler: float | None = None

    #: Prefix of the constraint's ``ExecComp`` in the model.
    COMPONENT_PREFIX = "linear_"

    @property
    def component(self):
        """The model subsystem that computes the value."""
        return f"{self.COMPONENT_PREFIX}{self.name}"

    @property
    def path(self):
        """The driver response path of the value."""
        return f"{self.component}.value"

    @property
    def constraint_kwargs(self):
        """Keyword dict for ``add_constraint``: the stated bounds and the scaler."""
        kw = {k: getattr(self, k) for k in ("equals", "lower", "upper") if getattr(self, k) is not None}
        kw["scaler"] = self.scaler
        return kw

    @classmethod
    def from_dict(cls, data, index):
        ctx = f"[[constraints.linear]] {index}"
        if not isinstance(data, dict):
            raise ConfigError(f"{ctx} must be a table, got {data!r}")
        unknown = sorted(set(data) - set(LINEAR_KEYS))
        if unknown:
            raise ConfigError(f"{ctx}: unknown key(s) {unknown}. Allowed: {sorted(LINEAR_KEYS)}")
        name = data.get("name")
        if not isinstance(name, str) or not name:
            raise ConfigError(f"{ctx}: name must be a non-empty string, got {name!r}")
        ctx = f"[[constraints.linear]] {name!r}"
        terms = data.get("terms")
        if not isinstance(terms, list):
            raise ConfigError(f"{ctx}: terms must be a list of {{point, response, coeff}} tables, got {terms!r}")
        if "scaler" not in data:
            raise ConfigError(f"{ctx}: scaler must be stated; no default is assumed")
        return cls(
            name=name,
            terms=tuple(LinearTermConfig.from_dict(t, f"{ctx} terms[{i}]") for i, t in enumerate(terms)),
            offset=_float_or_none(data.get("offset", 0.0), f"{ctx} offset"),
            **{k: _float_or_none(data.get(k), f"{ctx} {k}") for k in ("equals", "lower", "upper", "scaler")},
        )


@dataclass(frozen=True)
class ConstraintsConfig:
    lift: LiftConstraintConfig = field(default_factory=LiftConstraintConfig)
    moment: MomentConstraintConfig = field(default_factory=MomentConstraintConfig)
    #: ``[[constraints.linear]]`` entries, in TOML order.
    linear: tuple[LinearConstraintConfig, ...] = ()
    geometry: bool = False  # master switch; off when absent
    volume: VolumeConstraintConfig = field(default_factory=VolumeConstraintConfig)
    le_radius: LERadiusConstraintConfig = field(default_factory=LERadiusConstraintConfig)
    thickness: ThicknessConstraintConfig = field(default_factory=ThicknessConstraintConfig)
    curvature: CurvatureConstraintConfig = field(default_factory=CurvatureConstraintConfig)

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[constraints]")
        geom = data.get("geometry", False)
        if isinstance(geom, dict):  # geometry = { enabled = true }
            extra = sorted(set(geom) - {"enabled"})
            if extra:
                raise ConfigError(
                    f"[constraints] geometry: unknown key(s) {extra}; the only "
                    f'key is "enabled" (or write geometry = true/false)'
                )
            geom = geom.get("enabled", False)
        linear = data.get("linear", [])
        if not isinstance(linear, list):
            raise ConfigError(f"[[constraints.linear]] must be an array of tables, got {type(linear).__name__}")
        return cls(
            lift=LiftConstraintConfig.from_dict(sub_table(data, "lift")),
            moment=MomentConstraintConfig.from_dict(sub_table(data, "moment")),
            linear=tuple(LinearConstraintConfig.from_dict(item, i) for i, item in enumerate(linear)),
            geometry=bool(geom),
            volume=VolumeConstraintConfig.from_dict(sub_table(data, "volume")),
            le_radius=LERadiusConstraintConfig.from_dict(sub_table(data, "le_radius")),
            thickness=ThicknessConstraintConfig.from_dict(sub_table(data, "thickness")),
            curvature=CurvatureConstraintConfig.from_dict(sub_table(data, "curvature")),
        )
