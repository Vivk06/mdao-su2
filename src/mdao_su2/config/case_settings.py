"""The ``[case]`` table: freestream, reference values, physics profile and boundaries."""

from dataclasses import dataclass, field
from typing import Any

from ..base.errors import ConfigError
from .toml_processor import MIGRATE_HINT, check_keys, parse_floats, sub_table


def _enums():
    from ..solver import option_inventory_v85 as v85

    return v85.ENUMS


def _keys(data, allowed, ctx):
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ConfigError(f"{ctx}: unknown key(s) {unknown}. Allowed: {sorted(allowed)}")


def _options(value, enum, ctx):
    if value is None:
        return ()
    values = [value] if isinstance(value, str) else list(value)
    if not all(isinstance(item, str) for item in values):
        raise ConfigError(f"{ctx}: options must be strings or a list of strings")
    allowed = tuple(_enums()[enum])
    bad = [item for item in values if item not in allowed]
    if bad:
        raise ConfigError(f"{ctx}: {bad} must be chosen from {list(allowed)}")
    return tuple(values)


@dataclass(frozen=True)
class TurbulenceConfig:
    model: str = "SA"
    options: tuple = ()

    @classmethod
    def from_dict(cls, data):
        _keys(data, ("model", "options"), "[case.physics.turbulence]")
        model = data.get("model", "SA")
        allowed = tuple(v for v in _enums()["Turb_Model_Map"] if v != "NONE")
        if model not in allowed:
            raise ConfigError(f"[case.physics.turbulence] model={model!r} must be one of {list(allowed)}")
        return cls(
            model=model,
            options=_options(
                data.get("options"),
                "SA_Options_Map" if model == "SA" else "SST_Options_Map",
                "[case.physics.turbulence].options",
            ),
        )


@dataclass(frozen=True)
class TransitionConfig:
    model: str = "NONE"
    options: tuple = ()

    @classmethod
    def from_dict(cls, data):
        _keys(data, ("model", "options"), "[case.physics.transition]")
        model = data.get("model", "NONE")
        allowed = tuple(_enums()["Trans_Model_Map"])
        if model not in allowed:
            raise ConfigError(f"[case.physics.transition] model={model!r} must be one of {list(allowed)}")
        options = _options(data.get("options"), "LM_Options_Map", "[case.physics.transition].options")
        if model == "NONE" and options:
            raise ConfigError('[case.physics.transition] options require model="LM"')
        return cls(model=model, options=options)


@dataclass(frozen=True)
class GasConfig:
    """Explicit gas values; ``None`` keeps SU2's STANDARD_AIR defaults implicit."""

    fluid_model: str = None
    gamma: float = None
    gas_constant: float = None
    acentric_factor: float = None
    specific_heat_cp: float = None
    molecular_weight: float = None
    viscosity_model: str = None
    mu_ref: float = None
    mu_t_ref: float = None
    sutherland_constant: float = None
    prandtl_lam: float = None
    prandtl_turb: float = None
    conductivity_model: str = None
    turbulent_conductivity_model: str = None
    init_option: str = None
    freestream_option: str = None

    @classmethod
    def from_dict(cls, data):
        allowed = (
            "fluid_model",
            "gamma",
            "gas_constant",
            "acentric_factor",
            "specific_heat_cp",
            "molecular_weight",
            "viscosity_model",
            "mu_ref",
            "mu_t_ref",
            "sutherland_constant",
            "prandtl_lam",
            "prandtl_turb",
            "conductivity_model",
            "turbulent_conductivity_model",
            "init_option",
            "freestream_option",
        )
        _keys(data, allowed, "[case.physics.gas]")
        d = dict(data)
        enums = {
            "fluid_model": "FluidModel_Map",
            "viscosity_model": "ViscosityModel_Map",
            "conductivity_model": "ConductivityModel_Map",
            "turbulent_conductivity_model": "TurbConductivityModel_Map",
            "init_option": "InitOption_Map",
            "freestream_option": "FreeStreamOption_Map",
        }
        for key, enum in enums.items():
            if key in d and d[key] not in _enums()[enum]:
                raise ConfigError(f"[case.physics.gas] {key}={d[key]!r} must be one of {list(_enums()[enum])}")
        for key in (
            "gamma",
            "gas_constant",
            "acentric_factor",
            "specific_heat_cp",
            "molecular_weight",
            "mu_ref",
            "mu_t_ref",
            "sutherland_constant",
            "prandtl_lam",
            "prandtl_turb",
        ):
            if key in d:
                d[key] = float(d[key])
        return cls(**d)


def profile_id(physics):
    """Return the stable profile key used in resolved_config.json."""
    solver = "euler" if physics.inviscid else "rans"
    if physics.inviscid:
        return "euler"
    turb = physics.turbulence
    transition = physics.transition
    turb_options = ",".join(turb.options) or "none"
    trans_options = ",".join(transition.options) or "none"
    return f"{solver}:{turb.model.lower()}[{turb_options.lower()}]+{transition.model.lower()}[{trans_options.lower()}]"


def _names(value, ctx):
    """Normalize a marker name (str or list of str) to a tuple. Names are exact — no stripping/casing."""
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (list, tuple)):
        out = []
        for v in value:
            if not isinstance(v, str) or not v:
                raise ConfigError(f"{ctx}: marker names must be non-empty strings, got {v!r}")
            out.append(v)
        dupes = sorted({n for n in out if out.count(n) > 1})
        if dupes:
            raise ConfigError(f"{ctx}: marker(s) {dupes} listed twice")
        return tuple(out)
    raise ConfigError(f"{ctx}: expected a marker name or a list of them, got {type(value).__name__}")


@dataclass(frozen=True)
class FreestreamConfig:
    """Free-stream cfg block. ``reynolds_number`` is a string so the cfg keeps its exponent form."""

    temperature: float = 288.15  # ISA sea-level static temperature, K
    reynolds_number: str | None = None  # required for turbulent physics
    reynolds_length: float = 1.0
    #: FREESTREAM_PRESSURE. 0.0 = omit (SU2 default); inviscid cases must set explicitly.
    pressure: float = 0.0
    #: REF_DIMENSIONALIZATION. '' = omit (SU2 default DIMENSIONAL).
    dimensionalization: str = ""

    DIMENSIONALIZATIONS = (
        "",
        "DIMENSIONAL",
        "FREESTREAM_PRESS_EQ_ONE",
        "FREESTREAM_VEL_EQ_MACH",
        "FREESTREAM_VEL_EQ_ONE",
    )

    @classmethod
    def from_dict(cls, data, ctx="[case.freestream]"):
        check_keys(cls, data, ctx)
        d = dict(data)
        for k in ("temperature", "reynolds_length", "pressure"):
            if k in d:
                d[k] = float(d[k])
        if "reynolds_number" in d:
            d["reynolds_number"] = str(d["reynolds_number"])
        if d.get("dimensionalization", "") not in cls.DIMENSIONALIZATIONS:
            raise ConfigError(
                f"{ctx} dimensionalization="
                f"{d['dimensionalization']!r} must be one of "
                f"{[x for x in cls.DIMENSIONALIZATIONS if x]} (or omitted)"
            )
        return cls(**d)


@dataclass(frozen=True)
class ReferenceConfig:
    """REF_* normalisation quantities for C_L/C_D."""

    origin_moment: tuple[float, float, float] = (0.25, 0.0, 0.0)
    length: float = 1.0
    #: REF_AREA. 0.0 = sentinel: SU2 auto-computes planform area from monitored markers.
    area: float = 1.0
    #: Figure axes (x, y or z); unset means the ndim default of :meth:`axes`.
    span_axis: str | None = None
    lift_axis: str | None = None

    #: Written into the cfg verbatim when ``area`` holds it.
    AUTO_AREA = 0.0

    def axes(self, ndim):
        """``(span_axis, lift_axis)``: the stated axes, else z/y in 2D and y/z in 3D."""
        span, lift = ("z", "y") if ndim == 2 else ("y", "z")
        return self.span_axis or span, self.lift_axis or lift

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[case.reference]")
        d = dict(data)
        for k in ("span_axis", "lift_axis"):
            if k in d and d[k] not in ("x", "y", "z"):
                raise ConfigError(f"[case.reference] {k} must be x, y or z")
        if d.get("span_axis") and d.get("span_axis") == d.get("lift_axis"):
            raise ConfigError("[case.reference] span_axis and lift_axis must differ")
        if "origin_moment" in d:
            x, y, z = parse_floats(d["origin_moment"], "[case.reference] origin_moment", 3)
            d["origin_moment"] = (x, y, z)
        for k in ("length", "area"):
            if k in d:
                d[k] = float(d[k])
        return cls(**d)

    @property
    def area_is_auto(self):
        return self.area == self.AUTO_AREA


@dataclass(frozen=True)
class PhysicsConfig:
    """Flow equations and the typed SU2 physics profile."""

    kind: str = "rans_sa"  # | 'euler'
    turbulence: TurbulenceConfig = field(default_factory=TurbulenceConfig)
    transition: TransitionConfig = field(default_factory=TransitionConfig)
    gas: GasConfig = field(default_factory=GasConfig)
    turbulence_intensity: float = None
    turb2lam_viscosity_ratio: float = None

    KINDS = ("rans_sa", "euler")

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[case.physics]")
        d = dict(data)
        if "kind" in d and d["kind"] not in cls.KINDS:
            raise ConfigError(f"[case.physics] kind={d['kind']!r} must be one of {list(cls.KINDS)}")
        d["turbulence"] = TurbulenceConfig.from_dict(sub_table(d, "turbulence"))
        d["transition"] = TransitionConfig.from_dict(sub_table(d, "transition"))
        d["gas"] = GasConfig.from_dict(sub_table(d, "gas"))
        for key in ("turbulence_intensity", "turb2lam_viscosity_ratio"):
            if key in d:
                d[key] = float(d[key])
        return cls(**d)

    @property
    def inviscid(self):
        return self.kind == "euler"

    @property
    def su2_solver(self):
        return "EULER" if self.inviscid else "RANS"

    @property
    def turbulent(self):
        """Whether turbulence keys apply."""
        return not self.inviscid


@dataclass(frozen=True)
class BoundaryConfig:
    """One ``[[case.boundary]]`` entry: markers, SU2 bc family, its parameters, roles."""

    markers: tuple[str, ...]
    bc: str
    roles: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data, idx):
        from ..solver.option_inventory_v85 import ENUMS
        from ..solver.option_registry import BC_FAMILIES, ROLE_KEYS

        ctx = f"[[case.boundary]] #{idx}"
        d = dict(data)
        bc = d.pop("bc", None)
        family = BC_FAMILIES.get(bc)
        if family is None:
            raise ConfigError(f"{ctx}: bc={bc!r} must be one of {sorted(BC_FAMILIES)}")
        markers = _names(d.pop("markers", None), f"{ctx} markers")
        if not markers:
            raise ConfigError(f"{ctx}: markers must name at least one marker")
        if family.paired and len(markers) != 2:
            raise ConfigError(f"{ctx}: bc={bc!r} takes exactly two markers (inlet, outlet), got {list(markers)}")
        roles = tuple(d.pop("roles", ()))
        bad = sorted(set(roles) - set(ROLE_KEYS))
        if bad or len(set(roles)) != len(roles):
            raise ConfigError(f"{ctx}: roles {list(roles)} must be distinct names from {list(ROLE_KEYS)}")
        if "design" in roles and not family.wall:
            raise ConfigError(f'{ctx}: role "design" needs a wall bc, not {bc!r}')
        if "deform_sym" in roles and bc != "sym":
            raise ConfigError(
                f'{ctx}: role "deform_sym" needs bc = "sym"; '
                f"MARKER_DEFORM_MESH_SYM_PLANE takes its normal from "
                f"a real plane"
            )
        params = {}
        for p in family.params:
            if p.name not in d:
                raise ConfigError(f"{ctx}: bc={bc!r} needs parameter {p.name!r}")
            v = d.pop(p.name)
            if p.enum:
                if v not in ENUMS[p.enum]:
                    raise ConfigError(f"{ctx}: {p.name}={v!r} must be one of {list(ENUMS[p.enum])}")
            elif p.n > 1:
                v = tuple(parse_floats(v, f"{ctx} {p.name}", p.n))
            else:
                v = float(v)
            params[p.name] = v
        if d:
            raise ConfigError(
                f"{ctx}: unknown key(s) {sorted(d)} for bc={bc!r}. "
                f"Allowed: markers, bc, roles, "
                f"{[p.name for p in family.params]}"
            )
        return cls(markers=markers, bc=bc, roles=roles, params=params)


@dataclass(frozen=True)
class CaseConfig:
    """Case paths. ``root`` is repo-relative; sub-paths are root-relative.

    ``name``, ``root`` and ``mesh`` have no default: every TOML names its case. The empty strings only let the dataclass be built bare.
    """

    name: str = ""
    root: str = ""
    ndim: int = 2
    mesh: str = ""
    freestream: FreestreamConfig = field(default_factory=FreestreamConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    boundaries: tuple[BoundaryConfig, ...] = ()

    SUBTABLES = ("freestream", "reference", "physics", "boundary")
    REQUIRED = ("name", "root", "mesh")

    @classmethod
    def from_dict(cls, data):
        retired = sorted({"markers", "wall_marker"} & set(data))
        if retired:
            raise ConfigError(
                f"[case] {retired} are no longer accepted: declare every marker in [[case.boundary]] ({MIGRATE_HINT})"
            )
        plain = {k: v for k, v in data.items() if k not in cls.SUBTABLES}
        check_keys(cls, plain, "[case]")
        physics = PhysicsConfig.from_dict(sub_table(data, "physics"))
        raw = data.get("boundary")
        if raw is None:
            raise ConfigError("[case] needs [[case.boundary]] entries naming every mesh marker and its bc")
        if not isinstance(raw, list):
            raise ConfigError("[[case.boundary]] must be an array of tables")
        boundaries = tuple(BoundaryConfig.from_dict(b, i) for i, b in enumerate(raw))
        seen = {}
        for i, b in enumerate(boundaries):
            for name in b.markers:
                if name in seen:
                    raise ConfigError(
                        f"[[case.boundary]] marker {name!r} is in "
                        f"entries #{seen[name]} and #{i}; a marker "
                        f"has one boundary condition"
                    )
                seen[name] = i
        unset = [k for k in cls.REQUIRED if not plain.get(k)]
        if unset:
            raise ConfigError(f"[case] {unset} must be set: no case is assumed")
        return cls(
            freestream=FreestreamConfig.from_dict(sub_table(data, "freestream")),
            reference=ReferenceConfig.from_dict(sub_table(data, "reference")),
            physics=physics,
            boundaries=boundaries,
            **plain,
        )

    def markers_with(self, role):
        """Marker names carrying ``role``, in declaration order."""
        return tuple(n for b in self.boundaries if role in b.roles for n in b.markers)

    def markers_of(self, bc):
        """Marker names with boundary condition ``bc``, in declaration order."""
        return tuple(n for b in self.boundaries if b.bc == bc for n in b.markers)

    def all_markers(self):
        return tuple(n for b in self.boundaries for n in b.markers)

    @property
    def design_markers(self):
        """The wall seam surface: every marker with role ``design``."""
        return self.markers_with("design")

    @property
    def wall_single(self):
        """The sole design marker. Multi-marker walls run through MultiMarkerSU2AeroComp."""
        walls = self.design_markers
        if len(walls) != 1:
            raise ConfigError(
                f"[[case.boundary]] names {len(walls)} design markers {list(walls)}, "
                f"but this call site needs exactly one. The frozen single-marker "
                f"SU2AeroComp cannot serve a multi-marker wall; a case with several "
                f"design markers must run through MultiMarkerSU2AeroComp."
            )
        return walls[0]

    @property
    def is_multi_marker_wall(self):
        return len(self.design_markers) > 1
