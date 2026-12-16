"""Geometry-parameterization registry: one ``ParamSpec`` per kind.

Every place that branches on ``[geometry] parameterization`` looks the kind up
here. The module imports no pyGeo, OpenMDAO, MPhys or pysu2 at module level and
nothing from ``config`` or ``output``, so config loading and ``--print-config``
stay light and the config modules can import it; every hook imports what it needs
when it is called. Physics values stay in ``RunConfig``. The load-time hooks of
each kind are ``config/parameterization_hooks.py::HOOKS`` and its artifact writers
``output/geometry_artifacts.py::ARTIFACT_WRITERS``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "PARAMETERIZATIONS",
    "REGISTRY",
    "ParamSpec",
    "spec_for",
    "has",
    "build_geometry_component",
    "add_geometry_dvs",
    "add_shape_dvs",
    "embed_and_add_shape_dvs",
    "add_geometry_constraints",
]

#: Capabilities a ``ParamSpec.supports`` may hold.
CAPABILITIES = frozenset(
    {
        "shape_off",  # wall embedding without shape DVs
        "symmetry_pin",  # ``[geometry] pin_symmetry``
        "twist",  # ``[dv.twist]``
        "outward_only",  # ``[dv.shape] outward_only``
        "shape_diagnostics",  # recorded shape sensitivities (FFD check_totals)
        "ffd_lattice",  # an FFD lattice drives the DV maps and surface plots
        "directions",  # ``[dv.shape]`` directions, bounds and n_le
        "pattern",  # ``[dv.shape] pattern``
    }
)


@dataclass(frozen=True)
class ParamSpec:
    """Everything one parameterization kind contributes.

    ``component(cfg)`` is the geometry component class and ``component_kwargs(cfg, directory)`` its constructor
    arguments (``directory`` holds a materialized FFD box file).
    ``add_shape_dvs(geometry, builder, cfg)`` embeds the wall and registers
    the shape DVs, returning ``(n, per_direction_counts)``. ``embed_wall`` is
    the shape-off embedding (None: shape off is unsupported), ``pin(geometry,
    point_set, reference, rows, axis)`` the symmetry-pin hook (None: pin
    unsupported). ``tag(cfg)`` names the kind in C_r tables.
    ``thickness_axes`` lists the allowed ``[constraints.thickness]`` axes (None:
    any). ``shape_bounds(shape, n_shape, counts)`` gives the
    shape-array bounds. ``geometry_basis_keys`` are the ``[geometry]`` keys that
    define the basis and ``input_file`` the ``(label, RunConfig attribute)`` of
    the input a design start must match (None: none): a file path, compared by
    SHA-256, or a definition value, compared for equality. ``figures`` names the DV-map
    figures that exist for the kind. ``supports`` holds ``CAPABILITIES``.
    """

    kind: str
    component: Callable[[Any], type]
    component_kwargs: Callable[[Any, str | None], dict]
    add_shape_dvs: Callable[[Any, Any, Any], tuple]
    embed_wall: Callable[[Any, Any], None] | None
    pin: Callable[[Any, str, Any, Any, Any], None] | None
    tag: Callable[[Any], str]
    thickness_axes: tuple | None
    supports: frozenset
    shape_bounds: Callable[[Any, int, tuple | None], tuple | None]
    geometry_basis_keys: tuple
    input_file: tuple | None
    figures: frozenset


# ---- FFD --------------------------------------------------------------------


def _ffd_component(cfg):
    from .ffd import FFDGeoComp

    return FFDGeoComp


def _ffd_kwargs(cfg, directory=None):
    """The pyGeo file: an inline box is written to ``directory`` first (pyGeo reads Plot3D only)."""
    options = cfg.geometry.dvgeo_options(cfg.ffd_shape) or None
    return {"file": cfg.ffd_file(directory), "type": "ffd", "options": options}


def _ffd_add_shape_dvs(geometry, builder, cfg):
    from .ffd import add_ffd_shape_dvs

    return add_ffd_shape_dvs(geometry, builder, shape_cfg=cfg.dv.shape)


def _ffd_embed_wall(geometry, builder):
    from .ffd import embed_wall

    embed_wall(geometry, builder)


def _ffd_pin(geometry, point_set, reference, rows, axis):
    geometry.nom_pin_points(point_set, rows, axis, reference)


def _ffd_tag(cfg):
    return cfg.geometry.ffd


def _directions_bounds(shape, n_shape, counts):
    """Bounds of a direction-based shape array (FFD, CST): scalar, or per DV."""
    if counts is None and len(shape.resolved_directions) > 1:
        return None
    if counts is None or len(counts) == 1:
        # outward_only: every DV of the pattern moves the surface outward when
        # positive (validate.py), so the lower bound is 0 (paper Case 1).
        lower = 0.0 if shape.outward_only else -shape.bound
        return lower, shape.bound
    import numpy as np

    bounds = np.repeat(np.asarray(shape.resolved_bounds), counts)
    return -bounds, bounds


# ---- CST --------------------------------------------------------------------


def _cst_component(cfg):
    from .cst import CSTGeoComp

    return CSTGeoComp


def _cst_kwargs(cfg, directory=None):
    return {"dat_file": cfg.dat_path, "n_cst": cfg.geometry.n_cst}


def _cst_add_shape_dvs(geometry, builder, cfg):
    from mphys import MPhysVariables

    _V = MPhysVariables.Aerodynamics.Surface
    geometry.nom_add_discipline_coords(_V.Geometry, points=builder.get_surface_points())
    return geometry.add_shape_dv()


def _cst_tag(cfg):
    return f"cst{cfg.geometry.n_cst}"


# ---- Hicks-Henne ------------------------------------------------------------


def _hh_component(cfg):
    from .hicks_henne import HicksHenneGeoComp

    return HicksHenneGeoComp


def _hh_kwargs(cfg, directory=None):
    shape = cfg.dv.shape
    return {
        "n_dv": shape.n_dv,
        "distribution": shape.distribution,
        "bump_width": shape.bump_width,
        "upper_only": shape.upper_only,
    }


def _hh_add_shape_dvs(geometry, builder, cfg):
    from mphys import MPhysVariables

    _V = MPhysVariables.Aerodynamics.Surface
    geometry.nom_set_surface_segments(getattr(builder, "wall_segments", None))
    geometry.nom_add_discipline_coords(_V.Geometry, points=builder.get_surface_points())
    return geometry.add_shape_dv()


def _hh_pin(geometry, point_set, reference, rows, axis):
    geometry.nom_pin_points(point_set, rows, axis)


def _hh_tag(cfg):
    return "hicks_henne"


def _hh_bounds(shape, n_shape, counts):
    """Upper-only arrays (one surface) start at 0; both surfaces are symmetric."""
    lower = 0.0 if n_shape == shape.n_dv else -shape.bound
    return lower, shape.bound


_CHORD_ZSPAN = ("chord_zspan",)  # config.optimization_settings.AXES_CHORD_ZSPAN

REGISTRY = {
    "ffd": ParamSpec(
        kind="ffd",
        component=_ffd_component,
        component_kwargs=_ffd_kwargs,
        add_shape_dvs=_ffd_add_shape_dvs,
        embed_wall=_ffd_embed_wall,
        pin=_ffd_pin,
        tag=_ffd_tag,
        thickness_axes=None,
        supports=frozenset(
            {
                "shape_off",
                "symmetry_pin",
                "twist",
                "outward_only",
                "shape_diagnostics",
                "ffd_lattice",
                "directions",
                "pattern",
            }
        ),
        shape_bounds=_directions_bounds,
        geometry_basis_keys=("ffd_order",),
        input_file=("FFD lattice", "ffd_input"),
        figures=frozenset({"ffd_box_3d", "ffd_box", "dv_influence", "basis_functions", "section_setup"}),
    ),
    "cst": ParamSpec(
        kind="cst",
        component=_cst_component,
        component_kwargs=_cst_kwargs,
        add_shape_dvs=_cst_add_shape_dvs,
        embed_wall=None,
        pin=None,
        tag=_cst_tag,
        thickness_axes=_CHORD_ZSPAN,
        supports=frozenset({"directions"}),
        shape_bounds=_directions_bounds,
        geometry_basis_keys=("n_cst",),
        input_file=("dat file", "dat_path"),
        figures=frozenset({"cst_basis_functions", "cst_dv_influence", "cst_classification"}),
    ),
    "hicks_henne": ParamSpec(
        kind="hicks_henne",
        component=_hh_component,
        component_kwargs=_hh_kwargs,
        add_shape_dvs=_hh_add_shape_dvs,
        embed_wall=None,
        pin=_hh_pin,
        tag=_hh_tag,
        thickness_axes=_CHORD_ZSPAN,
        supports=frozenset({"symmetry_pin"}),
        shape_bounds=_hh_bounds,
        geometry_basis_keys=(),
        input_file=None,
        figures=frozenset({"hh_basis_functions", "hh_dv_influence", "section_setup"}),
    ),
}

#: Supported kinds, in registry order.
PARAMETERIZATIONS = tuple(REGISTRY)


def _kind(cfg_or_kind):
    return cfg_or_kind if isinstance(cfg_or_kind, str) else cfg_or_kind.geometry.parameterization


def spec_for(cfg_or_kind):
    """The ``ParamSpec`` of a kind or of ``cfg.geometry.parameterization``."""
    kind = _kind(cfg_or_kind)
    try:
        return REGISTRY[kind]
    except KeyError:
        raise ValueError(
            f"geometry parameterization {kind!r} is not supported; choose from {list(PARAMETERIZATIONS)}"
        ) from None


def has(cfg_or_kind, capability):
    """Whether the kind exists and holds ``capability``; False for an unknown kind."""
    spec = REGISTRY.get(_kind(cfg_or_kind))
    return spec is not None and capability in spec.supports


def kinds_with(capability):
    """The kinds that hold ``capability``, in registry order."""
    return tuple(kind for kind, spec in REGISTRY.items() if capability in spec.supports)


def figure_kinds(figure):
    """The kinds a DV-map figure applies to."""
    return tuple(kind for kind, spec in REGISTRY.items() if figure in spec.figures)


# ---- builders ---------------------------------------------------------------


def build_geometry_component(cfg, rundir=None):
    """Build the OpenMDAO geometry component selected by ``cfg``.

    ``rundir`` is the run's ``RunDir``: an inline FFD box is read from its ``ffd/``
    directory, where ``make_run_dir`` wrote it. Without it the box goes to a
    per-process scratch directory.
    """
    spec = spec_for(cfg)
    return spec.component(cfg)(**spec.component_kwargs(cfg, rundir.ffd if rundir is not None else None))


def add_geometry_dvs(geometry, builder, cfg):
    """Embed the wall and register the enabled geometry DVs, in ``cfg.geometry_dvs`` order.

    Returns ``{name: (n, per_direction_counts)}``. ``[geometry] pin_symmetry``
    is applied once the wall points are embedded, so the pinned surface is the
    geometry component's own output.
    """
    dvs = {}
    if cfg.dv.shape.enabled:
        dvs["shape"] = embed_and_add_shape_dvs(geometry, builder, cfg)
    else:
        spec = REGISTRY.get(cfg.geometry.parameterization)
        if spec is None or spec.embed_wall is None:
            from ..base.errors import ConfigError

            raise ConfigError(
                f'[dv.shape] off is supported for parameterization "ffd" only; got {cfg.geometry.parameterization!r}'
            )
        spec.embed_wall(geometry, builder)
    if cfg.dv.twist.enabled:
        n = geometry.add_twist_dvs(cfg.dv.twist)
        dvs["twist"] = (n, (n,))
    from .symmetry_pins import apply_symmetry_pin

    apply_symmetry_pin(geometry, builder, cfg)
    return dvs


def add_shape_dvs(geometry, builder, cfg):
    """``(n_shape, counts)`` of :func:`add_geometry_dvs` (callers that need shape only)."""
    return add_geometry_dvs(geometry, builder, cfg).get("shape", (0, (0,)))


def embed_and_add_shape_dvs(geometry, builder, cfg):
    """Embed the wall and register the shape DVs: ``(n_shape, counts)``."""
    return spec_for(cfg).add_shape_dvs(geometry, builder, cfg)


def add_geometry_constraints(geometry, builder, cfg):
    """Register geometric constraints for the selected parameterization."""
    spec = spec_for(cfg)
    if spec.thickness_axes is not None:
        from ..base.errors import ConfigError

        axes = cfg.constraints.thickness.axes
        if axes not in spec.thickness_axes:
            raise ConfigError(
                f'[constraints.thickness] {spec.kind} requires axes="{spec.thickness_axes[0]}"; got {axes!r}'
            )

    from .ffd import add_geometry_constraints_from_config

    return add_geometry_constraints_from_config(geometry, builder, cfg)
