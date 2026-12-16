"""Metadata for every SU2 v8.5 objective, keyed from its generated enum."""

from dataclasses import dataclass

from . import option_inventory_v85
from .cfg_file import cfg_value


@dataclass(frozen=True)
class Response:
    name: str
    output: str
    su2_objective: str
    history_field: str
    requires: str
    alpha_rule: str
    dimension: str
    scope: str
    #: Identity of a response that is not an SU2 objective; '' for SU2 objectives.
    custom_functional: str = ""

    @property
    def functional(self):
        """Identity for caches, captures, convergence and file stems.

        The SU2 objective token, except for a Python functional of nodal loads,
        which names itself (its ``su2_objective`` is only a placeholder).
        """
        return self.custom_functional or self.su2_objective


MAPPED = {
    "DRAG": ("drag", "C_D", "DRAG", "monitor", "wind_drag"),
    "LIFT": ("lift", "C_L", "LIFT", "monitor", "wind_lift"),
    "SIDEFORCE": ("sideforce", "C_Y", "SIDEFORCE", "monitor_3d", "body"),
    "EFFICIENCY": ("efficiency", "C_EFF", "EFFICIENCY", "monitor", "wind_efficiency"),
    "MOMENT_X": ("moment_x", "C_MX", "MOMENT_X", "monitor_3d", "moment"),
    "MOMENT_Y": ("moment_y", "C_MY", "MOMENT_Y", "monitor_3d", "moment"),
    "MOMENT_Z": ("moment_z", "C_MZ", "MOMENT_Z", "monitor", "moment"),
    "FORCE_X": ("force_x", "C_FX", "FORCE_X", "monitor", "body"),
    "FORCE_Y": ("force_y", "C_FY", "FORCE_Y", "monitor", "body"),
    "FORCE_Z": ("force_z", "C_FZ", "FORCE_Z", "monitor_3d", "body"),
    # Separation sensor of the monitored viscous walls; SU2 registers its
    # history field only for viscous solvers (CFlowCompOutput.cpp:197-199).
    "BUFFET": ("buffet", "C_BUFFET", "BUFFET", "monitor_viscous", "freestream"),
}


def make_response(objective):
    item = MAPPED.get(objective)
    if item:
        name, output, field, requires, alpha = item
    else:
        name = objective.lower()
        output = "R_" + objective
        field = objective
        requires = "unmapped"
        alpha = "none"
    return Response(name, output, objective, field, requires, alpha, "coefficient", "monitored")


CATALOG = tuple(make_response(item) for item in option_inventory_v85.ENUMS["Objective_Map"])
_BY_NAME = {item.name: item for item in CATALOG}
_MOMENT_Z = _BY_NAME["moment_z"]
_LEGACY_MOMENT = Response(
    "moment",
    "C_M",
    "MOMENT_Z",
    "MOMENT_Z",
    "monitor",
    "moment",
    "coefficient",
    "monitored",
)


def lookup(name, registry=None):
    """The ``Response`` named ``name``; ``registry`` adds the run's extension responses."""
    key = str(name).lower()
    if key == "moment":
        return _LEGACY_MOMENT
    if key in _BY_NAME:
        return _BY_NAME[key]
    if registry is not None and registry.response(key) is not None:
        return registry.record(key)
    known = sorted(_BY_NAME)
    if registry is not None:
        known = sorted(known + [s.name for s in registry.responses])
    raise ValueError(f"unknown response {name!r}; known: {known}")


def supports(item, cfg):
    if item.requires == "unmapped":
        return False
    if item.requires == "extension":
        spec = cfg.registry.by_functional(item.functional)
        return spec is not None and bool(spec.supports(cfg, cfg.registry.settings(spec.owner)))
    if item.requires.endswith("_3d") and cfg.case.ndim != 3:
        return False
    if item.requires == "monitor_viscous":
        return not cfg.case.physics.inviscid and bool(cfg.case.markers_with("monitor"))
    if item.requires == "monitor" or item.requires.endswith("_3d"):
        return bool(cfg.case.markers_with("monitor"))
    return True


def su2_token(functional, registry=None):
    """The SU2 ``OBJECTIVE_FUNCTION`` token actually run for ``functional``."""
    spec = registry.by_functional(functional) if registry is not None else None
    return spec.su2_objective if spec is not None else str(functional)


def adjoint_overrides(functional, adjoint_cfg, registry=None):
    """Runtime cfg keys of the adjoint of ``functional`` (an SU2 objective or an extension's).

    An extension adjoint runs SU2 with its placeholder objective at its declared
    weight and its own solution and restart stems, so its files cannot collide
    with a real adjoint of the placeholder at the same point. The seam and the
    run capture both build the cfg from this one function.
    """
    spec = registry.by_functional(functional) if registry is not None else None
    if spec is None:
        return {"OBJECTIVE_FUNCTION": functional}
    out = {"OBJECTIVE_FUNCTION": spec.su2_objective, "OBJECTIVE_WEIGHT": spec.objective_weight}
    for key, default in (("SOLUTION_ADJ_FILENAME", "solution_adj"), ("RESTART_ADJ_FILENAME", "restart_adj")):
        out[key] = (cfg_value(adjoint_cfg, key) or default) + spec.stem_suffix
    return out


__all__ = [
    "Response",
    "adjoint_overrides",
    "su2_token",
    "MAPPED",
    "make_response",
    "CATALOG",
    "lookup",
    "supports",
]
