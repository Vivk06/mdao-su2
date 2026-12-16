"""Synthetic response extension for the extension API tests: a scaled wall force sum.

``C_WF = scale * sum(F_x) / k`` over the design marker's nodal loads. It is a
test fixture, not a shipped extension: its formulation exists only so the tests
exercise settings parsing, load-time validation, the reserved file-stem suffix,
the primal load check, flow-load adjoint seeds and the adjoint cfg rewrite.
Tests install it as ``extensions.wall_force`` with ``install(monkeypatch)``.
"""

import math
import sys
import types
from dataclasses import dataclass

import numpy as np

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.extension_api import AdjointPlan, PrimalResult, ResponseSpec
from mdao_su2.config.toml_processor import check_keys

TABLE = "[extensions.wall_force]"
NAME = "wall_force"
FUNCTIONAL = "WALL_FORCE"
MODULE = f"extensions.{NAME}"


@dataclass(frozen=True)
class WallForceSettings:
    marker: str
    scale: float


def parse_settings(raw):
    if not raw:
        return None
    check_keys(WallForceSettings, raw, TABLE)
    missing = [k for k in ("marker", "scale") if k not in raw]
    if missing:
        raise ConfigError(f"{TABLE} {missing} must be set")
    return WallForceSettings(marker=str(raw["marker"]), scale=float(raw["scale"]))


def validate(cfg, settings):
    if settings is None:
        return []
    errors = []
    if not math.isfinite(settings.scale):
        errors.append(f"{TABLE} scale={settings.scale} must be finite")
    elif settings.scale <= 0.0:
        errors.append(f"{TABLE} scale={settings.scale} must be > 0")
    if settings.marker not in cfg.case.design_markers:
        errors.append(f"{TABLE} marker={settings.marker!r} is not a design marker of the case")
    return errors


def supports(cfg, settings):
    return settings is not None and settings.marker in cfg.case.design_markers


def evaluate(ctx):
    positions, loads = ctx.wall_loads()
    k = ctx.force_ref
    local = np.array([loads[:, 0].sum()])
    ctx.reduce(local)
    total = float(local[0]) / k
    expected = float(ctx.output_value("FORCE_X"))
    failure = None
    if not abs(total - expected) <= 1e-8 * max(1.0, abs(expected)):
        failure = f"wall_force load check: sum of nodal Fx / k = {total:.12g} but SU2 FORCE_X = {expected:.12g}"
    return PrimalResult(value=ctx.settings.scale * total, failure=failure, state={"k": k})


def adjoint_plan(ctx, state):
    seed = (ctx.settings.scale / state["k"], 0.0)
    return AdjointPlan(flow_load_seeds={(marker_id, iv): seed for marker_id, iv, _gid, _pos in ctx.owned_vertices})


def register(registry):
    registry.add_response(
        ResponseSpec(
            name=NAME,
            output="C_WF",
            functional_id=FUNCTIONAL,
            su2_objective="FORCE_X",
            objective_weight="0",
            stem_suffix="_wforce",
            restart_tag="wforce",
            alpha_rule="body",
            supports=supports,
            evaluate=evaluate,
            adjoint_plan=adjoint_plan,
        )
    )


def install(monkeypatch):
    """Make ``extensions.wall_force`` importable for one test."""
    module = types.ModuleType(MODULE)
    for name in ("WallForceSettings", "parse_settings", "validate", "register"):
        setattr(module, name, globals()[name])
    import extensions

    monkeypatch.setitem(sys.modules, MODULE, module)
    monkeypatch.setattr(extensions, NAME, module, raising=False)
    return module
