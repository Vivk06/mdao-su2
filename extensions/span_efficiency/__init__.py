"""ADODG Eq. 9 span efficiency ``e0`` against the zero-lift drag ``C_D0``.

``e0 = C_L^2 / (pi AR (C_D - C_D0))`` per point, from the span-load record of
the results file, so ``span_load`` must be declared. Settings are
the ``[extensions.span_efficiency]`` table.
"""

import math
from dataclasses import dataclass

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.extension_api import RunHook
from mdao_su2.config.toml_processor import check_keys

TABLE = "[extensions.span_efficiency]"
NAME = "span_efficiency"


@dataclass(frozen=True)
class SpanEfficiencySettings:
    """``cd0``: the drag coefficient of the alpha = 0 run."""

    cd0: float


def parse_settings(raw):
    """``SpanEfficiencySettings`` from the table ``raw``."""
    check_keys(SpanEfficiencySettings, raw, TABLE)
    if "cd0" not in raw:
        raise ConfigError(f"{TABLE} cd0 must be set")
    try:
        cd0 = float(raw["cd0"])
    except TypeError, ValueError:
        raise ConfigError(f"{TABLE} cd0 must be a number") from None
    if not math.isfinite(cd0) or cd0 < 0.0:
        raise ConfigError(f"{TABLE} cd0={cd0} must be finite and >= 0")
    return SpanEfficiencySettings(cd0=cd0)


def validate(cfg, settings):
    """The span-load post-processing supplies the lift and drag; error messages."""
    producer = cfg.registry.settings("span_load")
    if producer is None or not producer.enabled:
        return [f"{TABLE} needs [extensions.span_load] enabled = true"]
    return []


def e0(cl, cd, aspect_ratio, cd0):
    """``C_L^2 / (pi AR (C_D - C_D0))``."""
    return cl**2 / (math.pi * aspect_ratio * (cd - cd0))


def after_run(ctx):
    """One ``e0`` per point from ``result["span_load"]``; raises when that block is absent."""
    block = ctx.result.get("span_load")
    if block is None:
        raise ValueError("the results file has no span_load block")
    cd0 = ctx.settings.cd0
    points = []
    for rec in block["points"]:
        if "error" in rec:
            points.append({"point": rec["point"], "error": rec["error"]})
            continue
        value = e0(rec["CL_integrated"], rec["CD"], rec["aspect_ratio"], cd0)
        points.append({"point": rec["point"], "e0": value})
    return {"CD0": cd0, "note": "e0 = C_L^2 / (pi AR (C_D - C_D0)), ADODG Eq. 9", "points": points}


def register(registry):
    """Add the ``span_efficiency`` run hook."""
    registry.add_hook(RunHook(NAME, after_run, requires=("span_load",)))
