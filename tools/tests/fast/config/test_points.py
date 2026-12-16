import json

import pytest
from support import RAE_MP4, RAE_SP

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.toml_processor import load_config
from mdao_su2.workflows.model.problem import responses
from mdao_su2.workflows.tasks.trim import trim_targets

SP = RAE_SP
MP4 = RAE_MP4


def _start_cfg(**overrides):
    return load_config(MP4, overrides, check_files=False)


_NO_LIFT = {"constraints.lift.enabled": False, "execution.task": "trim"}


def test_point_inheritance_and_start_target_provenance():
    """Point inheritance and start target provenance."""
    base = load_config(SP)
    assert base.resolved_points[0].freestream == base.case.freestream
    varied = load_config(SP, {"points.0.weight": 2.0, "points.0.freestream.reynolds_number": "4.0E6"})
    resolved = varied.resolved_points[0]
    assert resolved.freestream.reynolds_number == "4.0E6"
    assert resolved.freestream.temperature == varied.case.freestream.temperature
    assert resolved.source["freestream"]["reynolds_number"] == "points.freestream"
    cfg = load_config(SP, {"points.0.weight": 3.0})
    assert cfg.weights == [1.0]
    assert cfg.resolved_points[0].weight_normalized == 1.0
    cfg = _start_cfg(**{"points.1.start_cl": 0.61})
    assert cfg.points[1].start_cl == 0.61
    resolved = cfg.resolved_points
    assert resolved[1].start_cl == 0.61 and resolved[1].source["start_cl"] == "points"
    assert resolved[0].start_cl is None and resolved[0].source["start_cl"] == "none"
    assert json.loads(json.dumps([p.start_cl for p in resolved])) == [None, 0.61, None, None]
    for overrides, match in [
        ({"points.1.start_cl": 0.6, "points.1.target_cl": 0.7}, "pt1: start_cl and target_cl are mutually exclusive"),
        (
            {
                "points.3.start_cl": 0.6,
                "points.3.alpha": "fixed",
                "points.3.aoa_init": 4.0,
                "points.3.aoa_lower": 4.0,
                "points.3.aoa_upper": 4.0,
                "trim.enabled": False,
            },
            'pt3.start_cl cannot be used with alpha="fixed"',
        ),
        ({"points.1.start_cl": float("nan")}, "pt1.start_cl=nan must be finite"),
    ]:
        with pytest.raises(ConfigError, match=match):
            _start_cfg(**overrides)


def test_trim_target_precedence_does_not_add_lift_constraints():
    """Trim target precedence does not add lift constraints."""
    cfg = _start_cfg(**{"points.0.target_cl": 0.5, "points.1.start_cl": 0.61})
    assert list(trim_targets(cfg)) == [0.5, 0.61, 0.733, 0.733]
    base = [(p, k) for p, k, _ in responses(_start_cfg(), "", "geometry", [])]
    with_start = [(p, k) for p, k, _ in responses(_start_cfg(**{"points.1.start_cl": 0.61}), "", "geometry", [])]
    assert with_start == base
    with pytest.raises(ConfigError, match='start_cl on every alpha="design" point'):
        _start_cfg(**_NO_LIFT)
    with pytest.raises(ConfigError, match='start_cl on every alpha="design" point'):
        _start_cfg(**_NO_LIFT, **{"points.0.start_cl": 0.7})
    starts = {f"points.{i}.start_cl": 0.6 + 0.01 * i for i in range(4)}
    cfg = _start_cfg(**_NO_LIFT, **starts)
    assert list(trim_targets(cfg)) == pytest.approx([0.6, 0.61, 0.62, 0.63])
    assert not any((k == "lift" for _, k, _ in responses(cfg, "", "geometry", [])))
