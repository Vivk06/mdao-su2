"""``[constraints.lift]`` is a named mode, not an inference."""

import pytest
from support import OBJECTIVE_TOML, run_rows, write_case_delta

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.optimization_settings import LiftConstraintConfig
from mdao_su2.config.toml_processor import load_config


def write(tmp_path, body, name="run.toml"):
    """A config file that includes the real case, so only the delta is written."""
    header = 'name = "t"\n[[points]]\nid = "pt0"\nmach = 0.74\n'
    return write_case_delta(tmp_path, header + body, name, finish=lambda text: text + OBJECTIVE_TOML)


def lift(tmp_path, body):
    if "enabled" not in body:
        body = "enabled = true\n" + body
    return load_config(write(tmp_path, "[constraints.lift]\n" + body), check_files=False).constraints.lift


def test_lift_modes_have_explicit_targets_and_scaling(tmp_path):
    """Lift modes have explicit targets and scaling."""
    cfg = load_config(write(tmp_path, "[trim]\nenabled = false\n"), check_files=False).constraints.lift
    assert not cfg.enabled
    assert (cfg.kind, cfg.equals, cfg.lower, cfg.upper) == (None, None, None, None)
    for body, target, kwargs in [
        ('kind = "equals"\nequals = 0.733\n', 0.733, {"equals": 0.733, "scaler": 1.0}),
        ('kind = "min"\nlower = 0.723\n', 0.723, {"lower": 0.723, "scaler": 1.0}),
        ('kind = "range"\nlower = 0.72\nupper = 0.75\n', 0.72, {"lower": 0.72, "upper": 0.75, "scaler": 1.0}),
        ('kind = "min"\nlower = 0.7\nscaler = 10.0\n', 0.7, {"lower": 0.7, "scaler": 10.0}),
    ]:
        cfg = lift(tmp_path, body)
        assert cfg.trim_target == target
        assert cfg.constraint_kwargs == kwargs
    cfg = LiftConstraintConfig(enabled=True, kind="min", lower=0.0)
    assert cfg.constraint_kwargs == {"lower": 0.0, "scaler": 1.0}


#: name -> (body, match)
INVALID_LIFT = [
    ("no-kind", ("equals = 0.733\n", "constraints\\.lift\\.kind  \\(needed by")),
    ("mixed-modes", ('kind = "min"\nlower = 0.7\nequals = 0.9\n', "equals=0.9 is set but kind='min'")),
    ("reversed-range", ('kind = "range"\nlower = 0.75\nupper = 0.72\n', "lower < upper")),
    ("unknown-kind", ('kind = "greater"\nequals = 0.733\n', "kind=")),
    ("min-without-lower", ('kind = "min"\n', "constraints\\.lift\\.lower  \\(needed by")),
    ("range-without-upper", ('kind = "range"\nlower = 0.72\n', "constraints\\.lift\\.upper  \\(needed by")),
    ("implausible-minimum", ('kind = "min"\nlower = 2.5\n', "plausible 2D airfoil")),
    ("implausible-equality", ('kind = "equals"\nequals = 9.0\n', "not a plausible 2D airfoil C_L target")),
]


def _reject_lift(tmp_path, body, match):
    with pytest.raises(ConfigError, match=match):
        lift(tmp_path, body)


def test_invalid_lift_modes_and_bounds_are_rejected(tmp_path):
    """Invalid lift modes and bounds are rejected."""
    run_rows([(name, {"body": b, "match": m}) for name, (b, m) in INVALID_LIFT], _reject_lift, tmp_path)


def test_minimum_lift_requires_a_free_alpha_upper_bound(tmp_path):
    """Minimum lift requires a free alpha upper bound."""
    lift_body = '[constraints.lift]\nenabled = true\nkind = "min"\nlower = 0.723\n'
    tight = write(tmp_path, "aoa_init = 5.0\naoa_upper = 5.0\n" + lift_body, name="tight.toml")
    with pytest.raises(ConfigError, match="aoa_upper"):
        load_config(tight, check_files=False)
    raised = write(tmp_path, "aoa_upper = 8.0\n" + lift_body, name="raised.toml")
    assert load_config(raised, check_files=False).constraints.lift.trim_target == 0.723
