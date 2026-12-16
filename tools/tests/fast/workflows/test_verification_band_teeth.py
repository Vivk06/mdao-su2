"""Unit tests for the two band changes that make ``check_totals`` verdicts mean
something — the C_r band cap, and the pivot-chord C_M alpha gate.

Both exist for the same reason, one level up: a gate must be able to
FAIL.  A band wide enough to admit a sign-flipped derivative reports a pass
while testing nothing, and a band narrower than the reference's own noise
floor reports a failure that no correct implementation could avoid.  These
tests pin the failure boundary itself, with the RAE 2822 numbers that motivated
each choice.
"""

import dataclasses

import numpy as np
import pytest
from support import RAE_FD_MOMENT

from mdao_su2.config.toml_processor import load_config
from mdao_su2.workflows.verification.fd_verdict import judge_rows

CONFIG = RAE_FD_MOMENT
PARAM = "ffd10"
CL_AN, CL_FD = (0.13861364105, 0.1386124764)
CD_AN, CD_FD = (0.011282078426, 0.011282005971)
CM_AN, CM_FD = (0.0004750780551, 0.00047477384978)
#: Baseline (alpha_deg, C_L, C_D) of the RAE 2822 point (tools/tests/data/rae2822/rae2822_test_reference.toml).
STATE = {"sp0": (2.70, 0.791755, 0.020697)}


@pytest.fixture(scope="module")
def v():
    return load_config(CONFIG).verification


def check_totals_band(data, shape_rows, verification, param=None):
    """The failure lines of the one verdict function."""
    return judge_rows(data, shape_rows, verification, param, point_state=STATE)[1]


def _row(a, f):
    return {"J_rev": np.atleast_2d(a), "J_fd": np.atleast_2d(f)}


def _alpha_data(cm_analytic, cm_fd=CM_FD):
    return {
        ("obj_comb.obj", "alpha_0"): _row(CD_AN, CD_FD),
        ("sp0.C_L", "alpha_0"): _row(CL_AN, CL_FD),
        ("sp0.C_D", "alpha_0"): _row(CD_AN, CD_FD),
        ("sp0.C_M", "alpha_0"): _row(cm_analytic, cm_fd),
    }


def test_pivot_gate_and_config_band_exclusivity(v):
    # pivot gate acceptance failure and normalization
    assert not check_totals_band(_alpha_data(CM_AN), set(), v, param=PARAM)
    rel = abs(CM_AN - CM_FD) / abs(CM_FD)
    assert rel == pytest.approx(0.0006407, rel=0.001)
    assert rel > 0.0001
    assert abs(CM_AN - CM_FD) / CL_AN == pytest.approx(2.1932e-06, rel=0.001)
    assert v.alpha_row_is_pivot_gated("C_M")
    assert not v.alpha_row_is_pivot_gated("C_L")
    assert not v.alpha_row_is_pivot_gated("C_D")
    for factor, should_pass in [(1.0, True), (1.025, True), (1.03, False), (0.0, False), (-1.0, False)]:
        failures = check_totals_band(_alpha_data(factor * CM_FD), set(), v, param=PARAM)
        assert bool(failures) != should_pass
        if failures:
            assert "chords" in failures[0]
    data = {("sp0.C_M", "alpha_0"): _row(CM_AN, CM_FD)}
    failures = check_totals_band(data, set(), v, param=PARAM)
    assert len(failures) == 1
    assert "normalizer" in failures[0] and "missing" in failures[0]


def test_cancellation_cap_exclusions_and_flat_bands(v):
    # the cap is where a band stops discriminating and the measured tables are verifiable except one row
    assert v.shape_band_cap == 1.0
    assert v.shape_band_slope * 500.0 == pytest.approx(v.shape_band_cap)
    over = {
        (f, i)
        for f, crs in v.cancellation_cr.items()
        for i in range(len(crs))
        if not v.shape_row_is_verifiable(f, i, param=PARAM)
    }
    assert over == {("C_M", 2)}, "the set of rows past the cap changed; a C_r table moved"
    assert v.cancellation_cr["C_M"][2] == pytest.approx(3059.3)
    assert v.shape_row_band("C_M", 2, param=PARAM) == pytest.approx(6.1186)
    tight = sum((1 for crs in v.cancellation_cr.values() for c in crs if c <= 50))
    assert tight == 51

    # an over cap row never passes even when the derivative is exact
    unack = dataclasses.replace(v, shape_rows_unverifiable={})
    exact = {("sp0.C_M", "shape"): _row(np.full(18, 0.001), np.full(18, 0.001))}
    failures = check_totals_band(exact, set(exact), unack, param=PARAM)
    assert len(failures) == 1
    assert "NOT FD-VERIFIABLE" in failures[0] and "[2]" in failures[0]
    assert "sign-flipped" in failures[0]

    # acknowledging a row removes the verdict not the row
    zeroed = {("sp0.C_M", "shape"): _row(np.zeros(18), np.full(18, 0.001))}
    failures = check_totals_band(zeroed, set(zeroed), v, param=PARAM)
    assert len(failures) == 17, "row 2 is acknowledged; the other 17 fail"
    assert not any(("[2]:" in f for f in failures))

    # the cap does not touch the flat fallback
    loose = dataclasses.replace(
        v, shape_band=2.0, cancellation_cr={}, cancellation_cr_param="", shape_rows_unverifiable={}
    )
    assert loose.shape_row_is_verifiable("C_D", 0, param=PARAM)
    assert loose.shape_row_band("C_D", 0, param=PARAM) == 2.0
