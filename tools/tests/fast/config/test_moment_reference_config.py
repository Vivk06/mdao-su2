"""Moment reference configuration and FD-output selection gates."""

import numpy as np
from support import RAE_FD_MOMENT

from mdao_su2.config.toml_processor import load_config
from mdao_su2.solver.cfg_file import generate_cfg_content, parse_cfg_content
from mdao_su2.workflows.model.problem import TopOpt
from mdao_su2.workflows.verification.check_totals import check_totals


def test_moment_reference_reaches_cfg_pair_and_builder():
    """Moment reference reaches cfg pair and builder."""
    cfg = load_config(RAE_FD_MOMENT)
    for is_adjoint in (False, True):
        values = parse_cfg_content(generate_cfg_content(cfg, cfg.points[0], is_adjoint))
        assert values["REF_ORIGIN_MOMENT_X"] == "0.25"
        assert values["REF_ORIGIN_MOMENT_Y"] == "0.00"
        assert values["REF_ORIGIN_MOMENT_Z"] == "0.00"
    primal = parse_cfg_content(generate_cfg_content(cfg, cfg.points[0], False))
    assert "MOMENT_Z" in primal["HISTORY_OUTPUT"]
    assert "MOMENT_Z" in primal["SCREEN_OUTPUT"]
    cfg = load_config(RAE_FD_MOMENT)
    builder = TopOpt._solver_builder(cfg, "primal.cfg", "adjoint.cfg")
    assert builder.moment_key == "MOMENT_Z"


def test_moment_verification_requests_shape_and_alpha_rows():
    """Moment verification requests shape and alpha rows."""
    from mdao_su2.workflows.model.problem import responses

    cfg = load_config(RAE_FD_MOMENT)

    class _Model:
        _scenario_prefix = ""
        driver_responses = responses(cfg, "", "geometry", [])

    class _Problem:
        model = _Model()

        def __init__(self):
            self.calls = []

        def run_model(self):
            pass

        def get_val(self, path, get_remote=True):
            values = {"sp0.C_M": -0.08, "alpha_0": 2.7, "sp0.C_L": 0.791755, "sp0.C_D": 0.020697}
            assert path in values
            return np.array([values[path]])

        def check_totals(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs["wrt"] == ["shape"]:
                assert "sp0.C_M" in kwargs["of"]
                return {("sp0.C_M", "shape"): {"J_rev": np.array([[0.1]]), "J_fd": np.array([[0.1]])}}
            if "sp0.C_M" in kwargs["of"]:
                assert "sp0.C_L" in kwargs["of"]
                return {
                    ("sp0.C_L", "alpha_0"): {"J_rev": np.array([[0.13861364105]]), "J_fd": np.array([[0.1386124764]])},
                    ("sp0.C_D", "alpha_0"): {
                        "J_rev": np.array([[0.011282078426]]),
                        "J_fd": np.array([[0.011282005971]]),
                    },
                    ("sp0.C_M", "alpha_0"): {"J_rev": np.array([[0.1]]), "J_fd": np.array([[0.1]])},
                }
            return {}

    problem = _Problem()
    check_totals(problem, cfg, rank0=False)
    assert "sp0.C_M" in problem.calls[0]["of"]
    assert "sp0.C_M" in problem.calls[1]["of"]
    assert problem.calls[1]["wrt"] == ["alpha_0"]
