"""The time-domain cfg, its restart levels and its history reading (``solver/unsteady_primal.py``). No SU2."""

import os

import pytest
from su2live.history import read_history_rows
from support import REPO

from mdao_su2.config.toml_processor import load_config
from mdao_su2.solver import unsteady_primal as U
from mdao_su2.solver.cfg_file import generate_cfg_content, parse_cfg, substitute

# Synthetic fixture: the RAE 2822 test case with a [polar.urans] block whose values exist for this test only.
POLAR_URANS = os.path.join(REPO, "tools", "tests", "data", "rae2822", "input", "configs", "run_polar_urans.toml")


@pytest.fixture(scope="module")
def steady_cfg(tmp_path_factory):
    cfg = load_config(POLAR_URANS, check_files=False)
    path = tmp_path_factory.mktemp("steady") / "steady.cfg"
    path.write_text(generate_cfg_content(cfg, cfg.resolved_points[0], False))
    return (cfg, str(path))


def _urans(steady_cfg, tmp_path, alpha=7.0):
    cfg, path = steady_cfg
    out = U.write_urans_cfg(
        path, str(tmp_path / "urans.cfg"), cfg.polar.urans, alpha, "/mesh/case.su2", str(tmp_path / "work")
    )
    return parse_cfg(out)


def _wave(periods, per_period=100, lead=3):
    """Rows of a sine ``CL`` with ``lead`` earlier rows, ``Time_Iter`` from 0."""
    import math

    values = [9.0] * lead + [
        1.0 + 0.3 * math.sin(2 * math.pi * (i + 0.5) / per_period) for i in range(periods * per_period)
    ]
    return [{"Time_Iter": float(i), "CL": v} for i, v in enumerate(values)]


def test_urans_cfg_and_restart_artifacts_follow_task_settings(steady_cfg, tmp_path):
    """Urans cfg and restart artifacts follow task settings."""
    values = parse_cfg(steady_cfg[1])
    assert "ITER" in values and values["DEFORM_MESH"] == "YES"
    assert values["TIME_DOMAIN" if "TIME_DOMAIN" in values else "RESTART_SOL"] == "NO"
    values = _urans(steady_cfg, tmp_path)
    assert "ITER" not in values
    assert values["TIME_DOMAIN"] == "YES" and values["RESTART_SOL"] == "YES"
    assert values["DEFORM_MESH"] == "NO"
    assert float(values["AOA"]) == 7.0
    assert values["MESH_FILENAME"] == "/mesh/case.su2"
    values = _urans(steady_cfg, tmp_path)
    assert values["TIME_MARCHING"] == "DUAL_TIME_STEPPING-2ND_ORDER"
    assert values["INNER_ITER"] == "40" and values["TIME_ITER"] == "1201"
    assert float(values["CFL_NUMBER"]) == 12.0
    assert values["CFL_ADAPT"] == "NO" and values["MGLEVEL"] == "1"
    assert values["WINDOW_CAUCHY_CRIT"] == "NO" and values["OUTPUT_WRT_FREQ"] == "200"
    values = _urans(steady_cfg, tmp_path)
    steady = parse_cfg(steady_cfg[1])
    for key in ("SOLUTION_FILENAME", "RESTART_FILENAME", "CONV_FILENAME", "SURFACE_FILENAME", "VOLUME_FILENAME"):
        assert values[key] == os.path.basename(steady[key]), key
        assert not os.path.isabs(values[key]), key
    assert len(values["SOLUTION_FILENAME"] + "_00000.dat") < U.SU2_RESTART_NAME_LIMIT
    values = _urans(steady_cfg, tmp_path)
    length = float(values["TIME_ITER"]) * float(values["TIME_STEP"])
    assert float(values["MAX_TIME"]) > length
    groups = [g.strip() for g in _urans(steady_cfg, tmp_path)["HISTORY_OUTPUT"].split(",")]
    for group in U.HISTORY_GROUPS:
        assert groups.count(group) == 1, group
    assert "MOMENT_Z" in groups
    assert "AERO_COEFF" not in groups
    groups = [g.strip() for g in U._with_history_groups("MOMENT_Z").split(",")]
    assert groups.count("AERO_COEFF") == 1, "requested when the steady cfg lists no coefficient field"
    cfg, path = steady_cfg
    out = U.write_urans_cfg(
        path, str(tmp_path / "urans.cfg"), cfg.polar.urans, 7.0, "/mesh/case.su2", str(tmp_path / "work")
    )
    history = U.urans_history_path(out, str(tmp_path / "work"))
    stem = parse_cfg(out)["CONV_FILENAME"]
    stem = stem[: -len(".csv")] if stem.endswith(".csv") else stem
    assert history == os.path.join(str(tmp_path / "work"), f"{stem}_00002.csv")
    assert os.path.dirname(history) == str(tmp_path / "work")
    long_cfg = tmp_path / "long.cfg"
    stem = "s" * (U.SU2_RESTART_NAME_LIMIT - len("_00000.dat"))
    long_cfg.write_text(substitute(open(path).read(), {"SOLUTION_FILENAME": stem}))
    with pytest.raises(ValueError, match="Read_SU2_Restart_Binary"):
        U.write_urans_cfg(
            str(long_cfg), str(tmp_path / "urans.cfg"), cfg.polar.urans, 7.0, "/mesh/case.su2", str(tmp_path)
        )
    restart = tmp_path / "restart.dat"
    restart.write_bytes(b"steady")
    stem = str(tmp_path / "work" / "solution_flow_p")
    paths = U.seed_time_levels(str(restart), str(tmp_path), stem, 2, ".dat")
    assert [os.path.basename(p) for p in paths] == ["solution_flow_p_00000.dat", "solution_flow_p_00001.dat"]
    assert all((open(p, "rb").read() == b"steady" for p in paths))
    one = U.seed_time_levels(str(restart), str(tmp_path), "single", 1, ".csv")
    assert one == [str(tmp_path / "single_00000.csv")]


def test_history_acceptance_uses_only_the_selected_window(tmp_path):
    """History acceptance uses only the selected window."""
    lines = ['"Time_Iter","Inner_Iter","CL"'] + [f"{i}, 9, {cl}" for i, cl in enumerate([5.0, 1.0, 1.2, 0.9, 1.1])]
    path = tmp_path / "history.csv"
    path.write_text("\n".join(lines) + "\n")
    rows = read_history_rows(str(path))
    assert U.window_cl_range(rows, first=2) == pytest.approx(0.3)
    assert U.window_cl_range(rows, last=2) == pytest.approx(0.2)
    assert U.window_cl_range(rows, first=9) is None
    rows = _wave(4)
    assert U.window_cycles(rows, first=3) == 2
    assert U.window_cycles(_wave(6), first=3) == 4
    assert U.window_cycles(_wave(1), first=3) == 0
    assert U.window_cycles(rows, first=len(rows)) == 0
    flat = [{"Time_Iter": float(i), "CL": 1.0} for i in range(50)]
    assert U.window_cycles(flat, first=0) == 0
    assert U.window_cycles(flat[:1], first=0) == 0
    rows = [{"Time_Iter": float(i), "rms[Rho]": r} for i, r in enumerate([-1.0, -5.0, -9.0, -7.0, -9.0, float("nan")])]
    assert U.window_inner_miss(rows, -8.0, first=2) == pytest.approx(0.5)
    assert U.window_inner_miss(rows, -8.0, first=0) == pytest.approx(4 / 6)
    assert U.window_inner_miss(rows, -8.0, first=10) is None
    assert U.window_inner_miss([{"Time_Iter": 0.0, "CL": 1.0}], -8.0) is None
    rows = [{"Time_Iter": float(i), "rms[Rho]": -7.4} for i in range(10)]
    assert U.window_inner_miss(rows, -6.0, first=0) == 0.0
    assert U.window_inner_miss(rows, -8.0, first=0) == 1.0
