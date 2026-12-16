"""Optimizer settings and run-directory output contracts."""

import os
import types

import pytest

from mdao_su2.workflows.model import driver_setup as D


class _FakeDriver:
    """Stands in for `om.pyOptSparseDriver`: an options dict and an
    `opt_settings` attribute is the whole surface `setup_driver` touches."""

    def __init__(self):
        self.options = {}
        self.opt_settings = None


class _FakeProblem:
    driver = None


@pytest.fixture
def fake_pyoptsparse(monkeypatch):
    made = []

    def factory():
        d = _FakeDriver()
        made.append(d)
        return d

    monkeypatch.setattr(D.om, "pyOptSparseDriver", factory)
    return made


def _cfg(name="SLSQP", settings=None, hist_file="", debug_print=("objs",), print_opt_prob=True):
    opt = types.SimpleNamespace(
        name=name,
        debug_print=list(debug_print),
        print_opt_prob=print_opt_prob,
        opt_settings=dict(settings or {}),
        resolved_hist_file=lambda: hist_file or f"opt_{name}.hst",
    )
    return types.SimpleNamespace(optimizer=opt, restart=types.SimpleNamespace(hot_start=""))


class TestOptimizerConfiguration:
    def test_optimizer_options_and_files_follow_config_and_rundir(self, fake_pyoptsparse, tmp_path):
        """Optimizer options and files follow config and rundir."""
        _case_root = tmp_path
        tmp_path = _case_root / "test_every_driver_option_is_the_configured_one"
        tmp_path.mkdir()
        cfg = _cfg(name="IPOPT", debug_print=("objs", "desvars"), print_opt_prob=False)
        prob = _FakeProblem()
        drv = D.setup_driver(prob, cfg)
        assert drv.options["optimizer"] == "IPOPT"
        assert drv.options["debug_print"] == ["objs", "desvars"]
        assert drv.options["print_opt_prob"] is False
        assert prob.driver is drv
        assert D.setup_driver(_FakeProblem(), _cfg(name="SNOPT")).options["hist_file"] == "opt_SNOPT.hst"
        tmp_path = _case_root / "test_opt_settings_are_passed_through_unchanged_without_a_rundir"
        tmp_path.mkdir()
        settings = {"MAXIT": 200, "ACC": 1e-06, "IFILE": "opt.out"}
        drv = D.setup_driver(_FakeProblem(), _cfg(settings=settings))
        assert drv.opt_settings == settings
        tmp_path = _case_root / "test_the_history_file_moves_into_the_run_opt_dir"
        tmp_path.mkdir()
        rundir = types.SimpleNamespace(opt=str(tmp_path / "opt"))
        drv = D.setup_driver(_FakeProblem(), _cfg(hist_file="hist/opt.hst"), rundir=rundir)
        assert drv.options["hist_file"] == os.path.join(rundir.opt, "opt.hst")
        assert drv.options["output_dir"] == rundir.opt
        tmp_path = _case_root / "test_every_declared_file_key_is_redirected"
        tmp_path.mkdir()
        "Loops over `OPT_FILE_KEYS` itself, so a key added to the tuple without\n        redirection support fails here rather than silently writing outside the run directory."
        rundir = types.SimpleNamespace(opt=str(tmp_path / "opt"))
        for key in D.OPT_FILE_KEYS:
            drv = D.setup_driver(_FakeProblem(), _cfg(settings={key: "sub/dir/thing.out"}), rundir=rundir)
            assert drv.opt_settings[key] == os.path.join(rundir.opt, "thing.out"), key
        tmp_path = _case_root / "test_no_output_dir_is_forced_without_a_rundir"
        tmp_path.mkdir()
        drv = D.setup_driver(_FakeProblem(), _cfg())
        assert "output_dir" not in drv.options or drv.options.get("output_dir") is None
        tmp_path = _case_root / "test_a_non_file_setting_and_a_non_string_file_key_are_left_alone"
        tmp_path.mkdir()
        "`os.path.basename(2)` would raise; the isinstance guard is load bearing."
        rundir = types.SimpleNamespace(opt=str(tmp_path / "opt"))
        drv = D.setup_driver(_FakeProblem(), _cfg(settings={"MAXIT": 200, "ACC": 1e-06}), rundir=rundir)
        assert drv.opt_settings == {"MAXIT": 200, "ACC": 1e-06}
        drv = D.setup_driver(_FakeProblem(), _cfg(settings={"IFILE": 2}), rundir=rundir)
        assert drv.opt_settings["IFILE"] == 2
