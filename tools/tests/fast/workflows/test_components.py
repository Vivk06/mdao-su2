"""Adjoint restart, geometry-builder and objective-component contracts."""

import types

import pytest
from support import ADODG1_SP, RAE_MP4, FakeComm, composite_overrides

from mdao_su2.solver.cfg_file import cfg_value
from mdao_su2.workflows.model import problem as C


def _adj_cfg(tmp_path, name="adjoint_pt0.cfg", rst="restart_adj", sol="solution_adj", restart_sol="NO"):
    p = tmp_path / name
    p.write_text(
        f"MATH_PROBLEM= DISCRETE_ADJOINT\nRESTART_ADJ_FILENAME= {rst}\nSOLUTION_ADJ_FILENAME= {sol}\nRESTART_SOL= {restart_sol}\nMGLEVEL= 0\n"
    )
    return str(p)


class TestAdjointRestarts:
    def _comp(self, point_cfgs, enabled=True):
        c = C.AdjointWarmStartComp(point_cfgs=point_cfgs, enabled=enabled)
        c.comm = FakeComm()
        c.setup()
        return c

    def test_adjoint_restart_naming_and_identity_component(self, tmp_path, monkeypatch):
        """Adjoint restart naming and identity component."""
        _case_root = tmp_path
        _case_patches = monkeypatch
        tmp_path = _case_root / "test_a_cold_start_is_a_no_op"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            "First iteration has no restart files; RESTART_SOL must stay NO, or\n        SU2 fails looking for a solution file that was never written."
            monkeypatch.chdir(tmp_path)
            cfg = _adj_cfg(tmp_path)
            C.sync_adjoint_restart(cfg)
            assert cfg_value(cfg, "RESTART_SOL") == "NO"
            assert not list(tmp_path.glob("solution_adj_*.dat"))
        tmp_path = _case_root / "test_both_functionals_are_synced_in_one_call"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            "One adjoint per functional: a trimmed run has both a drag and\n        a lift adjoint, and warm-starting only one is a silent half-cold start."
            monkeypatch.chdir(tmp_path)
            cfg = _adj_cfg(tmp_path)
            (tmp_path / "restart_adj_cd.dat").write_bytes(b"D")
            (tmp_path / "restart_adj_cl.dat").write_bytes(b"L")
            C.sync_adjoint_restart(cfg)
            assert (tmp_path / "solution_adj_cd.dat").read_bytes() == b"D"
            assert (tmp_path / "solution_adj_cl.dat").read_bytes() == b"L"
            assert cfg_value(cfg, "RESTART_SOL") == "YES"
        tmp_path = _case_root / "test_the_configured_basenames_are_honoured"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            "The names come from the cfg, not from the defaults, whenever the cfg\n        states them -- a run that renamed its restarts must still warm-start."
            monkeypatch.chdir(tmp_path)
            cfg = _adj_cfg(tmp_path, rst="myrst", sol="mysol")
            (tmp_path / "myrst_cd.dat").write_bytes(b"X")
            C.sync_adjoint_restart(cfg)
            assert (tmp_path / "mysol_cd.dat").read_bytes() == b"X"
        tmp_path = _case_root / "test_the_defaults_apply_when_the_cfg_is_silent"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            monkeypatch.chdir(tmp_path)
            p = tmp_path / "adjoint.cfg"
            p.write_text("MATH_PROBLEM= DISCRETE_ADJOINT\nMGLEVEL= 0\n")
            (tmp_path / "restart_adj_cd.dat").write_bytes(b"X")
            C.sync_adjoint_restart(str(p))
            assert (tmp_path / "solution_adj_cd.dat").read_bytes() == b"X"
        tmp_path = _case_root / "test_it_edits_the_cfg_it_was_handed_and_nothing_else"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            "The in-place edit is legitimate only on a GENERATED cfg. A\n        second cfg in the same directory must be untouched."
            monkeypatch.chdir(tmp_path)
            mine = _adj_cfg(tmp_path, name="mine.cfg")
            other = _adj_cfg(tmp_path, name="other.cfg")
            before = open(other).read()
            (tmp_path / "restart_adj_cd.dat").write_bytes(b"X")
            C.sync_adjoint_restart(mine)
            assert open(other).read() == before
        tmp_path = _case_root / "test_disabled_still_passes_the_value_but_syncs_nothing"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            monkeypatch.chdir(tmp_path)
            cfg = _adj_cfg(tmp_path)
            (tmp_path / "restart_adj_cd.dat").write_bytes(b"X")
            c = self._comp([("primal.cfg", cfg)], enabled=False)
            out = {"obj_out": 0.0}
            c.compute({"obj_in": 1.5}, out)
            assert out["obj_out"] == 1.5
            assert not (tmp_path / "solution_adj_cd.dat").exists()
            assert cfg_value(cfg, "RESTART_SOL") == "NO"
        tmp_path = _case_root / "test_enabled_syncs_every_point"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            monkeypatch.chdir(tmp_path)
            cfgs = [_adj_cfg(tmp_path, name=f"adj{i}.cfg", rst=f"r{i}", sol=f"s{i}") for i in range(3)]
            for i in range(3):
                (tmp_path / f"r{i}_cd.dat").write_bytes(b"X")
            c = self._comp([(f"p{i}.cfg", cfgs[i]) for i in range(3)])
            c.compute({"obj_in": 1.0}, {"obj_out": 0.0})
            for i in range(3):
                assert (tmp_path / f"s{i}_cd.dat").exists()
                assert cfg_value(cfgs[i], "RESTART_SOL") == "YES"
        tmp_path = _case_root / "test_setup_declares_a_constant_unit_partial"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            "The derivative is identity and the reverse pass must cost nothing; a declared\n        CONSTANT partial of 1.0 is what makes that true."
            c = self._comp([])
            declared = c._declared_partials_patterns
            key = next((k for k in declared if "obj_out" in k[0] and "obj_in" in k[1]))
            assert declared[key].get("val") == 1.0


class TestGeoBuilder:
    def test_scenario_geometry_is_built_on_its_own_communicator(self, monkeypatch):
        """Scenario geometry is built on its own communicator."""
        _case_patches = monkeypatch
        with _case_patches.context() as monkeypatch:
            "One shared OM_DVGEOCOMP across scenarios is the size-0 reshape crash\n        this class exists to fix -- so each call must return a NEW object."
            made = []

            def fake_build(cfg, rundir=None):
                obj = types.SimpleNamespace(cfg=cfg)
                made.append(obj)
                return obj

            monkeypatch.setattr(C, "build_geometry_component", fake_build)
            cfg = types.SimpleNamespace()
            b = C.GeoBuilder(cfg)
            a = b.get_mesh_coordinate_subsystem("pt0")
            c = b.get_mesh_coordinate_subsystem("pt1")
            assert a is not c
            assert [m.cfg for m in made] == [cfg, cfg]


class TestObjectiveComp:
    MP4 = RAE_MP4
    COMPOSITE = composite_overrides()

    @staticmethod
    def _problem(cfg, values):
        import openmdao.api as om

        from mdao_su2.workflows.model.problem import add_objective_comp

        compiled = cfg.objective_compiled
        prob = om.Problem()
        for pid in compiled.base_functionals:
            stub = prob.model.add_subsystem(pid, om.IndepVarComp())
            for output in compiled.base_functionals[pid]:
                stub.add_output(output, val=values[pid][output])
        add_objective_comp(prob.model, compiled)
        prob.setup(force_alloc_complex=True)
        prob.run_model()
        return (prob, compiled)

    @staticmethod
    def _values(cfg, seed=0):
        import numpy as np

        rng = np.random.default_rng(seed)
        return {p.id: {"C_D": rng.uniform(0.008, 0.03), "C_L": rng.uniform(0.6, 0.9)} for p in cfg.points}

    def test_objective_connections_partials_and_status_provenance(self, tmp_path, monkeypatch):
        """Objective connections partials and status provenance."""
        _case_root = tmp_path
        _case_patches = monkeypatch
        tmp_path = _case_root / "test_connections_match_the_compiled_connections"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            from mdao_su2.config.toml_processor import load_config

            cfg = load_config(self.MP4, self.COMPOSITE)
            prob, compiled = self._problem(cfg, self._values(cfg))
            conns = prob.model._conn_global_abs_in2out
            for source, target in compiled.connections:
                assert conns[target] == source
        tmp_path = _case_root / "test_check_partials_passes"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            from openmdao.utils.assert_utils import assert_check_partials

            from mdao_su2.config.toml_processor import load_config

            cfg = load_config(self.MP4, self.COMPOSITE)
            prob, _ = self._problem(cfg, self._values(cfg))
            data = prob.check_partials(method="fd", step=1e-07, out_stream=None, includes=["obj_comb"])
            assert_check_partials(data, atol=1e-06, rtol=1e-05)
        tmp_path = _case_root / "test_mp4_objective_equals_the_pre_p3_formula"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            "The four-point weighted drag, written out here as the hand-written driver wrote it."
            from mdao_su2.config.toml_processor import load_config

            cfg = load_config(self.MP4)
            values = self._values(cfg, seed=3)
            prob, _ = self._problem(cfg, values)
            cd = [values[p.id]["C_D"] for p in cfg.points]
            pre_p3 = (cd[0] + cd[1] + 2.0 * cd[2] + 3.0 * cd[3]) / 7.0
            assert prob.get_val("obj_comb.obj")[0] == pytest.approx(pre_p3, rel=1e-15)
        tmp_path = _case_root / "test_formulation_round_trips_and_records_response_status"
        tmp_path.mkdir()
        with _case_patches.context() as monkeypatch:
            import json

            from mdao_su2.config.toml_processor import load_config

            cfg = load_config(ADODG1_SP)
            from mdao_su2.records.output.run_directory import resolved_config

            record = resolved_config(cfg)
            path = tmp_path / "resolved_config.json"
            path.write_text(json.dumps(record))
            again = json.loads(path.read_text())
            assert again == json.loads(json.dumps(record))
            assert [p["id"] for p in again["points"]] == [p.id for p in cfg.points]
            again = again["formulation"]
            assert again["expression"] == "wsum(drag)"
            assert again["responses"] == [
                {
                    "name": "drag",
                    "output": "C_D",
                    "profile": "euler",
                }
            ]
            assert "warnings" not in again
            assert again["connections"] == [[f"{p.id}.C_D", f"obj_comb.C_D_{i}"] for i, p in enumerate(cfg.points)]
