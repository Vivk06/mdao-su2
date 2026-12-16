"""Tests for the stage-demarcated snapshot output (Output Uniformity)."""

import json
import os
import textwrap

import numpy as np
import pytest
from support import run_rows


def _tiny_su2_mesh(path, ndim=2):
    """Write a minimal valid SU2 mesh file."""
    if ndim == 2:
        lines = textwrap.dedent(
            "            NDIME= 2\n            NELEM= 2\n            5 0 1 2  0\n            5 0 2 3  1\n            NPOIN= 4\n            0.0 0.0 0\n            1.0 0.0 1\n            1.0 1.0 2\n            0.0 1.0 3\n            MARKER_TAG= AIRFOIL\n            MARKER_ELEMS= 1\n            3 0 1  0\n            MARKER_TAG= FARFIELD\n            MARKER_ELEMS= 1\n            3 2 3  1\n        "
        )
    else:
        lines = textwrap.dedent(
            "            NDIME= 3\n            NELEM= 1\n            10 0 1 2 3  0\n            NPOIN= 4\n            0.0 0.0 0.0 0\n            1.0 0.0 0.0 1\n            0.5 1.0 0.0 2\n            0.5 0.5 1.0 3\n            MARKER_TAG= WALL\n            MARKER_ELEMS= 1\n            5 0 1 2  0\n        "
        )
    with open(path, "w") as f:
        f.write(lines)


def _tiny_vtu(path, npts=4, ndim=3, with_field=True):
    """Write a minimal valid VTU file."""
    pts = np.random.rand(npts, ndim)
    if ndim == 2:
        pts = np.column_stack([pts, np.zeros(npts)])
    cells = [np.array([0, 1, 2])]
    cell_types = np.array([5])
    from su2plot.vtu import write_unstructured

    point_data = {"Mach": np.ones(npts)} if with_field else None
    write_unstructured(path, pts, cells, cell_types, point_data=point_data)


def _check_mesh_round_trip(tmp_path, ndim, n_cells):
    from airfoilmesh.su2_file import su2_mesh_to_vtu
    from su2plot.vtu import read_su2_vtu

    mesh, vtu = (tmp_path / "mesh.su2", tmp_path / "mesh.vtu")
    _tiny_su2_mesh(str(mesh), ndim=ndim)
    su2_mesh_to_vtu(str(mesh), str(vtu))
    data = read_su2_vtu(str(vtu))
    assert data["points"].shape == (4, 3)
    assert len(data["cells"]) == n_cells


def test_mesh_snapshot_round_trip(tmp_path):
    rows = [("surface2d", {"ndim": 2, "n_cells": 2}), ("volume3d", {"ndim": 3, "n_cells": 1})]
    run_rows(rows, _check_mesh_round_trip, tmp_path)


class TestDeformedSu2FromVtu:
    def test_deformed_mesh_capture_preserves_ids_and_rejects_mismatch(self, tmp_path):
        scenario_root = tmp_path

        # replaces coordinates and preserves noncontiguous ids
        tmp_path = scenario_root / "test_replaces_coordinates_and_preserves_noncontiguous_ids"
        tmp_path.mkdir()
        reference = tmp_path / "reference.su2"
        output = tmp_path / "deformed.su2"
        flow = tmp_path / "flow.vtu"
        reference.write_text(
            textwrap.dedent(
                "            NDIME= 2\n            NELEM= 2\n            5 10 20 30  0\n            5 10 30 40  1\n            NPOIN= 4\n            0.0 0.0 10\n            1.0 0.0 20\n            1.0 1.0 30\n            0.0 1.0 40\n            MARKER_TAG= AIRFOIL\n            MARKER_ELEMS= 1\n            3 10 20  0\n        "
            )
        )
        coordinates = np.array([[0.1, 0.2, 0.0], [1.1, 0.2, 0.0], [1.1, 1.2, 0.0], [0.1, 1.2, 0.0]])
        from su2plot.vtu import write_unstructured

        write_unstructured(str(flow), coordinates, [np.array([0, 1, 2]), np.array([0, 2, 3])], np.array([5, 5]))
        from mdao_su2.solver.mesh import parse_su2_mesh, write_deformed_su2_from_vtu

        write_deformed_su2_from_vtu(str(reference), str(flow), str(output))
        points, elements, markers = parse_su2_mesh(str(output))
        assert list(points) == [10, 20, 30, 40]
        assert np.allclose([points[i] for i in points], coordinates[:, :2])
        assert elements == [(5, 10, 20, 30, 0), (5, 10, 30, 40, 1)]
        assert markers == {"AIRFOIL": [(3, 10, 20, 0)]}

        # rejects point count mismatch without output
        tmp_path = scenario_root / "test_rejects_point_count_mismatch_without_output"
        tmp_path.mkdir()
        reference = tmp_path / "reference.su2"
        output = tmp_path / "deformed.su2"
        flow = tmp_path / "flow.vtu"
        _tiny_su2_mesh(str(reference))
        _tiny_vtu(str(flow), npts=3)
        from mdao_su2.solver.mesh import write_deformed_su2_from_vtu

        with pytest.raises(ValueError, match="mesh point mismatch"):
            write_deformed_su2_from_vtu(str(reference), str(flow), str(output))
        assert not output.exists()


class TestSplitSolverLog:
    def test_the_primal_adjoint_split(self, tmp_path):
        from mdao_su2.records.output.console import _split_solver_log

        log = tmp_path / "solver.log"
        log.write_text("iter 1\niter 2\niter 3\n")
        primal, adjoint = _split_solver_log(str(log))
        assert (len(primal), len(adjoint)) == (3, 0), "primal-only log"
        log.write_text("primal iter 1\nprimal iter 2\n--- Discrete Adjoint ---\nadjoint iter 1\nadjoint iter 2\n")
        primal, adjoint = _split_solver_log(str(log))
        assert (len(primal), len(adjoint)) == (2, 3), "banner split"
        log.write_text("primal output\nMATH_PROBLEM= DISCRETE_ADJOINT\nadjoint output\n")
        primal, adjoint = _split_solver_log(str(log))
        assert (len(primal), len(adjoint)) == (1, 2), "MATH_PROBLEM marker"
        primal, adjoint = _split_solver_log(str(tmp_path / "nope.log"))
        assert (primal, adjoint) == ([], []), "missing file"


class _Point:
    def __init__(self, pid, mach):
        self.id = pid
        self.mach = mach


class TestOrganizeStages:
    def _case(self, tmp_path, point_ids=("pt0",)):
        import types

        from mdao_su2.config.execution_settings import SnapshotsConfig, SU2OutputConfig
        from mdao_su2.records.output.run_directory import SUBDIRS, RunDir

        rd = RunDir(run_id="test", root=str(tmp_path / "test"))
        for sub in SUBDIRS:
            os.makedirs(os.path.join(rd.root, sub), exist_ok=True)
        points = [_Point(pid, 0.74) for pid in point_ids]
        cfg = types.SimpleNamespace(
            points=points,
            mesh_path=None,
            uses_cfg_templates=False,
            weights=[1.0 / len(points)] * len(points),
            name="case",
            case=types.SimpleNamespace(name="case"),
            execution=types.SimpleNamespace(task="run_driver"),
            optimizer=types.SimpleNamespace(name="SLSQP"),
            output=types.SimpleNamespace(snapshots=SnapshotsConfig(), su2=SU2OutputConfig()),
        )
        for point in points:
            _tiny_vtu(os.path.join(rd.workdir, f"surface_flow_{point.id}.vtu"))
            _tiny_vtu(os.path.join(rd.workdir, f"flow_{point.id}.vtu"))
            open(os.path.join(rd.workdir, f"history_{point.id}.csv"), "w").write("Iter\n1\n")
            open(os.path.join(rd.workdir, f"restart_flow_{point.id}.dat"), "wb").write(b"R")
            open(os.path.join(rd.workdir, f"case_primal_{point.id}.cfg"), "w").write("SOLVER= EULER\n")
        evaluation = os.path.join(rd.evaluations, "calls", "call_0000")
        os.makedirs(evaluation)
        return (rd, cfg, evaluation)

    def test_snapshot_stages_follow_point_and_volume_policies(self, tmp_path):
        scenario_root = tmp_path

        # single point stage is flat and complete
        tmp_path = scenario_root / "test_single_point_stage_is_flat_and_complete"
        tmp_path.mkdir()
        from mdao_su2.records.output.driver_recording import _organize_stages

        rd, cfg, evaluation = self._case(tmp_path)
        manifest = _organize_stages(rd.workdir, evaluation, cfg, rd, True)
        assert set(manifest) == {"primal"}
        assert {"history.csv", "surface.vtu", "surface.csv", "volume.vtu", "restart.dat"} <= set(manifest["primal"])
        assert not os.path.exists(os.path.join(evaluation, "primal", "pt0"))

        # multipoint stages are suffixed siblings
        tmp_path = scenario_root / "test_multipoint_stages_are_suffixed_siblings"
        tmp_path.mkdir()
        from mdao_su2.records.output.driver_recording import _organize_stages

        rd, cfg, evaluation = self._case(tmp_path, ("left", "right"))
        manifest = _organize_stages(rd.workdir, evaluation, cfg, rd, False)
        assert set(manifest) == {"primal_left", "primal_right"}
        assert not os.path.exists(os.path.join(evaluation, "primal"))
        assert "volume.vtu" not in manifest["primal_left"]

        # baseline writer contains geometry and primal results
        tmp_path = scenario_root / "test_baseline_writer_contains_geometry_and_primal_results"
        tmp_path.mkdir()
        import types

        from mdao_su2.records.output.driver_recording import write_snapshot

        rd, cfg, _ = self._case(tmp_path)
        mesh = tmp_path / "baseline.su2"
        _tiny_su2_mesh(str(mesh))
        cfg.mesh_path = str(mesh)
        cfg.geometry = types.SimpleNamespace(parameterization="hicks_henne")
        cfg.case = types.SimpleNamespace(design_markers=("AIRFOIL",))
        cfg.dv = types.SimpleNamespace(
            shape=types.SimpleNamespace(n_dv=1, distribution="even", bump_width=3, upper_only=True)
        )
        surface = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.1], [0.5, -0.1]])
        write_snapshot(rd, cfg, "baseline", surface=surface, shape_dvs=np.zeros(1), fields="surface", want_volume=True)
        root = __import__("pathlib").Path(rd.evaluations) / "baseline"
        assert {path.name for path in root.iterdir()} == {"geometry", "primal", "call_summary.json"}
        assert (root / "geometry" / "mesh.su2").is_file()
        assert (root / "geometry" / "mesh.vtu").is_file()
        assert (root / "geometry" / "hicks_henne_bumps.vtu").is_file()
        assert (root / "primal" / "volume.vtu").is_file()
        summary = json.loads((root / "call_summary.json").read_text())
        assert summary["status"] == "baseline" and summary["call"] is None

        # volume policy keeps restart and derived mesh
        tmp_path = scenario_root / "test_volume_policy_keeps_restart_and_derived_mesh"
        tmp_path.mkdir()
        import types

        from mdao_su2.records.output.driver_recording import write_snapshot

        rd, cfg, _ = self._case(tmp_path)
        cfg.geometry = types.SimpleNamespace(parameterization="hicks_henne")
        cfg.case = types.SimpleNamespace(design_markers=("AIRFOIL",))
        cfg.dv = types.SimpleNamespace(
            shape=types.SimpleNamespace(n_dv=1, distribution="even", bump_width=3, upper_only=True)
        )
        mesh = tmp_path / "baseline.su2"
        _tiny_su2_mesh(str(mesh))
        cfg.mesh_path = str(mesh)
        from airfoilmesh.su2_file import su2_mesh_to_vtu
        from su2plot.vtu import read_su2_vtu, write_unstructured

        flow = os.path.join(rd.workdir, "flow_pt0.vtu")
        su2_mesh_to_vtu(str(mesh), flow)
        mesh_vtu = read_su2_vtu(flow)
        write_unstructured(
            flow,
            mesh_vtu["points"],
            mesh_vtu["cells"],
            mesh_vtu["cell_types"],
            point_data={"Mach": np.ones(len(mesh_vtu["points"]))},
        )
        surface = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.1], [0.5, -0.1]])
        write_snapshot(
            rd,
            cfg,
            "calls/call_0001",
            call=1,
            status="pending",
            surface=surface,
            shape_dvs=np.zeros(1),
            fields="surface",
            want_volume=False,
        )
        root = tmp_path / "test" / "evaluations" / "calls" / "call_0001"
        assert not (root / "primal" / "volume.vtu").exists()
        assert (root / "primal" / "restart.dat").is_file()
        assert (root / "geometry" / "mesh.su2").is_file()
        assert (root / "geometry" / "mesh.vtu").is_file()
        from su2plot.vtu import read_su2_vtu

        from mdao_su2.solver.mesh import parse_su2_mesh

        points, _elements, markers = parse_su2_mesh(str(root / "geometry" / "mesh.su2"))
        flow_points = read_su2_vtu(os.path.join(rd.workdir, "flow_pt0.vtu"))["points"][:, :2]
        assert np.allclose([points[i] for i in points], flow_points)
        assert set(markers) == {"AIRFOIL", "FARFIELD"}
        extracted = read_su2_vtu(str(root / "geometry" / "mesh.vtu"))
        assert extracted["point_data"] == {}, "the flow field is stripped from the mesh snapshot"
        assert extracted["points"].shape[0] == 4
        assert len(extracted["cells"]) == 2
        summary = json.loads((root / "call_summary.json").read_text())
        assert summary["call"] == 1
        assert set(summary["stages"]) == {"primal", "geometry"}
        assert set(summary["geometry_constraints"]) == {"surface", "constraints", "design_variables"}


class TestFunctionalAdjointCapture:
    def test_functional_stage_attaches_to_current_evaluation(self, tmp_path):
        import types

        from mdao_su2.records.output.solve_hooks import component_point_id

        cfg = types.SimpleNamespace(points=[_Point("left", 0.7), _Point("right", 0.8)])
        component = types.SimpleNamespace(options={"primal_cfg": "/tmp/case_primal_right.cfg"})
        assert component_point_id(component, cfg) == "right"
        import types

        from mdao_su2.config.execution_settings import SnapshotsConfig, SU2OutputConfig
        from mdao_su2.config.extension_api import ExtensionRegistry
        from mdao_su2.records.output.run_directory import SUBDIRS, RunDir
        from mdao_su2.records.output.solve_hooks import install_solve_hooks

        rd = RunDir("test", str(tmp_path / "run"))
        for sub in SUBDIRS:
            os.makedirs(os.path.join(rd.root, sub), exist_ok=True)
        evaluation = tmp_path / "run" / "evaluations" / "calls" / "call_0000"
        evaluation.mkdir(parents=True)
        adjoint_cfg = tmp_path / "run" / "su2_workdir" / "adjoint.cfg"
        adjoint_cfg.write_text("MATH_PROBLEM= DISCRETE_ADJOINT\n")

        class Component:
            _ndim = 2
            comm = types.SimpleNamespace(rank=0)
            options = {"primal_cfg": str(tmp_path / "primal_pt0.cfg"), "adjoint_cfg": str(adjoint_cfg)}

            def compute(self, inputs, outputs):
                return None

            def _run_adjoint(self, objective, inputs):
                _tiny_vtu(os.path.join(rd.workdir, "surface_adjoint_pt0.vtu"))
                _tiny_vtu(os.path.join(rd.workdir, "adjoint_pt0.vtu"))
                open(os.path.join(rd.workdir, "history_adj_pt0.csv"), "w").write("Iter\n1\n")
                open(os.path.join(rd.workdir, "restart_adj_pt0_cd.dat"), "wb").write(b"R")
                return (np.ones(8), 0.25)

        component = Component()
        prob = types.SimpleNamespace(model=types.SimpleNamespace(system_iter=lambda **kwargs: [component]))
        cfg = types.SimpleNamespace(
            registry=ExtensionRegistry(),
            points=[_Point("pt0", 0.74)],
            output=types.SimpleNamespace(snapshots=SnapshotsConfig(keep_volume="none"), su2=SU2OutputConfig()),
        )
        done = []
        snapshotter = types.SimpleNamespace(
            rundir=rd,
            current="calls/call_0000",
            snapshots=cfg.output.snapshots,
            call_failed=lambda message: None,
            adjoint_done=lambda *a: done.append(a),
        )
        restore = install_solve_hooks(prob, cfg, rd, snapshotter)
        try:
            component._run_adjoint("DRAG", {"x_aero": np.zeros(8)})
        finally:
            restore()
        stage = evaluation / "adjoint_C_D"
        assert {
            "config.cfg",
            "history.csv",
            "surface.vtu",
            "surface.csv",
            "sensitivity.vtu",
            "sensitivity.csv",
            "restart.dat",
        } == {path.name for path in stage.iterdir()}
        assert done and done[0][:3] == ("DRAG", "pt0", 0.25)
        assert "OBJECTIVE_FUNCTION= DRAG" in (stage / "config.cfg").read_text()


def test_run_reader_resolves_calls_stages_mesh_and_final(tmp_path):
    run = tmp_path / "run"
    primal = run / "evaluations" / "calls" / "call_0001" / "primal_point_a"
    primal.mkdir(parents=True)
    _tiny_vtu(str(primal / "surface.vtu"))
    (primal / "history.csv").write_text("Iter\n1\n")
    (primal.parent / "call_summary.json").write_text('{"call": 1}')
    (run / "evaluations" / "iterations" / "iter_001").mkdir(parents=True)
    from mdao_su2.records.output.run_directory import Run

    r = Run(str(run))
    assert r.evaluations() == ["call_0001"]
    assert r.iterations() == ["iter_001"]
    assert "primal_point_a" in r.surface_path("call_0001", "point_a")
    assert "primal_point_a" in r.history_path("call_0001", "point_a")
    assert r.summary("call_0001")["call"] == 1
    adjoint = run / "evaluations" / "baseline" / "adjoint_C_D_pt0"
    adjoint.mkdir(parents=True)
    (adjoint / "history.csv").write_text("Iter\n1\n")
    (adjoint / "sensitivity.csv").write_text("Sensitivity\n1\n")
    from mdao_su2.records.output.run_directory import Run

    path = Run(str(run)).history_path("baseline", "pt0", stage="adjoint", objective="drag")
    assert "adjoint_C_D_pt0" in path
    assert "adjoint_C_D_pt0" in Run(str(run)).gradient_path("baseline", "pt0", objective="DRAG")
    geometry = run / "evaluations" / "baseline" / "geometry"
    geometry.mkdir(parents=True)
    _tiny_vtu(str(geometry / "hicks_henne_bumps.vtu"))
    _tiny_vtu(str(geometry / "mesh.vtu"))
    from mdao_su2.records.output.run_directory import Run

    assert Run(str(run)).mesh_vtu_path("baseline").endswith("/mesh.vtu")
    for name, value in (("iterations/iter_000", 0), ("final", 1)):
        directory = run / "evaluations" / name
        directory.mkdir(parents=True)
        (directory / "call_summary.json").write_text(json.dumps({"value": value}))
    from mdao_su2.records.output.run_directory import Run

    r = Run(str(run))
    assert r.summary()["value"] == 1
    assert r.summary("latest")["value"] == 1
    assert r.summary("iter_000")["value"] == 0
