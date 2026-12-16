"""Behavior contracts for run output. These tests avoid directory-tree goldens."""

import hashlib
import json
import os
import struct
from datetime import datetime, timezone

import pytest
from support import RAE_MP4, RAE_SP, REPO, assert_config_rejected, load_manifest, output_overrides, run_rows

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.design_start import seed_lines, seed_solutions
from mdao_su2.config.toml_processor import load_config
from mdao_su2.records.output.run_directory import finish, make_run_dir, resolve_run_id

SP = RAE_SP
MP4 = RAE_MP4
N_MESH = load_manifest().mesh_fingerprint["n_nodes"]


def cfg_in(tmp_path, **overrides):
    return load_config(SP, {**output_overrides(tmp_path), **overrides})


def _restart(path, n_points=N_MESH):
    """An SU2 binary restart header: magic, field count, point count."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as stream:
        stream.write(struct.pack("<3i", 535532, 7, n_points) + b"fields")


def _seeded(tmp_path, seeds, config=SP, **overrides):
    """Load ``config`` with ``seeds``, copy them into a new run, return (run, plan)."""
    cfg = load_config(
        config, {"output.root": str(tmp_path / "output"), "output.run_id": "run", "restart.seed": seeds, **overrides}
    )
    rd = make_run_dir(cfg)
    return rd, seed_solutions(cfg, rd)


def _rejected(tmp_path, seeds, match, config=SP, **overrides):
    assert_config_rejected(config, {**output_overrides(tmp_path), "restart.seed": seeds, **overrides}, match)


def test_run_id_uses_minute_resolution_or_explicit_name():
    stamp = datetime(2026, 7, 30, 14, 12, tzinfo=timezone.utc)
    assert resolve_run_id(load_config(SP), stamp) == "20260730T1412_sp_ffd10_slsqp"
    assert resolve_run_id(load_config(SP, {"output.run_id": "chosen"})) == "chosen"


def _check_run_creation(tmp_path, task):
    import tomllib

    import numpy as np

    from mdao_su2.config.toml_processor import resolve_dict
    from mdao_su2.geometry.ffd_lattice import read_plot3d

    overrides = {
        "output.root": str(tmp_path / "output"),
        "output.run_id": "run",
        "optimizer.SLSQP.MAXIT": 3,
        "geometry.ffd": "ffd20",
        "execution.task": task,
    }
    cfg = load_config(SP, overrides)
    rd = make_run_dir(cfg, argv=["run/task.py", "--config", "x.toml"])
    assert rd.root == str(tmp_path / "output/run")
    assert os.path.isdir(rd.workdir)
    assert os.path.isdir(rd.opt) == (task == "run_driver")
    assert os.path.isdir(rd.evaluations) == (task == "run_driver")
    assert rd.logs == os.path.join(rd.root, "logs") and os.path.isdir(rd.logs)
    assert os.listdir(rd.ffd) == ["ffd20.xyz"]
    assert np.array_equal(read_plot3d(os.path.join(rd.ffd, "ffd20.xyz")), cfg.ffd_lattice)
    for retired in ("resolved_points.json", "formulation.json", "snapshots", "work", "log"):
        assert not os.path.exists(os.path.join(rd.root, retired)), retired
    resolved = json.load(open(os.path.join(rd.root, "resolved_config.json")))
    assert resolved["points"][0]["id"] == cfg.points[0].id
    assert resolved["points"][0]["index"] == 0
    assert resolved["points"][0]["source"]["freestream"]["temperature"] == "case.freestream"
    expected = json.loads(json.dumps(cfg.objective_formulation))
    expected.pop("points")
    assert resolved["formulation"] == expected
    text = open(rd.run_toml).read()
    assert "# provenance: git_sha=" in text
    assert "# provenance: argv=['run/task.py', '--config', 'x.toml']" in text
    assert "[case]" in text
    assert tomllib.loads(text) == resolve_dict(SP, overrides)


def test_run_creation_records_config_and_owns_runtime_outputs(tmp_path):
    run_rows(
        [("run_model", {"task": "run_model"}), ("run_driver", {"task": "run_driver"})], _check_run_creation, tmp_path
    )


def _check_existing_policy(tmp_path, policy, kept):
    first = make_run_dir(cfg_in(tmp_path, **{"output.run_id": "run"}))
    field = os.path.join(first.workdir, "restart_flow_sp0.dat")
    open(field, "w").close()
    again = make_run_dir(cfg_in(tmp_path, **{"output.run_id": "run", "output.on_exists": policy}))
    assert os.path.isfile(os.path.join(again.workdir, os.path.basename(field))) == kept


def test_existing_run_policy_controls_solver_fields(tmp_path):
    run_rows(
        [("resume", {"policy": "resume", "kept": True}), ("overwrite", {"policy": "overwrite", "kept": False})],
        _check_existing_policy,
        tmp_path,
    )


def _check_finish(tmp_path, status, message, expected):
    cfg = cfg_in(tmp_path, **{"output.run_id": "run"})
    assert cfg.output.solver_stdout == "log"
    rd = make_run_dir(cfg)
    for name in ("solver.log", "solver_last.out", "progress.log"):
        open(os.path.join(rd.logs, name), "w").close()
    finish(rd, status, message)
    assert open(os.path.join(rd.root, "STATUS")).read().strip() == expected
    for name in ("solver.log.gz", "solver_last.out", "progress.log"):
        assert os.path.isfile(os.path.join(rd.logs, name))
    assert os.path.isdir(rd.workdir)
    text = open(rd.run_toml).read()
    assert "# provenance: status=" in text and "# provenance: wall_seconds=" in text


def test_finish_records_status_and_keeps_solver_evidence(tmp_path):
    rows = [
        ("done", {"status": "DONE", "message": None, "expected": "DONE"}),
        ("failed", {"status": "FAILED", "message": "AnalysisError", "expected": "FAILED:AnalysisError"}),
    ]
    run_rows(rows, _check_finish, tmp_path)


#: name -> (source, kind, restart files under the source, copied destinations)
SEED_SOURCES = [
    ("final-flow", ("src", "flow", ["final/sp0/restart.dat"], ["solution_flow_sp0.dat"])),
    ("final-adjoint", ("src", "adjoint", ["final/sp0/adjoint_drag_restart.dat"], ["restart_adj_sp0_cd.dat"])),
    (
        "failed-workdir",
        (
            "failed/su2_workdir",
            "both",
            ["restart_flow_sp0.dat", "restart_adj_sp0_cl.dat"],
            ["restart_adj_sp0_cl.dat", "solution_flow_sp0.dat"],
        ),
    ),
]


def _check_seed_resolution(tmp_path, source, kind, files, destinations):
    base = tmp_path / "output" / source
    for name in files:
        _restart(str(base / name))
    if kind == "adjoint":
        (base / "final/sp0/adjoint_drag.cfg").write_text("OBJECTIVE_FUNCTION= DRAG\n")
    kinds = ["flow", "adjoint"] if kind == "both" else [kind]
    rd, plan = _seeded(tmp_path, [{"kind": k, "from": source} for k in kinds])
    assert sorted(f for f in os.listdir(rd.workdir) if f.endswith(".dat")) == destinations
    if kind == "flow":
        assert seed_lines(plan) == ["[seed] flow from src: sp0"]
        path = str(base / files[0])
        seeds = json.load(open(os.path.join(rd.root, "resolved_config.json")))["seeds"]
        assert seeds == [
            {
                "kind": "flow",
                "from": "src",
                "point": "sp0",
                "source_point": "sp0",
                "path": os.path.relpath(path, REPO),
                "name": "solution_flow_sp0.dat",
                "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            }
        ]


def _check_seed_neighbour(tmp_path):
    _restart(str(tmp_path / "output/src/final/pt0/restart.dat"))
    rd, plan = _seeded(tmp_path, [{"kind": "flow", "from": "src", "points": {"pt0": "pt0", "pt1": "pt0"}}], config=MP4)
    assert {e["name"] for e in plan} == {"solution_flow_pt0.dat", "solution_flow_pt1.dat"}
    assert os.path.isfile(os.path.join(rd.workdir, "solution_flow_pt1.dat"))
    assert seed_lines(plan) == ["[seed] flow from src: pt0, pt1 <- pt0"]


def test_seed_resolves_files_and_records_source_hash(tmp_path):
    keys = ("source", "kind", "files", "destinations")
    rows = [(name, dict(zip(keys, row, strict=True))) for name, row in SEED_SOURCES]
    run_rows(
        [*rows, ("mapped-neighbour", {})],
        lambda tmp_path, **row: _check_seed_resolution(tmp_path, **row) if row else _check_seed_neighbour(tmp_path),
        tmp_path,
    )


#: name -> (seed entry, config, restart point count, overrides, expected error fragment)
INVALID_SEEDS = [
    ("missing-flow", ({"kind": "flow", "from": "src"}, MP4, N_MESH, {}, "no flow restart for point 'pt1'")),
    ("missing-adjoint", ({"kind": "adjoint", "from": "src"}, MP4, N_MESH, {}, "no adjoint restart for point 'pt0'")),
    ("mesh-size", ({"kind": "flow", "from": "src"}, SP, 5000, {}, "has 5000 points; the mesh")),
    (
        "cold-primal",
        (
            {"kind": "flow", "from": "src"},
            SP,
            N_MESH,
            {"restart.warm_start.primal": False},
            "warm_start.primal = false",
        ),
    ),
    (
        "cold-adjoint",
        (
            {"kind": "adjoint", "from": "src"},
            SP,
            N_MESH,
            {"restart.warm_start.adjoint": False},
            "warm_start.adjoint = false",
        ),
    ),
    ("absolute-escape", ({"kind": "flow", "from": "/tmp"}, SP, N_MESH, {}, "under the output root")),
    ("relative-escape", ({"kind": "flow", "from": "../x"}, SP, N_MESH, {}, "under the output root")),
    ("missing-directory", ({"kind": "flow", "from": "missing"}, SP, N_MESH, {}, "is not a directory")),
    ("missing-final", ({"kind": "flow", "from": "nofinal"}, SP, N_MESH, {}, "has no final/")),
    (
        "unknown-point",
        ({"kind": "flow", "from": "src", "points": {"zz": "sp0"}}, SP, N_MESH, {}, "point 'zz' is not a point"),
    ),
    ("unknown-kind", ({"kind": "mesh", "from": "src"}, SP, N_MESH, {}, "kind must be one of")),
    ("unknown-field", ({"kind": "flow", "from": "src", "to": "x"}, SP, N_MESH, {}, "unknown key")),
]


def _check_invalid_seed(tmp_path, seed, config, n_points, overrides, match):
    for point in ("sp0", "pt0"):
        _restart(str(tmp_path / "output" / "src" / "final" / point / "restart.dat"), n_points)
    (tmp_path / "output/nofinal").mkdir()
    _rejected(tmp_path, [seed], match, config=config, **overrides)


def test_invalid_seed_fails_at_load(tmp_path):
    keys = ("seed", "config", "n_points", "overrides", "match")
    run_rows([(name, dict(zip(keys, row, strict=True))) for name, row in INVALID_SEEDS], _check_invalid_seed, tmp_path)


def test_seed_cli_and_retired_config_key(task_cli):
    with pytest.raises(ConfigError, match=r"\[output\] seed_from was renamed: use \[restart\] seed"):
        load_config(SP, {"output.seed_from": "src"})
    args = task_cli.build_parser().parse_args(["--config", SP, "--seed-from", "src"])
    assert task_cli.collect_overrides(args)["restart.seed"] == [
        {"kind": "flow", "from": "src"},
        {"kind": "adjoint", "from": "src"},
    ]
