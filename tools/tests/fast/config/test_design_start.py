"""``[dv] start`` contracts: a recorded design is read unscaled, only from the
same parameterization, inside every bound, with alpha mapped by point id."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from support import (
    ADODG1_HH,
    E387_CASE,
    RAE_MP4,
    RAE_SP,
    REPO,
    WING3D_CASE,
    assert_config_rejected,
    case_config,
    output_overrides,
    run_rows,
)

from mdao_su2.config.design_start import check_shape_start, read_start, start_lines
from mdao_su2.config.toml_processor import load_config
from mdao_su2.records.output.run_directory import make_run_dir

SP = RAE_SP
MP4 = RAE_MP4
HH = ADODG1_HH
CST = case_config(E387_CASE, "run_e387_jst_sa_bcm")
TWIST = case_config(WING3D_CASE, "opt_ffd_twist_n3")


def _root(tmp_path):
    return output_overrides(tmp_path)


def _source(tmp_path, config, design=None, points=None, run_id="src", **overrides):
    """A source run: its run.toml and, with ``design``, a results_run_driver.json."""
    cfg = load_config(config, {**_root(tmp_path), "output.run_id": run_id, **overrides})
    rd = make_run_dir(cfg)
    if design is not None:
        if points is None:
            points = [{"id": p.id, "alpha": p.aoa_init} for p in cfg.points]
        with open(os.path.join(rd.root, "results_run_driver.json"), "w") as stream:
            json.dump({"points": points, "optimizer": {"final_design": design}}, stream)
    return rd


def _start(tmp_path, config, start="src", **overrides):
    return read_start(load_config(config, {**_root(tmp_path), "dv.start": start, **overrides}))


def _rejected(tmp_path, config, match, start="src", **overrides):
    assert_config_rejected(config, {**_root(tmp_path), "dv.start": start, **overrides}, match)


def _read_source(tmp_path, source_kind):
    is_run = source_kind == "run"
    value, alpha = (0.01, 3.1) if is_run else (-0.02, 2.9)
    rd = _source(tmp_path, SP, {"shape": [value] * 18, "alpha_0": [alpha]}, points=[{"id": "sp0", "alpha": alpha}])
    start_path = "src"
    if not is_run:
        folder = Path(rd.root) / "evaluations/calls/call_0002"
        (folder / "geometry").mkdir(parents=True)
        np.save(folder / "geometry/design_variables.npy", np.full(18, value))
        (folder / "call_summary.json").write_text(
            json.dumps({"status": "accepted", "points": [{"id": "sp0", "alpha": alpha}]})
        )
        start_path += "/evaluations/calls/call_0002"
    start = _start(tmp_path, SP, start=start_path)
    assert start.values["shape"].tolist() == [value] * 18
    assert start.alphas == {"sp0": ("sp0", alpha)}
    if is_run:
        assert start.files == (os.path.join(rd.root, "results_run_driver.json"),)


def test_start_reads_unscaled_design_and_alpha(tmp_path):
    run_rows([("run", {"source_kind": "run"}), ("evaluation", {"source_kind": "evaluation"})], _read_source, tmp_path)


#: name -> (source_kind, start, match)
INVALID_SOURCES = [
    ("failed-evaluation", ("failed", "src/evaluations/calls/call_0003", "evaluation failed")),
    ("missing-result", ("no_result", "src", "no results_run_driver.json")),
    ("absolute-escape", ("run", "/tmp", "under the output root")),
    ("relative-escape", ("run", "src/../../x", "under the output root")),
    ("non-evaluation", ("folder", "src/final", "neither a run id nor an evaluation folder")),
]


def _reject_source(tmp_path, source_kind, start, match):
    _source(tmp_path, SP, None if source_kind == "no_result" else {"shape": [0.0] * 18})
    if source_kind in {"failed", "folder"}:
        folder = Path(tmp_path / "output" / start)
        folder.mkdir(parents=True)
        if source_kind == "failed":
            (folder / "call_summary.json").write_text(
                json.dumps({"status": "failed", "failure": "primal diverged", "points": []})
            )
    _rejected(tmp_path, SP, match, start=start)


def test_invalid_start_source_fails_before_build(tmp_path):
    rows = [(name, dict(source_kind=k, start=s, match=m)) for name, (k, s, m) in INVALID_SOURCES]
    run_rows(rows, _reject_source, tmp_path)


#: name -> (config, design, source overrides, target overrides, match); ``match=None`` accepts the start.
BASIS_CASES = [
    (
        "same-size-different-ffd",
        (
            SP,
            {"shape": [0.0] * 58},
            {"geometry.ffd": "ffd30cos"},
            {"geometry.ffd": "ffd30"},
            "FFD lattice definition differs",
        ),
    ),
    (
        "hh-count",
        (
            HH,
            {"shape": [0.0] * 30, "alpha_0": [0.0]},
            {"dv.shape.n_dv": 30},
            {"dv.shape.n_dv": 40},
            r"\[dv.shape\] \['n_dv'\]",
        ),
    ),
    ("cst-order", (CST, {"shape": [0.0] * 16}, {"geometry.n_cst": 6}, {}, r"\[geometry\] \['n_cst'\]")),
    ("matching-cst", (CST, {"shape": [0.001] * 16}, {}, {}, None)),
    ("bound-is-not-basis", (SP, {"shape": [0.01] * 18}, {"dv.shape.bound": 0.1}, {}, None)),
    ("twist-count", (TWIST, {"twist": [0.5, 0.5]}, {}, {}, "twist has 2 values; this configuration has 3")),
]


def _check_basis(tmp_path, config, design, source_overrides, target_overrides, match):
    _source(tmp_path, config, design, **source_overrides)
    if match:
        _rejected(tmp_path, config, match, **target_overrides)
    else:
        assert _start(tmp_path, config, **target_overrides).values["shape"].tolist() == design["shape"]


def test_start_requires_same_basis_and_unscaled_values(tmp_path):
    keys = ("config", "design", "source_overrides", "target_overrides", "match")
    run_rows([(name, dict(zip(keys, values, strict=True))) for name, values in BASIS_CASES], _check_basis, tmp_path)


#: name -> (config, design, points, match)
PHYSICAL_VIOLATIONS = [
    ("missing-shape", (SP, {"alpha_0": [2.7]}, None, r"missing \['shape'\]")),
    ("extra-twist", (SP, {"shape": [0.0] * 18, "twist": [1.0]}, None, r"unknown \['twist'\]")),
    ("nonfinite", (SP, {"shape": [float("nan")] + [0.0] * 17}, None, "non-finite")),
    ("shape-bound", (SP, {"shape": [0.06] + [0.0] * 17}, None, r"shape DVs \[0\] lie outside")),
    ("twist-bound", (TWIST, {"twist": [50.0] * 3}, None, "twist DVs .* lie outside")),
    ("alpha-bound", (SP, {"shape": [0.0] * 18}, [{"id": "sp0", "alpha": 7.5}], "alpha of point 'sp0' is 7.5 deg")),
]


def _check_physical(tmp_path, config, design, points, match, task):
    _source(tmp_path, config, design, points=points)
    _rejected(tmp_path, config, match, **{"execution.task": task})


def test_start_checks_all_physical_dv_bounds(tmp_path):
    rows = [
        (f"{name}-{task}", dict(config=c, design=d, points=p, match=m, task=task))
        for name, (c, d, p, m) in PHYSICAL_VIOLATIONS
        for task in ("run_model", "compute_totals", "run_driver")
    ]
    run_rows(rows, _check_physical, tmp_path)


def test_start_basis_bounds_and_source_provenance(tmp_path):
    scenario_root = tmp_path

    # built geometry checks each shape bound
    tmp_path = scenario_root / "test_built_geometry_checks_each_shape_bound"
    tmp_path.mkdir()
    cfg = load_config(SP, _root(tmp_path))
    inside, outside = (np.full(18, 0.05), np.r_[np.zeros(17), -0.051])
    assert check_shape_start(cfg, inside, counts=(18,)) == []
    assert check_shape_start(cfg, outside, counts=(18,)) == ["shape DVs [17] lie outside their bounds"]

    # resolved config records the source its hash and the mapping
    tmp_path = scenario_root / "test_resolved_config_records_the_source_its_hash_and_the_mapping"
    tmp_path.mkdir()
    src = _source(tmp_path, SP, {"shape": [0.01] * 18}, points=[{"id": "sp0", "alpha": 3.0}])
    rd = make_run_dir(load_config(SP, {**_root(tmp_path), "dv.start": "src", "output.run_id": "dst"}))
    record = json.load(open(os.path.join(rd.root, "resolved_config.json")))["design_start"]
    results = os.path.join(src.root, "results_run_driver.json")
    assert record["source"] == "src"
    assert record["files"] == [
        {"path": os.path.relpath(results, REPO), "sha256": hashlib.sha256(open(results, "rb").read()).hexdigest()}
    ]
    assert record["values"]["shape"] == [0.01] * 18
    assert record["alpha"] == {"sp0": {"from": "sp0", "deg": 3.0}}


def _check_alpha_mapping(tmp_path, fixed):
    config = TWIST if fixed else MP4
    design = {"twist": [0.5] * 3} if fixed else {"shape": [0.0] * 18}
    points = (
        [{"id": "adodg3_le_exact", "alpha": 1.0}]
        if fixed
        else [{"id": "pt2", "alpha": 2.0}, {"id": "pt0", "alpha": 3.3}, {"id": "other", "alpha": 1.0}]
    )
    _source(tmp_path, config, design, points=points)
    start = _start(tmp_path, config)
    if fixed:
        assert start.alphas == {} and start.fixed == ("adodg3_le_exact",)
    else:
        assert start.alphas == {"pt0": ("pt0", 3.3), "pt2": ("pt2", 2.0)}
        assert start.kept == ("pt1", "pt3")
        lines = "\n".join(start_lines(start))
        assert "pt0 3.3000 deg" in lines and "kept at aoa_init: pt1, pt3" in lines


def test_start_alpha_mapping_respects_point_ids_and_fixed_points(tmp_path):
    run_rows([("map-by-point-id", {"fixed": False}), ("fixed-alpha", {"fixed": True})], _check_alpha_mapping, tmp_path)
