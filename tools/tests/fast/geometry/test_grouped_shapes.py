"""Explicit grouped FFD motion, pyGeo reverse products, and pin protection."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from pygeo import DVGeometry
from support import ADODG2_SP

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.dv_settings import ShapeDVConfig, build_design_variable_table
from mdao_su2.config.toml_processor import load_config
from mdao_su2.geometry.ffd import FFDGeoComp, shape_functions
from mdao_su2.records.plotting.geometry_figures import deformed_lattice, dv_entries
from mdao_su2.workflows.model.problem import _shape_dv_options


def _group(points, bound=0.01, scaler=50.0):
    return {
        "points": [{"index": list(index), "vector": list(vector)} for index, vector in points],
        "bound": bound,
        "scaler": scaler,
    }


def _shape():
    return ShapeDVConfig.from_dict(
        {
            "enabled": True,
            "pattern": "grouped_shape",
            "groups": [
                _group(
                    [((1, 1, 1), (0, 1, 0)), ((1, 0, 0), (0, 1, 0)), ((1, 0, 1), (0, 1, 0)), ((1, 1, 0), (0, 1, 0))]
                ),
                _group([((1, 0, 0), (0, 2, 0))], bound=0.02, scaler=25.0),
            ],
        }
    )


def test_group_order_overlap_and_inventory():
    shape = _shape()
    cfg = load_config(ADODG2_SP)
    cfg = replace(cfg, dv=replace(cfg.dv, shape=shape))
    shapes = shape_functions(shape, cfg.ffd_shape)
    assert len(shapes) == 2
    assert list(shapes[0]) == sorted(shapes[0])
    index = np.ravel_multi_index((1, 0, 0), cfg.ffd_shape)
    assert np.array_equal(shapes[0][index], (0, 1, 0))
    assert np.array_equal(shapes[1][index], (0, 2, 0))
    lattice = np.zeros((*cfg.ffd_shape, 3))
    moved = deformed_lattice(lattice, np.array([0.01, -0.02]), shape)
    assert np.array_equal(moved[1, 0, 0], (0, -0.03, 0))
    assert np.array_equal(moved[1, 1, 1], (0, 0.01, 0))
    assert np.count_nonzero(moved[..., 1]) == 4
    rows = [row for row in build_design_variable_table(cfg) if row["name"] == "shape"]
    assert [(row["lower"], row["upper"], row["scaler"]) for row in rows] == [(-0.01, 0.01, 50), (-0.02, 0.02, 25)]
    assert [row["label"] for row in rows] == ["group[0]", "group[1]"]
    lower, upper, scaler = _shape_dv_options(cfg, 2, (2,))
    assert np.array_equal(lower, (-0.01, -0.02))
    assert np.array_equal(upper, (0.01, 0.02))
    assert np.array_equal(scaler, (50, 25))
    assert [entry["label"] for entry in dv_entries(cfg, lattice) if entry["name"] == "shape"] == [
        "group[0]",
        "group[1]",
    ]


def test_group_validation_and_freezes():
    for groups, match in (
        ([], "at least one group"),
        ([_group([])], "nonempty"),
        ([_group([((1, 0, 0), (0, 0, 0))])], "nonzero"),
        ([_group([((1, 0, 0), (0, float("inf"), 0))])], "finite"),
        ([_group([((1, 0, 0), (0, 1, 0)), ((1, 0, 0), (0, 2, 0))])], "repeats"),
        ([_group([((1, 0, 0), (0, 1, 0))], bound=0)], "positive"),
    ):
        with pytest.raises(ConfigError, match=match):
            ShapeDVConfig.from_dict({"enabled": True, "pattern": "grouped_shape", "groups": groups})
    with pytest.raises(ConfigError, match="requires pattern"):
        ShapeDVConfig.from_dict({"pattern": "ffd3d", "groups": [_group([((1, 0, 0), (0, 1, 0))])]})
    shape = _shape()
    with pytest.raises(ValueError, match="outside"):
        shape_functions(
            replace(
                shape,
                groups=(replace(shape.groups[1], points=(replace(shape.groups[1].points[0], index=(10, 0, 0)),)),),
            ),
            (10, 2, 2),
        )
    with pytest.raises(ValueError, match="frozen"):
        shape_functions(replace(shape, freeze_points=((1, 0, 0),)), (10, 2, 2))
    with pytest.raises(ValueError, match="frozen"):
        shape_functions(replace(shape, freeze_i=(1,)), (10, 2, 2))


def test_pygeo_motion_reverse_overlap_and_pin():
    cfg = load_config(ADODG2_SP)
    dvgeo = DVGeometry(cfg.ffd_file())
    li = dvgeo.getLocalIndex(0)
    coef = np.asarray(dvgeo.FFD.coef)
    probe = np.mean([coef[li[1, j, k]] for j in range(2) for k in range(2)], axis=0)
    dvgeo.addPointSet(np.vstack((probe, probe)), "probe")
    dvgeo.addShapeFunctionDV("shape", shape_functions(_shape(), li.shape, li))
    baseline = dvgeo.update("probe").copy()
    FFDGeoComp.nom_pin_points(SimpleNamespace(nom_getDVGeo=lambda: dvgeo), "probe", np.array([0]), 1, baseline)
    values = np.array([0.001, 0.002])
    dvgeo.setDesignVars({"shape": values})
    moved = dvgeo.update("probe")
    assert moved[0, 1] == baseline[0, 1]
    assert moved[1, 1] > baseline[1, 1]
    seed = np.zeros((1, 2, 3))
    seed[0, :, 1] = 1
    reverse = dvgeo.totalSensitivity(seed, "probe")["shape"][0]
    assert np.all(reverse > 0)
    epsilon = 1e-6
    for index in range(2):
        plus = values.copy()
        plus[index] += epsilon
        dvgeo.setDesignVars({"shape": plus})
        finite_difference = (dvgeo.update("probe")[:, 1].sum() - moved[:, 1].sum()) / epsilon
        assert reverse[index] == pytest.approx(finite_difference, rel=2e-5, abs=1e-8)
    only_pinned = np.zeros((1, 2, 3))
    only_pinned[0, 0, 1] = 1
    assert np.array_equal(dvgeo.totalSensitivity(only_pinned, "probe")["shape"], np.zeros((1, 2)))
