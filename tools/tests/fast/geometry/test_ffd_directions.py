"""``[dv.shape]`` multi-direction schema."""

import os

import numpy as np
import pytest
from support import (
    RAE_SP,
    REPO,
    WING3D_SP,
    ShapeRecorder,
    SurfaceBuilder,
    all_configs,
    lattice_indices,
    write_case_delta,
)

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.dv_settings import ShapeDVConfig
from mdao_su2.config.toml_processor import load_config
from mdao_su2.geometry.ffd import _ffd3d_shapes, add_ffd_shape_dvs, frozen_lattice_points

CONFIGS = os.path.join(REPO, "cases")
ALL_CONFIGS = all_configs(CONFIGS, include_deferred=False)


def write(tmp_path, body, name="run.toml"):
    return write_case_delta(tmp_path, 'name = "t"\n[[points]]\nid = "pt0"\nmach = 0.74\n' + body, name)


def shape(tmp_path, body):
    return load_config(write(tmp_path, "[dv.shape]\n" + body), check_files=False).dv.shape


def shape3d(tmp_path, body):
    return load_config(
        write(tmp_path, '[dv.shape]\npattern = "ffd3d"\nlink_k = false\n' + body), check_files=False
    ).dv.shape


def test_direction_bounds_and_scalers_resolve_in_order(tmp_path):
    """Direction bounds and scalers resolve in order."""
    s = shape(tmp_path, 'direction = "z"\n')
    assert s.resolved_directions == ((0, 0, 1),)
    s = shape3d(tmp_path, 'directions = ["y", "x"]\n')
    assert s.resolved_directions == ((0, 1, 0), (1, 0, 0))
    s = shape3d(tmp_path, "directions = [[0, 3, 0], [4, 0, 0]]\n")
    assert s.resolved_directions == ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    s = shape3d(tmp_path, 'directions = ["y", "x"]\nbound = 0.05\n')
    assert s.resolved_bounds == (0.05, 0.05)
    s2 = shape3d(tmp_path, 'directions = ["y", "x"]\nbounds = [0.05, 0.005]\n')
    assert s2.resolved_bounds == (0.05, 0.005)
    s = shape3d(tmp_path, 'directions = ["y", "x"]\nbounds = [0.05, 0.005]\n')
    assert s.resolved_scalers == (20.0, 200.0)
    s = shape3d(tmp_path, 'directions = ["y", "x"]\nscaler = 5.0\n')
    assert s.resolved_scalers == (5.0, 5.0)
    for p in _REPRESENTATIVE_SINGLE:
        cfg = load_config(p, check_files=False)
        s = cfg.dv.shape
        assert len(s.resolved_directions) == 1, f"{os.path.relpath(p, REPO)} unexpectedly has multiple directions"
        assert s.resolved_bounds == (s.bound,)
        assert s.resolved_scalers == (s.resolved_scaler,)


def test_invalid_direction_configuration_is_rejected(tmp_path):
    """Invalid direction configuration is rejected."""
    for body in ('directions = ["y", "y"]\n', 'directions = ["y", [0, -1, 0]]\n'):
        with pytest.raises(ConfigError, match="parallel"):
            shape3d(tmp_path, body)
    with pytest.raises(ConfigError, match="bounds has 3 entries"):
        shape3d(tmp_path, 'directions = ["y", "x"]\nbounds = [0.05, 0.005, 0.001]\n')
    with pytest.raises(ConfigError, match='pattern="ffd3d"'):
        shape(tmp_path, 'directions = ["y", "x"]\n')
    with pytest.raises(ConfigError, match="pattern=.*unsupported2d"):
        shape(tmp_path, 'pattern = "unsupported2d"\n')


def _onera_lattice():
    """11x9x2 synthetic lattice (ONERA M6 dimensions)."""
    return lattice_indices(11, 9, 2)


def _naca_lattice():
    """11x11x2 synthetic lattice (NACA 0012 dimensions)."""
    return lattice_indices(11, 11, 2)


def test_shape_map_preserves_order_freezes_linking_and_counts(tmp_path):
    """Shape map preserves order freezes linking and counts."""
    "R2 gate: a single-direction call must produce the same 198-entry list."
    li = _onera_lattice()
    shapes = _ffd3d_shapes(li, [(0, 0, 1)], False, ((), (), ()))
    assert len(shapes) == 198
    diry = np.array([0.0, 0.0, 1.0])
    expected = []
    for i in range(11):
        for j in range(9):
            for k in range(2):
                expected.append({li[i, j, k]: diry})
    assert len(shapes) == len(expected)
    for got, want in zip(shapes, expected):
        assert got.keys() == want.keys()
        for key in want:
            np.testing.assert_array_equal(got[key], want[key])
    "D5: the first 198 entries equal the single-direction list (prefix)."
    li = _onera_lattice()
    single = _ffd3d_shapes(li, [(0, 0, 1)], False, ((), (), ()))
    double = _ffd3d_shapes(li, [(0, 0, 1), (1, 0, 0)], False, ((), (), ()))
    assert len(double) == 396
    for got, want in zip(double[:198], single):
        assert got.keys() == want.keys()
        for key in want:
            np.testing.assert_array_equal(got[key], want[key])
    "A frozen plane removes its points from both direction blocks."
    li = _onera_lattice()
    freeze = ([0, -1], [], [])
    single = _ffd3d_shapes(li, [(0, 0, 1)], False, freeze)
    double = _ffd3d_shapes(li, [(0, 0, 1), (1, 0, 0)], False, freeze)
    expected_per_dir = 9 * 9 * 2
    assert len(single) == expected_per_dir
    assert len(double) == expected_per_dir * 2
    "A point free in x but frozen in y is NOT reported frozen."
    s = shape3d(tmp_path, 'directions = ["y", "x"]\nfreeze_i = [0, -1]\n')
    lattice_shape = (11, 9, 2)
    frozen = frozen_lattice_points(s, lattice_shape)
    for j in range(9):
        for k in range(2):
            assert (0, j, k) in frozen
            assert (10, j, k) in frozen
    for i in range(1, 10):
        for j in range(9):
            for k in range(2):
                assert (i, j, k) not in frozen
    "With link_k=True, each direction's DV moves both k-planes. 2 directions x 121 =\n    242 dicts of 2 entries each. 242 is SU2's own DEFINITION_DV count for the NACA 0012\n    FFD box with movements in both y and x."
    li = _naca_lattice()
    shapes = _ffd3d_shapes(li, [(0, 1, 0), (1, 0, 0)], True, ((), (), ()))
    assert len(shapes) == 242
    for d in shapes:
        assert len(d) == 2, f"expected 2 entries per linked-k DV, got {len(d)}"
    "No two returned dicts are equal."
    li = _onera_lattice()
    shapes = _ffd3d_shapes(li, [(0, 0, 1), (1, 0, 0)], False, ((), (), ()))
    seen = []
    for s in shapes:
        frozen_s = frozenset(((k, tuple(v)) for k, v in s.items()))
        assert frozen_s not in seen, f"duplicate shape: {s}"
        seen.append(frozen_s)
    "Single-direction ffd3d returns ``(n, (n,))``; two directions return per-direction counts that sum to the total."
    rows = (
        (_onera_lattice(), {"direction": "z", "link_k": False, "bound": 0.001}, 198, (198,)),
        (_naca_lattice(), {"directions": ["y", "x"], "link_k": True, "bound": 0.02}, 242, (121, 121)),
    )
    for li, body, total, per_direction in rows:
        geo = ShapeRecorder(li)
        cfg = ShapeDVConfig.from_dict({"pattern": "ffd3d", **body})
        n, counts = add_ffd_shape_dvs(geo, SurfaceBuilder(), shape_cfg=cfg)
        assert n == total, body
        assert counts == per_direction, body
        assert sum(counts) == n, body
    "Non-ffd3d patterns return ``(n, (n,))``."
    li = lattice_indices(10, 2, 2)
    geo = ShapeRecorder(li)
    n, counts = add_ffd_shape_dvs(geo, SurfaceBuilder(), shape_cfg=ShapeDVConfig())
    assert isinstance(counts, tuple)
    assert counts == (n,)


_REPRESENTATIVE_SINGLE = [RAE_SP, WING3D_SP]
