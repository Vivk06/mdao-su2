"""Shipped FFD configs: control-point maps, lattices, freeze reports."""

from pathlib import Path

import pytest
from support import ADODG2_SP, ONERA_MESH, REPO


def _moved_points(shapes, points):
    """Each shape as the sorted (control point, direction) pairs it moves."""
    import numpy as np

    return [
        sorted((tuple(np.round(points[k], 12)), tuple(np.asarray(v, float))) for k, v in shape.items())
        for shape in shapes
    ]


def test_optimizer_and_dv_map_move_the_same_control_points():
    """The optimizer keys shapes by pyGeo's index, the DV map and snapshot by C
    order; for every shipped FFD config both must move the same points."""
    import numpy as np
    from pygeo import DVGeometry

    from mdao_su2.config.dv_settings import ShapeDVConfig
    from mdao_su2.config.toml_processor import load_config
    from mdao_su2.geometry.ffd import add_ffd_shapes, shape_functions

    class Geometry:
        def __init__(self, dvgeo):
            self.dvgeo = dvgeo
            self.shapes = None

        def nom_getDVGeo(self):
            return self.dvgeo

        def nom_addShapeFunctionDV(self, *, dvName, shapes):
            assert dvName == "shape"
            self.shapes = shapes

    def check(cfg, shape_cfg, dvgeos={}):
        ffd_path = cfg.ffd_file()
        dvgeo = dvgeos.setdefault(ffd_path, DVGeometry(ffd_path))
        lattice = cfg.ffd_lattice
        # Same (i, j, k) is the same point in pyGeo and in the DV-map reader.
        coef = np.asarray(dvgeo.FFD.coef)
        assert np.allclose(coef[np.asarray(dvgeo.getLocalIndex(0))], lattice)
        geometry = Geometry(dvgeo)
        add_ffd_shapes(geometry, shape_cfg)
        dv_map = shape_functions(shape_cfg, lattice.shape)
        assert _moved_points(geometry.shapes, coef) == _moved_points(dv_map, lattice.reshape(-1, 3)), ffd_path

    repo = Path(REPO)
    checked = 0
    for path in sorted(repo.glob("cases/*/input/configs/*.toml")):
        if path.name.startswith("parent"):
            continue
        cfg = load_config(str(path))
        if cfg.geometry.parameterization == "ffd" and cfg.dv.shape.enabled:
            check(cfg, cfg.dv.shape)
            checked += 1
    assert checked, "no shipped FFD shape config was discovered"
    # Patterns no shipped TOML uses yet.
    cfg = load_config(ADODG2_SP, {"geometry.ffd": "ffd30"})
    for pattern in (
        {"pattern": "bspline", "n_basis": 8, "degree": 3},
        {"pattern": "control_point_2d", "n_le": 4, "free_te": True},
        {"pattern": "bspline", "n_basis": 10, "degree": 3, "n_le": 3},
    ):
        check(cfg, ShapeDVConfig.from_dict(pattern))


def test_freeze_marker_validation_and_module_entrypoint(tmp_path):
    scenario_root = tmp_path

    # geometry freeze reports a wall marker the mesh lacks
    tmp_path = scenario_root / "test_ffd_freeze_reports_a_wall_marker_the_mesh_lacks"
    tmp_path.mkdir()
    from mdao_su2.geometry.ffd_lattice import read_wall_edges

    mesh = tmp_path / "wall.su2"
    mesh.write_text(
        "NDIME= 3\nNELEM= 0\nNPOIN= 3\n0.0 0.0 0.0 0\n1.0 0.0 0.0 1\n0.0 1.0 0.0 2\nMARKER_TAG= WING\nMARKER_ELEMS= 1\n5 0 1 2\n"
    )
    coords, segments = read_wall_edges(mesh, ["WING"])
    assert len(coords) == 3 and len(segments) == 3
    with pytest.raises(ValueError, match="\\['WINGS'\\] not found"):
        read_wall_edges(mesh, ["WING", "WINGS"])

    # The geometry command reports native freeze planes.
    import subprocess
    import sys

    repo = Path(REPO)
    mesh = Path(ONERA_MESH)
    done = subprocess.run(
        [
            sys.executable,
            "run/geometry.py",
            "freeze",
            str(mesh),
            "--wall",
            "UPPER_SIDE",
            "--wall",
            "LOWER_SIDE",
            "--wall",
            "TIP",
            "--symmetry-plane",
            "--continuity",
            "2ND_DERIVATIVE",
        ],
        capture_output=True,
        text=True,
        cwd=repo,
    )
    assert done.returncode == 0, done.stderr
    assert "freeze_i =" in done.stdout and "freeze_j =" in done.stdout
