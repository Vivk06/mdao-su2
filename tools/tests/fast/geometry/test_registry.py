"""Gates for the geometry parameterization registry."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from support import RAE_SP, WING3D_CASE, WING3D_SP, ShapeRecorder, SurfaceBuilder, case_config, lattice_indices

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.dv_settings import HicksHenneDVConfig
from mdao_su2.config.toml_processor import load_config
from mdao_su2.geometry import parameterizations as F
from mdao_su2.geometry.ffd import add_ffd_shape_dvs
from mdao_su2.workflows.model.problem import GeoBuilder, _shape_dv_options

CONFIG_PATHS = (Path(RAE_SP), Path(WING3D_SP))
_SHAPE_3D = {
    "dv.shape.enabled": True,
    "dv.shape.pattern": "ffd3d",
    "dv.shape.direction": "z",
    "dv.shape.link_k": False,
    "dv.shape.bound": 1000.0,
    "dv.shape.scaler": "auto",
}


def _shape_key_order(geometry):
    return [list(shape) for shape in geometry.shapes]


def test_geometry_registry_preserves_component_options_and_dv_counts():
    """Geometry registry preserves component options and dv counts."""
    for config_path in CONFIG_PATHS:
        cfg = load_config(config_path, _SHAPE_3D if config_path == CONFIG_PATHS[1] else None, check_files=False)
        if cfg.geometry.parameterization != "ffd":
            pytest.skip(f"non-FFD config ({cfg.geometry.parameterization})")
        lattice_shape = cfg.ffd_shape
        direct_geometry = ShapeRecorder(lattice_indices(*lattice_shape))
        registry_geometry = ShapeRecorder(lattice_indices(*lattice_shape))
        builder = SurfaceBuilder()
        direct = add_ffd_shape_dvs(direct_geometry, builder, shape_cfg=cfg.dv.shape)
        through_registry = F.add_shape_dvs(registry_geometry, builder, cfg)
        assert through_registry == direct
        assert _shape_key_order(registry_geometry) == _shape_key_order(direct_geometry)
    cfg = load_config(CONFIG_PATHS[1], {"geometry.ffd_order": "bezier"}, check_files=False)
    expected = cfg.geometry.dvgeo_options(cfg.ffd_shape)
    top_level = F.build_geometry_component(cfg)
    scenario = GeoBuilder(cfg).get_mesh_coordinate_subsystem("m6")
    assert expected
    assert top_level.options["options"] == expected
    assert scenario.options["options"] == expected
    path = CONFIG_PATHS[0]
    with pytest.raises(ConfigError) as exc:
        load_config(path, {"geometry.parameterization": "magic"}, check_files=False)
    message = str(exc.value)
    assert "parameterization='magic'" in message
    assert "ffd" in message
    cfg = load_config(CONFIG_PATHS[0], check_files=False)
    assert cfg.geometry.parameterization == "ffd"
    assert F.PARAMETERIZATIONS == ("ffd", "cst", "hicks_henne")
    "The FFD parameterization builds the one ``FFDGeoComp``."
    from pygeo.mphys import OM_DVGEOCOMP

    from mdao_su2.geometry.ffd import FFDGeoComp

    cfg = load_config(CONFIG_PATHS[0], check_files=False)
    comp = F.build_geometry_component(cfg)
    assert isinstance(comp, FFDGeoComp)
    assert isinstance(comp, OM_DVGEOCOMP)


def test_geometry_registration_preserves_sign_bounds_and_twist_only_path():
    """Geometry registration preserves sign bounds and twist only path."""
    for expected_upper_only in (True, False):
        cfg = SimpleNamespace(
            geometry=SimpleNamespace(parameterization="hicks_henne"),
            dv=SimpleNamespace(shape=HicksHenneDVConfig(n_dv=4, upper_only=expected_upper_only)),
        )
        assert F.spec_for(cfg).component_kwargs(cfg)["upper_only"] is expected_upper_only, expected_upper_only
    for n_shape, expected_lower in [(4, 0.0), (8, -0.02)]:
        shape = HicksHenneDVConfig(n_dv=4, bound=0.02)
        cfg = SimpleNamespace(geometry=SimpleNamespace(parameterization="hicks_henne"), dv=SimpleNamespace(shape=shape))
        lower, upper, scaler = _shape_dv_options(cfg, n_shape, counts=())
        assert lower == expected_lower
        assert upper == 0.02
        assert scaler == 50.0
    "ADODG1 FFD thickness method: one DV per free column, upper +y, lower -y."
    from mdao_su2.geometry.ffd import _thickness2d_shapes

    li = np.arange(5 * 2 * 2).reshape(5, 2, 2)
    shapes = _thickness2d_shapes(li, freeze_i=(0, -1))
    assert len(shapes) == 3
    for i, shape in zip((1, 2, 3), shapes):
        assert len(shape) == 4
        for k in range(2):
            np.testing.assert_array_equal(shape[li[i, 1, k]], [0.0, 1.0, 0.0])
            np.testing.assert_array_equal(shape[li[i, 0, k]], [0.0, -1.0, 0.0])
    from mdao_su2.geometry.ffd import _thickness2d_shapes

    with pytest.raises(ValueError, match="2-row"):
        _thickness2d_shapes(np.arange(4 * 3 * 2).reshape(4, 3, 2))
    for outward_only, lower in [(True, 0.0), (False, -0.1)]:
        from mdao_su2.config.dv_settings import ShapeDVConfig

        shape = ShapeDVConfig.from_dict({"pattern": "thickness2d", "outward_only": outward_only, "bound": 0.1})
        cfg = SimpleNamespace(dv=SimpleNamespace(shape=shape), geometry=SimpleNamespace(parameterization="ffd"))
        assert _shape_dv_options(cfg, 9, (9,)) == (lower, 0.1, 10.0)
    "[dv.shape] off, [dv.twist] on: the model's geometry path."
    import os

    os.environ.setdefault("OPENMDAO_REPORTS", "0")
    import openmdao.api as om
    from mphys import MPhysVariables

    from mdao_su2.geometry.ffd import FFDGeoComp

    _V = MPhysVariables.Aerodynamics.Surface.Geometry
    ffd = load_config(
        Path(case_config(WING3D_CASE, "parent")),
        {"geometry.ffd": "wing_n3"},
        check_files=False,
    ).ffd_file()
    pts = np.array([[x, y, 0.0] for y in (0.0, 1.55, 3.0) for x in (0.0, 1.0)])

    class Builder:
        def get_surface_points(self):
            return pts.ravel()

    cfg = _twist_cfg()
    dvs = {}

    class Model(om.Group):
        def setup(self):
            self.add_subsystem("geometry", FFDGeoComp(file=str(ffd), type="ffd"))

        def configure(self):
            dvs.update(F.add_geometry_dvs(self.geometry, Builder(), cfg))

    prob = om.Problem(Model())
    prob.setup()
    assert dvs == {"twist": (3, (3,))}
    prob.set_val(f"geometry.{_V.COORDINATES_INPUT}", pts.ravel())
    prob.set_val("geometry.twist", np.full(3, 1.0))
    prob.run_model()
    out = prob.get_val(f"geometry.{_V.COORDINATES_OUTPUT}").reshape(3, 2, 3)
    angle = np.degrees(np.arctan2(out[:, 0, 2] - out[:, 1, 2], out[:, 1, 0] - out[:, 0, 0]))
    assert np.allclose(angle, 1.0, atol=1e-08)
    cfg = _twist_cfg()
    cfg.geometry.parameterization = "hicks_henne"
    with pytest.raises(ConfigError, match="ffd"):
        F.add_geometry_dvs(object(), SurfaceBuilder(), cfg)


def _twist_cfg(n=3):
    twist = SimpleNamespace(
        enabled=True,
        n=n,
        lower_deg=-4.0,
        upper_deg=4.0,
        scaler=1.0,
        include_root=True,
        axis_x_fraction=1.05 / 1.1,
        init_deg=0.0,
        n_dv=n,
    )
    return SimpleNamespace(
        geometry=SimpleNamespace(parameterization="ffd", pin_symmetry=False),
        dv=SimpleNamespace(shape=SimpleNamespace(enabled=False), twist=twist),
    )
