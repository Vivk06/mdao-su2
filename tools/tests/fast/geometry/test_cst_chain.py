"""CST parameterization integrates with the OpenMDAO model."""

import os

import pytest
from support import RAE_FD_CST8, WING3D_SP, write_case_delta


def _load(path, **overrides):
    from mdao_su2.config.toml_processor import load_config

    return load_config(path, overrides=overrides, check_files=True)


def _load_no_files(path, **overrides):
    from mdao_su2.config.toml_processor import load_config

    return load_config(path, overrides=overrides, check_files=False)


def test_cst_component_selection_and_config_boundaries(tmp_path):
    # cst problem builds
    os.environ.setdefault("OPENMDAO_REPORTS", "0")
    import openmdao.api as om

    from mdao_su2.geometry.cst import CSTGeoComp
    from mdao_su2.geometry.parameterizations import build_geometry_component

    cfg = _load(RAE_FD_CST8)
    comp = build_geometry_component(cfg)
    assert isinstance(comp, CSTGeoComp)
    prob = om.Problem()
    prob.model.add_subsystem("geom", comp)
    prob.setup(mode="rev")
    n_cst = cfg.geometry.n_cst
    expected = n_cst * 2 if isinstance(n_cst, int) else sum(n_cst)
    assert expected == 16, f"expected 16 shape DVs for n_cst=8, got {expected}"

    # cst on 3d case rejected
    from mdao_su2.base.errors import ConfigError

    with pytest.raises(ConfigError, match="ndim"):
        _load_no_files(
            WING3D_SP,
            **{
                "geometry.parameterization": "cst",
                "geometry.dat_file": "dummy.dat",
                "geometry.n_cst": 8,
                "dv.shape.enabled": True,
                "dv.shape.bound": 0.1,
                "dv.shape.scaler": "auto",
            },
        )

    # ffd keys rejected on cst config
    from mdao_su2.base.errors import ConfigError
    from mdao_su2.config.toml_processor import load_config

    body = (
        'name = "bad_cst"\n\n[[points]]\nid = "sp0"\nmach = 0.74\nweight = 1\n\n[geometry]\nparameterization = "cst"\n'
        'dat_file = "input/geom/rae2822_surface.dat"\nn_cst = 8\nffd = "ffd10"\n\n[dv]\nshape = { bound = 0.1 }\n'
    )
    config = write_case_delta(tmp_path, body, "bad_cst.toml", finish=lambda text: text)
    with pytest.raises(ConfigError, match="FFD-only"):
        load_config(config, check_files=True)

    # inherited ffd keys do not break a cst config
    cfg = _load(RAE_FD_CST8)
    assert cfg.geometry.parameterization == "cst"
    assert cfg.geometry.ffd == ""
