"""Phase X3A gates for geometric constraints on the CST path."""

import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENMDAO_REPORTS", "0")
import numpy as np
import openmdao.api as om
import pytest
from mphys import MPhysVariables
from pygeo.mphys import OM_DVGEOCOMP
from support import RAE_SP, RAE_SURFACE

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.toml_processor import load_config
from mdao_su2.geometry import parameterizations
from mdao_su2.geometry.cst import CSTGeoComp
from mdao_su2.geometry.ffd import add_ffd_shape_dvs, add_geometry_constraints_from_config
from mdao_su2.geometry.hicks_henne import HicksHenneGeoComp
from mdao_su2.solver.mesh import parse_su2_mesh

_V = MPhysVariables.Aerodynamics.Surface
_DAT = Path(RAE_SURFACE)
_CONFIG = Path(RAE_SP)
CST_FFD_BAND = (0.0002, 0.02)


class _Builder:
    def __init__(self, cfg):
        points, _elements, markers = parse_su2_mesh(cfg.mesh_path)
        segments = [(edge[1], edge[2]) for edge in markers[cfg.case.wall_single]]
        gids = sorted({gid for edge in segments for gid in edge})
        self._position = {gid: pos for pos, gid in enumerate(gids)}
        self._points = np.zeros((len(gids), 3))
        self._points[:, :2] = [points[gid] for gid in gids]
        self._segments = segments
        self.wall_segments = [(self._position[a], self._position[b]) for a, b in segments]

    def get_surface_points(self):
        return self._points.reshape(-1)

    def get_triangulated_surface(self, zspan=0.5):
        p0, p1, p2 = ([], [], [])
        for ga, gb in self._segments:
            a = self._points[self._position[ga], :2]
            b = self._points[self._position[gb], :2]
            alo = [a[0], a[1], -zspan]
            blo = [b[0], b[1], -zspan]
            ahi = [a[0], a[1], zspan]
            bhi = [b[0], b[1], zspan]
            p0.extend((alo, alo))
            p1.extend((blo, bhi))
            p2.extend((bhi, ahi))
        return [np.asarray(p0), np.asarray(p1), np.asarray(p2)]


class _ConstraintGeometry(om.Group):
    def initialize(self):
        self.options.declare("backend", values=("ffd", "cst", "hicks_henne"))
        self.options.declare("builder", recordable=False)
        self.options.declare("cfg", recordable=False)

    def setup(self):
        cfg = self.options["cfg"]
        if self.options["backend"] == "ffd":
            geometry = OM_DVGEOCOMP(
                file=cfg.ffd_file(), type="ffd", options=cfg.geometry.dvgeo_options(cfg.ffd_shape) or None
            )
        elif self.options["backend"] == "hicks_henne":
            geometry = HicksHenneGeoComp(n_dv=6, distribution="1-cos", bump_width=6)
        else:
            geometry = CSTGeoComp(dat_file=str(_DAT), n_cst=8)
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])
        self.add_subsystem("geometry", geometry)

    def configure(self):
        cfg = self.options["cfg"]
        builder = self.options["builder"]
        geometry = self.geometry
        if self.options["backend"] == "ffd":
            n_shape, _counts = add_ffd_shape_dvs(geometry, builder, shape_cfg=cfg.dv.shape)
            add_geometry_constraints_from_config(geometry, builder, cfg)
        elif self.options["backend"] == "hicks_henne":
            geometry.nom_set_surface_segments(builder.wall_segments)
            geometry.nom_add_discipline_coords(_V.Geometry, builder.get_surface_points())
            n_shape, _counts = geometry.add_shape_dv()
            hh_cfg = replace(cfg, geometry=replace(cfg.geometry, parameterization="hicks_henne"))
            parameterizations.add_geometry_constraints(geometry, builder, hh_cfg)
        else:
            geometry.nom_add_discipline_coords(_V.Geometry, builder.get_surface_points())
            n_shape, _counts = geometry.add_shape_dv()
            cst_cfg = replace(cfg, geometry=replace(cfg.geometry, parameterization="cst"))
            parameterizations.add_geometry_constraints(geometry, builder, cst_cfg)
        self.dvs.add_output("shape", val=np.zeros(n_shape))
        self.connect("shape", "geometry.shape")


@pytest.fixture(scope="module")
def cfg():
    return load_config(_CONFIG)


@pytest.fixture(scope="module")
def builder(cfg):
    return _Builder(cfg)


def _problem(backend, cfg, builder, mode="rev"):
    prob = om.Problem(model=_ConstraintGeometry(backend=backend, cfg=cfg, builder=builder))
    prob.setup(mode=mode)
    prob.run_model()
    return prob


@pytest.fixture(scope="module")
def baseline(cfg, builder):
    return {name: _problem(name, cfg, builder) for name in ("ffd", "cst")}


def _inside_band(cst, ffd):
    delta = np.abs(cst - ffd)
    limit = np.maximum(CST_FFD_BAND[0], CST_FFD_BAND[1] * np.abs(ffd))
    return delta <= limit


def test_constraint_registration_preserves_probe_geometry_and_total_derivatives(baseline, cfg, builder):
    """Constraint registration preserves probe geometry and total derivatives."""
    for x, lower in cfg.constraints.thickness.stations:
        name = f"thick_{int(round(x * 100)):02d}c"
        ffd = baseline["ffd"].get_val(f"geometry.{name}")
        cst = baseline["cst"].get_val(f"geometry.{name}")
        assert np.all(_inside_band(cst, ffd)), (name, cst, ffd)
        assert np.all(cst >= lower), (name, cst, lower)
    dvgeo = baseline["cst"].model.geometry._dvgeo
    for x, _lower in cfg.constraints.thickness.stations:
        name = f"thick_{int(round(x * 100)):02d}c"
        point_set = dvgeo.points[name]
        upper = set(point_set["upper"])
        lower = set(point_set["lower"])
        for index in range(0, len(point_set["points"]), 2):
            assert {index, index + 1} & upper and {index, index + 1} & lower, (name, index)
    geometry = baseline["cst"].model.geometry
    point_set = geometry._dvgeo.points["thick_99c"]
    saved_upper = point_set["upper"].copy()
    saved_lower = point_set["lower"].copy()
    point_set["upper"] = np.unique(np.append(point_set["upper"], [0, 1]))
    point_set["lower"] = point_set["lower"][~np.isin(point_set["lower"], [0, 1])]
    try:
        with pytest.raises(ValueError, match="thick_99c.*x=0\\.99"):
            geometry._assert_thickness_straddles("thick_99c")
    finally:
        point_set["upper"] = saved_upper
        point_set["lower"] = saved_lower
    value = baseline["cst"].get_val("geometry.volcon")
    assert np.allclose(value, 1.0, rtol=0.0, atol=1e-10)
    ffd = baseline["ffd"].get_val("geometry.rcon")
    cst = baseline["cst"].get_val("geometry.rcon")
    assert np.all(_inside_band(cst, ffd)), (cst, ffd)
    prob = _problem("cst", cfg, builder)
    outputs = ["geometry.thick_35c", "geometry.thick_96c", "geometry.thick_99c", "geometry.volcon", "geometry.rcon"]
    checked = prob.check_totals(of=outputs, wrt=["shape"], method="fd", form="central", step=1e-06, out_stream=None)
    for output in outputs:
        derivs = checked[output, "shape"]
        analytic = derivs["J_rev"]
        finite_difference = derivs["J_fd"]
        scale = np.linalg.norm(finite_difference)
        assert scale > 0.0, output
        relative_error = np.linalg.norm(analytic - finite_difference) / scale
        assert relative_error < 1e-06, output
    of = ["geometry.thick_35c", "geometry.volcon", "geometry.rcon"]
    for backend in ("cst", "hicks_henne"):
        jac = {
            mode: _problem(backend, cfg, builder, mode).compute_totals(of=of, wrt=["shape"], return_format="flat_dict")
            for mode in ("fwd", "rev")
        }
        for output in of:
            rev = jac["rev"][output, "shape"]
            assert np.linalg.norm(rev) > 0.0, (backend, output)
            err = np.max(np.abs(jac["fwd"][output, "shape"] - rev))
            assert err <= 1e-12 * np.max(np.abs(rev)), (backend, output)
    thickness = replace(cfg.constraints.thickness, axes="span_y", probe_x=[0.35, 0.96, 0.99])
    for parameterization in ("cst", "hicks_henne"):
        bad_cfg = replace(
            cfg,
            geometry=replace(cfg.geometry, parameterization=parameterization),
            constraints=replace(cfg.constraints, thickness=thickness),
        )
        component = CSTGeoComp(dat_file=str(_DAT), n_cst=8)
        with pytest.raises(ConfigError, match="chord_zspan"):
            parameterizations.add_geometry_constraints(component, builder, bad_cfg)
