"""Multi-marker walls, inviscid cfg generation, 3D DVs."""

import numpy as np
import pytest
from support import (
    ONERA_MESH,
    RAE_SP,
    WING3D_FD_TWIST,
    WING3D_SP,
    ShapeRecorder,
    SurfaceBuilder,
    generated_keys,
    lattice_indices,
)

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.case_settings import BoundaryConfig, CaseConfig
from mdao_su2.config.toml_processor import load_config
from mdao_su2.solver.mesh import read_mesh_header

WING3D = WING3D_SP
TWIST_FD = WING3D_FD_TWIST
RAE = RAE_SP
WING3D_WALLS = ("WING", "TIP")
SHAPE_3D = {
    "dv.shape.enabled": True,
    "dv.shape.pattern": "ffd3d",
    "dv.shape.direction": "z",
    "dv.shape.link_k": False,
    "dv.shape.bound": 1000.0,
    "dv.shape.scaler": "auto",
    "dv.shape.freeze_i": [],
    "dv.shape.freeze_j": [],
    "dv.shape.freeze_k": [],
}


@pytest.fixture(scope="module")
def wing3d():
    return load_config(WING3D, SHAPE_3D)


def _keys(cfg, is_adjoint=False):
    return generated_keys(cfg, adjoint=is_adjoint)


def _roles(cfg, **roles):
    """``cfg`` with each named marker's role tuple replaced (one marker per entry)."""
    from dataclasses import replace

    bounds = tuple((replace(b, roles=tuple(roles.get(b.markers[0], b.roles))) for b in cfg.case.boundaries))
    return replace(cfg, case=replace(cfg.case, boundaries=bounds))


class TestBoundaryRoles:
    @staticmethod
    def _boundaries(order=None, monitor=None):
        """The 3D wing's [[case.boundary]] entries, reordered or with monitor roles moved."""
        entries = [
            {"markers": list(b.markers), "bc": b.bc, "roles": list(b.roles), **b.params}
            for b in load_config(WING3D).case.boundaries
        ]
        if monitor is not None:
            for e in entries:
                e["roles"] = [r for r in e["roles"] if r != "monitor"]
                if e["markers"][0] in monitor:
                    e["roles"].append("monitor")
        if order is not None:
            entries.sort(key=lambda e: order.index(e["markers"][0]) if e["markers"][0] in order else len(order))
        return entries

    @staticmethod
    def _errors(cfg, **roles):
        from mdao_su2.config.checks.case import check_case

        return check_case(_roles(cfg, **roles))

    WALL = ("design", "monitor", "plot", "deform")

    def test_marker_schema_and_symmetry_deformation_contract(self, wing3d):
        """Marker schema and symmetry deformation contract."""
        one = BoundaryConfig.from_dict({"markers": "AIRFOIL", "bc": "euler"}, 0)
        many = BoundaryConfig.from_dict({"markers": ["AIRFOIL"], "bc": "euler"}, 0)
        assert one.markers == many.markers == ("AIRFOIL",)
        "The upstream typo in the tutorial mesh is load-bearing; nothing may 'tidy' it."
        far = ("XNORMAL_FACES", "ZNORMAL_FACES", "YNORMAL_FACE")
        assert "YNORMAL_FACE" in read_mesh_header(ONERA_MESH)["markers"]
        assert "YNORMAL_FACES" not in read_mesh_header(ONERA_MESH)["markers"]
        boundaries = [e for e in TestBoundaryRoles._boundaries() if e["bc"] != "far"] + [
            {"markers": [m], "bc": "far", "roles": []} for m in far
        ]
        cfg = load_config(WING3D, {"case.boundary": boundaries}, check_files=False)
        assert cfg.case.markers_of("far") == far
        assert _keys(cfg)["MARKER_FAR"] == "( XNORMAL_FACES, ZNORMAL_FACES, YNORMAL_FACE )"
        with pytest.raises(ConfigError, match="listed twice"):
            BoundaryConfig.from_dict({"markers": ["TIP", "TIP"], "bc": "euler"}, 0)
        with pytest.raises(ConfigError, match="has one boundary condition"):
            CaseConfig.from_dict(
                {
                    "boundary": [
                        {"markers": ["TIP"], "bc": "euler", "roles": ["design"]},
                        {"markers": ["TIP"], "bc": "far"},
                    ]
                }
            )
        "The silent-empty-surface guard. ``GetMarkerIndices().get('A, B, C', -1)``\n        returns -1 on every rank: no error, no surface, coefficients for a shape nobody moved."
        assert wing3d.case.is_multi_marker_wall
        with pytest.raises(ConfigError, match="needs exactly one"):
            _ = wing3d.case.wall_single
        "The check is about MEMBERSHIP; marker order is not physics."
        cfg = load_config(WING3D, {"case.boundary": self._boundaries(order=["TIP", "WING"])})
        assert cfg.case.markers_with("monitor")[0] == "TIP"
        assert set(cfg.case.markers_with("monitor")) == set(WING3D_WALLS)
        with pytest.raises(ConfigError, match="design wall"):
            load_config(WING3D, {"case.boundary": self._boundaries(monitor=["WING"])})
        errors = self._errors(wing3d, SYMMETRY=())
        assert any(("neither role" in e for e in errors)), errors
        errors = self._errors(wing3d, SYMMETRY=("deform", "deform_sym"))
        assert any(('both "deform" and "deform_sym"' in e for e in errors)), errors
        with pytest.raises(ConfigError, match='needs bc = "sym"'):
            BoundaryConfig.from_dict({"markers": ["WING"], "bc": "euler", "roles": ["deform_sym"]}, 0)
        errors = self._errors(wing3d, FARFIELD=("deform",))
        assert any(("may add only symmetry planes" in e for e in errors)), errors
        errors = self._errors(wing3d, TIP=("design", "monitor", "plot"))
        assert any(("the wall is incomplete" in e for e in errors)), errors
        "RAE 2822 names no symmetry marker: the guard must stay silent."
        rae = load_config(RAE)
        assert not rae.case.is_multi_marker_wall
        assert rae.case.wall_single == "AIRFOIL"
        assert rae.case.markers_of("sym") == ()
        assert rae.case.markers_with("deform_sym") == ()
        assert _keys(rae)["MARKER_DEFORM_MESH"] == "( AIRFOIL )"
        assert "MARKER_DEFORM_MESH_SYM_PLANE" not in _keys(rae)


class TestShapeMaps:
    def _build(self, shape_cfg, ni=11, nj=9, nk=2):
        from mdao_su2.geometry.ffd import add_ffd_shape_dvs

        geo = ShapeRecorder(lattice_indices(ni, nj, nk))
        n, _counts = add_ffd_shape_dvs(geo, builder=SurfaceBuilder(), shape_cfg=shape_cfg)
        return (n, geo.shapes)

    WALLS = ["UPPER_SIDE", "LOWER_SIDE", "TIP"]

    @pytest.fixture(scope="class")
    @classmethod
    def computed(cls):
        from mdao_su2.geometry.ffd_lattice import compute

        box, inter, frozen, n_seg = compute(ONERA_MESH, cls.WALLS, continuity="2ND_DERIVATIVE", symmetry_plane=True)
        return (box, inter, frozen, n_seg)

    LI = (11, 9, 2)

    def _shapes(self, **kw):
        from mdao_su2.geometry.ffd import _ffd3d_shapes

        li = lattice_indices(*self.LI)
        return _ffd3d_shapes(
            li,
            [(0.0, 0.0, 1.0)],
            kw.pop("link_k", False),
            (kw.pop("fi", ()), kw.pop("fj", ()), kw.pop("fk", ())),
            kw.pop("fp", ()),
        )

    def test_shape_dv_maps_freezes_and_continuity_contract(self, wing3d, computed):
        """Shape dv maps freezes and continuity contract."""
        "11 x 9 x 2 = 198, one DV per control point, moving in z, as the SU2 tutorial's\n        DEFINITION_DV does (198 entries of kind 11 with movement vector (0, 0, 1))."
        n, shapes = self._build(wing3d.dv.shape)
        assert n == 198
        assert all((len(s) == 1 for s in shapes)), "k must NOT be linked"
        for s in shapes:
            for vec in s.values():
                assert np.allclose(vec, [0.0, 0.0, 1.0])
        touched = [i for s in shapes for i in s]
        assert sorted(touched) == list(range(198))
        n_linked, shapes = self._build(load_config(WING3D, {**SHAPE_3D, "dv.shape.link_k": True}).dv.shape)
        assert n_linked == 99
        assert all((len(s) == 2 for s in shapes))
        n, _ = self._build(load_config(WING3D, {**SHAPE_3D, "dv.shape.freeze_i": [0, -1]}).dv.shape)
        assert n == 198 - 2 * 9 * 2
        from mdao_su2.config.dv_settings import ShapeDVConfig

        d = ShapeDVConfig.from_dict({"direction": [0.0, 3.0, 4.0]}).resolved_direction
        assert np.allclose(d, [0.0, 0.6, 0.8])
        with pytest.raises(ConfigError, match="zero vector"):
            load_config(WING3D, {**SHAPE_3D, "dv.shape.direction": [0.0, 0.0, 0.0]})
        cfg = load_config(WING3D, {**SHAPE_3D, "dv.shape.freeze_k": [0, 1]})
        with pytest.raises(ValueError, match="no design variables"):
            self._build(cfg.dv.shape)
        "RAE's DV count must not move -- 10x2x2 ffd10 gives 18 shape DVs."
        cfg = load_config(RAE)
        n, _ = self._build(cfg.dv.shape, ni=10, nj=2, nk=2)
        assert n == 18
        "The tutorial design space is the unfrozen one; the 3D shape config states it the same way.\n        SU2 freezes nothing on this case (the measured result, recorded so a change to it is visible)."
        _, inter, frozen, _ = computed
        assert not any(inter.values())
        assert frozen == {"i": [], "j": [], "k": []}
        shape = wing3d.dv.shape
        assert list(shape.freeze_i) == frozen["i"]
        assert list(shape.freeze_j) == frozen["j"]
        assert list(shape.freeze_k) == frozen["k"]
        "The negative control: the test can detect an intersection at all."
        from mdao_su2.geometry.ffd_lattice import compute

        _, inter, frozen, _ = compute(ONERA_MESH, self.WALLS, continuity="2ND_DERIVATIVE", symmetry_plane=False)
        assert inter["j0"] is True
        assert frozen["j"] == [0, 1, 2]
        assert frozen["i"] == [] and frozen["k"] == []
        "NONE/1ST/2ND freeze 1/2/3 planes inward from a cut face."
        from mdao_su2.geometry.ffd_lattice import compute

        depths = {"NO_DERIVATIVE": [0], "1ST_DERIVATIVE": [0, 1], "2ND_DERIVATIVE": [0, 1, 2]}
        for level, expected in depths.items():
            _, _, frozen, _ = compute(ONERA_MESH, self.WALLS, continuity=level, symmetry_plane=False)
            assert frozen["j"] == expected, level
        "SU2 guards second-order freezes with `degree > 1` (CSurfaceMovement.cpp:1480)."
        from mdao_su2.geometry.ffd_lattice import fixed_planes

        box, _, _, _ = computed
        assert box.degree[2] == 1
        all_cut = {f: True for f in ("i0", "i1", "j0", "j1", "k0", "k1")}
        frozen = fixed_planes(box, all_cut, "2ND_DERIVATIVE")
        assert frozen["k"] == [], "a degree-1 axis must never be frozen"
        assert frozen["i"] == [0, 1, 2, 8, 9, 10]
        assert frozen["j"] == [0, 1, 2, 6, 7, 8]
        "18 285 distinct wall nodes -- the same deduplicated count an independent\n        derivation from FFD_SURFACE_POINTS gives."
        from mdao_su2.geometry.ffd_lattice import read_wall_edges

        coords, segments = read_wall_edges(ONERA_MESH, self.WALLS)
        assert len(np.unique(segments)) == 18285
        assert len(self._shapes()) == 11 * 9 * 2 == 198, "no freeze is the full lattice"
        assert len(self._shapes(fj=(0,))) == 198 - 11 * 2 == 176
        assert len(self._shapes(fj=(0,), fp=((0, 0, 0),))) == 176
        assert len(self._shapes(fj=(0,), fp=((0, 1, 0),))) == 175
        from mdao_su2.config.dv_settings import freeze_points_from_figure

        pts = freeze_points_from_figure([(i, 1, k) for k in (1, 2) for i in (1, 3, 5, 7, 9, 11)])
        assert len(pts) == 12
        assert len(self._shapes(fp=pts)) == 198 - 12 == 186
        "Fig 3's ``(11, 1, 2)`` is our ``(10, 0, 1)``. SU2's own DEFINITION_DV on this\n        box runs 0..10 / 0..8 / 0..1, so the figure and the config disagree by one in every index."
        from mdao_su2.config.dv_settings import freeze_points_from_figure

        assert freeze_points_from_figure([(11, 1, 2), (1, 1, 1)]) == ((10, 0, 1), (0, 0, 0))
        "One half of a linked k pair cannot be frozen, so the DV goes."
        assert len(self._shapes(link_k=True)) == 11 * 9
        assert len(self._shapes(link_k=True, fp=((3, 4, 0),))) == 11 * 9 - 1


class TestSeamNodeAccumulation:
    class _FakeDriver:
        """Minimal stand-in for the pysu2ad surface API. ``markers`` maps marker_id ->
        list of (global_index, sensitivity)."""

        def __init__(self, markers, ndim=3):
            self._m = markers
            self._ndim = ndim

        def GetMarkerNode(self, mid, iv):
            return (mid, iv)

        def GetNodeGlobalIndex(self, node):
            return self._m[node[0]][node[1]][0]

        def GetNodeDomain(self, node):
            return True

        def GetMarkerDisplacementSensitivity(self, mid, iv):
            return self._m[mid][iv][1]

    def _comp(self, gid_order, ndim=3):
        from mdao_su2.solver.response_comp import MultiMarkerSU2AeroComp

        comp = MultiMarkerSU2AeroComp.__new__(MultiMarkerSU2AeroComp)
        comp._ndim = ndim
        comp._gid_order = gid_order
        comp._gid_pos = {g: i for i, g in enumerate(gid_order)}
        comp.x_aero0 = np.zeros(len(gid_order) * ndim)
        return comp

    def test_duplicate_marker_nodes_accumulate_once(self):
        """Duplicate marker nodes accumulate once."""
        "A wing tip has such nodes, where it meets both surfaces: a seam node is\n        assigned, not summed, however many markers reach it."
        comp = self._comp([7])
        v = (2.0, -1.0, 0.5)
        driver = self._FakeDriver({0: [(7, v)], 1: [(7, v)], 2: [(7, v)]})
        djdx = comp._read_sensitivities(driver, [(0, 1), (1, 1), (2, 1)])
        assert list(djdx) == list(v)
        "The seam handling must not perturb the 2D path. With one marker every node is\n        touched once,"
        comp = self._comp([2, 4, 6])
        sens = {0: [(2, (1.5, -2.0, 0.25)), (4, (0.0, 1.0, 0.0)), (6, (-3.0, 0.5, 7.0))]}
        driver = self._FakeDriver(sens)
        got = comp._read_sensitivities(driver, [(0, 3)])
        expected = np.zeros(9)
        for gid, s in sens[0]:
            for d in range(3):
                expected[3 * comp._gid_pos[gid] + d] = s[d]
        assert np.array_equal(got, expected)


class TestObjectiveRowFindsItsCancellationTable:
    def _data(self, of, analytic, fd):
        return {(of, "shape"): {"J_rev": np.array([[analytic]]), "J_fd": np.array([[fd]])}}

    CR_TABLE = '\n[verification]\ncancellation_cr_param = "wing_n5"\n[verification.cancellation_cr]\nC_D = [239.3, 33.2, 9.1, 4.3, 2.4, 2.4, 34.0, 6.7]\nC_L = [35.0, 12.8, 14.9, 19.8, 1.9, 2.1, 6.1, 4.9]\n'

    @pytest.fixture
    def check_totals_config(self, tmp_path):
        """The ADODG3 twist FD gate with a measured C_r table added (the shipped gate states none)."""
        p = tmp_path / "fd_cr.toml"
        p.write_text(f'schema_version = 1\ninclude = "{TWIST_FD}"\nname = "fd_cr"\n' + self.CR_TABLE)
        return str(p)

    def test_objective_and_named_rows_use_correct_cancellation_table(self, check_totals_config):
        """Objective and named rows use correct cancellation table."""
        from mdao_su2.workflows.verification.fd_verdict import judge_rows

        v = load_config(check_totals_config).verification
        assert v.cancellation_cr["C_D"][0] > 100, "fixture assumes a large C_r[0]"
        data = self._data("obj_comb.obj", 0.0012, 0.001)
        failures = judge_rows(data, set(data), v, v.cancellation_cr_param)[1]
        assert not failures, f"the objective row is still falling back to the flat band: {failures}"
        "The same row must still fail once it exceeds the tiered band."
        from mdao_su2.workflows.verification.fd_verdict import judge_rows

        v = load_config(check_totals_config).verification
        band = v.shape_row_band(v.OBJECTIVE_CR_KEY, 0, param=v.cancellation_cr_param)
        data = self._data("obj_comb.obj", 0.001 * (1 + 2 * band), 0.001)
        assert judge_rows(data, set(data), v, v.cancellation_cr_param)[1]
        from mdao_su2.workflows.verification.fd_verdict import judge_rows

        v = load_config(check_totals_config).verification
        data = self._data("m6.C_L", 0.001, 0.001)
        assert not judge_rows(data, set(data), v, v.cancellation_cr_param)[1]


class TestTriangulatedSurfaceContract:
    def _fake(self, cls, **attrs):
        """A builder instance with the surface state filled in by hand."""
        b = object.__new__(cls)
        for k, v in attrs.items():
            setattr(b, k, v)
        return b

    def test_builder_triangles_preserve_surface_contract(self):
        """Builder triangles preserve surface contract."""
        from mdao_su2.solver.builder import SU2Builder
        from mdao_su2.solver.response_comp import MultiMarkerSU2Builder

        two_d = self._fake(SU2Builder, x_ref=np.array([0.0, 0.0, 1.0, 0.0]), n_nodes=2, ndim=2, wall_segments=[(0, 1)])
        three_d = self._fake(
            MultiMarkerSU2Builder,
            x_ref=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            n_nodes=3,
            ndim=3,
            wall_faces=[(0, 1, 2)],
        )
        for name, builder, ntri in (("2D", two_d, 2), ("3D", three_d, 1)):
            surf = builder.get_triangulated_surface()
            assert isinstance(surf, list), (
                f"{name} builder returned {type(surf).__name__}; DVCon.setSurface accepts only list or ndarray"
            )
            assert len(surf) == 3
            for arr in surf:
                assert isinstance(arr, np.ndarray)
                assert arr.shape == (ntri, 3), f"{name}: {arr.shape}"
        "A wing wall can carry both triangles and quads."
        from mdao_su2.solver.response_comp import MultiMarkerSU2Builder

        b = self._fake(
            MultiMarkerSU2Builder,
            x_ref=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]),
            n_nodes=4,
            ndim=3,
            wall_faces=[(0, 1, 2, 3)],
        )
        p0, p1, p2 = b.get_triangulated_surface()
        assert p0.shape == (2, 3)
        assert np.allclose(p0[0], p0[1])
