"""The shared wall seam, against stub drivers.

``TestMultiMarkerAdjointCharacterization`` pins the multi-marker reverse path end to
end (displacement, per-node sensitivity, rank reduction projection). It was
written against the pre-seam component and must pass unchanged after delegation.
"""

import math
import sys
import types

import numpy as np
import pytest
from support import PROJECTION_COEFFICIENTS, run_rows

from mdao_su2.solver import wall_seam as seam


class _Driver:
    """pysu2/pysu2ad surface API. ``markers``: name -> [(gid, coord, owned, sens)]."""

    def __init__(self, markers, ndim=2, sens_aoa=0.0, rms_adj=-10.0):
        self._names = list(markers)
        self._rms_adj = rms_adj
        self._m = markers
        self._ndim = ndim
        self._sens_aoa = sens_aoa
        self.displaced = {}
        self.alpha = None
        self.finalized = False

    def GetNumberDimensions(self):
        return self._ndim

    def GetMarkerIndices(self):
        return {n: i for i, n in enumerate(self._names)}

    def GetNumberMarkerNodes(self, mid):
        assert mid >= 0, "never index a marker this rank lacks"
        return len(self._m[self._names[mid]])

    def MarkerInitialCoordinates(self, mid):
        coords = [e[1] for e in self._m[self._names[mid]]]
        return types.SimpleNamespace(Get=lambda iv: coords[iv])

    def GetMarkerNode(self, mid, iv):
        return (mid, iv)

    def _e(self, ipoint):
        mid, iv = ipoint
        return self._m[self._names[mid]][iv]

    def GetNodeDomain(self, ipoint):
        return self._e(ipoint)[2]

    def GetNodeGlobalIndex(self, ipoint):
        return self._e(ipoint)[0]

    def GetMarkerDisplacementSensitivity(self, mid, iv):
        return self._e((mid, iv))[3]

    def SetMarkerCustomDisplacement(self, mid, iv, disp):
        self.displaced[self._names[mid], iv] = disp

    def SetFarFieldAoA(self, alpha):
        self.alpha = alpha

    def StartSolver(self):
        pass

    def GetOutputValue(self, name):
        return {"SENS_AOA": self._sens_aoa, "RMS_ADJ_DENSITY": self._rms_adj}[name]

    def Finalize(self):
        self.finalized = True


class _Comm:
    """One process standing in for two ranks: ``Allreduce`` adds ``other``."""

    rank = 0

    def __init__(self, other=None, others_gather=(), found=()):
        self.other = other
        self.others_gather = list(others_gather)
        self.found = [set(f) for f in found]

    def Allreduce(self, sendbuf, recvbuf, op=None):
        buf = recvbuf if not isinstance(sendbuf, np.ndarray) else sendbuf
        if self.other is not None:
            buf += self.other
        return buf

    def bcast(self, obj, root=0):
        return obj

    def allgather(self, obj):
        if isinstance(obj, set):
            return [obj, *self.found]
        return [obj] + self.others_gather


MARKERS = {
    "UPPER": [(5, (0.5, 0.1), True, (1.0, 2.0)), (7, (1.0, 0.0), True, (3.0, -1.0))],
    "LOWER": [(7, (1.0, 0.0), True, (3.0, -1.0)), (9, (0.5, -0.1), False, (99.0, 99.0))],
    "FAR": [(1, (9.0, 9.0), True, (0.0, 0.0))],
}
GIDS = [5, 7, 9]
X_REF = np.array([0.5, 0.1, 1.0, 0.0, 0.5, -0.1])


@pytest.fixture
def fake_pysu2(monkeypatch):
    """A fake ``pysu2`` module and the slot its driver factory reads."""
    holder = {}
    mod = types.ModuleType("pysu2")
    mod.CSinglezoneDriver = lambda cfg, zone, comm: holder["driver"]
    monkeypatch.setitem(sys.modules, "pysu2", mod)
    return holder


class TestSeamFunctions:
    def test_marker_discovery_and_reference_surface(self, fake_pysu2):
        # local markers skips absent and empty
        d = _Driver({"UPPER": MARKERS["UPPER"], "EMPTY": []})
        assert seam.local_markers(d, ["UPPER", "LOWER", "EMPTY"]) == [(0, 2)]

        # reference surface is gid sorted halo free and deduplicated
        d = _Driver({"UPPER": MARKERS["UPPER"], "LOWER": MARKERS["LOWER"]})
        other = {9: (0.5, -0.1)}
        x, gids, ndim = seam.reference_surface(d, _Comm(others_gather=[other]), ["UPPER", "LOWER"], "c.cfg")
        assert gids == GIDS and ndim == 2
        assert list(x) == list(X_REF)
        assert d.finalized, "the pristine driver is torn down after one read"

        # reference surface raises on a marker no rank has
        d = _Driver({"UPPER": MARKERS["UPPER"]})
        with pytest.raises(RuntimeError, match="resolve on no rank"):
            seam.reference_surface(d, _Comm(), ["UPPER", "TYPO"], "c.cfg")

        # the multi-marker wrapper: absence on one rank is not an error while another rank has the marker
        from mdao_su2.solver.response_comp import get_reference_surface_multi as wrapper

        fake_pysu2["driver"] = _Driver({"UPPER": [(1, (0.0, 0.0), True, (0.0, 0.0))]})
        _, gids, _ = wrapper("c.cfg", _Comm(others_gather=[{}], found=[{"LOWER"}]), ["UPPER", "LOWER"])
        assert gids == [1]

        # the wrapper names every marker no rank resolves
        fake_pysu2["driver"] = _Driver({"UPPER": [(1, (0.0, 0.0), True, (0.0, 0.0))], "FARFIELD": []})
        with pytest.raises(RuntimeError, match="resolve on no rank") as e:
            wrapper("c.cfg", _Comm(), ["UPPER", "TYPO"])
        assert "FARFIELD" in str(e.value) and "TYPO" in str(e.value)

        # the wrapper reads 3D coordinates
        fake_pysu2["driver"] = _Driver({"WING": [(1, (0.1, 0.2, 0.3), True, (0.0, 0.0, 0.0))]}, ndim=3)
        x, _, ndim = wrapper("c.cfg", _Comm(), ["WING"])
        assert ndim == 3
        assert list(x) == [0.1, 0.2, 0.3]

    def test_displacement_and_sensitivity_node_maps(self):
        # displacements are from the reference and reach halos
        d = _Driver({"UPPER": MARKERS["UPPER"], "LOWER": MARKERS["LOWER"]})
        x = X_REF + np.array([0.0, 0.01, 0.0, 0.0, 0.0, -0.02])
        markers = seam.local_markers(d, ["UPPER", "LOWER"])
        seam.apply_displacements(d, markers, x, X_REF, {g: i for i, g in enumerate(GIDS)}, 2)
        assert d.displaced["UPPER", 0] == (0.0, pytest.approx(0.01))
        assert d.displaced["LOWER", 1] == (0.0, pytest.approx(-0.02)), (
            "halo vertices are displaced too, so the volume warp sees one surface"
        )

        # sensitivities are assigned per node and skip halos
        d = _Driver({"UPPER": MARKERS["UPPER"], "LOWER": MARKERS["LOWER"]})
        markers = seam.local_markers(d, ["UPPER", "LOWER"])
        djdx = seam.read_sensitivities(d, markers, {g: i for i, g in enumerate(GIDS)}, 2, 6)
        assert list(djdx) == [1.0, 2.0, 3.0, -1.0, 0.0, 0.0]

        # a gid missing from the map raises unless skipping is asked for
        d = _Driver({"UPPER": MARKERS["UPPER"]})
        with pytest.raises(KeyError):
            seam.read_sensitivities(d, [(0, 2)], {7: 0}, 2, 2)
        djdx = seam.read_sensitivities(d, [(0, 2)], {7: 0}, 2, 2, skip_unmapped=True)
        assert list(djdx) == [3.0, -1.0]

    def test_rank_reduction_and_wind_axis_projection(self):
        # reduce sums the ranks
        local = np.array([1.0, 0.0, 0.0])
        out = seam.reduce(_Comm(other=np.array([0.0, 2.0, 0.0])), local)
        assert list(out) == [1.0, 2.0, 0.0]

        # alpha projection
        for objective, expected in [
            ("DRAG", 0.5 + 0.8 * math.pi / 180.0),
            ("LIFT", 0.5 - 0.02 * math.pi / 180.0),
            ("MOMENT_Z", 0.5),
        ]:
            got = seam.project_alpha(objective, 0.5, cl=0.8, cd=0.02, moment_key="MOMENT_Z")
            assert got == expected

        # without a moment key every non drag objective is lift
        assert seam.project_alpha("MOMENT_Z", 0.5, 0.8, 0.02, None) == 0.5 - 0.02 * math.pi / 180.0

        # projection is the rotation derivative of fixed body forces
        for objective in ["DRAG", "LIFT", "EFFICIENCY"]:
            (cl, cd), a0 = (PROJECTION_COEFFICIENTS, math.radians(10.0))
            cx = cd * math.cos(a0) - cl * math.sin(a0)
            cy = cd * math.sin(a0) + cl * math.cos(a0)

            def wind(deg, cx=cx, cy=cy, objective=objective):
                a = math.radians(deg)
                d = cx * math.cos(a) + cy * math.sin(a)
                lift = -cx * math.sin(a) + cy * math.cos(a)
                return {"DRAG": d, "LIFT": lift, "EFFICIENCY": lift / d}[objective]

            h = 0.0001
            fd = (wind(10.0 + h) - wind(10.0 - h)) / (2 * h)
            got = seam.project_alpha(objective, 0.0, cl, cd, moment_key="MOMENT_Z")
            assert got == pytest.approx(fd, rel=1e-07)


@pytest.fixture
def fake_pysu2ad(monkeypatch):
    holder = {}
    mod = types.ModuleType("pysu2ad")
    mod.CDiscAdjSinglezoneDriver = lambda cfg, zone, comm: holder["driver"]
    monkeypatch.setitem(sys.modules, "pysu2ad", mod)
    return holder


def _mm_comp(tmp_path, other_rank=None):
    from mdao_su2.solver.response_comp import MultiMarkerSU2AeroComp

    adj = tmp_path / "adj.cfg"
    adj.write_text("MATH_PROBLEM= DISCRETE_ADJOINT\nOBJECTIVE_FUNCTION= DRAG\n")
    c = MultiMarkerSU2AeroComp(
        primal_cfg="p.cfg", adjoint_cfg=str(adj), wall_markers=("UPPER", "LOWER"), moment_key="MOMENT_Z"
    )
    c.comm = _Comm(other=other_rank)
    c._ndim = 2
    c._gid_order = GIDS
    c._gid_pos = {g: i for i, g in enumerate(GIDS)}
    c.x_aero0 = X_REF.copy()
    c._cl, c._cd = (0.8, 0.02)
    return c


class TestMultiMarkerAdjointCharacterization:
    def _run_adjoint_row(self, tmp_path, fake_pysu2ad, objective, dalpha):
        c = _mm_comp(tmp_path, other_rank=np.array([0, 0, 0, 0, 4.0, 5.0]))
        d = _Driver({"UPPER": MARKERS["UPPER"], "LOWER": MARKERS["LOWER"], "FAR": MARKERS["FAR"]}, sens_aoa=0.5)
        fake_pysu2ad["driver"] = d
        x = X_REF + np.array([0.0, 0.01, 0.0, 0.0, 0.0, 0.0])
        djdx, djda = c._run_adjoint(objective, {"x_aero": x, "alpha": np.array([2.5])})
        assert list(djdx) == [1.0, 2.0, 3.0, -1.0, 4.0, 5.0]
        assert djda == dalpha
        assert d.alpha == 2.5 and d.finalized
        assert d.displaced["UPPER", 0] == (0.0, pytest.approx(0.01))
        assert ("FAR", 0) not in d.displaced, "only wall markers are displaced"

    def test_run_adjoint(self, tmp_path, fake_pysu2ad):
        rows = [
            ("drag", {"objective": "DRAG", "dalpha": 0.5 + 0.8 * math.pi / 180.0}),
            ("moment-z", {"objective": "MOMENT_Z", "dalpha": 0.5}),
        ]
        run_rows(rows, lambda **row: self._run_adjoint_row(fake_pysu2ad=fake_pysu2ad, **row), tmp_path)

    def test_a_failed_multi_marker_adjoint_raises_and_finalizes(self, tmp_path, fake_pysu2ad, monkeypatch):
        """Reject an unconverged adjoint, and a NaN sensitivity; no gradient is returned."""
        import openmdao.api as om

        monkeypatch.chdir(tmp_path)
        rows = [
            (
                "above-residual-floor",
                {"UPPER": MARKERS["UPPER"]},
                {"sens_aoa": 0.5, "rms_adj": -2.25},
                "\\[DRAG\\] did not reach",
                True,
            ),
            (
                "nan-sensitivity",
                {"UPPER": [(5, (0.5, 0.1), True, (float("nan"), 0.0))]},
                {"sens_aoa": 0.0},
                "NaN",
                False,
            ),
        ]
        for name, markers, driver_kwargs, match, finalized in rows:
            c = _mm_comp(tmp_path)
            d = _Driver(markers, **driver_kwargs)
            fake_pysu2ad["driver"] = d
            with pytest.raises(om.AnalysisError, match=match):
                c._run_adjoint("DRAG", {"x_aero": X_REF, "alpha": np.array([2.5])})
            if finalized:
                assert d.finalized, name


def test_the_multi_marker_setup_sets_what_the_inherited_methods_read():
    """Every attribute the frozen setup() assigns and an inherited SU2AeroComp
    method reads must also be assigned by MultiMarkerSU2AeroComp.setup(). Commit
    e8e1977 added _fixed_cl_mode to the frozen setup only, and every ONERA M6
    solve then failed with AttributeError."""
    import ast
    import inspect
    import textwrap

    from mdao_su2.solver.aero_comp import SU2AeroComp
    from mdao_su2.solver.response_comp import MultiMarkerSU2AeroComp

    def attrs(fn, ctx):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        return {
            n.attr
            for n in ast.walk(tree)
            if isinstance(n, ast.Attribute)
            and isinstance(n.ctx, ctx)
            and isinstance(n.value, ast.Name)
            and (n.value.id == "self")
        }

    frozen_sets = attrs(SU2AeroComp.setup, ast.Store)
    inherited = [
        m
        for name, m in vars(SU2AeroComp).items()
        if callable(m) and name not in ("setup", "initialize") and (name not in vars(MultiMarkerSU2AeroComp))
    ]
    read = set().union(*(attrs(m, ast.Load) for m in inherited))
    missing = (frozen_sets & read) - attrs(MultiMarkerSU2AeroComp.setup, ast.Store)
    assert not missing, sorted(missing)
