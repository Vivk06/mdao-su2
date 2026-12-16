"""The pyGeo FFD -> SU2 geometry chain (SU2Builder +
mdao_su2.geometry.ffd)."""

import os
import tempfile

import numpy as np
import openmdao.api as om
import pytest
from mpi4py import MPI
from pygeo.mphys import OM_DVGEOCOMP
from support import CFG_NAMES, MANIFEST

from mdao_su2.base.mpi import on_root
from mdao_su2.config.dv_settings import ShapeDVConfig
from mdao_su2.config.toml_processor import load_config
from mdao_su2.geometry.ffd import add_ffd_shape_dvs, add_geometry_constraints_from_config
from mdao_su2.solver.builder import _V, SU2Builder

# Tier 0 of the refactor ladder must run in seconds, so the whole module is marked: it
# builds SU2Builder, which constructs a pysu2 driver to read the mesh. `verify.sh` uses -m "not slow", which still selects these.
pytestmark = pytest.mark.solver


CHECK_CONFIG = MANIFEST.check_totals_config
COMM = MPI.COMM_WORLD

# The FFD path and the minimum thickness values are read from the config, not from
# module constants.
CFG = load_config(CHECK_CONFIG)
FFD_FILE = CFG.ffd_file()
MIN_THICKNESS = CFG.thickness_stations

# The cfg pair is GENERATED, not tracked.
_CFG_DIR = os.path.join(tempfile.gettempdir(), f"mdao_su2_geom_chain_cfg_{COMM.bcast(os.getpid(), root=0)}")
PRIMAL_CFG = os.path.join(_CFG_DIR, CFG_NAMES[0])
ADJOINT_CFG = os.path.join(_CFG_DIR, CFG_NAMES[1])


@pytest.fixture(scope="session", autouse=True)
def geometry_chain_cfgs():
    import shutil

    from support import write_case_cfg_pair

    # Rank 0 raising inside a bare guard before a Barrier hangs the run.
    on_root(COMM, write_case_cfg_pair, _CFG_DIR, what="generate the geometry-chain cfg pair")
    yield
    COMM.Barrier()
    if COMM.rank == 0:
        shutil.rmtree(_CFG_DIR, ignore_errors=True)


# These tests take the shared scratch CWD from conftest.py; they never chdir into
# the case directory. The generated cfg pair carries an ABSOLUTE MESH_FILENAME and
# the tests pass absolute cfg paths, so a case-directory CWD would only make the
# tracked case directory SU2's OUTPUT directory.


class _GeometryOnly(om.Group):
    """dvs -> mesh -> geometry (OM_DVGEOCOMP), no scenario — exercises the pyGeo
    half of the chain (embed, shape DVs, constraints) with NO SU2 solve."""

    def initialize(self):
        self.options.declare("builder", recordable=False)
        self.options.declare("constraints", types=bool, default=False)

    def setup(self):
        b = self.options["builder"]
        self._b = b
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])
        self.add_subsystem("mesh", b.get_mesh_coordinate_subsystem())
        self.add_subsystem("geometry", OM_DVGEOCOMP(file=FFD_FILE, type="ffd"))
        self.connect(f"mesh.{_V.Mesh.COORDINATES}", f"geometry.{_V.Geometry.COORDINATES_INPUT}")

    def configure(self):
        n_shape, _counts = add_ffd_shape_dvs(self.geometry, self._b, ShapeDVConfig())
        if self.options["constraints"]:
            add_geometry_constraints_from_config(self.geometry, self._b, CFG)
        self.dvs.add_output("shape", val=np.zeros(n_shape))
        self.connect("shape", "geometry.shape")


def _geometry_problem(constraints):
    b = SU2Builder(PRIMAL_CFG, ADJOINT_CFG, restart=False)
    b.initialize(COMM)
    prob = om.Problem(comm=COMM)
    prob.model = _GeometryOnly(builder=b, constraints=constraints)
    prob.setup(mode="rev")
    return prob


class TestFFDEmbedding:
    """Test 1: every wall node embeds in the FFD; zero-DV round-trip is exact."""

    def test_ffd_embedding(self, case_manifest, in_solver_cwd):
        tol = case_manifest.tolerances["embed_roundtrip_abs"]
        prob = _geometry_problem(constraints=False)
        prob.run_model()  # pyGeo only (no SU2)

        xin = prob.get_val(f"geometry.{_V.Geometry.COORDINATES_INPUT}", get_remote=True)
        xout = prob.get_val(f"geometry.{_V.Geometry.COORDINATES_OUTPUT}", get_remote=True)
        # no orphan points: pyGeo would raise on embed failure, and a dropped point
        # would leave the output size mismatched
        assert xin.size == xout.size and xin.size > 0
        err = np.abs(xin - xout).max()
        assert err <= tol, f"zero-DV embed round-trip err {err:.2e} > {tol:.0e}"


class TestConstraintBaseline:
    """Test 3: baseline geometry constraints report the RAE 2822's real geometry
    (catches station/scaling/surface-format mistakes). No SU2 solve."""

    def test_constraint_values_baseline(self, case_manifest, in_solver_cwd):
        geom = case_manifest.geometry
        prob = _geometry_problem(constraints=True)
        prob.run_model()  # pyGeo only (no SU2)

        # 35%c thickness is the airfoil's near-max. Station 0 of the n_chord=2
        # group sits exactly at x=0.35 (indices 0 and 2 = the two spans).
        t35_ref = geom["thickness_35c"]
        t35_rel = geom["thickness_35c_rel"]
        t35 = prob.get_val("geometry.thick_35c", get_remote=True)
        t35_station0 = float(t35[0])
        assert abs(t35_station0 - t35_ref) <= t35_rel * t35_ref, (
            f"35%c thickness {t35_station0:.5f} not within {t35_rel:.0%} of "
            f"{t35_ref}c (scaled=False absolute t/c, case-manifest truth)"
        )

        # every configured station's baseline thickness must clear its own minimum, else
        # the baseline already violates the design constraint (station/bound error)
        for x, tmin in MIN_THICKNESS.items():
            name = f"thick_{int(round(x * 100)):02d}c"
            vals = prob.get_val(f"geometry.{name}", get_remote=True)
            assert float(vals[0]) >= tmin, f"{name} baseline station-0 {float(vals[0]):.5f} < minimum {tmin}"

        # volume + LE-radius rails report 1.0 at baseline (ratio to baseline)
        atol = geom["constraint_baseline_abs"]
        assert abs(float(prob.get_val("geometry.volcon", get_remote=True)[0]) - 1.0) <= atol
        assert np.allclose(prob.get_val("geometry.rcon", get_remote=True), 1.0, atol=atol)
