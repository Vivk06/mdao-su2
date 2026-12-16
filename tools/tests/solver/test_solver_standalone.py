"""Standalone solver scripts: primal coefficients, adjoint-vs-FD, objective switch."""

import math
import os
import shutil
import tempfile

import numpy as np
import pytest

from diagnostics.standalone.steady_adjoint import ensure_primal_solution, run_adjoint_one
from diagnostics.standalone.steady_primal import run_primal
from mdao_su2.base.mpi import on_root

# Tier 0 of the refactor ladder must run in seconds, so the whole module is marked: it
# launches full SU2 solves. `verify.sh` uses -m "not slow", which still selects these.
pytestmark = pytest.mark.solver


def _get_comm():
    try:
        from mpi4py import MPI

        return MPI.COMM_WORLD
    except ImportError:
        return None


# No cfg template is tracked: the pair is GENERATED from
# `tools/tests/data/rae2822/input/configs/run_sp.toml` into a session-scoped temp directory. ABSOLUTE paths, and a temp directory rather than the case tree, because the slow tests below `edit_cfg` these files -- against the tracked templates that would leave tracked input files modified (a test run left CONV_RESIDUAL_MINVAL= -8 and CFL_ADAPT= YES behind in a tracked input file).
_COMM = _get_comm()
_CFG_DIR = os.path.join(
    tempfile.gettempdir(),
    "mdao_su2_standalone_cfg_%d" % (os.getpid() if _COMM is None else _COMM.bcast(os.getpid(), root=0)),
)
from support import CFG_NAMES  # noqa: E402  -- the case's cfg basenames

PRIMAL_CFG = os.path.join(_CFG_DIR, CFG_NAMES[0])
ADJOINT_CFG = os.path.join(_CFG_DIR, CFG_NAMES[1])


@pytest.fixture(autouse=True)
def standalone_cfgs():
    """A FRESH cfg pair before every test; rank 0 writes, all ranks wait."""
    from support import write_case_cfg_pair

    if _COMM is None:
        write_case_cfg_pair(_CFG_DIR)
    else:
        # A bare `if rank == 0:` before a Barrier deadlocks every other rank if
        # rank 0 raises -- it never arrives at the barrier and they wait forever. on_root catches, broadcasts, and every rank raises together; its bcast is the synchronisation, so no separate Barrier is needed.
        on_root(_COMM, write_case_cfg_pair, _CFG_DIR, what="generate the standalone cfg pair")
    yield


@pytest.fixture(autouse=True, scope="session")
def standalone_cfg_dir_cleanup():
    yield
    if _COMM is not None:
        _COMM.Barrier()
    if _COMM is None or _COMM.rank == 0:
        shutil.rmtree(_CFG_DIR, ignore_errors=True)


class TestPrimalCoefficients:
    """Test 1: Primal on committed mesh reproduces the manifest C_L/C_D within 1%."""

    def test_primal_converges(self, case_manifest, in_solver_cwd):
        comm = _get_comm()
        ref_cl = case_manifest.coefficients["C_L"]
        ref_cd = case_manifest.coefficients["C_D"]
        tol = case_manifest.tolerances["standalone_rel"]
        cl, cd, driver = run_primal(PRIMAL_CFG, comm=comm)
        driver.Finalize()

        assert not math.isnan(cl), "C_L is NaN — primal diverged"
        assert not math.isnan(cd), "C_D is NaN — primal diverged"
        assert abs(cl - ref_cl) / ref_cl <= tol, f"C_L = {cl:.6f} deviates >{tol:.1%} from reference {ref_cl}"
        assert abs(cd - ref_cd) / ref_cd <= tol, f"C_D = {cd:.6f} deviates >{tol:.1%} from reference {ref_cd}"


class TestObjectiveSwitch:
    """Test 3: DRAG and LIFT adjoint sensitivity fields are not identical."""

    def test_objective_switch(self, in_solver_cwd):
        comm = _get_comm()

        # Need primal solution first
        cl, cd, driver = run_primal(PRIMAL_CFG, comm=comm)
        driver.Finalize()
        ensure_primal_solution()

        drag_sens, _, _, drv = run_adjoint_one(ADJOINT_CFG, "DRAG", comm=comm)
        drv.Finalize()

        lift_sens, _, _, drv = run_adjoint_one(ADJOINT_CFG, "LIFT", comm=comm)
        drv.Finalize()

        # Sensitivity arrays are rank-local: a rank owning no AIRFOIL
        # nodes has shape (0, 2). Reduce the max diff across ranks.
        local_diff = 0.0 if drag_sens.size == 0 else float(np.abs(drag_sens - lift_sens).max())
        if comm is not None:
            from mpi4py import MPI

            diff = comm.allreduce(local_diff, op=MPI.MAX)
        else:
            diff = local_diff
        assert diff > 1e-12, (
            f"DRAG and LIFT sensitivity fields are identical (max diff = {diff}). "
            "Objective selection may not be working."
        )
