"""SU2AeroComp: compute parity, check_totals gate, warm start,
AnalysisError on divergence, serial/parallel coefficient consistency."""

import os
import shutil
import tempfile

import openmdao.api as om
import pytest
from mpi4py import MPI
from support import CFG_NAMES

from mdao_su2.base.mpi import on_root
from mdao_su2.solver.aero_comp import SU2AeroComp
from mdao_su2.solver.cfg_file import substitute

# Tier 0 of the refactor ladder must run in seconds, so the whole module is marked: it
# launches full SU2 solves. `verify.sh` uses -m "not slow", which still selects these.
pytestmark = pytest.mark.solver


COMM = MPI.COMM_WORLD

# No cfg template is tracked: the pair is GENERATED from
# `tools/tests/data/rae2822/input/configs/run_sp.toml` into a session-scoped temp directory. Absolute paths, because these tests chdir between the case directory and a scratch dir and a generated cfg no longer sits at a fixed depth from anything. The directory name is BROADCAST, not computed per rank: a per-rank os.getpid() would have rank 0 write a pair the other ranks never find.
_CFG_DIR = os.path.join(tempfile.gettempdir(), f"mdao_su2_aero_comp_cfg_{COMM.bcast(os.getpid(), root=0)}")
PRIMAL_CFG = os.path.join(_CFG_DIR, CFG_NAMES[0])
ADJOINT_CFG = os.path.join(_CFG_DIR, CFG_NAMES[1])


@pytest.fixture(scope="session", autouse=True)
def aero_comp_cfgs():
    """Emit the cfg pair once per session (rank 0 writes; all ranks wait)."""
    from support import write_case_cfg_pair

    # on_root, not a bare rank-0 block before a Barrier -- if rank 0
    # raises there, every other rank hangs at the barrier forever.
    on_root(COMM, write_case_cfg_pair, _CFG_DIR, what="generate the aero-comp cfg pair")
    yield
    COMM.Barrier()
    if COMM.rank == 0:
        shutil.rmtree(_CFG_DIR, ignore_errors=True)


def _bare_problem(restart, primal_cfg=PRIMAL_CFG, comm=None):
    prob = om.Problem(comm=COMM if comm is None else comm)
    prob.model.add_subsystem(
        "aero", SU2AeroComp(primal_cfg=primal_cfg, adjoint_cfg=ADJOINT_CFG, restart=restart), promotes=["*"]
    )
    prob.setup(mode="rev")
    return prob


class TestComputeMatchesReference:
    """Component cold-start C_L/C_D match the standalone reference values."""

    def test_compute_matches_reference(self, case_manifest, in_solver_cwd):
        ref_cl = case_manifest.coefficients["C_L"]
        ref_cd = case_manifest.coefficients["C_D"]
        tol = case_manifest.tolerances["component_rel"]

        prob = _bare_problem(restart=False)
        prob.run_model()
        cl = float(prob.get_val("C_L")[0])
        cd = float(prob.get_val("C_D")[0])

        assert abs(cl - ref_cl) / ref_cl <= tol, f"C_L {cl:.10f} deviates from reference {ref_cl}"
        assert abs(cd - ref_cd) / ref_cd <= tol, f"C_D {cd:.10f} deviates from reference {ref_cd}"


class TestWarmStart:
    """Test 3: warm vs cold converge to the same answer (manifest warm_cold_abs)."""

    def test_warm_start_consistency(self, case_manifest, in_solver_cwd):
        tol = case_manifest.tolerances["warm_cold_abs"]
        if COMM.rank == 0 and os.path.exists("solution_flow.dat"):
            # missing_ok-style: a raise before the Barrier hangs the other ranks
            try:
                os.remove("solution_flow.dat")  # force the first run cold
            except OSError:
                pass
        COMM.Barrier()

        prob = _bare_problem(restart=True)
        prob.run_model()  # cold (no solution file yet)
        cd_cold = float(prob.get_val("C_D")[0])
        prob.run_model()  # warm (restarts from the copy)
        cd_warm = float(prob.get_val("C_D")[0])

        assert abs(cd_warm - cd_cold) <= tol, f"warm C_D {cd_warm:.12f} deviates from cold {cd_cold:.12f}"


class TestAnalysisError:
    """Test 4: an unconvergeable primal raises om.AnalysisError, not a crash."""

    def test_analysis_error_on_divergence(self, solver_cwd, case_dir, in_solver_cwd):
        scratch = os.path.join(solver_cwd, "_divtest")
        scratch_cfg = os.path.join(scratch, "input", "cfg", CFG_NAMES[0])

        def _build_scratch():
            if os.path.isdir(scratch):
                shutil.rmtree(scratch)
            os.makedirs(os.path.join(scratch, "input", "cfg"))
            os.symlink(os.path.join(case_dir, "input", "mesh"), os.path.join(scratch, "input", "mesh"))
            with open(PRIMAL_CFG) as f:
                content = f.read()
            # An explicit cap, not a string replace: a generated cfg whose ITER happened
            # to differ would silently leave the real 10000 in place and the test would wait for a converging solve instead of an unconvergeable one.
            content = substitute(content, {"ITER": "5"})
            with open(scratch_cfg, "w") as f:
                f.write(content)

        on_root(COMM, _build_scratch, what="build the divergence scratch dir")

        os.chdir(scratch)
        try:
            prob = _bare_problem(restart=False, primal_cfg=scratch_cfg)
            with pytest.raises(om.AnalysisError):
                prob.run_model()
        finally:
            os.chdir(solver_cwd)
            COMM.Barrier()
            if COMM.rank == 0:
                # ignore_errors: a raise here sits between two Barriers, so it
                # would hang every other rank instead of failing the test.
                shutil.rmtree(scratch, ignore_errors=True)
            COMM.Barrier()


class TestSerialParallelConsistency:
    """Integration criterion: N-rank coefficients match serial (manifest tol)."""

    def test_serial_parallel_coefficients(self, case_manifest, in_solver_cwd):
        if COMM.size == 1:
            pytest.skip("one rank: the N-rank solve would repeat the serial one")
        tol = case_manifest.tolerances["serial_parallel_abs"]

        # --- leg 1: the serial reference, produced HERE, not read from disk ---
        serial_dir = os.path.join(in_solver_cwd, f"_serial_rank{COMM.rank}")
        os.makedirs(serial_dir, exist_ok=True)
        os.chdir(serial_dir)
        try:
            prob = _bare_problem(restart=False, comm=MPI.COMM_SELF)
            prob.run_model()
            ref_cl = float(prob.get_val("C_L")[0])
            ref_cd = float(prob.get_val("C_D")[0])
        finally:
            os.chdir(in_solver_cwd)

        # Every rank ran its own serial solve; they must agree with rank 0's
        # before that value can serve as "the" serial reference.
        ref_cl, ref_cd = COMM.bcast((ref_cl, ref_cd), root=0)

        # --- leg 2: the N-rank solve, in the same invocation ---
        prob = _bare_problem(restart=False)
        prob.run_model()
        cl = float(prob.get_val("C_L")[0])
        cd = float(prob.get_val("C_D")[0])

        assert abs(cl - ref_cl) <= tol, (
            f"{COMM.size}-rank C_L {cl:.14f} != serial {ref_cl:.14f} (Δ={abs(cl - ref_cl):.2e} > {tol:.0e})"
        )
        assert abs(cd - ref_cd) <= tol, (
            f"{COMM.size}-rank C_D {cd:.14f} != serial {ref_cd:.14f} (Δ={abs(cd - ref_cd):.2e} > {tol:.0e})"
        )
