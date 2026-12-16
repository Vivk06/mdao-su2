"""Parallel-point equivalence test."""

import os

import pytest

from mdao_su2.base.repository import REPO

pytestmark = pytest.mark.solver


# ------------------------------------------------------------------ 5d Parallel-point
# equivalence test: sequential vs MultipointParallel. Must be run with mpirun -np 4 (or higher).


@pytest.mark.slow
class TestParallelEqualsSequential:
    """MultipointParallel produces identical results to sequential
    Multipoint."""

    def test_parallel_equals_sequential(self, in_solver_cwd):
        import numpy as np
        from mpi4py import MPI

        comm = MPI.COMM_WORLD

        if comm.size < 4:
            pytest.skip(f"Need mpirun -np >= 4, got {comm.size}")
        ranks_per_point = comm.size // 4

        # The four points come from
        # the config, and `parallel_points` is an override rather than a keyword.
        from mdao_su2.config.toml_processor import load_config
        from mdao_su2.solver.cfg_file import generate_point_cfgs
        from mdao_su2.workflows.model.problem import build_problem

        cfg_path = os.path.join(REPO, "tools", "tests", "data", "rae2822", "input", "configs", "run_mp4.toml")
        SCENARIO_NAMES = [p.id for p in load_config(cfg_path, comm=comm).points]
        MACH_POINTS = [p.mach for p in load_config(cfg_path, comm=comm).points]
        N_POINTS = len(SCENARIO_NAMES)

        # One shared scratch CWD for every rank inside the output purview;
        # SU2 opens the cfgs relative to it.
        work = os.path.join(in_solver_cwd, "mp_par_cfg")

        def _eval(parallel):
            # Cold: the three evaluations share one CWD, and run_mp4.toml warm-starts,
            # so each would otherwise restart from the previous one's solution.
            cfg = load_config(
                cfg_path, {"execution.parallel_points": parallel, "restart.warm_start.primal": False}, comm=comm
            )
            point_cfgs = generate_point_cfgs(cfg, work, comm=comm, relative_to=in_solver_cwd)
            prob = build_problem(cfg, point_cfgs, comm=comm)
            prob.setup(mode="rev")
            prob.run_model()
            pfx = prob.model._scenario_prefix
            cls = [float(prob.get_val(f"{pfx}{s}.C_L", get_remote=True)[0]) for s in SCENARIO_NAMES]
            cds = [float(prob.get_val(f"{pfx}{s}.C_D", get_remote=True)[0]) for s in SCENARIO_NAMES]
            obj = float(prob.get_val("obj_comb.obj")[0])
            prob.cleanup()
            return cls, cds, obj

        seq_cl, seq_cd, seq_obj = _eval(parallel=False)
        par_cl1, par_cd1, par_obj1 = _eval(parallel=True)
        par_cl2, par_cd2, par_obj2 = _eval(parallel=True)

        rank0 = comm.rank == 0
        if rank0:
            print(f"\n[5d gate] np={comm.size} ({ranks_per_point} rank(s)/point) — seq vs parallel:")
            for i in range(N_POINTS):
                print(
                    f"  pt{i} M={MACH_POINTS[i]:.2f}: "
                    f"seq C_L={seq_cl[i]:.8f} par C_L={par_cl1[i]:.8f} "
                    f"seq C_D={seq_cd[i]:.8f} par C_D={par_cd1[i]:.8f}"
                )
            print(f"  obj: seq={seq_obj:.10f} par={par_obj1:.10f}")

        # Finiteness: a partition fault (size-0 surface) would surface as
        # NaN/garbage identically in both runs; equality alone would not catch it.
        for i in range(N_POINTS):
            assert np.isfinite(par_cl1[i]) and np.isfinite(par_cd1[i]), (
                f"pt{i} parallel coefficient not finite: C_L={par_cl1[i]} C_D={par_cd1[i]}"
            )
        assert np.isfinite(par_obj1), f"parallel obj not finite: {par_obj1}"

        # Sequential solves each point on every rank, parallel on comm.size//4:
        # the partition differs, which moves converged coefficients by ~5e-8.
        # 1e-6 stays far below the closest pair of points (C_D 5.1e-4 apart),
        # so a misrouted or swapped point still fails; determinism stays exact.
        tol = 1e-6
        for i in range(N_POINTS):
            assert abs(seq_cl[i] - par_cl1[i]) <= tol, f"pt{i} C_L mismatch: seq={seq_cl[i]:.10e} par={par_cl1[i]:.10e}"
            assert abs(seq_cd[i] - par_cd1[i]) <= tol, f"pt{i} C_D mismatch: seq={seq_cd[i]:.10e} par={par_cd1[i]:.10e}"
        assert abs(seq_obj - par_obj1) <= tol, f"obj mismatch: seq={seq_obj:.10e} par={par_obj1:.10e}"

        for i in range(N_POINTS):
            assert par_cl1[i] == par_cl2[i], f"pt{i} C_L non-deterministic: {par_cl1[i]} vs {par_cl2[i]}"
            assert par_cd1[i] == par_cd2[i], f"pt{i} C_D non-deterministic: {par_cd1[i]} vs {par_cd2[i]}"
        assert par_obj1 == par_obj2, f"obj non-deterministic: {par_obj1} vs {par_obj2}"

        if rank0:
            print("[5d gate] PASS — parallel == sequential, deterministic")
