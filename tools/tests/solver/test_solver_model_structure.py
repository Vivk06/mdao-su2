#!/usr/bin/env python3
"""Tier 1: structural facts of the model under MPI that would break silently."""

import os

import numpy as np
import pytest
from support import MANIFEST

from mdao_su2.config.toml_processor import load_config

pytestmark = pytest.mark.solver


SP_CONFIG = MANIFEST.run_config


def _comm():
    from mpi4py import MPI

    return MPI.COMM_WORLD


class TestModelStructure:
    """Structural facts that hold at any N and would break silently."""

    def test_surface_node_count_matches_the_mesh(self, tmp_path_factory):
        """R2: if the surface partition changes, pyGeo point i stops mapping to node i
        and the shape derivatives are quietly permuted."""
        from mdao_su2.solver.builder import SU2Builder
        from mdao_su2.solver.cfg_file import generate_point_cfgs

        comm = _comm()
        cfg = load_config(SP_CONFIG, comm=comm)
        # Rank 0 picks the sandbox; a per-rank tmp dir would give each rank a
        # different path for the same file.
        sandbox = str(tmp_path_factory.mktemp("surface")) if comm.rank == 0 else None
        sandbox = comm.bcast(sandbox, root=0)

        # The cfg pair is GENERATED -- MESH_FILENAME already
        # names cfg.mesh_path.
        primal, adjoint = generate_point_cfgs(cfg, sandbox, comm=comm, relative_to=sandbox)[0]
        paths = [os.path.join(sandbox, primal), os.path.join(sandbox, adjoint)]
        comm.Barrier()

        b = SU2Builder(*paths, wall_marker=cfg.case.wall_single, restart=False)
        cwd = os.getcwd()
        try:
            os.chdir(sandbox)
            b.initialize(comm)
        finally:
            os.chdir(cwd)

        n_wall = MANIFEST.mesh_fingerprint["n_wall_elements"]
        assert b.n_nodes == n_wall, f"{MANIFEST.markers['wall']} marker has {b.n_nodes} nodes, expected {n_wall}"
        assert b.ndim == cfg.case.ndim
        assert np.asarray(b.x_ref).size == b.n_nodes * b.ndim
