"""MPI collective contracts: rank-0 writes, broadcasts, and raising together."""

import faulthandler

import numpy as np
import openmdao.api as om
import pytest
from mpi4py import MPI
from support import FakeComm

from mdao_su2.base.mpi import on_root, raise_together

pytestmark = pytest.mark.mpi


# Merged from mpi/test_mpi_collective.py
"""Tests for mdao_su2.base.mpi — serial + MPI. Serial tests run under plain pytest;"""


def _boom():
    raise RuntimeError("bang")


def _raise_value_error():
    raise ValueError("custom error in fn")


def _rank0_boom():
    raise RuntimeError("rank0 boom")


def _run_collective_rows(rows):
    """Run each row on every rank in the same order; report rank-local failures after the last row.

    A discrepancy must not end a rank early: its peers would wait forever at the next collective.
    """
    failures = []
    for name, row in rows:
        try:
            row()
        except (Exception, pytest.fail.Exception) as exc:
            failures.append(f"{name}: {exc!r}")
    assert not failures, failures


def _serial_on_root_success():
    assert on_root(FakeComm(), lambda x: x * 2, 21, what="double") == 42


def _serial_on_root_failure():
    with pytest.raises(RuntimeError, match="bang"):
        on_root(FakeComm(), _boom, what="boom test")


def _serial_on_root_custom_error():
    with pytest.raises(ValueError, match="custom"):
        on_root(FakeComm(), _raise_value_error, what="custom", error=ValueError)


def test_on_root_serial():
    """A serial caller gets the result and the arguments; failures wrap with the default or custom error."""
    rows = [
        ("success", _serial_on_root_success),
        ("failure", _serial_on_root_failure),
        ("custom-error", _serial_on_root_custom_error),
    ]
    _run_collective_rows(rows)


def _serial_raise_together_failure():
    with pytest.raises(RuntimeError, match="bad mesh"):
        raise_together(FakeComm(), "bad mesh")


def _serial_raise_together_custom_error():
    with pytest.raises(ValueError, match="schema"):
        raise_together(FakeComm(), "schema error", error=ValueError)


def test_raise_together_serial():
    """A serial caller continues without failure and raises the default or custom error with it."""
    rows = [
        ("no-failure", lambda: raise_together(FakeComm(), None)),
        ("failure", _serial_raise_together_failure),
        ("custom-error", _serial_raise_together_custom_error),
    ]
    _run_collective_rows(rows)


try:
    from mpi4py import MPI

    _HAS_MPI = True
except ImportError:
    _HAS_MPI = False
mpi = pytest.mark.skipif(not _HAS_MPI, reason="mpi4py not available")


def _mpi_on_root_success():
    comm = MPI.COMM_WORLD
    assert on_root(comm, lambda: comm.rank, what="rank check") == 0


def _mpi_on_root_failure():
    """Rank 0 raises inside fn; ALL ranks must get the exception."""
    with pytest.raises(RuntimeError, match="rank0 boom"):
        on_root(MPI.COMM_WORLD, _rank0_boom, what="mpi boom")


def _mpi_on_root_broadcast():
    """The return value from rank 0 reaches every rank."""
    assert on_root(MPI.COMM_WORLD, lambda: {"key": "value"}, what="dict broadcast") == {"key": "value"}


@mpi
def test_on_root_mpi():
    rows = [
        ("success", _mpi_on_root_success),
        ("root-failure", _mpi_on_root_failure),
        ("result-broadcast", _mpi_on_root_broadcast),
    ]
    _run_collective_rows(rows)


def _mpi_raise_together_one_rank_fails():
    """Only rank 0 has a failure; EVERY rank must raise."""
    comm = MPI.COMM_WORLD
    failure = "rank 0 found a problem" if comm.rank == 0 else None
    with pytest.raises(RuntimeError, match="rank 0 found a problem"):
        raise_together(comm, failure)


def _mpi_raise_together_all_fail():
    comm = MPI.COMM_WORLD
    with pytest.raises(RuntimeError, match="everyone"):
        raise_together(comm, f"everyone (rank {comm.rank})")


@mpi
def test_raise_together_mpi():
    rows = [
        ("all-ok", lambda: raise_together(MPI.COMM_WORLD, None)),
        ("one-rank-fails", _mpi_raise_together_one_rank_fails),
        ("all-ranks-fail", _mpi_raise_together_all_fail),
    ]
    _run_collective_rows(rows)


# Merged from mpi/test_mpi_parallel_failure.py
"""Parallel failure propagation tests. MPI tests requiring ``mpirun -np 4 python -m
pytest tools/tests/test_parallel_failure.py``."""


try:
    from mpi4py import MPI

    _HAS_MPI = MPI.COMM_WORLD.size >= 4
except ImportError:
    _HAS_MPI = False
needs_four_ranks = pytest.mark.skipif(not _HAS_MPI, reason="needs mpirun -np 4+")
_TIMEOUT = 30


class _FailForwardComp(om.ExplicitComponent):
    """Fake component that raises AnalysisError on one sub-comm."""

    def initialize(self):
        self.options.declare("fail", types=bool, default=False)

    def setup(self):
        self.add_input("x", val=1.0)
        self.add_output("y", val=1.0)
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        if self.options["fail"]:
            raise om.AnalysisError("intentional forward failure")
        outputs["y"] = inputs["x"] * 2.0


class _FailOnRootOnlyComp(om.ExplicitComponent):
    """Raises only on sub-comm rank 0, simulating pre-fix behavior. Uses ``on_root`` to
    make it collective so all ranks raise together instead of hanging."""

    def setup(self):
        self.add_input("x", val=1.0)
        self.add_output("y", val=1.0)
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        from mdao_su2.base.mpi import on_root

        def _might_fail():
            raise RuntimeError("root-only boom")

        on_root(self.comm, _might_fail, what="root-only op", error=om.AnalysisError)
        outputs["y"] = inputs["x"] * 2.0


_N_DV = 3


class _NaNReverseComp(om.ExplicitComponent):
    """Produces NaN derivatives on one sub-comm, simulating adjoint poison."""

    def initialize(self):
        self.options.declare("poison", types=bool, default=False)

    def setup(self):
        self.add_input("x", val=np.ones(_N_DV))
        self.add_output("y", val=1.0)

    def compute(self, inputs, outputs):
        outputs["y"] = np.sum(inputs["x"]) * 2.0

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode):
        if mode == "rev" and "x" in d_inputs and ("y" in d_outputs):
            if self.options["poison"]:
                d_inputs["x"] += float("nan")
            else:
                d_inputs["x"] += d_outputs["y"] * 2.0


@needs_four_ranks
def test_analysis_error_propagates():
    """AnalysisError on one sub-comm propagates to all ranks via ParallelGroup."""
    faulthandler.dump_traceback_later(_TIMEOUT, exit=True)
    try:
        prob = om.Problem(comm=MPI.COMM_WORLD)
        par = prob.model.add_subsystem("par", om.ParallelGroup())
        par.add_subsystem("good", _FailForwardComp(fail=False))
        par.add_subsystem("bad", _FailForwardComp(fail=True))
        prob.setup()
        with pytest.raises(om.AnalysisError):
            prob.run_model()
    finally:
        faulthandler.cancel_dump_traceback_later()


@needs_four_ranks
def test_root_only_exception_no_hang():
    """Root-only exception wrapped with on_root does NOT hang."""
    faulthandler.dump_traceback_later(_TIMEOUT, exit=True)
    try:
        prob = om.Problem(comm=MPI.COMM_WORLD)
        par = prob.model.add_subsystem("par", om.ParallelGroup())
        par.add_subsystem("boom", _FailOnRootOnlyComp())
        par.add_subsystem("ok", _FailForwardComp(fail=False))
        prob.setup()
        with pytest.raises(om.AnalysisError):
            prob.run_model()
    finally:
        faulthandler.cancel_dump_traceback_later()


def _nan_reverse_problem():
    """A ParallelGroup whose ``dirty`` member poisons its reverse pass."""
    prob = om.Problem(comm=MPI.COMM_WORLD)
    model = prob.model
    par = model.add_subsystem("par", om.ParallelGroup())
    par.add_subsystem("clean", _NaNReverseComp(poison=False))
    par.add_subsystem("dirty", _NaNReverseComp(poison=True))
    model.add_subsystem("ivc", om.IndepVarComp("x", val=np.ones(_N_DV)), promotes=["*"])
    model.connect("x", "par.clean.x")
    model.connect("x", "par.dirty.x")
    model.add_design_var("x")
    model.add_objective("par.clean.y")
    model.add_constraint("par.dirty.y", lower=0.0)
    prob.setup(mode="rev", force_alloc_complex=False)
    prob.run_model()
    return prob


@needs_four_ranks
def test_nan_reverse_no_hang():
    """NaN-poisoned derivatives on one sub-comm do not hang compute_totals."""
    faulthandler.dump_traceback_later(_TIMEOUT, exit=True)
    try:
        prob = _nan_reverse_problem()
        totals = prob.compute_totals(of=["par.dirty.y"], wrt=["x"])
        assert totals["par.dirty.y", "x"].shape == (1, _N_DV)
    finally:
        faulthandler.cancel_dump_traceback_later()


@needs_four_ranks
@pytest.mark.xfail(
    strict=True,
    reason="OpenMDAO 3.45.0: a NaN partial produced inside a ParallelGroup member is discarded by the reverse reduction. A collective failure flag is required; this remains an independent OpenMDAO behavior probe.",
)
def test_nan_reaches_totals():
    """The contract: a poisoned reverse pass must show up in the totals."""
    faulthandler.dump_traceback_later(_TIMEOUT, exit=True)
    try:
        prob = _nan_reverse_problem()
        dy_dx = prob.compute_totals(of=["par.dirty.y"], wrt=["x"])["par.dirty.y", "x"]
        assert np.any(np.isnan(dy_dx)), f"Expected NaN in dirty totals, got {dy_dx}"
    finally:
        faulthandler.cancel_dump_traceback_later()


@needs_four_ranks
def test_snapshot_writes_are_collective_safe(tmp_path, monkeypatch):
    """A rank-0 failure inside the snapshot writer raises everywhere, not hangs."""
    import types

    from mdao_su2.records.output import geometry_artifacts as results
    from mdao_su2.records.output.driver_recording import write_snapshot
    from mdao_su2.records.output.run_directory import RunDir

    comm = MPI.COMM_WORLD
    cfg = types.SimpleNamespace(
        points=[types.SimpleNamespace(id="pt0", mach=0.74)],
        weights=[1.0],
        name="fake",
        execution=types.SimpleNamespace(task="run_driver"),
        optimizer=types.SimpleNamespace(name="SLSQP"),
    )

    def fail_makedirs(*_args, **_kwargs):
        raise OSError("injected snapshot write failure")

    monkeypatch.setattr(results.os, "makedirs", fail_makedirs)
    rd = RunDir(run_id="collective", root=str(tmp_path / "run"))
    faulthandler.dump_traceback_later(_TIMEOUT, exit=True)
    try:
        with pytest.raises(Exception, match="write evaluation"):
            write_snapshot(rd, cfg, "calls/call_0000", comm=comm, call=0, status="pending", cds=[0.02], fields="none")
    finally:
        faulthandler.cancel_dump_traceback_later()
    comm.Barrier()
