"""Shared pytest configuration for mdao-su2-dev tests. MPI output control: under mpirun, only
rank 0 prints pytest output."""

# OPENMDAO_REPORTS must be set BEFORE OpenMDAO is first imported: building an om.Problem
# otherwise drops a `<name>_out/reports/` tree into the process CWD, which for anything run from the repo root means run artifacts in the source tree. `run/task.py` has always done this; every other entry point that reaches OpenMDAO needs it too.
import os

os.environ.setdefault("OPENMDAO_REPORTS", "0")
import importlib.util
import shutil
import sys

import pytest

_devnull = None


def pytest_configure(config):
    global _devnull

    # Markers are declared in pyproject.toml [tool.pytest.ini_options] under
    # --strict-markers; registering them here as well would mask a typo'd marker.

    try:
        from mpi4py import MPI

        rank = MPI.COMM_WORLD.Get_rank()
        size = MPI.COMM_WORLD.Get_size()
    except ImportError:
        rank = 0
        size = 1

    config._mpi_rank = rank
    config._mpi_size = size

    if rank != 0 and size > 1:
        _devnull = open(os.devnull, "w")
        sys.stdout = _devnull
        sys.stderr = _devnull
        config.option.verbose = -1
        config.option.tbstyle = "no"
        config.option.no_header = True


def pytest_unconfigure(config):
    global _devnull
    if _devnull is not None:
        _devnull.close()
        _devnull = None


# Every case-specific value comes from a fixture.  `MDAO_SU2_TEST_CASE=<name>`
# selects any discovered fixture without a code-side registry. Importing support here,
# on every rank, keeps its module-level openmdao import symmetric under mpirun.
from support import MANIFEST, TASK_CLI  # noqa: E402  (tools/tests/ is on sys.path)

CASE = MANIFEST.case_dir


def solver_scratch_dir(comm=None):
    """A CWD for solver tests that is inside the output purview."""
    pid = os.getpid() if comm is None else comm.bcast(os.getpid(), root=0)
    work = os.path.join(CASE, "output", f"_tests_{pid}", "work")
    if comm is None or comm.rank == 0:
        os.makedirs(work, exist_ok=True)
        # STATUS makes it a normal run directory, and a stray one left by a
        # killed test run is self-describing.
        with open(os.path.join(work, os.pardir, "STATUS"), "w") as f:
            f.write("RUNNING\n")
    if comm is not None:
        comm.Barrier()
    return work


def drop_solver_scratch_dir(work, comm=None):
    """Remove a `solver_scratch_dir` tree.  Safe to call on every rank."""
    if comm is not None:
        comm.Barrier()
    if comm is None or comm.rank == 0:
        # ignore_errors: this sits between barriers in the callers, so a raise
        # here would hang every other rank instead of failing a test.
        shutil.rmtree(os.path.dirname(work), ignore_errors=True)
    if comm is not None:
        comm.Barrier()


@pytest.fixture(scope="session")
def solver_cwd():
    """Session-scoped scratch CWD under the case's ``output/``."""
    from mpi4py import MPI

    work = solver_scratch_dir(MPI.COMM_WORLD)
    yield work
    drop_solver_scratch_dir(work, MPI.COMM_WORLD)


@pytest.fixture
def in_solver_cwd(solver_cwd):
    """Run the test body from the scratch work directory. NOT autouse, and not a chdir
    into the case directory."""
    orig = os.getcwd()
    os.chdir(solver_cwd)
    yield solver_cwd
    os.chdir(orig)


# ------------------------------------------------ case fixtures


@pytest.fixture(scope="session")
def case_manifest():
    """The active case's measured reference record."""
    return MANIFEST


@pytest.fixture(scope="session")
def case_dir(case_manifest):
    """Absolute path to the active case's ``tools/tests/data/<name>/`` directory."""
    return case_manifest.case_dir


@pytest.fixture
def task_cli():
    """A fresh copy of the ``run/task.py`` module, so a test may patch its entry point."""
    spec = importlib.util.spec_from_file_location("task_cli", TASK_CLI)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Print a clear PASS/FAIL banner on rank 0 only."""
    rank = getattr(config, "_mpi_rank", 0)
    size = getattr(config, "_mpi_size", 1)

    if rank != 0:
        return

    stats = terminalreporter.stats
    passed = len(stats.get("passed", []))
    failed = len(stats.get("failed", []))
    errors = len(stats.get("error", []))
    skipped = len(stats.get("skipped", []))
    total = passed + failed + errors + skipped

    np_tag = f" (np={size})" if size > 1 else ""
    sep = "=" * 60

    terminalreporter.write_line("")
    terminalreporter.write_line(sep)

    if failed == 0 and errors == 0:
        terminalreporter.write_line(f"  PASS  --  {passed}/{total} passed, {skipped} skipped{np_tag}", green=True)
    else:
        terminalreporter.write_line(
            f"  FAIL  --  {failed} failed, {errors} errors, {passed} passed, {skipped} skipped{np_tag}", red=True
        )
        for report in stats.get("failed", []):
            terminalreporter.write_line(f"    FAILED: {report.nodeid}", red=True)
        for report in stats.get("error", []):
            terminalreporter.write_line(f"    ERROR:  {report.nodeid}", red=True)

    terminalreporter.write_line(sep)
    terminalreporter.write_line("")
