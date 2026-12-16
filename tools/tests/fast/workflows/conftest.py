"""Fixtures shared by the task tests."""

import pytest

from mdao_su2.workflows.tasks import runner as T


@pytest.fixture(autouse=True)
def _geometry_preflight(monkeypatch):
    monkeypatch.setattr(
        "mdao_su2.workflows.verification.geometry_check.check_geometry", lambda *args, **kwargs: {"status": "PASS"}
    )


@pytest.fixture
def quiet_console(monkeypatch):
    """``SolverConsole`` redirects fd 1; a no-op keeps pytest's capture sane."""

    class _Null:
        terminal = None

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def solver_output(self):
            from contextlib import nullcontext

            return nullcontext()

    monkeypatch.setattr(T, "SolverConsole", _Null)
