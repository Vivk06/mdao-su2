"""Builder selection and reverse-mode setup.

Every derivative runs in reverse mode. The table samples ``select_builder``
by capability factor: the 2D single-marker standard-output path keeps the
frozen ``SU2Builder``; a 3D wall, a multi-marker wall or catalog responses
take the reverse-only ``ResponseSU2Builder``.
"""

from types import SimpleNamespace

from mdao_su2.config.checks.task import select_builder

# Columns: id, (ndim, walls, responses, parallel), expected builder. The parallel row has two points,
# the least a parallel-points run accepts.
ROWS = [
    ("capable", (2, 1, (), False), "SU2Builder"),
    ("3d", (3, 1, (), False), "ResponseSU2Builder"),
    ("multi-marker", (2, 2, (), False), "ResponseSU2Builder"),
    ("responses", (2, 1, ("efficiency",), False), "ResponseSU2Builder"),
    ("parallel", (2, 1, (), True), "SU2Builder"),
]


def _cfg(ndim, walls, responses, parallel, task="check_totals"):
    return SimpleNamespace(
        case=SimpleNamespace(ndim=ndim, is_multi_marker_wall=walls > 1),
        points=[SimpleNamespace(id=f"pt{i}", responses=responses) for i in range(2 if parallel else 1)],
        n_points=2 if parallel else 1,
        remesh=SimpleNamespace(enabled=False),
        execution=SimpleNamespace(task=task, parallel_points=parallel),
        geometry=SimpleNamespace(parameterization="ffd"),
    )


def test_builder_is_selected_by_capability():
    for name, factors, builder_name in ROWS:
        assert select_builder(_cfg(*factors)).__name__ == builder_name, name


def test_build_problem_sets_up_reverse_mode(monkeypatch):
    """OpenMDAO is always set up in rev mode."""
    from mdao_su2.workflows.model import problem as M

    calls = []

    class _Problem:
        def __init__(self, comm=None):
            self.model = None

        def setup(self, mode):
            calls.append(mode)

    monkeypatch.setattr(M.om, "Problem", _Problem)
    monkeypatch.setattr(M, "TopOpt", lambda **kwargs: None)
    for parallel in (True, False):
        M.build_problem(_cfg(2, 1, (), parallel), [], comm=object())
    assert calls == ["rev", "rev"]
