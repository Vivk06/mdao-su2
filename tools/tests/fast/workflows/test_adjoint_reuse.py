"""Unit tests for ``model/adjoint_cache.py``: one adjoint per (functional, design)."""

import numpy as np

from mdao_su2.workflows.model.adjoint_cache import reuse_adjoints


class _Component:
    """The surface ``solver_components`` and ``reuse_adjoints`` touch."""

    comm = None

    def __init__(self):
        self.options = {"adjoint_cfg": "a.cfg", "primal_cfg": "p.cfg"}
        self.calls = []

    def _run_adjoint(self, functional, inputs):
        self.calls.append(functional)
        return np.full(4, float(len(self.calls))), 0.5


class _Model:
    def __init__(self, component):
        self.component = component

    def system_iter(self, include_self=True, recurse=True):
        return iter([self.component])


def _inputs(shift=0.0):
    return {"x_aero": np.arange(4.0) + shift, "alpha": np.array([1.0])}


def test_adjoint_cache_hit_copy_invalidation_and_restoration():
    """A repeated design is solved once and copied; a new design invalidates; exit restores the methods."""
    comp = _Component()
    with reuse_adjoints(_Model(comp)) as counts:
        first = comp._run_adjoint("DRAG", _inputs())
        second = comp._run_adjoint("DRAG", _inputs())
        second[0][:] = -1.0
        third = comp._run_adjoint("DRAG", _inputs())
    assert comp.calls == ["DRAG"]
    np.testing.assert_array_equal(first[0], third[0])
    assert second[0] is not first[0] and third[0] is not first[0]
    assert counts == {"solved": 1, "reused": 2}

    comp = _Component()
    with reuse_adjoints(_Model(comp)) as counts:
        comp._run_adjoint("DRAG", _inputs())
        comp._run_adjoint("DRAG", _inputs(1.0))
        comp._run_adjoint("DRAG", _inputs())
    assert comp.calls == ["DRAG"] * 3
    assert counts == {"solved": 3, "reused": 0}

    comp = _Component()
    with reuse_adjoints(_Model(comp)):
        assert "_run_adjoint" in comp.__dict__
    assert "_run_adjoint" not in comp.__dict__
    comp._run_adjoint("DRAG", _inputs())
    comp._run_adjoint("DRAG", _inputs())
    assert comp.calls == ["DRAG", "DRAG"]


def test_an_extension_functional_does_not_share_an_entry_with_its_placeholder(monkeypatch):
    import wall_force_extension

    from mdao_su2.config.extension_api import load_extensions
    from mdao_su2.solver.response_catalog import lookup

    wall_force_extension.install(monkeypatch)
    registry = load_extensions(["wall_force"], [])
    comp = _Component()
    comp._run_response_adjoint = lambda record, inputs: (comp.calls.append(record.functional), (np.zeros(4), 0.0))[1]
    with reuse_adjoints(_Model(comp)) as counts:
        comp._run_response_adjoint(lookup("force_x"), _inputs())
        comp._run_response_adjoint(lookup("wall_force", registry=registry), _inputs())
    assert comp.calls == ["FORCE_X", "WALL_FORCE"]
    assert counts == {"solved": 2, "reused": 0}
