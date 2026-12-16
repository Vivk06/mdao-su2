"""The toggle registry contract."""

import io
import json
from contextlib import redirect_stdout

import pytest
from support import RAE_MESH_REL, RAE_REL, RAE_SP

from mdao_su2.base.errors import ConfigError
from mdao_su2.config import feature_switches as T
from mdao_su2.config.run_settings import RunConfig
from mdao_su2.config.toml_processor import load_config

SP = RAE_SP
RUN_PATHS = {t.path for t in T.RUN}


def _set(data, dotted, value):
    node = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _synthetic(**tables):
    """A synthetic RAE run with every block off; ``tables`` are merged on top."""
    d = {
        "name": "t",
        "case": {
            "name": "c",
            "root": RAE_REL,
            "mesh": RAE_MESH_REL,
            "boundary": [
                {
                    "markers": ["AIRFOIL"],
                    "bc": "heatflux",
                    "value": 0.0,
                    "roles": ["design", "monitor", "plot", "deform"],
                },
                {"markers": ["FARFIELD"], "bc": "far"},
            ],
            "freestream": {"reynolds_number": "6.5E6"},
        },
        "points": [{"id": "pt0", "mach": 0.74}],
        "objective": {"expression": "wsum(drag)", "scaler": 100.0},
        "restart": {"warm_start": {"primal": False, "adjoint": False}},
    }
    for dotted, value in tables.items():
        _set(d, dotted.replace("__", "."), value)
    return d


def test_absent_and_disabled_switches_do_not_enable_children():
    """Absent and disabled switches do not enable children."""
    assert T.states({}) == {t.path: False for t in T.RUN}
    for t in T.RUN:
        data = {}
        _set(data, t.block, {})
        assert not T.state(data, t), f"{t.path} is on for an empty block"
    data = {"constraints": {"geometry": False, "volume": {"enabled": True}}}
    assert not T.state(data, T.BY_BLOCK["constraints.volume"])
    data["constraints"]["geometry"] = {"enabled": True}
    assert T.state(data, T.BY_BLOCK["constraints.volume"])
    d = _synthetic(
        **{
            "dv.shape": {
                "enabled": True,
                "pattern": "control_point_2d",
                "bound": 0.05,
                "scaler": "auto",
                "direction": "y",
            },
            "geometry.ffd": "ffd10",
        }
    )
    cfg = RunConfig.from_dict(d)
    states = T.states_of(cfg)
    assert states.pop("dv.shape.enabled") is True
    assert not any(states.values()), states
    assert cfg.trim.enabled is False and cfg.constraints.geometry is False
    d = _synthetic(
        **{
            "constraints.thickness": {"enabled": False, "axes": "nonsense", "probe_x": [0.3]},
            "constraints.lift": {"enabled": False, "kind": "nonsense"},
            "trim": {"enabled": False},
        }
    )
    cfg = RunConfig.from_dict(d)
    assert cfg.constraints.thickness.axes == "nonsense"
    assert T.missing(d) == []
    from mdao_su2.config.toml_processor import validate

    d = _synthetic(**{"dv.shape": {"enabled": False, "bound": -1.0}})
    validate(RunConfig.from_dict(d), check_files=False)
    d = _synthetic(**{"constraints.volume": {"enabled": True}})
    assert T.missing(d) == []


def test_enabled_blocks_require_the_values_they_read():
    """Enabled blocks require the values they read."""
    for t in [t for t in T.RUN if t.requires({}, t.block)]:
        d = _synthetic()
        chain = [t]
        while chain[-1].parent:
            chain.append(T.BY_BLOCK[chain[-1].parent])
        for link in chain:
            _set(d, link.path, True)
        required = t.requires(d, t.block)
        with pytest.raises(ConfigError, match="no default is assumed") as exc:
            RunConfig.from_dict(d)
        for key in required:
            assert key in str(exc.value), f"{t.path}: {key}"
    d = _synthetic(**{"trim": {"enabled": True}})
    with pytest.raises(ConfigError, match="trim.max_iter"):
        RunConfig.from_dict(d)
    d["trim"].update(max_iter=3, tol=0.001, dcl_da_init=0.1, alpha_clip=[0.0, 4.0])
    assert RunConfig.from_dict(d).trim.max_iter == 3
    base = {"enabled": True, "n_span": 2, "n_chord": 2, "scaled": False, "te_offset": 0.05, "stations": [[0.3, 0.1]]}
    chord = _synthetic(**{"constraints.geometry": True, "constraints.thickness": dict(base, axes="chord_zspan")})
    assert T.missing(chord) == []
    span = _synthetic(**{"constraints.geometry": True, "constraints.thickness": dict(base, axes="span_y")})
    assert {k for _, k in T.missing(span)} == {"constraints.thickness.probe_x", "constraints.thickness.span_offsets"}
    d = _synthetic()
    del d["restart"]
    with pytest.raises(ConfigError, match="restart.warm_start.adjoint"):
        RunConfig.from_dict(d)
    d = _synthetic()
    del d["case"]["root"]
    with pytest.raises(ConfigError, match="\\['root'\\] must be set"):
        RunConfig.from_dict(d)


def test_toggle_sources_reach_formulation_and_cli(task_cli):
    """Toggle sources reach formulation and cli."""
    cfg = load_config(SP, check_files=False)
    assert set(cfg.objective_formulation["toggles"]) == RUN_PATHS
    assert cfg.objective_formulation["toggles"] == T.states_of(cfg)
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert task_cli.main(["--config", SP, "--print-config", "--no-trim"]) == 0
    shown = json.loads(buf.getvalue())["toggles"]
    assert set(shown) == RUN_PATHS
    assert shown["trim.enabled"] == {"on": False, "source": "override"}
    assert shown["constraints.curvature.enabled"]["source"] == "absent"
    assert shown["dv.shape.enabled"] == {"on": True, "source": "toml"}
