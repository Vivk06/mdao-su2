"""The one SU2 cfg reader/writer: parsing, substitution, writing and parity."""

import os

import pytest
from support import RAE_MP4

from mdao_su2.config.toml_processor import load_config
from mdao_su2.solver import cfg_file as C
from mdao_su2.solver.cfg_file import generate_point_cfgs

MP4 = RAE_MP4


@pytest.fixture(scope="module")
def real_pair(tmp_path_factory):
    """The GENERATED primal/adjoint pair for one point: a case is described by its TOML,"""
    cfg = load_config(MP4)
    out = str(tmp_path_factory.mktemp("real_cfg"))
    primal, adjoint = generate_point_cfgs(cfg, out, relative_to=out)[0]
    return (os.path.join(out, primal), os.path.join(out, adjoint))


SAMPLE = "% a comment line\nMACH_NUMBER= 0.74\nAOA = 2.70   % trailing comment\nITER= 10000\nMGLEVEL= 0\nCFL_ADAPT_PARAM= ( 0.1, 2.0, 1.0, 100.0 )\nMARKER_HEATFLUX= ( AIRFOIL, 0.0 )\n"


@pytest.fixture
def sample_cfg(tmp_path):
    p = tmp_path / "sample.cfg"
    p.write_text(SAMPLE)
    return str(p)


def test_cfg_read_modify_write_and_pair_parity(sample_cfg, tmp_path, real_pair):
    """Cfg read modify write and pair parity."""
    d = C.parse_cfg(sample_cfg)
    assert d["MACH_NUMBER"] == "0.74"
    assert d["AOA"] == "2.70", "trailing % comment must be stripped"
    assert d["CFL_ADAPT_PARAM"] == "( 0.1, 2.0, 1.0, 100.0 )", "a parenthesised list is one value, not split"
    assert "% a comment line" not in d
    for k, v in d.items():
        assert C.cfg_value(sample_cfg, k) == v
    assert C.cfg_value(sample_cfg, "NOT_A_KEY") is None
    assert C.cfg_value(sample_cfg, "NOT_A_KEY", "fallback") == "fallback"
    assert C.cfg_values(sample_cfg, ["AOA", "NOT_A_KEY"]) == {"AOA": "2.70", "NOT_A_KEY": None}
    p = tmp_path / "dup.cfg"
    p.write_text("AOA= 1.0\nAOA= 2.0\n")
    assert C.cfg_value(str(p), "AOA") == "1.0"
    assert C.parse_cfg(str(p))["AOA"] == "1.0"
    for path in real_pair:
        seen, dupes = (set(), [])
        with open(path) as f:
            for line in f:
                head, sep, _ = line.split("%")[0].strip().partition("=")
                if sep:
                    key = head.strip()
                    dupes.append(key) if key in seen else seen.add(key)
        assert not dupes, f"duplicate keys in {path}: {dupes}"
    out = C.substitute(SAMPLE, {"MACH_NUMBER": "0.68"})
    assert "MACH_NUMBER= 0.68" in out
    assert out.index("MACH_NUMBER") < out.index("AOA"), "line order preserved"
    assert len(out.splitlines()) == len(SAMPLE.splitlines())
    out = C.substitute(SAMPLE, {"AOA": "3.0"})
    assert "AOA= 3.0" in out
    assert "trailing comment" not in out
    out = C.substitute(SAMPLE, {"RESTART_SOL": "YES"})
    assert C.parse_cfg_content(out)["RESTART_SOL"] == "YES"
    assert out.endswith("\n\nRESTART_SOL= YES\n")
    assert len(out.splitlines()) == len(SAMPLE.splitlines()) + 2
    src = "INNER_ITER= 5\nITER= 100\n% ITER= 999\n"
    out = C.substitute(src, {"ITER": "7"})
    d = C.parse_cfg_content(out)
    assert d["ITER"] == "7" and d["INNER_ITER"] == "5"
    assert "% ITER= 999" in out
    d = C.parse_cfg(sample_cfg)
    out = C.substitute(SAMPLE, d)
    assert C.parse_cfg_content(out) == d
    gen = C.derive_cfg(sample_cfg, str(tmp_path / "g.cfg"), {"MACH_NUMBER": "0.68", "RESTART_SOL": "YES"})
    assert C.changed_keys(sample_cfg, gen) == ["MACH_NUMBER", "RESTART_SOL"]
    copy = C.derive_cfg(sample_cfg, str(tmp_path / "c.cfg"), {})
    assert C.changed_keys(sample_cfg, copy) == []
    repl = {"MACH_NUMBER": "0.76", "RESTART_SOL": "YES"}
    expected = C.substitute(SAMPLE, repl)
    tmp = C.rewrite_cfg(sample_cfg, repl, dir=str(tmp_path))
    derived = C.derive_cfg(sample_cfg, str(tmp_path / "d.cfg"), repl)
    edited = C.edit_cfg(sample_cfg, repl)
    for path in (tmp, derived, edited):
        with open(path) as f:
            assert f.read() == expected
    assert C.cfg_value(sample_cfg, "AOA") == "2.70"
    before = open(sample_cfg).read()
    C.derive_cfg(sample_cfg, str(tmp_path / "out.cfg"), {"AOA": "0.0"})
    assert open(sample_cfg).read() == before
    tmp = C.rewrite_cfg(sample_cfg, {"AOA": "9.9"})
    try:
        assert os.path.dirname(tmp) == os.path.dirname(sample_cfg)
        assert os.path.basename(tmp).startswith("su2comp_")
    finally:
        os.unlink(tmp)
    C.assert_cfg_parity(*real_pair)
    assert C.cfg_parity_diff(*real_pair) == {}
    primal, adjoint = real_pair
    for key, value in (
        ("MESH_FILENAME", "mesh/other.su2"),
        ("MARKER_HEATFLUX", "( WRONG, 0.0 )"),
        ("REF_AREA", "99.0"),
    ):
        bad = C.derive_cfg(adjoint, str(tmp_path / f"{key}.cfg"), {key: value})
        with pytest.raises(C.CfgParityError, match=key):
            C.assert_cfg_parity(primal, bad)
    from mphys import MPhysVariables

    from mdao_su2.solver import aero_comp, builder

    assert builder._V is MPhysVariables.Aerodynamics.Surface
    assert builder.X_AERO_2D == "x_aero_2d"
    assert aero_comp._cfg_value is C.cfg_value
    assert aero_comp._rewrite_cfg is C.rewrite_cfg
