"""cfg -> TOML -> cfg round trip on synthetic transitional cfgs and the ONERA M6 SU2 test-case cfg."""

import os
import re

import pytest
from support import E387_CASE, ONERA_MESH_NAME, ONERA_NATIVE_REL, RAE_REL, REPO

from mdao_su2.base.errors import ConfigError
from mdao_su2.config import cfg_importer as imp
from mdao_su2.config.run_settings import RunConfig
from mdao_su2.config.toml_processor import load_config, resolve_dict
from mdao_su2.solver import option_registry as reg
from mdao_su2.solver.cfg_file import generate_cfg_content, parse_cfg, parse_cfg_content

E387_MESH_REL = "input/mesh/e387_ogrid_w824_n147k.su2"
E387_ROOT = os.path.join("cases", E387_CASE)
# Synthetic transitional cfgs written for this test on the E387 tutorial O-grid's markers.
TUTORIALS = [
    (os.path.join(REPO, "tools", "tests", "data", "cfg_import", f"transitional_{model}.cfg"), E387_MESH_REL)
    for model in ("sa_lm", "sst_lm")
]
SU2_DEFAULTS = {"MUSCL_TURB": "NO", "LINEAR_SOLVER_PREC": "ILU"}
SUPERSET_KEYS = ("HISTORY_OUTPUT", "SCREEN_OUTPUT")


def _same(a, b):
    ta, tb = (imp.tokens(a), imp.tokens(b))
    if len(ta) != len(tb):
        return False
    for x, y in zip(ta, tb):
        try:
            if float(x) != float(y):
                return False
        except ValueError:
            if x.upper() != y.upper():
                return False
    return True


@pytest.fixture(scope="module")
def imported(tmp_path_factory):
    """``{cfg file name: (cfg path, imported TOML path)}`` for both synthetic transitional cfgs."""
    out = {}
    for path, mesh in TUTORIALS:
        assert os.path.isfile(path), f"tutorial input missing: {path}"
        toml = tmp_path_factory.mktemp("imp") / "imported.toml"
        assert imp.main(["--cfg", path, "--out", str(toml), "--case-root", E387_ROOT, "--mesh", mesh]) == 0
        out[os.path.basename(path)] = (path, str(toml))
    return out


def _check_tutorial(src, toml):
    cfg = RunConfig.from_dict(resolve_dict(toml, {}), source=toml)
    original = parse_cfg(src)
    side = original.get("MATH_PROBLEM", "DIRECT") == "DISCRETE_ADJOINT"
    emitted = parse_cfg_content(generate_cfg_content(cfg, cfg.points[0], side))
    wrong = {}
    for key, value in original.items():
        if key in reg.RUNTIME_KEYS:
            continue
        got = emitted.get(key)
        if got is None:
            if not _same(value, SU2_DEFAULTS.get(key, "\x00")):
                wrong[key] = (value, "(absent)")
        elif key in SUPERSET_KEYS:
            if not set(imp.tokens(value)) <= set(imp.tokens(got)):
                wrong[key] = (value, got)
        elif not _same(value, got):
            wrong[key] = (value, got)
    assert not wrong, wrong
    for key in (
        "KIND_TRANS_MODEL",
        "SST_OPTIONS",
        "FLUID_MODEL",
        "FREESTREAM_TURBULENCEINTENSITY",
        "FREESTREAM_TURB2LAMVISCRATIO",
    ):
        if key in original:
            assert key not in cfg.solver.su2_extra["both"], key
    with pytest.raises(ConfigError) as exc:
        load_config(toml)
    problems = [ln.strip() for ln in str(exc.value).splitlines()[1:] if ln.strip()]
    assert all((p.startswith(("[geometry]", "[objective]")) for p in problems)), problems


def test_imported_cfg_preserves_physics_boundaries_and_emitted_values(imported, tmp_path):
    """Both tutorial cfgs round-trip; the importer's negative and fixed-CL cases run once."""
    for name, (src, toml) in imported.items():
        try:
            _check_tutorial(src, toml)
        except BaseException as exc:
            exc.add_note(f"tutorial: {name}")
            raise
    bad = tmp_path / "bad.cfg"
    bad.write_text("SOLVER= RANS\nNOT_AN_SU2_KEY= 1\n")
    assert imp.main(["--cfg", str(bad), "--out", str(tmp_path / "x.toml"), "--case-root", RAE_REL]) == 1
    bad.write_text("SOLVER= RANS\nMG_PRE_SMOOTH= ( 1, 2, 3 )\n")
    with pytest.raises(imp.CfgImportError, match="one count"):
        imp.import_cfg(str(bad), RAE_REL)
    entries, _ = imp._boundaries(
        {
            "MARKER_HEATFLUX": "( upper, 0.0, lower, 0.0 )",
            "MARKER_FAR": "( far,out )",
            "MARKER_PLOTTING": "( upper, lower )",
        }
    )
    assert [(e["markers"], e["bc"]) for e in entries] == [
        (["upper"], "heatflux"),
        (["lower"], "heatflux"),
        (["far"], "far"),
        (["out"], "far"),
    ]
    assert set(entries[0]["roles"]) == {"plot", "design", "deform", "monitor"}
    assert re.fullmatch("0(\\.0)?", str(entries[0]["value"]))
    src = os.path.join(REPO, "cases", "oneram6_euler_ffd", "input", "reference", "inv_ONERAM6_adv.cfg")
    original = parse_cfg(src)
    assert original.get("FIXED_CL_MODE", "NO").upper() == "YES", "fixture changed"
    out = tmp_path / "m6.toml"
    assert (
        imp.main(
            [
                "--cfg",
                src,
                "--out",
                str(out),
                "--case-root",
                ONERA_NATIVE_REL,
                "--mesh",
                ONERA_MESH_NAME,
            ]
        )
        == 0
    )
    cfg = RunConfig.from_dict(resolve_dict(str(out), {}), source=str(out))
    assert cfg.trim.enabled and cfg.constraints.lift.kind == "equals"
    assert cfg.constraints.lift.equals == float(original["TARGET_CL"])
    emitted = parse_cfg_content(generate_cfg_content(cfg, cfg.points[0], False))
    assert not set(emitted) & reg.FIXED_CL_KEYS
    bad = tmp_path / "euler.cfg"
    bad.write_text(
        "SOLVER= EULER\nKIND_TURB_MODEL= NONE\nMARKER_EULER= ( WING )\nMARKER_FAR= ( FAR )\nMARKER_NEARFIELD= ( NONE )\nMARKER_HEATFLUX= ( NONE )\n"
    )
    data, _ = imp.import_cfg(str(bad), ONERA_NATIVE_REL)
    assert [e["bc"] for e in data["case"]["boundary"]] == ["euler", "far"]
    assert "turbulence" not in data["case"].get("physics", {})
