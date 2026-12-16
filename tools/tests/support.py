"""Measured test references shared by purpose-owned tests."""

import glob
import os
import tomllib
import types

import numpy as np

from mdao_su2.base.repository import REPO
from mdao_su2.config.execution_settings import TASKS, SU2OutputConfig
from mdao_su2.config.extension_api import ExtensionRegistry

TESTS = os.path.dirname(os.path.abspath(__file__))
REFERENCE_DIR = os.path.join(TESTS, "data", "rae2822")
REFERENCE_FILE = "rae2822_test_reference.toml"


# ---- repository and case paths: one owner per file the tests name

RAE_ROOT = os.path.join(TESTS, "data", "rae2822")
RAE_REL = "tools/tests/data/rae2822"
RAE_CONFIGS = os.path.join(RAE_ROOT, "input", "configs")
RAE_MESH_REL = "input/mesh/rae2822_unstr_w192_n14k.su2"
RAE_SURFACE = os.path.join(RAE_ROOT, "input", "geom", "rae2822_surface.dat")
RAE_PARENT = os.path.join(RAE_CONFIGS, "parent.toml")
RAE_SP = os.path.join(RAE_CONFIGS, "run_sp.toml")
RAE_MP4 = os.path.join(RAE_CONFIGS, "run_mp4.toml")
RAE_FD_CHECK = os.path.join(RAE_CONFIGS, "fd_check_totals.toml")
RAE_FD_MOMENT = os.path.join(RAE_CONFIGS, "fd_moment.toml")
RAE_FD_CST8 = os.path.join(RAE_CONFIGS, "fd_cst8.toml")


def case_config(case, name):
    """Absolute path of ``cases/<case>/input/configs/<name>.toml``."""
    return os.path.join(REPO, "cases", case, "input", "configs", f"{name}.toml")


ADODG1_CASE = "adodg1_naca0012_euler"
ADODG1_SP = case_config(ADODG1_CASE, "run_sp")
ADODG1_HH = case_config(ADODG1_CASE, "opt_hh_even")
ADODG2_SP = case_config("adodg2_rae2822_rans_sa", "run_sp")
WING3D_CASE = "adodg3_naca0012_euler"
WING3D_SP = case_config(WING3D_CASE, "run_alpha0_sp")
WING3D_FD_TWIST = case_config(WING3D_CASE, "fd_twist_n5")
E387_CASE = "val_e387_rans_sa_bcm"
E387_INPUT = os.path.join(REPO, "cases", E387_CASE, "input")
ONERA_NATIVE_REL = "cases/su2_native/oneram6_euler_ffd"
ONERA_NATIVE = os.path.join(REPO, ONERA_NATIVE_REL)
ONERA_MESH_NAME = "mesh_ONERAM6_inv_FFD.su2"
ONERA_MESH = os.path.join(ONERA_NATIVE, ONERA_MESH_NAME)

#: ``(C_L, C_D)`` used to check the wind-axis projection of alpha sensitivities.
PROJECTION_COEFFICIENTS = (0.92742, 0.023558)

#: ``run/task.py``, the CLI entry point the tests load.
TASK_CLI = os.path.join(REPO, "run", "task.py")


def available_cases():
    """Every measured case reference, sorted."""
    return [REFERENCE_FILE[:-5]]


def selected_case():
    """Select an explicitly requested reference, or the sole shipped one.

    A new measured reference needs no code or registry entry: the normal test
    run selects the shipped reference and CI may select one with
    ``MDAO_SU2_TEST_CASE``.
    """
    requested = os.environ.get("MDAO_SU2_TEST_CASE")
    if requested:
        return requested
    cases = available_cases()
    if not cases:
        raise FileNotFoundError(f"no measured case references found under {REFERENCE_DIR}")
    return cases[0]


class CaseManifest:
    """Read-only view of one measured case reference. Every path accessor returns an
    ABSOLUTE path."""

    def __init__(self, name, data):
        self.name = name
        self._d = data

    # -- raw access -------------------------------------------------------
    def __getitem__(self, key):
        return self._d[key]

    def get(self, key, default=None):
        return self._d.get(key, default)

    @property
    def coefficients(self):
        return self._d["coefficients"]

    @property
    def tolerances(self):
        return self._d["tolerances"]

    @property
    def check_totals(self):
        return self._d["check_totals"]

    @property
    def markers(self):
        return self._d["markers"]

    @property
    def geometry(self):
        return self._d["geometry"]

    @property
    def mesh_fingerprint(self):
        return self._d["mesh_fingerprint"]

    @property
    def cancellation_ratios(self):
        """Measured C_r per shape DV, ``{functional: [...]}``; ``{}`` if none."""
        from mdao_su2.config.toml_processor import load_config

        v = load_config(self.check_totals_config).verification
        out = {k: list(vals) for k, vals in v.cancellation_cr.items()}
        if v.cancellation_cr_param:
            out["measured_on"] = v.cancellation_cr_param
        return out

    def shape_row_band(self, functional, i):
        """Tiered acceptance band for shape row ``i``."""
        ct = self.check_totals
        crs = self.cancellation_ratios.get(functional)
        if not crs or i >= len(crs):
            return ct["shape_rel"]
        return max(ct["shape_floor"], ct["shape_slope"] * crs[i])

    @property
    def cancellation_ratios_ffd(self):
        """Which parameterization the C_r table was measured on."""
        return self.cancellation_ratios.get("measured_on", "")

    # -- absolute paths ---------------------------------------------------
    @property
    def case_dir(self):
        return os.path.join(TESTS, "data", self._d["case"]["name"])

    @property
    def mesh_path(self):
        return os.path.join(self.case_dir, self._d["case"]["mesh"])

    @property
    def run_config(self):
        return os.path.join(REPO, self._d["case"]["run_config"])

    @property
    def check_totals_config(self):
        return os.path.join(REPO, self._d["case"]["check_totals_config"])


def run_rows(rows, check, tmp_path=None):
    """Run ``check(**row)`` for each ``(name, row)`` of a test table.

    With ``tmp_path`` each row gets a fresh subdirectory, passed as ``tmp_path=``. A failure
    carries the row name as a note and keeps its type and traceback.
    """
    for name, row in rows:
        kwargs = dict(row)
        if tmp_path is not None:
            row_dir = tmp_path / name
            row_dir.mkdir()
            kwargs["tmp_path"] = row_dir
        try:
            check(**kwargs)
        except BaseException as exc:
            exc.add_note(f"table row: {name}")
            raise


def load_manifest(name=None):
    name = name or selected_case()
    path = os.path.join(REFERENCE_DIR, f"{name}.toml")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"no measured case reference for case {name!r} at {path}; available: {', '.join(available_cases())}"
        )
    with open(path, "rb") as fh:
        return CaseManifest(name, tomllib.load(fh))


"""One recursive path scanner; callers choose whether deferred configs belong."""


def all_configs(root, *, include_deferred=True, include_parents=True):
    """Every ``*.toml`` under ``root``. A file whose stem has a ``parent`` word
    (``parent.toml``, ``parent_half.toml``, ``e387_parent.toml``) is include-only by
    the file placement contract and not runnable alone; ``include_parents=False``
    drops it."""
    pattern = (
        os.path.join(root, "**", "input", "configs", "*.toml")
        if os.path.basename(root) == "cases"
        else os.path.join(root, "**", "*.toml")
    )
    return sorted(
        {
            os.path.realpath(path)
            for path in glob.glob(pattern, recursive=True)
            if (include_deferred or "deferred" not in os.path.relpath(path, root).split(os.sep))
            and (include_parents or "parent" not in os.path.splitext(os.path.basename(path))[0].split("_"))
        }
    )


"""Explicit run-TOML tables for synthetic test configs.

The schema no longer supplies an objective or a lift target, so a test that
builds a run config states the values it relies on. These are the RAE 2822
values the shipped four-point TOML states.

A block is off when absent and an enabled block states every value
it reads. :func:`fill_schema_defaults` and :func:`fill_schema_defaults_file` give a synthetic config
the switches and values the schema defaults supplied, computed by
``tools/tests/schema_defaults.py``.
"""

OBJECTIVE = {"expression": "wsum(drag)", "scaler": 100.0}
LIFT = {"enabled": True, "kind": "equals", "equals": 0.733}

OBJECTIVE_TOML = '\n[objective]\nexpression = "wsum(drag)"\nscaler = 100.0\n'
LIFT_TOML = '\n[constraints.lift]\nenabled = true\nkind = "equals"\nequals = 0.733\n'


#: The composite drag/lift objective the objective tests share, and its parameters.
COMPOSITE_EXPRESSION = "wsum(omega_d*(maximum(drag - cd_target, 0.0)/cd_target)**2 + omega_l*(1 - lift/cl_target)**2)"
COMPOSITE_PARAMS = {"omega_d": 0.1, "omega_l": 1.0, "cd_target": 0.013, "cl_target": 0.733}


def composite_overrides():
    """CLI-style overrides that select the composite objective with its parameters and a scaler of 6."""
    return {
        "objective.expression": COMPOSITE_EXPRESSION,
        "objective.parameters": dict(COMPOSITE_PARAMS),
        "objective.scaler": 6.0,
    }


def explicit_toml(body):
    """``body`` plus the objective and lift tables it does not already state."""
    out = body
    if "[objective]" not in body:
        out += OBJECTIVE_TOML
    if "[constraints.lift]" not in body and "lift =" not in body:
        out += LIFT_TOML
    return out


#: The RAE 2822 case's markers, as its parent.toml declares them.
BOUNDARY = [
    {"markers": ["AIRFOIL"], "bc": "heatflux", "value": 0.0, "roles": ["design", "monitor", "plot", "deform"]},
    {"markers": ["FARFIELD"], "bc": "far", "roles": []},
]


def generated_keys(cfg, point=None, adjoint=False):
    """The parsed key/value pairs of ``cfg``'s generated SU2 cfg for ``point`` (the first point by default)."""
    from mdao_su2.solver.cfg_file import generate_cfg_content, parse_cfg_content

    return parse_cfg_content(generate_cfg_content(cfg, point or cfg.points[0], adjoint))


def synthetic_run_dict():
    """A fresh minimal synthetic RunConfig dict: one WALL/FAR case, one point, objective and lift."""
    import copy

    return copy.deepcopy(
        {
            "name": "synthetic",
            "case": {
                "name": "synthetic",
                "root": "cases/synthetic",
                "mesh": "mesh.su2",
                "boundary": [
                    {
                        "markers": ["WALL"],
                        "bc": "heatflux",
                        "value": 0.0,
                        "roles": ["design", "monitor", "plot", "deform"],
                    },
                    {"markers": ["FAR"], "bc": "far"},
                ],
                "freestream": {"reynolds_number": "6.5E6"},
            },
            "geometry": {"ffd": "ffdbox"},
            "points": [{"id": "pt0", "mach": 0.74, "aoa_init": 2.7}],
            "objective": dict(OBJECTIVE),
            "constraints": {"lift": {"enabled": True, "kind": "equals", "equals": 0.733}},
        }
    )


def explicit_dict(d):
    """A synthetic RunConfig dict with case boundaries, objective and lift stated."""
    import copy

    d = copy.deepcopy(d)
    case = d.setdefault("case", {})
    case.setdefault("boundary", copy.deepcopy(BOUNDARY))
    case.setdefault("freestream", {}).setdefault("reynolds_number", "6.5E6")
    d.setdefault("objective", dict(OBJECTIVE))
    d.setdefault("constraints", {}).setdefault("lift", dict(LIFT))
    return fill_schema_defaults(d)


#: ``[case]`` paths a synthetic config states explicitly; the schema has no path defaults.
SCHEMA_DEFAULT_CASE = {
    "name": "rae2822",
    "root": "tools/tests/data/rae2822",
    "mesh": "input/mesh/rae2822_unstr_w192_n14k.su2",
}


def fill_schema_defaults(d):
    """``d`` with the switches and values the implicit-default schema supplied made explicit."""
    from schema_defaults import explicit_data

    out = explicit_data(d)
    case = out.setdefault("case", {})
    for key, value in SCHEMA_DEFAULT_CASE.items():
        case.setdefault(key, value)
    return out


def output_overrides(tmp_path, run_id=None):
    """Overrides that put a run's output under ``tmp_path/output``, optionally with a fixed run id."""
    overrides = {"output.root": str(tmp_path / "output")}
    if run_id is not None:
        overrides["output.run_id"] = run_id
    return overrides


def assert_config_rejected(config, overrides, match):
    """``load_config`` rejects ``config`` with ``overrides`` as a ``ConfigError`` matching ``match``."""
    import pytest

    from mdao_su2.base.errors import ConfigError
    from mdao_su2.config.toml_processor import load_config

    with pytest.raises(ConfigError, match=match):
        load_config(config, overrides)


def write_case_delta(tmp_path, body, name="run.toml", finish=explicit_toml):
    """A run TOML that includes the RAE parent and states only ``finish(body)``.

    ``finish`` completes the body (``explicit_toml`` adds the objective and lift tables it lacks);
    the schema-default switches are made explicit in the written file. Returns the path.
    """
    path = tmp_path / name
    path.write_text(f'schema_version = 1\ninclude = "{RAE_PARENT}"\n' + finish(body))
    return fill_schema_defaults_file(path)


def fill_schema_defaults_file(path):
    """Rewrite the synthetic run TOML at ``path`` the same way; returns ``path``."""
    from schema_defaults import explicit_file

    explicit_file(str(path))
    return str(path)


# ---- FFD stand-ins: what ``add_ffd_shape_dvs`` hands pyGeo


def lattice_indices(ni, nj, nk):
    """The C-order local index array of an ``ni x nj x nk`` lattice."""
    return np.arange(ni * nj * nk).reshape(ni, nj, nk)


class ShapeRecorder:
    """A pyGeo geometry stand-in over one lattice index array; stores the submitted shapes."""

    def __init__(self, indices):
        self._indices = indices
        self.shapes = None

    def nom_add_discipline_coords(self, name=None, points=None, *args, **kwargs):
        self.point_set = (name, points)

    def nom_getDVGeo(self):
        return self

    def getLocalIndex(self, volume):
        assert volume == 0
        return self._indices

    def nom_addShapeFunctionDV(self, dvName, shapes):
        assert dvName == "shape"
        self.shapes = shapes


class SurfaceBuilder:
    """A builder stand-in with no surface points."""

    @staticmethod
    def get_surface_points():
        return None


# ---- stand-ins for the task tests (runner, run driver, FD progress)


class FakeComm:
    rank = 0
    size = 1

    def bcast(self, value, root=0):
        return value

    def allgather(self, value):
        return [value]


class FakeRunDir:
    def __init__(self, root):
        self.root = root
        self.workdir = os.path.join(root, "work")
        self.su2_cfg = os.path.join(root, "cfg")
        self.run_toml = os.path.join(root, "run.toml")
        self.opt = os.path.join(root, "opt")
        self.logs = os.path.join(root, "logs")
        self.final = os.path.join(root, "final")
        self.entered = False
        for d in (self.workdir, self.su2_cfg, self.opt):
            os.makedirs(d, exist_ok=True)

    def enter(self):
        self.entered = True


def make_verification(**kw):
    from mdao_su2.config.execution_settings import VerificationConfig

    return VerificationConfig(**kw)


class FakeExecution(types.SimpleNamespace):
    """``[execution]`` stand-in; ``spec`` raises ``KeyError`` for an unknown task like the real config."""

    @property
    def spec(self):
        return TASKS[self.task]


def make_cfg(task="run_model", n=1, **kw):
    pts = [types.SimpleNamespace(id=f"pt{i}", mach=0.7 + 0.02 * i) for i in range(n)]
    cfg = types.SimpleNamespace(
        registry=ExtensionRegistry(),
        geometry_dvs=("shape",),
        name="synthetic",
        source="synthetic.toml",
        n_points=n,
        points=pts,
        point_ids=[p.id for p in pts],
        weights=np.full(n, 1.0 / n),
        overrides=[],
        execution=FakeExecution(task=task, parallel_points=1),
        restart=types.SimpleNamespace(clean_solver_files=False, seed=()),
        optimizer=types.SimpleNamespace(name="SLSQP"),
        objective=types.SimpleNamespace(expression="wsum(drag)", scaler=100.0),
        remesh=types.SimpleNamespace(mode="none", enabled=False),
        case=types.SimpleNamespace(name="synthetic_case", ndim=2, is_multi_marker_wall=False),
        constraints=types.SimpleNamespace(
            lift=types.SimpleNamespace(trim_target=0.733, enabled=True, applies=lambda pid: True),
            moment=types.SimpleNamespace(enabled=False, applies=lambda pid: False),
            linear=(),
        ),
        output=types.SimpleNamespace(
            per_rank_solver_log=False, plots=types.SimpleNamespace(enabled=False), su2=SU2OutputConfig()
        ),
        dv=types.SimpleNamespace(start=""),
        trim=types.SimpleNamespace(enabled=False, max_iter=6, tol=1.0e-4),
        verification=make_verification(),
        objective_compiled=types.SimpleNamespace(base_functionals={p.id: ("C_D",) for p in pts}),
        linear_compiled=(),
    )
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


# The case the solver lane runs; `MDAO_SU2_TEST_CASE=<name>` selects another fixture.
MANIFEST = load_manifest()
# `write_case_cfg_pair` is called through `on_root`, i.e. on rank 0 only. Importing
# openmdao (which `mdao_su2.solver` pulls in) runs a collective at import time, so a
# rank-0-only import blocks forever while every other rank waits at the next barrier
# -- a silent hang, measured at np=2. These imports stay at module level, and
# conftest.py imports this module on every rank before any fixture runs.
from mdao_su2.config.toml_processor import load_config  # noqa: E402
from mdao_su2.solver.cfg_file import write_unsuffixed_pair  # noqa: E402

CFG_NAMES = (f"{MANIFEST.name}_primal.cfg", f"{MANIFEST.name}_adjoint.cfg")


def write_case_cfg_pair(out_dir, config=None, overrides=None, names=None):
    """Generate the primal/adjoint pair for a case into ``out_dir``."""
    cfg = load_config(config or MANIFEST.run_config, overrides)
    return write_unsuffixed_pair(cfg, out_dir, names or CFG_NAMES)
