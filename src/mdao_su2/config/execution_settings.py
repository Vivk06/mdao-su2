"""Execution, verification, restart and output controls."""

import math
from dataclasses import dataclass, field
from typing import Any

from ..base.errors import ConfigError
from .toml_processor import MIGRATE_HINT, check_keys, parse_floats, sub_table

# ------------------------------------------------------------------ polar


@dataclass(frozen=True)
class PolarConfig:
    """``[polar]``: the lift curve of the ``polar`` task, URANS where steady stops.

    ``urans`` holds the SU2 v8.5 time-domain keys of ``[polar.urans]``; they
    derive the URANS cfg and never enter a generated steady cfg. The switch
    for running URANS is ``run_urans`` because TOML cannot hold a key and a
    table of one name. An enabled block states every value it uses.
    """

    enabled: bool = False
    #: Angles in degrees, strictly increasing.
    alpha: tuple[float, ...] = ()
    #: A URANS window whose ``C_L`` range is within this counts as settled and needs no
    #: ``urans_min_cycles``.
    cl_band: float = 0.0
    run_urans: bool = False
    #: Per point, the URANS angles run, in alpha order.
    urans_max_angles: int = 0
    #: Fewest oscillation cycles of ``C_L`` an unsteady averaging window must span.
    urans_min_cycles: int = 0
    #: Lowest Mach number the sweep covers (the case's range bound); several points need it.
    mach_floor: float = 0.0
    urans: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[polar]")
        d = dict(data)
        if "alpha" in d:
            d["alpha"] = tuple(parse_floats(d["alpha"], "[polar] alpha"))
        if "cl_band" in d:
            d["cl_band"] = float(d["cl_band"])
        if "urans_max_angles" in d:
            d["urans_max_angles"] = int(d["urans_max_angles"])
        if "urans_min_cycles" in d:
            d["urans_min_cycles"] = int(d["urans_min_cycles"])
        if "mach_floor" in d:
            d["mach_floor"] = float(d["mach_floor"])
        if "urans" in d:
            table = d["urans"]
            if not isinstance(table, dict):
                raise ConfigError("[polar.urans] must be a table of SU2 option keys")
            for key, value in table.items():
                items = value if isinstance(value, list) else [value]
                if not all(isinstance(v, (str, int, float, bool)) for v in items):
                    raise ConfigError(
                        f"[polar.urans] {key}: values must be strings, numbers, booleans, or lists of them"
                    )
            d["urans"] = dict(table)
        return cls(**d)


# ------------------------------------------------- execution / verification


@dataclass(frozen=True)
class TaskSpec:
    """What a task does, as the flags the runner and the load-time checks branch on.

    ``adjoint`` solves adjoints (the other tasks never read the adjoint settings),
    ``geometry_preflight`` runs the geometry check before the solves, ``driver``
    runs the optimizer and ``hooks`` runs the post-processing run hooks.
    """

    adjoint: bool
    geometry_preflight: bool
    driver: bool
    hooks: bool


TASKS = {
    "run_model": TaskSpec(adjoint=False, geometry_preflight=False, driver=False, hooks=True),
    "trim": TaskSpec(adjoint=False, geometry_preflight=False, driver=False, hooks=True),
    "compute_totals": TaskSpec(adjoint=True, geometry_preflight=True, driver=False, hooks=False),
    "check_totals": TaskSpec(adjoint=True, geometry_preflight=True, driver=False, hooks=False),
    "run_driver": TaskSpec(adjoint=True, geometry_preflight=True, driver=True, hooks=True),
    "polar": TaskSpec(adjoint=False, geometry_preflight=False, driver=False, hooks=False),
}
#: Tasks that solve adjoints.
DERIVATIVE_TASKS = tuple(name for name, spec in TASKS.items() if spec.adjoint)


@dataclass(frozen=True)
class ExecutionConfig:
    task: str = "run_model"
    parallel_points: bool = False  # requires comm.size >= n_points

    @property
    def spec(self):
        """The ``TaskSpec`` of the current task."""
        return TASKS[self.task]

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[execution]")
        return cls(**data)


def normal_force_slope(dcl_dalpha, dcd_dalpha, cl, cd, alpha_deg):
    """Body-frame dC_N/dalpha per degree from the wind-frame slopes (per degree).

    C_N = C_L cos(a) + C_D sin(a); the product rule adds the frame-rotation
    term (C_D cos(a) - C_L sin(a)) * pi/180.
    """
    a = math.radians(alpha_deg)
    return (
        dcl_dalpha * math.cos(a) + dcd_dalpha * math.sin(a) + (-cl * math.sin(a) + cd * math.cos(a)) * math.radians(1.0)
    )


@dataclass(frozen=True)
class VerificationConfig:
    """check_totals FD settings. Shape 1e-6 (the step plateau), alpha 1e-3 (convention)."""

    shape_step: float = 1.0e-6
    alpha_step: float = 1.0e-3
    #: FD step for [dv.twist] rows, in degrees. No default: a twist gate states it.
    twist_step: float | None = None
    form: str = "central"
    step_calc: str = "abs"
    # Acceptance bands. Unset by default: a run with no band reports
    # the differences without a verdict, and a run that states one must state
    # every band its rows use. The reference manual (Verification) gives the
    # recommended values.
    alpha_band: float | None = None
    alpha_band_moment: float = 0.0
    # Normalized-absolute C_M alpha gate, in CHORDS of equivalent pivot error:
    # |analytic - fd| / |dC_N/dalpha| <= this.  Supersedes alpha_band_moment.
    # A relative band on dC_M/dalpha about the aerodynamic center is ill-posed --
    # the pivot makes the quantity ~0 by definition, so C_r is ~10^5 and the
    # FD reference is cancellation-limited at ~6e-4 relative no matter how far
    # the primal is converged (measured: 3.04e-7 absolute at primal -12, and
    # the best any h can reach is 1.01e-7).  The pivot-error form is well posed:
    # the denominator is dC_N/dalpha to 0.4%, is NOT cancellation-limited, and
    # the criterion reads as "the moment derivative is right to within a pivot
    # misplacement of X chords".  At 1e-4 chords the row of a 2D airfoil passes with
    # 45.6x margin and still fails on a 2.92% error in dC_M/dalpha.
    alpha_band_moment_pivot: float = 0.0
    # Per shape row: max(shape_band_floor, shape_band_slope * C_r[func][i]).
    shape_band_floor: float | None = None
    shape_band_slope: float | None = None
    # {functional: [C_r per shape DV]}. Empty by default; case-specific, not inherited.
    cancellation_cr: dict[str, tuple[float, ...]] = field(default_factory=dict)
    # Parameterization tag (ffd10, cst8, ...) the C_r table was measured on;
    # the validator rejects a mismatch.
    cancellation_cr_param: str = ""
    # The FLAT fallback, for a functional with no measured C_r.
    shape_band: float | None = None
    # Ceiling on the C_r-tiered band.  A band only gates if a plausible bug
    # exceeds it: a sign-flipped row scores rel 2.0, a zeroed or doubled row
    # 1.0, a 10% error 0.1.  So at C_r > 500 the tiered band passes a ZEROED
    # derivative, and past ~1000 it passes a SIGN FLIP -- the row is reported
    # as verified while nothing about it has been tested.  Rows whose band
    # would exceed this cap are NOT FD-verifiable and FAIL (a gate that
    # waves a row through is not a gate) unless the config names them in
    # shape_rows_unverifiable.  Measured C_r: 51 of 54 rows sit at C_r <= 50.
    shape_band_cap: float = 1.0
    # {functional: [row indices]} explicitly acknowledged as beyond the cap.
    # Naming a row here records that it is UNVERIFIED, never that it passed.
    shape_rows_unverifiable: dict[str, tuple[int, ...]] = field(default_factory=dict)
    # Extra scenario outputs checked only against alpha; moment checks use C_M here
    # without paying for unverified shape rows.
    alpha_outputs: tuple[str, ...] = ()
    # Extra scenario outputs checked against shape DVs; empty preserves the
    # historical C_L/C_D shape gate. Moment checks use C_M here explicitly.
    shape_outputs: tuple[str, ...] = ()

    # Alias: objective row → C_D cancellation table.
    OBJECTIVE_CR_KEY = "C_D"

    @classmethod
    def from_dict(cls, data):
        d = dict(data)
        if "cancellation_cr_ffd" in d:
            raise ConfigError(
                "[verification] cancellation_cr_ffd is no longer "
                "accepted; write cancellation_cr_param "
                f"({MIGRATE_HINT})"
            )
        check_keys(cls, d, "[verification]")
        for k in (
            "shape_step",
            "alpha_step",
            "twist_step",
            "alpha_band",
            "alpha_band_moment",
            "alpha_band_moment_pivot",
            "shape_band",
            "shape_band_floor",
            "shape_band_slope",
            "shape_band_cap",
        ):
            if k in d:
                d[k] = float(d[k])
        if "shape_rows_unverifiable" in d:
            raw = d["shape_rows_unverifiable"]
            if not isinstance(raw, dict):
                raise ConfigError(
                    "[verification] shape_rows_unverifiable must be a table of "
                    "{functional = [row index, ...]}, got "
                    f"{type(raw).__name__}"
                )
            d["shape_rows_unverifiable"] = {str(k): tuple(int(v) for v in vals) for k, vals in raw.items()}
        if "cancellation_cr" in d:
            raw = d["cancellation_cr"]
            if not isinstance(raw, dict):
                raise ConfigError(
                    "[verification] cancellation_cr must be a table of "
                    "{functional = [C_r, ...]}, got "
                    f"{type(raw).__name__}"
                )
            d["cancellation_cr"] = {str(k): tuple(float(v) for v in vals) for k, vals in raw.items()}
        if "cancellation_cr_param" in d:
            d["cancellation_cr_param"] = str(d["cancellation_cr_param"])
        if "alpha_outputs" in d:
            d["alpha_outputs"] = tuple(str(v) for v in d["alpha_outputs"])
        if "shape_outputs" in d:
            d["shape_outputs"] = tuple(str(v) for v in d["shape_outputs"])
        return cls(**d)

    #: The acceptance bands a run states or leaves unset.
    BAND_KEYS = ("alpha_band", "shape_band", "shape_band_floor", "shape_band_slope")

    @property
    def stated_bands(self):
        """Band keys this config states; the moment overrides count when set."""
        stated = [k for k in self.BAND_KEYS if getattr(self, k) is not None]
        stated += [k for k in ("alpha_band_moment", "alpha_band_moment_pivot") if getattr(self, k) > 0]
        return tuple(stated)

    @property
    def judged(self):
        """True when check_totals gives verdicts; False when it only reports."""
        return bool(self.stated_bands)

    def shape_row_is_tiered(self, functional, param=None):
        """True when ``functional``'s shape rows take the C_r-tiered band."""
        if param is not None and self.cancellation_cr_param != param:
            return False
        return bool(self.cancellation_cr.get(functional))

    def alpha_row_band(self, functional):
        """Acceptance band for an alpha row. Uses alpha_band_moment for C_M when set."""
        if functional == "C_M" and self.alpha_band_moment > 0:
            return self.alpha_band_moment
        return self.alpha_band

    def alpha_row_is_pivot_gated(self, functional):
        """True when this alpha row is judged in pivot-chords, not relative error."""
        return functional == "C_M" and self.alpha_band_moment_pivot > 0

    def shape_row_band(self, functional, i, param=None):
        """Acceptance band for shape row i. Falls back to flat shape_band when no C_r measured."""
        if param is not None and self.cancellation_cr_param != param:
            return self.shape_band
        crs = self.cancellation_cr.get(functional)
        if not crs or i >= len(crs):
            return self.shape_band
        if self.shape_band_floor is None or self.shape_band_slope is None:
            return None
        return max(self.shape_band_floor, self.shape_band_slope * crs[i])

    def shape_row_is_verifiable(self, functional, i, param=None):
        """False when row i's band exceeds shape_band_cap -- the band has no teeth.

        The flat fallback is never capped: it is not derived from C_r, so a
        config that raises shape_band has said what it means. Only the TIERED
        band can silently inflate past the point where a bug would still pass.
        """
        if self.shape_band_cap <= 0:
            return True
        if param is not None and self.cancellation_cr_param != param:
            return True
        crs = self.cancellation_cr.get(functional)
        if not crs or i >= len(crs):
            return True
        band = self.shape_row_band(functional, i, param=param)
        return band is None or band <= self.shape_band_cap

    def shape_row_unverifiable_ack(self, functional, i):
        """True when the config explicitly records row i as not FD-verifiable."""
        return i in self.shape_rows_unverifiable.get(functional, ())


SEED_KINDS = ("flow", "adjoint")


@dataclass(frozen=True)
class SeedConfig:
    """One ``[[restart.seed]]``: restarts copied into ``su2_workdir/``.

    ``source`` is the TOML key ``from``: a run id (its ``final/``) or a solver
    directory under the output root. ``points`` maps a destination point id to
    the source point id it starts from; empty means every point from its own id.
    """

    kind: str = ""
    source: str = ""
    points: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_dict(cls, data, index):
        ctx = f"[[restart.seed]] {index}"
        if not isinstance(data, dict):
            raise ConfigError(f"{ctx} must be a table, got {data!r}")
        unknown = sorted(set(data) - {"kind", "from", "points"})
        if unknown:
            raise ConfigError(f"{ctx}: unknown key(s) {unknown}. Allowed: ['from', 'kind', 'points']")
        kind, source = data.get("kind"), data.get("from")
        if kind not in SEED_KINDS:
            raise ConfigError(f"{ctx}: kind must be one of {list(SEED_KINDS)}, got {kind!r}")
        if not isinstance(source, str) or not source:
            raise ConfigError(f"{ctx}: from must name a run id or a solver directory, got {source!r}")
        points = data.get("points", {})
        if not isinstance(points, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in points.items()
        ):
            raise ConfigError(f"{ctx}: points must map destination point ids to source point ids, got {points!r}")
        return cls(kind=kind, source=source, points=tuple(points.items()))


@dataclass(frozen=True)
class WarmStartConfig:
    """``[restart.warm_start]``: whether a solve starts from the previous solve's solution."""

    primal: bool = True
    adjoint: bool = True

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[restart.warm_start]")
        for key, value in data.items():
            if not isinstance(value, bool):
                raise ConfigError(f"[restart.warm_start] {key} must be true or false, got {value!r}")
        return cls(**data)


@dataclass(frozen=True)
class RestartConfig:
    """``[restart]``: every way a run starts from earlier work.

    ``warm_start`` chains solves inside a run; ``seed`` starts a new run's first
    solves from another run's files; ``clean_solver_files`` deletes stale solver
    restart files before the run; ``hot_start`` is a pyOptSparse ``.hst`` file
    (case-root-relative) that the optimizer replays so finished iterations cost
    no solves. Empty ``hot_start`` means none.
    """

    warm_start: WarmStartConfig = field(default_factory=WarmStartConfig)
    seed: tuple[SeedConfig, ...] = ()
    clean_solver_files: bool = True
    hot_start: str = ""

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, {k: v for k, v in data.items() if k not in ("warm_start", "seed")}, "[restart]")
        seeds = data.get("seed", [])
        if not isinstance(seeds, list):
            raise ConfigError("[restart] seed must be an array of tables, [[restart.seed]]")
        out = {k: v for k, v in data.items() if k not in ("warm_start", "seed")}
        for key, kind in (("clean_solver_files", bool), ("hot_start", str)):
            if key in out and not isinstance(out[key], kind):
                raise ConfigError(f"[restart] {key} must be a {kind.__name__}, got {out[key]!r}")
        return cls(
            warm_start=WarmStartConfig.from_dict(sub_table(data, "warm_start")),
            seed=tuple(SeedConfig.from_dict(e, i) for i, e in enumerate(seeds)),
            **out,
        )


@dataclass(frozen=True)
class SU2OutputConfig:
    """SU2 output settings. History/screen outputs differ by side on purpose.
    SU2 silently drops unrecognised names; use group names (RMS_RES) for portability.
    """

    wrt_freq: int = 10000
    mesh_format: str = "SU2"
    tabular_format: str = "CSV"
    history_output_primal: str = "ITER, RMS_RES, AOA, LIFT, DRAG, EFFICIENCY"
    history_output_adjoint: str = "ITER, RMS_RES, SENS_AOA, LINSOL_RESIDUAL, LINSOL_ITER"
    screen_output_primal: str = "INNER_ITER, RMS_RES, LIFT, DRAG"
    screen_output_adjoint: str = "INNER_ITER, RMS_RES, SENS_AOA, LINSOL_RESIDUAL, LINSOL_ITER"
    #: VOLUME_OUTPUT: field groups or names of the volume and surface files
    #: (SU2 has no separate surface list); empty leaves SU2's default.
    volume_output: list[str] = field(default_factory=list)
    #: OUTPUT_FILES; empty leaves SU2's default. Must hold RESTART. The stage copy
    #: reads RESTART, PARAVIEW and SURFACE_PARAVIEW (``.dat`` and ``.vtu``
    #: files); SURFACE_CSV and the other v8.5 formats stay in su2_workdir/.
    output_files: list[str] = field(default_factory=list)
    #: RESTART_FILENAME / VOLUME_FILENAME / SURFACE_FILENAME stems (``_<point>`` is appended).
    restart_basename: str = "restart_flow"
    volume_basename: str = "flow"
    surface_basename: str = "surface_flow"

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[output.su2]")
        d = dict(data)
        if "wrt_freq" in d:
            d["wrt_freq"] = int(d["wrt_freq"])
        for k in ("volume_output", "output_files"):
            if k in d:
                d[k] = [str(v) for v in d[k]]
        if "MESH" in d.get("output_files", ()):
            raise ConfigError(
                "[output.su2] output_files may not hold MESH: SU2 v8.5's MESH writer needs an undeclared boundary.dat"
            )
        if d.get("output_files") and "RESTART" not in d["output_files"]:
            raise ConfigError(
                "[output.su2] output_files needs RESTART: the adjoint and warm starts read the primal restart"
            )
        stems = [d.get(k, getattr(cls, k)) for k in ("restart_basename", "volume_basename", "surface_basename")]
        if len(set(stems)) != 3 or not all(s and s.replace("_", "").isalnum() for s in stems):
            raise ConfigError(
                "[output.su2] restart/volume/surface_basename must be distinct names of letters, digits and underscores"
            )
        return cls(**d)


@dataclass(frozen=True)
class SnapshotsConfig:
    """Saved OpenMDAO evaluations. Surface by default; volume is much larger."""

    # off / surface / volume
    mode: str = "surface"
    every_n: int = 1
    # none / baseline_latest / all
    keep_volume: str = "all"

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[output.snapshots]")
        d = dict(data)
        if "every_n" in d:
            d["every_n"] = int(d["every_n"])
        return cls(**d)


@dataclass(frozen=True)
class OutputConfig:
    """Per-run output directory settings."""

    root: str = "output"
    run_id: str = "auto"
    # fail / resume / overwrite
    on_exists: str = "fail"
    # log keeps each solve's SU2 output in logs/solver.log (the last 30 lines
    # of a successful solve, all of a failed one); discard keeps only the last
    # solve's, in logs/solver_last.out.
    solver_stdout: str = "log"
    su2: SU2OutputConfig = field(default_factory=SU2OutputConfig)
    snapshots: SnapshotsConfig = field(default_factory=SnapshotsConfig)

    @classmethod
    def from_dict(cls, data):
        if "per_rank_solver_log" in data:
            raise ConfigError('[output] per_rank_solver_log was removed; use solver_stdout = "discard" or "log"')
        for key in ("plots", "probes"):
            if key in data:
                raise ConfigError(
                    f"[output.{key}] was removed; figures are drawn "
                    "from files with su2plot or run/plot.py (docs/manuals/"
                    "plotting_cli.md)"
                )
        plain = {k: v for k, v in data.items() if k not in ("su2", "snapshots")}
        check_keys(cls, plain, "[output]")
        out = cls(
            su2=SU2OutputConfig.from_dict(sub_table(data, "su2")),
            snapshots=SnapshotsConfig.from_dict(sub_table(data, "snapshots")),
            **plain,
        )
        if out.solver_stdout not in ("discard", "log"):
            raise ConfigError('[output] solver_stdout must be "discard" or "log"')
        return out


# --------------------------------------------------------------- top level

#: Keys every run TOML states, with no default.
REQUIRED_KEYS = ("restart.warm_start.primal", "restart.warm_start.adjoint")
