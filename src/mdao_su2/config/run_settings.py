"""Compose validated run tables and expose run-level derived settings."""

import hashlib
import os
from dataclasses import asdict, dataclass, field, fields
from functools import cached_property

from ..base.errors import ConfigError
from ..geometry.ffd_lattice import plot3d_shape, read_plot3d, scratch_directory, write_plot3d
from . import feature_switches
from .case_settings import CaseConfig, profile_id
from .dv_settings import DVConfig, FFDBoxConfig, GeometryConfig
from .execution_settings import ExecutionConfig, OutputConfig, PolarConfig, RestartConfig, VerificationConfig
from .extension_api import ExtensionsConfig
from .flow_settings import DeformConfig, PointConfig, RemeshConfig, SolverBlockConfig, SolverConfig
from .formulation_compiler import weight_total
from .optimization_settings import ConstraintsConfig, ObjectiveConfig, OptimizerConfig, TrimConfig
from .toml_processor import SCHEMA_VERSION, check_retired_keys, sub_table

REQUIRED_KEYS = ("restart.warm_start.primal", "restart.warm_start.adjoint")


@dataclass(frozen=True)
class RunConfig:
    schema_version: int = SCHEMA_VERSION
    name: str = "run"
    case: CaseConfig = field(default_factory=CaseConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    points: tuple[PointConfig, ...] = ()
    dv: DVConfig = field(default_factory=DVConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    constraints: ConstraintsConfig = field(default_factory=ConstraintsConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    trim: TrimConfig = field(default_factory=TrimConfig)
    polar: PolarConfig = field(default_factory=PolarConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    deform: DeformConfig = field(default_factory=DeformConfig)
    remesh: RemeshConfig = field(default_factory=RemeshConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    restart: RestartConfig = field(default_factory=RestartConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    extensions: ExtensionsConfig = field(default_factory=ExtensionsConfig)
    # Bookkeeping, not user-facing: filled in by the TOML processor.
    source: str = ""
    overrides: tuple[str, ...] = ()

    # ---------------------------------------------------------- construction

    @classmethod
    def from_dict(cls, data, source=""):
        data = dict(data)
        data.pop("include", None)  # consumed by the TOML processor
        check_retired_keys(data)
        top = {k: v for k, v in data.items() if k in ("schema_version", "name", "source", "overrides")}
        nested = set(data) - set(top) - {"points"}
        allowed_nested = {f.name for f in fields(cls)} - set(top)
        unknown = sorted(nested - allowed_nested)
        if unknown:
            raise ConfigError(f"unknown top-level table(s) {unknown}. Allowed: {sorted(allowed_nested)}")

        version = int(top.get("schema_version", SCHEMA_VERSION))
        if version != SCHEMA_VERSION:
            raise ConfigError(f"schema_version {version} is not supported by this code (expects {SCHEMA_VERSION})")

        raw_points = data.get("points", [])
        if not isinstance(raw_points, list) or not raw_points:
            raise ConfigError(
                "at least one [[points]] entry is required (a single-point run "
                "is the N=1 case, not a separate config shape)"
            )

        unset = [k for k in REQUIRED_KEYS if not feature_switches.find_value(data, k)[0]]
        if unset:
            raise ConfigError(f"{unset} must be set explicitly: each selects a restart behavior with a recorded hazard")
        feature_switches.check(data)
        extensions = ExtensionsConfig.from_dict(sub_table(data, "extensions"))
        points = tuple(PointConfig.from_dict(p, i) for i, p in enumerate(raw_points))

        geometry = GeometryConfig.from_dict(sub_table(data, "geometry"))
        return cls(
            schema_version=version,
            name=str(top.get("name", "run")),
            source=source or str(top.get("source", "")),
            overrides=tuple(top.get("overrides", ())),
            case=CaseConfig.from_dict(sub_table(data, "case")),
            geometry=geometry,
            points=points,
            dv=DVConfig.from_dict(sub_table(data, "dv"), parameterization=geometry.parameterization),
            objective=ObjectiveConfig.from_dict(sub_table(data, "objective")),
            constraints=ConstraintsConfig.from_dict(sub_table(data, "constraints")),
            optimizer=OptimizerConfig.from_dict(sub_table(data, "optimizer")),
            trim=TrimConfig.from_dict(sub_table(data, "trim")),
            polar=PolarConfig.from_dict(sub_table(data, "polar")),
            solver=SolverConfig.from_dict(sub_table(data, "solver")),
            deform=DeformConfig.from_dict(sub_table(data, "deform")),
            remesh=RemeshConfig.from_dict(sub_table(data, "remesh")),
            execution=ExecutionConfig.from_dict(sub_table(data, "execution")),
            restart=RestartConfig.from_dict(sub_table(data, "restart")),
            verification=VerificationConfig.from_dict(sub_table(data, "verification")),
            output=OutputConfig.from_dict(sub_table(data, "output")),
            extensions=extensions,
        )

    # -------------------------------------------------------------- derived

    @property
    def registry(self):
        """The run's extension registry (empty when ``[extensions]`` loads nothing)."""
        return self.extensions.registry

    @property
    def n_points(self):
        return len(self.points)

    @property
    def point_ids(self):
        return [p.id for p in self.points]

    @property
    def weights(self):
        """Weights normalised to sum 1."""
        total = weight_total(self.points)
        return [p.weight / total for p in self.points]

    def _lookup(self, name):
        """``response_catalog.lookup`` over the core catalog and this run's extensions."""
        from ..solver.response_catalog import lookup

        return lookup(name, registry=self.registry)

    @cached_property
    def objective_compiled(self):
        """The compiled ``[objective] expression``."""
        from .formulation_compiler import ExpressionError, compile_expression

        obj = self.objective
        if obj.expression is None:
            raise ConfigError('[objective] expression is required, e.g. expression = "wsum(drag)"')
        prefix = "scenarios." if self.execution.parallel_points else ""
        try:
            return compile_expression(obj.expression, obj.parameters, self._lookup, self.points, prefix=prefix)
        except ExpressionError as exc:
            raise ConfigError(f"[objective] expression {obj.expression!r}: {exc}") from None

    @cached_property
    def linear_compiled(self):
        """``((constraint, Compiled), ...)`` for every ``[[constraints.linear]]``. Read only after the load-time checks have passed."""
        from .formulation_compiler import compile_linear

        prefix = "scenarios." if self.execution.parallel_points else ""
        return tuple((c, compile_linear(c, self._lookup, self.points, prefix=prefix)) for c in self.constraints.linear)

    @property
    def geometry_dvs(self):
        """Geometry design-variable names in DV-vector order."""
        return tuple(name for name, on in (("shape", self.dv.shape.enabled), ("twist", self.dv.twist.enabled)) if on)

    @property
    def objective_formulation(self):
        """The ``formulation`` block of ``resolved_config.json`` (objective, linear constraints and ``toggles``)."""
        compiled = self.objective_compiled
        weighted = [p for p in self.points if p.weight > 0.0]
        total = weight_total(weighted)
        profile = profile_id(self.case.physics)
        responses = []
        for name in compiled.responses:
            record = self._lookup(name)
            responses.append(
                {
                    "name": name,
                    "output": record.output,
                    "profile": profile,
                }
            )
        linear = []
        for constraint, source in self.linear_compiled:
            terms = []
            for term in constraint.terms:
                record = self._lookup(term.response)
                terms.append(
                    {
                        "point": term.point,
                        "response": term.response,
                        "output": record.output,
                        "coeff": term.coeff,
                    }
                )
            linear.append(
                {
                    "name": constraint.name,
                    "path": constraint.path,
                    "terms": terms,
                    "offset": constraint.offset,
                    **constraint.constraint_kwargs,
                    "rendered": source.rendered,
                    "execcomp_source": source.execcomp_src,
                }
            )
        return {
            "schema_version": 1,
            "expression": compiled.text,
            "scaler": self.objective.scaler,
            "parameters": dict(compiled.parameters),
            "weight_total": total,
            "points": [
                {
                    "id": p.id,
                    "index": i,
                    "weight": p.weight,
                    "normalized_weight": p.weight / total if p.weight > 0 else 0.0,
                }
                for i, p in enumerate(self.points)
            ],
            "base_functionals": {k: list(v) for k, v in compiled.base_functionals.items()},
            "connections": [list(c) for c in compiled.connections],
            "rendered": compiled.rendered,
            "execcomp_source": compiled.execcomp_src,
            "responses": responses,
            "linear_constraints": linear,
            "toggles": feature_switches.states_of(self),
        }

    @property
    def objective_expr(self):
        """``ExecComp`` source for ``obj_comb`` (weights enter once, through wsum)."""
        return self.objective_compiled.execcomp_src

    @property
    def objective_inputs(self):
        """``ExecComp`` input names, ``<output>_<point index>``."""
        return list(self.objective_compiled.inputs)

    @property
    def aero_functionals(self):
        """SU2AeroComp outputs that forward-mode derivatives must cover.

        Forward mode cannot see which outputs a response needs, so an output
        left out gets a silent zero derivative (decision 0014). This is a
        superset of every output a task differentiates.
        """
        task = self.execution.task
        names = {output for outputs in self.objective_compiled.base_functionals.values() for output in outputs}
        if self.constraints.lift.enabled or task in ("compute_totals", "check_totals"):
            names.add("C_L")
        if self.constraints.moment.enabled:
            names.add("C_M")
        for _constraint, compiled in self.linear_compiled:
            names.update(output for outputs in compiled.base_functionals.values() for output in outputs)
        names.update(self.verification.alpha_outputs)
        names.update(self.verification.shape_outputs)
        legacy = tuple(n for n in ("C_D", "C_L", "C_M") if n in names)

        extra = tuple(self._lookup(name).output for point in self.points for name in point.responses)
        return legacy + tuple(name for name in dict.fromkeys(extra) if name not in legacy)

    @property
    def resolved_points(self):
        from .flow_settings import resolve_points

        return resolve_points(self)

    @property
    def solver_blocks(self):
        """(primal, adjoint) with remesh overrides merged (explicit keys win)."""
        if not self.remesh.enabled:
            return self.solver.primal, self.solver.adjoint
        r = self.remesh.solver

        def merged(base, remesh_values):
            values = {}
            for name, value in remesh_values.items():
                values[name] = getattr(base, name) if name in base._explicit_keys else value
            for name in ("cfl_adapt",):
                values[name] = getattr(base, name)  # no remesh counterpart
            return SolverBlockConfig(_explicit_keys=base._explicit_keys, **values)

        primal = merged(
            self.solver.primal,
            {
                "iter": r.primal_iter,
                "mglevel": r.primal_mglevel,
                "cfl_adapt_param": r.cfl_adapt_param,
                "conv_residual_minval": r.primal_conv_residual_minval,
            },
        )
        adjoint = merged(
            self.solver.adjoint,
            {
                "iter": r.adjoint_iter,
                "mglevel": r.adjoint_mglevel,
                "cfl_adapt_param": r.cfl_adapt_param,
                "conv_residual_minval": r.adjoint_conv_residual_minval,
            },
        )
        return primal, adjoint

    # ---------------------------------------------------------------- paths

    @property
    def case_root(self):
        from ..base.repository import REPO

        return os.path.join(REPO, self.case.root)

    def abs_path(self, rel):
        """Absolute path for a case-root-relative entry (absolute passes through)."""
        return rel if os.path.isabs(rel) else os.path.join(self.case_root, rel)

    @property
    def hot_start_path(self):
        """Absolute path of ``[restart] hot_start``, or ``None`` when unset."""
        return self.abs_path(self.restart.hot_start) if self.restart.hot_start else None

    @property
    def mesh_path(self):
        return self.abs_path(self.case.mesh)

    @property
    def ffd_input(self):
        """What defines the selected lattice: the absolute path of an ``ffd_files`` entry, or the
        ``FFDBoxConfig.definition`` of an ``ffd_box`` entry.
        """
        selected = self.geometry.ffd_selected
        return selected.definition if isinstance(selected, FFDBoxConfig) else self.abs_path(selected)

    @property
    def ffd_lattice(self):
        """Control points ``(ni, nj, nk, 3)`` of the selected lattice."""
        selected = self.geometry.ffd_selected
        if isinstance(selected, FFDBoxConfig):
            return selected.lattice
        return read_plot3d(self.abs_path(selected))

    @property
    def ffd_shape(self):
        """``(ni, nj, nk)`` of the selected lattice."""
        selected = self.geometry.ffd_selected
        if isinstance(selected, FFDBoxConfig):
            return selected.counts
        return plot3d_shape(self.abs_path(selected))

    def ffd_file(self, directory=None):
        """Plot3D file of the selected lattice, as pyGeo reads it.

        An ``ffd_files`` entry is its case-input file. An ``ffd_box`` is written to
        ``<directory>/<name>.xyz``: a run passes its ``ffd/`` directory, which
        ``make_run_dir`` has already filled on rank 0; with no directory the file
        goes to a per-process scratch directory. Nothing is written under
        ``cases/*/input/``.
        """
        selected = self.geometry.ffd_selected
        if not isinstance(selected, FFDBoxConfig):
            return self.abs_path(selected)
        lattice = selected.lattice
        if directory is None:
            # One scratch file per distinct lattice: boxes that share a name never share a file.
            directory = os.path.join(scratch_directory(), hashlib.sha256(lattice.tobytes()).hexdigest()[:16])
        path = os.path.join(directory, f"{self.geometry.ffd}.xyz")
        if not os.path.isfile(path):
            write_plot3d(lattice, path)
        return path

    @property
    def dat_path(self):
        return self.abs_path(self.geometry.dat_file) if self.geometry.dat_file else ""

    @property
    def thickness_stations(self):
        """``{x/c: min t/c}`` -- the shape ``geometry/ffd.py`` consumes."""
        return {x: t for x, t in self.constraints.thickness.stations}

    def to_dict(self):
        """Plain dict for provenance JSON. Strips private _explicit_keys fields."""

        def clean(value):
            if isinstance(value, dict):
                return {k: clean(v) for k, v in value.items() if not k.startswith("_")}
            if isinstance(value, (list, tuple)):
                return type(value)(clean(v) for v in value)
            return value

        return clean(asdict(self))
