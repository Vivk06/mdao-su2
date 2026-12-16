"""Run-scoped registry for user extensions declared in the ``[extensions]`` table.

An extension adds a response computed in Python from SU2's nodal wall loads
(with its own adjoint seed), plus optional run hooks, without core code naming
it. A run names its extensions in TOML::

    [extensions]
    modules = ["<name>"]
    paths = []                   # extra directories put on sys.path first

    [extensions.<name>]          # settings of that module, parsed by the module
    key = "value"

Module convention: ``extensions/<name>/__init__.py`` defines
``register(registry)``; when it has settings it also defines
``parse_settings(raw) -> settings`` (a dataclass, or ``None`` when ``raw`` is
empty) and ``validate(cfg, settings) -> list[str]`` (error messages, collected
with the other load-time checks).

Every rank loads the same configuration, so every rank registers the same
set: registration must not depend on rank or environment. The registry holds
specs and callables only, never module objects, so it survives ``deepcopy``.
"""

import importlib
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from ..solver.response_comp import ResponseContext

__all__ = [
    "AdjointPlan",
    "ExtensionRegistry",
    "ExtensionsConfig",
    "PrimalResult",
    "ResponseContext",
    "ResponseSpec",
    "RunContext",
    "RunHook",
    "load_extensions",
    "validate_extensions",
]

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


@dataclass(frozen=True)
class PrimalResult:
    """Outcome of ``ResponseSpec.evaluate`` on one primal solve."""

    value: float
    failure: str | None = None
    #: Same-design state handed to ``adjoint_plan``.
    state: object = None
    #: JSON-able per-point record.
    diagnostics: dict | None = None


@dataclass(frozen=True)
class AdjointPlan:
    """How the adjoint of one response differs from an SU2 objective's.

    Attributes
    ----------
    flow_load_seeds : dict
        ``{(marker_id, vertex): tuple of floats}`` on owned vertices; the seam
        applies each with ``SetMarkerCustomFlowLoadAdjoint`` before the solve.
    explicit_partials : callable or None
        ``fn(ctx) -> ndarray`` of the shape of ``djdx``: rank-local, owned
        nodes once per global id; the seam adds it before the final reduction.
    artifacts : callable or None
        ``fn(ctx, djdx_su2_local, partial_local)``, collective, called before
        the adjoint driver is finalized.
    """

    flow_load_seeds: dict = field(default_factory=dict)
    explicit_partials: Callable | None = None
    artifacts: Callable | None = None


@dataclass(frozen=True)
class RunContext:
    """What a run hook sees after the run."""

    cfg: Any
    rundir: Any
    result: Any
    settings: Any


@dataclass(frozen=True)
class RunHook:
    """Runs ``after_run(ctx) -> dict`` on run-rank 0 after the run; calls no collective."""

    name: str
    after_run: Callable
    owner: str = ""
    requires: tuple[str, ...] = ()
    result_key: str | None = None
    enabled: Callable | None = None


@dataclass(frozen=True)
class ResponseSpec:
    """One extension response: identity, SU2 placeholder, files and callables."""

    name: str
    output: str
    functional_id: str
    #: Placeholder SU2 token the adjoint runs, e.g. ``MOMENT_Z``.
    su2_objective: str
    #: ``OBJECTIVE_WEIGHT`` of the placeholder, as a cfg string.
    objective_weight: str
    #: Appended to ``SOLUTION_ADJ_FILENAME`` and ``RESTART_ADJ_FILENAME``.
    stem_suffix: str
    #: SU2 restart suffix of this adjoint.
    restart_tag: str
    #: As ``response_catalog.Response.alpha_rule``.
    alpha_rule: str
    supports: Callable
    evaluate: Callable
    adjoint_plan: Callable
    history_fields: tuple = ()
    diagnostic_lines: Callable | None = None
    owner: str = ""


class ExtensionRegistry:
    """Responses and hooks registered by the extensions of one run."""

    def __init__(self):
        self._responses = []
        self._hooks = []
        self._settings = {}
        self._parsers = {}
        self._validators = {}
        self._owner = ""

    # --------------------------------------------------------- registration

    def add_response(self, spec):
        """Register ``spec``; reject any name, output, functional, tag or stem already taken."""
        from ..solver.response_catalog import CATALOG

        core_names = {r.name for r in CATALOG} | {"moment"}
        core_outputs = {r.output for r in CATALOG} | {"C_M"}
        core_functionals = {r.functional for r in CATALOG}
        key = spec.name.lower()
        if key in core_names or spec.output in core_outputs or spec.functional_id in core_functionals:
            raise ValueError(f"extension response {spec.name!r} collides with a core catalog entry")
        for other in self._responses:
            if key == other.name.lower() or spec.output == other.output or spec.functional_id == other.functional_id:
                raise ValueError(f"extension response {spec.name!r} collides with {other.name!r}")
            if spec.restart_tag == other.restart_tag:
                raise ValueError(f"extension response {spec.name!r}: restart tag {spec.restart_tag!r} is taken")
            if spec.stem_suffix == other.stem_suffix:
                raise ValueError(f"extension response {spec.name!r}: stem suffix {spec.stem_suffix!r} is taken")
        self._responses.append(replace(spec, owner=self._owner))

    def add_hook(self, hook):
        """Register a hook with one unique name and result destination."""
        if any(h.name == hook.name for h in self._hooks):
            raise ValueError(f"extension hook {hook.name!r} is registered twice")
        reserved = {
            "points",
            "task",
            "objective",
            "constraints",
            "extensions",
            "status",
            "derivative_mode",
            "responses",
            "convergence",
            "optimizer",
            "totals",
            "cost",
            "adjoint_reuse",
            "diagnostics",
            "shape_sensitivities",
            "parameterization",
            "judged",
            "verdict",
            "rows",
            "failures",
            "pass",
        }
        destination = hook.result_key
        if destination in reserved:
            raise ValueError(f"extension hook {hook.name!r}: result key {destination!r} is reserved")
        if any(
            (h.result_key or ("extensions", h.name)) == (destination or ("extensions", hook.name)) for h in self._hooks
        ):
            raise ValueError(f"extension hook {hook.name!r}: result destination is registered twice")
        self._hooks.append(replace(hook, owner=self._owner))

    # --------------------------------------------------------------- queries

    @property
    def responses(self):
        return tuple(self._responses)

    @property
    def hooks(self):
        """Hooks in dependency order; reject missing producers and cycles early."""
        by_name = {hook.name: hook for hook in self._hooks}
        ordered = []
        pending = dict(by_name)
        for hook in self._hooks:
            missing = set(hook.requires) - by_name.keys()
            if missing:
                raise ValueError(f"extension hook {hook.name!r} requires missing producer {sorted(missing)}")
        while pending:
            ready = [hook for hook in pending.values() if all(req not in pending for req in hook.requires)]
            if not ready:
                raise ValueError(f"extension hook dependency cycle: {list(pending)}")
            for hook in ready:
                ordered.append(hook)
                del pending[hook.name]
        return tuple(ordered)

    @property
    def parsers(self):
        """``{module: parse_settings}`` of the loaded modules that define one."""
        return dict(self._parsers)

    @property
    def validators(self):
        """``{module: validate}`` of the loaded modules that define one."""
        return dict(self._validators)

    def response(self, name):
        """The spec named ``name`` (case-insensitive), or ``None``."""
        key = str(name).lower()
        return next((s for s in self._responses if s.name.lower() == key), None)

    def by_functional(self, functional_id):
        """The spec whose functional ID is ``functional_id``, or ``None``."""
        return next((s for s in self._responses if s.functional_id == str(functional_id)), None)

    def settings(self, module):
        """Parsed settings of ``module``, or ``None``."""
        return self._settings.get(module)

    def set_settings(self, module, settings):
        if settings is not None:
            self._settings[module] = settings

    @property
    def stem_suffixes(self):
        """``{stem suffix: response name}``."""
        return {s.stem_suffix: s.name for s in self._responses}

    @property
    def restart_tags(self):
        """``{functional ID: SU2 restart tag}``."""
        return {s.functional_id: s.restart_tag for s in self._responses}

    def record(self, name):
        """The ``response_catalog.Response`` of the response named ``name``."""
        from ..solver import response_catalog

        spec = self.response(name)
        if spec is None:
            raise ValueError(f"unknown extension response {name!r}")
        return response_catalog.Response(
            spec.name,
            spec.output,
            spec.su2_objective,
            "",
            "extension",
            spec.alpha_rule,
            "coefficient",
            "monitored",
            custom_functional=spec.functional_id,
        )


def load_extensions(modules, paths):
    """Import ``extensions.<name>`` for each of ``modules`` and call its ``register``.

    Parameters
    ----------
    modules : iterable of str
        Extension module names.
    paths : iterable of str
        Directories prepended to ``sys.path`` when absent.
    """
    for path in paths:
        if path not in sys.path:
            sys.path.insert(0, path)
    registry = ExtensionRegistry()
    for name in modules:
        module = importlib.import_module(f"extensions.{name}")
        registry._owner = name
        try:
            module.register(registry)
        finally:
            registry._owner = ""
        if hasattr(module, "parse_settings"):
            registry._parsers[name] = module.parse_settings
        if hasattr(module, "validate"):
            registry._validators[name] = module.validate
    return registry


@dataclass(frozen=True)
class ExtensionsConfig:
    """``[extensions]``: modules to load, extra import paths, per-module settings."""

    modules: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()
    #: Module name -> parsed settings (a dataclass).
    settings: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data):
        from ..base.errors import ConfigError

        modules = data.get("modules", [])
        paths = data.get("paths", [])
        for key, value in (("modules", modules), ("paths", paths)):
            if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) and v for v in value):
                raise ConfigError(f"[extensions] {key} must be a list of non-empty strings")
        bad = [m for m in modules if not m.isidentifier()]
        if bad:
            raise ConfigError(f"[extensions] modules {bad} must be Python identifiers")
        if len(set(modules)) != len(modules):
            raise ConfigError("[extensions] modules lists a module twice")
        tables = {k: v for k, v in data.items() if k not in ("modules", "paths")}
        unlisted = sorted(set(tables) - set(modules))
        if unlisted:
            raise ConfigError(f"[extensions] settings for {unlisted}, which are not in modules {list(modules)}")
        for key, value in tables.items():
            if not isinstance(value, dict):
                raise ConfigError(f"[extensions] {key!r} must be a table of settings")
        resolved = tuple(p if os.path.isabs(p) else os.path.join(_REPO_ROOT, p) for p in paths)
        try:
            registry = load_extensions(modules, resolved)
        except ImportError as exc:
            raise ConfigError(f"[extensions] cannot load modules {list(modules)}: {exc}") from None
        parsers = registry.parsers
        settings = {}
        for name in modules:
            raw = tables.get(name)
            parser = parsers.get(name)
            if parser is None:
                if raw:
                    raise ConfigError(f"[extensions.{name}] given, but the module defines no parse_settings")
                continue
            parsed = parser(raw or {})
            registry.set_settings(name, parsed)
            if parsed is not None:
                settings[name] = parsed
        out = cls(modules=tuple(modules), paths=tuple(paths), settings=settings)
        try:
            _ = registry.hooks
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
        object.__setattr__(out, "_registry", registry)
        return out

    @property
    def registry(self):
        """The run's registry; empty for a config that loads no extension."""
        reg = self.__dict__.get("_registry")
        if reg is None:
            reg = ExtensionRegistry()
            object.__setattr__(self, "_registry", reg)
        return reg


def validate_extensions(cfg):
    """Error messages of every loaded module's ``validate(cfg, settings)``."""
    registry = cfg.registry
    errors = []
    for module, fn in registry.validators.items():
        errors += list(fn(cfg, registry.settings(module)))
    return errors
