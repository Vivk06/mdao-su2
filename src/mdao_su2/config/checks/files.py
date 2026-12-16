"""Input-file checks: mesh, lattice, DAT file, restart sources and primal/adjoint cfg parity."""

import os

from ...base.errors import ConfigError
from ...solver.cfg_file import (
    CfgParityError,
    assert_cfg_parity,
    generate_cfg_content,
    intentional_differences,
    parse_cfg_content,
)
from ..design_start import history_path, read_start, seed_plan
from .case import check_markers_against_mesh
from .geometry import check_cst_surface, check_symmetry_pin_mesh


def cst_file_errors(cfg):
    """The CST ``dat_file`` exists and is the mesh wall."""
    errors = []
    if cfg.geometry.dat_file:
        dat = cfg.dat_path
        if not os.path.isfile(dat):
            errors.append(f"[geometry] dat_file not found: {dat}")
        elif os.path.isfile(cfg.mesh_path):
            errors += check_cst_surface(cfg)
    return errors


def ffd_file_errors(cfg):
    """The selected lattice exists, and its spanwise sections match ``[dv.twist] n``."""
    errors = []
    try:
        selected = cfg.geometry.ffd_selected
    except ConfigError as exc:
        return [str(exc)]
    if isinstance(selected, str) and not os.path.isfile(cfg.abs_path(selected)):
        return [f"[geometry] ffd file not found: {cfg.abs_path(selected)}"]
    if cfg.dv.twist.enabled:
        nj = cfg.ffd_shape[1]
        if nj != cfg.dv.twist.n:
            source = cfg.abs_path(selected) if isinstance(selected, str) else f"[geometry.ffd_box.{cfg.geometry.ffd}]"
            errors.append(
                f"[dv.twist] n = {cfg.dv.twist.n} but {source} has {nj} spanwise (j) sections; twist sets one per section"
            )
    return errors


def check_input_files(cfg):
    """Every input file, checked before anything expensive starts."""
    from ..parameterization_hooks import HOOKS

    errors = []
    paths = [("case.mesh", cfg.mesh_path)]
    for label, path in paths:
        if not os.path.isfile(path):
            errors.append(f"[case] {label} not found: {path}")
    if os.path.isfile(cfg.mesh_path):
        errors += check_markers_against_mesh(cfg)
        if cfg.geometry.pin_symmetry and cfg.case.markers_of("sym"):
            errors += check_symmetry_pin_mesh(cfg)
    hooks = HOOKS.get(cfg.geometry.parameterization)
    if hooks is not None:
        errors += hooks.check_files(cfg)

    if cfg.restart.hot_start and cfg.execution.task == "run_driver":
        hot, own = cfg.hot_start_path, history_path(cfg)
        if not os.path.isfile(hot):
            errors.append(f"[restart] hot_start not found: {hot}")
        elif own is not None and os.path.realpath(hot) == os.path.realpath(own):
            errors.append(f"[restart] hot_start {hot} is the history this run writes; copy it elsewhere first")

    # A design start or seed that does not resolve would start the run from
    # the wrong state without a message, so every problem fails here.
    for check in (read_start, seed_plan):
        try:
            check(cfg)
        except ConfigError as exc:
            errors.append(str(exc))
    return errors


def check_cfg_parity(cfg):
    """Primal/adjoint parity: the two cfgs must describe the same problem:
    the physics keys agree, and every key that differs is a declared difference
    (registry ``parity``/``side`` or a side-specific passthrough).
    """
    errors = []
    allowed = intentional_differences(cfg)
    for point in cfg.points:
        primal = generate_cfg_content(cfg, point, is_adjoint=False)
        adjoint = generate_cfg_content(cfg, point, is_adjoint=True)
        try:
            assert_cfg_parity(primal, adjoint, as_text=True)
        except CfgParityError as exc:
            errors.append(f"point {point.id}: {exc}")
        p, a = parse_cfg_content(primal), parse_cfg_content(adjoint)
        undeclared = sorted(k for k in set(p) | set(a) if p.get(k) != a.get(k) and k not in allowed)
        if undeclared:
            errors.append(
                f"point {point.id}: primal/adjoint differ on undeclared "
                f"key(s) {undeclared}; the adjoint would linearize a "
                f"flow the primal did not solve"
            )
    return errors
