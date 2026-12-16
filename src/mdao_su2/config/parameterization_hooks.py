"""Per-kind configuration hooks: the load-time checks, required keys and ``[dv.shape]`` table class.

One ``ParamHooks`` per geometry parameterization kind, keyed like
``geometry.parameterizations.PARAMETERIZATIONS``. The geometry registry holds
what the geometry needs; this table holds what the run configuration needs.
"""

from collections.abc import Callable
from dataclasses import dataclass

from ..geometry.parameterizations import PARAMETERIZATIONS
from .checks.files import cst_file_errors, ffd_file_errors
from .checks.geometry import cst_geometry_errors, hicks_henne_geometry_errors
from .dv_settings import HicksHenneDVConfig, ShapeDVConfig
from .feature_switches import find_value

__all__ = ["HOOKS", "ParamHooks", "hicks_henne_shape_keys", "cst_shape_keys", "ffd_shape_keys"]


def hicks_henne_shape_keys(block):
    """The ``[dv.shape]`` keys of a Hicks-Henne run."""
    keys = ["n_dv", "distribution", "bump_width", "bound", "scaler", "upper_only"]
    return tuple(f"{block}.{k}" for k in keys)


def cst_shape_keys(data, block):
    """The ``[dv.shape]`` and ``[geometry]`` keys of a CST run."""
    return (f"{block}.bound", f"{block}.scaler", "geometry.n_cst", "geometry.dat_file")


def ffd_shape_keys(data, block):
    """The ``[dv.shape]`` and ``[geometry]`` keys of an FFD run."""
    out = [f"{block}.bound", f"{block}.scaler", f"{block}.pattern", "geometry.ffd"]
    pattern = find_value(data, f"{block}.pattern")[1]
    if pattern == "grouped_shape":
        return (f"{block}.pattern", f"{block}.groups", "geometry.ffd")
    if pattern == "bspline":
        out += [f"{block}.n_basis", f"{block}.degree"]
    if not find_value(data, f"{block}.directions")[0]:
        out.append(f"{block}.direction")
    return tuple(out)


def _ffd_validate(cfg):
    return []


def _no_file_errors(cfg):
    return []


def _hh_required_keys(data, block):
    return hicks_henne_shape_keys(block)


@dataclass(frozen=True)
class ParamHooks:
    """What the run configuration reads from one parameterization kind.

    ``validate(cfg)`` returns the kind's ``[geometry]``/``[dv.shape]`` errors,
    ``check_files(cfg)`` its input-file errors, ``required_keys(data, block)``
    the TOML keys ``[dv.shape]`` needs and ``shape_config`` the ``[dv.shape]``
    table class.
    """

    validate: Callable[[object], list]
    check_files: Callable[[object], list]
    required_keys: Callable[[dict, str], tuple]
    shape_config: type


HOOKS = {
    "ffd": ParamHooks(
        validate=_ffd_validate,
        check_files=ffd_file_errors,
        required_keys=ffd_shape_keys,
        shape_config=ShapeDVConfig,
    ),
    "cst": ParamHooks(
        validate=cst_geometry_errors,
        check_files=cst_file_errors,
        required_keys=cst_shape_keys,
        shape_config=ShapeDVConfig,
    ),
    "hicks_henne": ParamHooks(
        validate=hicks_henne_geometry_errors,
        check_files=_no_file_errors,
        required_keys=_hh_required_keys,
        shape_config=HicksHenneDVConfig,
    ),
}

assert set(HOOKS) == set(PARAMETERIZATIONS), "HOOKS keys must equal geometry.parameterizations.PARAMETERIZATIONS"
