"""``[geometry] pin_symmetry`` holds wall nodes on the half-model symmetry plane.

The ADODG Case 1 control-point box ends at x = 1.001, so its shape DVs lift the TE
off y = 0 unless the geometry component pins it, and the lifted corner stalls the
primal. These gates build only the
geometry chain (no solver), with the wall on rank 0 as SU2Builder partitions it.
"""

import os

os.environ.setdefault("OPENMDAO_REPORTS", "0")
from dataclasses import replace

import pytest
from mphys import MPhysVariables
from support import ADODG1_CASE, case_config

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.toml_processor import load_config, validate

_V = MPhysVariables.Aerodynamics.Surface
OUT = f"geometry.{_V.Geometry.COORDINATES_OUTPUT}"


def _config(name, pin=None):
    cfg = load_config(case_config(ADODG1_CASE, name), check_files=False)
    if pin is not None:
        cfg = replace(cfg, geometry=replace(cfg.geometry, pin_symmetry=pin))
    return cfg


def test_symmetry_pin_configuration_and_mesh_validation():
    # the validator refuses a pin without a symmetry plane
    cfg = _config("opt_ffd_thickness", pin=True)
    with pytest.raises(ConfigError, match="pin_symmetry"):
        validate(cfg, check_files=False)

    # the mesh check passes the half mesh and refuses a curved plane
    from mdao_su2.config.checks.geometry import check_symmetry_pin_mesh

    cfg = _config("opt_ffd_cp")
    assert check_symmetry_pin_mesh(cfg) == []
    swap = {"far": "sym", "sym": "far"}
    curved = replace(
        cfg,
        case=replace(cfg.case, boundaries=tuple((replace(b, bc=swap.get(b.bc, b.bc)) for b in cfg.case.boundaries))),
    )
    errors = check_symmetry_pin_mesh(curved)
    assert len(errors) == 1 and "axis-aligned" in errors[0], errors
