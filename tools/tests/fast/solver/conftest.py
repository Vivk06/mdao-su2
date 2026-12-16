"""Shared generated-cfg fixtures for the writer contract tests."""

import pytest
from support import RAE_MP4

from mdao_su2.config.toml_processor import load_config
from mdao_su2.solver import cfg_file as cfggen

MP4 = RAE_MP4


@pytest.fixture(scope="module")
def cfg():
    return load_config(MP4)


@pytest.fixture(scope="module")
def generated(cfg, tmp_path_factory):
    """All four point pairs, generated once per test module in a sandbox."""
    out = str(tmp_path_factory.mktemp("cfg"))
    pairs = cfggen.generate_point_cfgs(cfg, out, relative_to=out)
    return out, pairs
