"""FFD boxes: inline tables, recipe reproduction, wing lattice layout, Plot3D I/O."""

import pytest

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.dv_settings import FFDBoxConfig


def test_invalid_lattice_tables_are_rejected():
    # an invalid box is rejected
    for change, message in [
        ({"counts": [1, 2, 2]}, "counts must each be >= 2"),
        ({"counts": [3, 2]}, "counts must be \\[ni, nj, nk\\]"),
        ({"corners": [[0.0, 0.0, 0.0]] * 8}, "non-degenerate hexahedron"),
        ({"stations_i": [0.0, 0.5, 1.0]}, "stations_i has 3 entries"),
        ({"stations_i": [0.1, 0.5, 0.9, 1.0] + [1.0] * 6}, "must start at 0 and end at 1"),
        ({"stations_i": [0.0, 0.3, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]}, "strictly increasing"),
    ]:
        box = {"corners": [[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0)], "counts": [10, 2, 2]}
        with pytest.raises(ConfigError, match=message):
            FFDBoxConfig.from_dict({**box, **change}, "b")

    # a swapped corner order is a twisted hexahedron
    corners = [[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0)]
    corners[1], corners[2] = (corners[2], corners[1])
    with pytest.raises(ConfigError, match="one sign at all 8 corners"):
        FFDBoxConfig.from_dict({"corners": corners, "counts": [3, 3, 3]}, "b")
