"""Shared wing-section intersection independent of plotting and extensions."""

import numpy as np


def section_cut(points, faces, y_station):
    """Points (m,2) as (x, z) where the wall crosses y=const. Nodes on the plane are included."""
    hits = []
    for face in faces:
        n = len(face)
        for a in range(n):
            i, j = face[a], face[(a + 1) % n]
            ya, yb = points[i, 1], points[j, 1]
            if ya == y_station:
                hits.append((points[i, 0], points[i, 2]))
            if (ya - y_station) * (yb - y_station) < 0.0:
                t = (y_station - ya) / (yb - ya)
                p = points[i] + t * (points[j] - points[i])
                hits.append((p[0], p[2]))
    if not hits:
        raise ValueError(f"no wall intersection at y={y_station}")
    return np.unique(np.round(np.array(hits), 12), axis=0)
