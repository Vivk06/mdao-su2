"""Span load, span efficiency and Trefftz efficiency of a wing from its surface pressure.

- Sectional lift: each wall triangle carries the force ``-Cp * A`` (per unit
  dynamic pressure; ``A`` is its area vector pointing out of the body), which is
  split into lift and drag with the angle of attack. Triangles are binned by
  their centroid's spanwise coordinate, so the strips add up to the total
  exactly: ``sum(l' dy) / S_ref = C_L``.
- ``e = C_L^2 / (pi AR C_D)`` with the solver ``C_D``. A zero-lift drag
  correction ``e0`` is not computed here; the ``span_efficiency`` extension
  provides it as a run hook.
- ``e_trefftz``: a sine-series fit of the span load, ``l'(theta) = sum A_n
  sin(n theta)`` with ``y = s cos(theta)``, gives ``A_1^2 / sum n A_n^2``: the
  efficiency the load shape alone implies (1 for an elliptic load).

Wing-section intersection lives in geometry/section_cut.py.
"""

import math
import os
from dataclasses import dataclass

import numpy as np

from mdao_su2.base.errors import ConfigError
from mdao_su2.config.toml_processor import check_keys


@dataclass(frozen=True)
class SpanLoadConfig:
    """``[extensions.span_load]``: span load, e and the Trefftz efficiency after the run.

    Toggle ``extensions.span_load``. When on: ``n_stations``, ``span_axis``,
    ``lift_axis``, ``semispan`` (the b/2 of the elliptic reference) and
    ``aspect_ratio`` are required.
    """

    enabled: bool = False
    n_stations: int | None = None
    span_axis: str | None = None
    lift_axis: str | None = None
    semispan: float | None = None
    aspect_ratio: float | None = None

    @classmethod
    def from_dict(cls, data):
        check_keys(cls, data, "[extensions.span_load]")
        d = dict(data)
        if "n_stations" in d:
            d["n_stations"] = int(d["n_stations"])
        for k in ("semispan", "aspect_ratio"):
            if k in d:
                d[k] = float(d[k])
        cfg = cls(**d)
        if cfg.enabled:
            for k in ("span_axis", "lift_axis"):
                if getattr(cfg, k) not in ("x", "y", "z"):
                    raise ConfigError(f"[extensions.span_load] {k} must be x, y or z")
            if cfg.span_axis == cfg.lift_axis:
                raise ConfigError("[extensions.span_load] span_axis and lift_axis differ")
            if not (cfg.n_stations >= 4 and cfg.semispan > 0 and cfg.aspect_ratio > 0):
                raise ConfigError(
                    "[extensions.span_load] n_stations >= 4, semispan > 0 and aspect_ratio > 0 are needed"
                )
        return cfg


def parse_settings(raw):
    return SpanLoadConfig.from_dict(raw)


def validate(cfg, settings):
    return []


AXES = {"x": 0, "y": 1, "z": 2}


def area_vectors(points, tris, lift_axis="z"):
    """Triangle area vectors, oriented out of the body.

    A wing's upper surface faces +lift and its lower surface -lift, so the
    outward set has ``sum(A_lift * (h - h_mid)) > 0``; the whole set is flipped
    otherwise (a mesh's own orientation convention does not matter here).
    """
    p = np.asarray(points, dtype=float)
    t = np.asarray(tris, dtype=int)
    a = 0.5 * np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    k = AXES[lift_axis]
    h = p[t].mean(axis=1)[:, k]
    if np.sum(a[:, k] * (h - 0.5 * (h.min() + h.max()))) < 0.0:
        a = -a
    return a


def span_load(points, tris, cp, alpha_deg, s_ref, n_stations, span_axis="y", lift_axis="z", flow_axis="x"):
    """Sectional lift ``l' = c_l c`` (per unit span, per unit dynamic pressure) in strips."""
    p = np.asarray(points, dtype=float)
    t = np.asarray(tris, dtype=int)
    a = area_vectors(p, t, lift_axis)
    force = -np.asarray(cp, dtype=float)[t].mean(axis=1)[:, None] * a
    al = math.radians(alpha_deg)
    e_flow, e_lift = np.zeros(3), np.zeros(3)
    e_flow[AXES[flow_axis]] = 1.0
    e_lift[AXES[lift_axis]] = 1.0
    lift = force @ (-math.sin(al) * e_flow + math.cos(al) * e_lift)
    drag = force @ (math.cos(al) * e_flow + math.sin(al) * e_lift)
    y = p[t].mean(axis=1)[:, AXES[span_axis]]
    y0, y1 = float(p[:, AXES[span_axis]].min()), float(p[:, AXES[span_axis]].max())
    edges = np.linspace(y0, y1, int(n_stations) + 1)
    k = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, n_stations - 1)
    dy = np.diff(edges)
    strip_lift = np.bincount(k, weights=lift, minlength=n_stations)
    return {
        "y": 0.5 * (edges[:-1] + edges[1:]),
        "dy": dy,
        "edges": edges,
        "lprime": strip_lift / dy,
        "CL": float(lift.sum() / s_ref),
        "CD_pressure": float(drag.sum() / s_ref),
        "n_triangles": int(len(t)),
    }


def elliptic_load(y, cl, s_ref, semispan):
    """``l'(y)`` of an elliptic load with the same C_L on a half wing of area ``s_ref``."""
    l0 = 4.0 * cl * s_ref / (math.pi * semispan)
    return l0 * np.sqrt(np.clip(1.0 - (np.asarray(y) / semispan) ** 2, 0.0, None))


def trefftz_efficiency(y, lprime, semispan, n_modes=9):
    """``A_1^2 / sum n A_n^2`` from a least-squares odd sine series of the load."""
    theta = np.arccos(np.clip(np.asarray(y, dtype=float) / semispan, -1.0, 1.0))
    modes = np.arange(1, 2 * n_modes, 2)
    basis = np.sin(np.outer(theta, modes))
    coef, *_ = np.linalg.lstsq(basis, np.asarray(lprime, dtype=float), rcond=None)
    return float(coef[0] ** 2 / np.sum(modes * coef**2)), coef


def span_efficiency(cl, cd, aspect_ratio):
    """``e = C_L^2 / (pi AR C_D)``."""
    return cl**2 / (math.pi * aspect_ratio * cd)


def from_surface_vtu(path, alpha_deg, cd, s_ref, sl):
    """The full record for one SU2 ``surface_flow.vtu`` and a ``[extensions.span_load]`` settings."""
    from su2plot.vtu import read_su2_vtu, triangles

    data = read_su2_vtu(path)
    pts = np.asarray(data["points"], dtype=float)
    load = span_load(
        pts,
        triangles(data),
        data["point_data"]["Pressure_Coefficient"],
        alpha_deg,
        s_ref,
        sl.n_stations,
        sl.span_axis,
        sl.lift_axis,
    )
    e = span_efficiency(load["CL"], cd, sl.aspect_ratio)
    e_tr, coef = trefftz_efficiency(load["y"], load["lprime"], sl.semispan)
    return {
        "surface": path,
        "alpha_deg": alpha_deg,
        "CL_integrated": load["CL"],
        "CD": cd,
        "aspect_ratio": sl.aspect_ratio,
        "e": e,
        "e_trefftz": e_tr,
        "sine_coefficients": coef.tolist(),
        "y": load["y"].tolist(),
        "lprime": load["lprime"].tolist(),
        "lprime_elliptic": elliptic_load(load["y"], load["CL"], s_ref, sl.semispan).tolist(),
        "note": "e uses the solver C_D",
    }


def compute_run_span_load(cfg, rundir, result):
    """The ``span_load`` block of a finished run's results file, one record per point.

    Reads each point's ``final/<point>/surface.vtu`` (``output/run_directory.py``).
    """
    sl = cfg.registry.settings("span_load")
    records = []
    for point, res in zip(cfg.points, result["points"]):
        vtu = os.path.join(rundir.final, point.id, "surface.vtu")
        if not os.path.isfile(vtu):
            records.append({"point": point.id, "error": f"no final/{point.id}/surface.vtu"})
            continue
        rec = from_surface_vtu(vtu, float(res["alpha"]), float(res["C_D"]), cfg.case.reference.area, sl)
        rec["point"] = point.id
        records.append(rec)
    return {"points": records}


def register(registry):
    """Publish the span-load result at its established top-level key."""
    from mdao_su2.config.extension_api import RunHook

    registry.add_hook(
        RunHook("span_load", after_run, result_key="span_load", enabled=lambda settings: settings.enabled)
    )


def after_run(ctx):
    return compute_run_span_load(ctx.cfg, ctx.rundir, ctx.result)


def load_record(surface, alpha_deg, s_ref, semispan, n_stations, span_axis="y", lift_axis="z"):
    """Strip load and matching elliptic and Trefftz records for a plot."""
    from su2plot.vtu import triangles

    pts = np.asarray(surface["points"], dtype=float)
    data = surface["point_data"]
    load = span_load(
        pts, triangles(surface), data["Pressure_Coefficient"], alpha_deg, s_ref, n_stations, span_axis, lift_axis
    )
    e_tr, _ = trefftz_efficiency(load["y"], load["lprime"], semispan)
    return {
        "y": load["y"],
        "lprime": load["lprime"],
        "CL": load["CL"],
        "e_trefftz": e_tr,
        "elliptic": elliptic_load(load["y"], load["CL"], s_ref, semispan),
    }
