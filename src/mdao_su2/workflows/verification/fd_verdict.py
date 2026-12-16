"""Bands, normalization and verdicts for finite-difference rows."""

import numpy as np

from ...config.execution_settings import normal_force_slope
from ...records.output.tables import readable_response, render_table

NO_BAND_WARNING = (
    "No acceptance band stated: differences are reported, not judged. "
    "FD error depends on step size and cancellation (C_r); judge these "
    "rows or state a band."
)
FD_NOISE_VERDICT = "within FD noise"


def _analytic(d):
    return np.atleast_1d(np.squeeze(d["J_rev"]))


def _row_functional(of, verification):
    """'sp0.C_M' -> 'C_M'; the objective path -> the objective's C_r key."""
    functional = of.split(".")[-1]
    return verification.OBJECTIVE_CR_KEY if functional in ("obj", "obj_out") else functional


def _pivot_normalizer(data, of, wrt, point_state):
    """|dC_N/dalpha| for the point owning ``of``, or None when absent.

    A body-axis moment transfers with the body-normal force, so a moment-row
    error read as a pivot shift is |adjoint - FD| / |dC_N/dalpha|
    (``config/execution_settings.py::normal_force_slope``). It needs the point's C_L and
    C_D alpha rows and its baseline alpha, C_L and C_D; without one the
    pivot-gated row fails rather than falling back to a relative band.
    """
    point = of.rsplit(".", 1)[0]
    dcl = data.get((f"{point}.C_L", wrt))
    dcd = data.get((f"{point}.C_D", wrt))
    state = (point_state or {}).get(point)
    if dcl is None or dcd is None or state is None:
        return None
    alpha_deg, cl, cd = state
    return abs(normal_force_slope(float(_analytic(dcl)[0]), float(_analytic(dcd)[0]), cl, cd, alpha_deg))


def _shape_cr(verification, functional, i, tag):
    """Measured cancellation ratio for a shape row, or None when not measured."""
    cr = verification.cancellation_cr.get(functional)
    if cr and i < len(cr) and (tag is None or verification.cancellation_cr_param == tag):
        return float(cr[i])
    return None


def _row_tag(wrt, param_tag):
    """C_r tables are per parameterization; twist rows have their own tag."""
    return "twist" if wrt == "twist" else param_tag


def _jacobian(d, key):
    """An OpenMDAO check_totals block as (output index, DV index)."""
    return np.atleast_2d(np.asarray(d[key], dtype=float))


def judge_rows(data, shape_rows, verification, param_tag, geometry_paths=(), fd_noise=None, point_state=None):
    """Report every derivative entry, and judge it when the run states bands.

    Returns ``(rows, failures)``. A row is one (output index, DV index) entry.
    Every row carries the adjoint, the FD value, ``|adjoint - FD|``, the
    relative difference, and ``C_r`` where it was measured. A pivot-gated row
    also carries its pivot-chord error. Without a stated band every row reads
    ``not judged`` with ``pass: None`` and ``failures`` is empty. A row is
    named ``d <of> / d <wrt>[i]``, or ``d <of>[k] / d <wrt>[i]`` when the
    output is a vector, as geometric constraints are. With bands,
    a row is inside its band, outside it, or NOT FD-VERIFIABLE: a tiered band
    past ``shape_band_cap``, where even a sign-flipped derivative would score
    inside. The last fails unless ``shape_rows_unverifiable`` names it,
    because reporting it as a pass is a gate that does not gate,
    which is forbidden. Rows of ``geometry_paths`` are reported and never judged.

    ``fd_noise`` maps ``(of, wrt, k, i)`` to the smallest ``|adjoint - FD|``
    the run's finite difference resolves. A row outside its band whose
    difference is below that reads ``within FD noise`` with ``pass: None``:
    the FD cannot tell it from agreement, so it neither passes nor fails.
    Each judged row also carries ``band_ratio``, its metric over its band.

    ``point_state`` maps a point path to its baseline ``(alpha_deg, C_L, C_D)``,
    which the pivot-chord normalizer needs.
    """
    v = verification
    judged = v.judged
    rows, failures = [], []
    for key, d in data.items():
        of, wrt = key
        functional = _row_functional(of, v)
        analytic = _jacobian(d, "J_rev")
        fd = _jacobian(d, "J_fd")
        is_shape = key in shape_rows
        tag = _row_tag(wrt, param_tag)
        kind = ("twist" if wrt == "twist" else "shape") if is_shape else "alpha"
        n_out = analytic.shape[0]
        for k in range(n_out):
            for i in range(analytic.shape[1]):
                a, f = float(analytic[k, i]), float(fd[k, i])
                output = of if n_out == 1 else f"{of}[{k}]"
                row = {
                    "derivative": f"d {output} / d {wrt}[{i}]",
                    "of": of,
                    "wrt": wrt,
                    "output_index": k,
                    "index": i,
                    "analytic": a,
                    "fd": f,
                    "abs_difference": abs(a - f),
                    "relative_error": abs(a - f) / max(abs(f), 1e-30),
                    "kind": kind,
                }
                cr = _shape_cr(v, functional, i, tag) if is_shape else None
                if cr is not None:
                    row["cancellation_ratio"] = cr
                resolved = (fd_noise or {}).get((of, wrt, k, i))
                if resolved is not None and of not in geometry_paths:
                    row["fd_noise_abs"] = resolved
                    if f != 0.0:  # a relative noise needs a nonzero FD value
                        row["fd_noise"] = resolved / abs(f)
                failure = _judge_row(
                    row, data, functional, tag, key, v, judged, of in geometry_paths, cr, output, point_state
                )
                rows.append(row)
                if failure:
                    row["failure"] = failure
                    failures.append(failure)
    return rows, failures


def _judge_row(row, data, functional, tag, key, v, judged, geometric, cr, output, point_state=None):
    """Fill ``row``'s band, verdict and note; return its failure line or None."""
    of, wrt = key
    a, f, i = row["analytic"], row["fd"], row["index"]
    label = f"d({output})/d({wrt})[{i}]"
    pivot = row["kind"] == "alpha" and not geometric and v.alpha_row_is_pivot_gated(functional)
    scale = _pivot_normalizer(data, of, wrt, point_state) if pivot else None
    if pivot:
        row["normalizer_dcn_dalpha"] = scale
        row["pivot_chord_error"] = abs(a - f) / scale if scale else float("inf")
    if geometric or not judged:
        row.update(band=None, verdict="not judged", note_kind=None, note="")
        row["pass"] = None
        if geometric:
            row.update(note_kind="geometry", note="geometric constraint")
        elif cr is not None:
            row["note_kind"] = "cancellation"
        elif row["kind"] != "alpha":
            row["note"] = "C_r not measured"
        return None
    if row["kind"] != "alpha":
        band = v.shape_row_band(functional, i, param=tag)
        row["band"] = band
        row["metric"] = "relative"
        row["note_kind"] = "cancellation" if cr is not None else "flat"
        row["note"] = "tiered band" if cr is not None else "flat band, C_r not measured"
        why = f" [C_r={cr:.1f}]" if cr is not None else " [flat: C_r unmeasured]"
        if band is None:
            return _unbanded(row, label, "shape_band")
        verifiable = v.shape_row_is_verifiable(functional, i, param=tag)
        row["fd_verifiable"] = bool(verifiable)
        if not verifiable:
            # Never 'pass': the band has no discriminating power.
            row["acknowledged"] = bool(v.shape_row_unverifiable_ack(functional, i))
            row["pass"] = False
            row["verdict"] = "unverifiable_acknowledged" if row["acknowledged"] else "unverifiable"
            row["note_kind"] = "unverifiable"
            row["note"] += "; not FD-verifiable"
            if row["acknowledged"]:
                return None
            return (
                f"{label}: NOT FD-VERIFIABLE{why} -- band {band:.2e} exceeds the "
                f"{v.shape_band_cap:.1e} cap, so a zeroed or sign-flipped "
                f"derivative would score inside it. Acknowledge the row in "
                f"[verification] shape_rows_unverifiable, or reduce C_r."
            )
        metric, unit = row["relative_error"], "rel"
    elif pivot:
        band = v.alpha_band_moment_pivot
        row["band"] = band
        row["metric"] = "pivot_chords"
        row["fd_verifiable"] = True
        row["note_kind"] = "pivot"
        row["note"] = f"pivot error {row['pivot_chord_error']:.2e} chords"
        if scale is None or not np.isfinite(scale) or scale <= 0:
            row["pass"] = False
            row["verdict"] = "fail"
            return (
                f"{label}: pivot-chord gate needs dC_N/d({wrt}) (the C_L and C_D "
                f"rows and the point state) as its normalizer and it is "
                f"{'missing' if scale is None else repr(scale)}."
            )
        if "fd_noise_abs" in row:
            row["fd_noise"] = row["fd_noise_abs"] / scale
        metric, unit = row["pivot_chord_error"], "chords"
        why = f" [pivot-chords, /|dC_N/dalpha|={scale:.6e}]"
    else:
        band = v.alpha_row_band(functional)
        row["band"] = band
        row["metric"] = "relative"
        row["fd_verifiable"] = True
        moment = functional == "C_M" and v.alpha_band_moment > 0
        row["note_kind"] = "moment" if moment else None
        row["note"] = "moment band" if moment else ""
        if band is None:
            return _unbanded(row, label, "alpha_band")
        metric, unit = row["relative_error"], "rel"
        why = " [moment]" if moment else ""
    row["pass"] = bool(np.all(np.isfinite([a, f, metric, band])) and metric <= band)
    row["verdict"] = "pass" if row["pass"] else "fail"
    if np.isfinite(metric) and np.isfinite(band) and band > 0:
        row["band_ratio"] = float(metric / band)
    if row["pass"]:
        return None
    noise = row.get("fd_noise")
    if noise is not None and np.isfinite(metric) and metric <= noise:
        row["pass"] = None
        row["verdict"] = FD_NOISE_VERDICT
        return None
    return f"{label}: analytic={a: .8e}  fd={f: .8e}  {unit}={metric:.3e} > {band:.1e}{why}"


def _unbanded(row, label, band_key):
    """A judged run reached a row no stated band covers: fail it, by name."""
    row["pass"] = False
    row["verdict"] = "fail"
    return f"{label}: no band stated for this row; set [verification] {band_key}"


def _wrt_text(row, point_ids):
    """``shape[15]``, ``twist[0]`` or ``alpha`` (``alpha[<point>]`` with several points) for a row."""
    wrt = row["wrt"]
    if wrt.startswith("alpha_"):
        k = int(wrt.split("_", 1)[1])
        return f"alpha[{point_ids[k]}]" if len(point_ids) > 1 and k < len(point_ids) else "alpha"
    return f"{wrt}[{row['index']}]"


def _metric(row):
    """The row's compared value: its relative difference, or the pivot error in chords."""
    return row["pivot_chord_error"] if row.get("metric") == "pivot_chords" else row["relative_error"]


def _verdict_word(row):
    return {"unverifiable_acknowledged": "unverifiable, acknowledged"}.get(row["verdict"], row["verdict"])


def _fmt(value, spec):
    return "-" if value is None else format(value, spec)


def allowed_text(verification):
    """The allowed relative difference of each row kind, stated once above the table."""
    v = verification

    def stated(value):
        return "unset" if value is None else f"{value:.1e}"

    if v.shape_band_floor is not None or v.shape_band_slope is not None:
        floor, slope = (f"{x:.0e}" if x is not None else "unset" for x in (v.shape_band_floor, v.shape_band_slope))
        shape = (
            f"shape max({floor}, {slope} x C_r) (else {stated(v.shape_band)} flat where no C_r is measured; "
            f"rows above {v.shape_band_cap:.1e} are not verifiable)"
        )
    else:
        shape = f"shape {stated(v.shape_band)} (flat, no C_r measured)"
    parts = [shape, f"alpha {stated(v.alpha_band)}"]
    if v.alpha_band_moment > 0:
        parts.append(f"C_M alpha {stated(v.alpha_band_moment)}")
    if v.alpha_band_moment_pivot > 0:
        parts.append(f"C_M alpha {stated(v.alpha_band_moment_pivot)} (pivot error in chords)")
    return "   ".join(parts)


def format_check_totals(rows, verification, prefix="", point_ids=(), points_text="", form=""):
    """The check_totals table: adjoint and FD side by side, with the allowed relative difference.

    Shape and twist rows come first, then a blank line and the alpha rows.
    Geometric-constraint rows are summarized as one line per constraint (row
    count and largest ``|adj-FD|``); the results file keeps every row.
    """
    geometric = [r for r in rows if r.get("note_kind") == "geometry"]
    rows = [r for r in rows if r.get("note_kind") != "geometry"]
    columns = [
        ("of", "<"),
        ("wrt", "<"),
        ("adjoint", ">"),
        ("FD", ">"),
        ("rel diff", ">"),
        ("allowed", ">"),
        ("FD noise", ">"),
        ("verdict", "<"),
    ]

    def cells(r):
        return [
            readable_response(r["of"], prefix),
            _wrt_text(r, point_ids),
            f"{r['analytic']:.5e}",
            f"{r['fd']:.5e}",
            f"{_metric(r):.2e}",
            _fmt(r.get("band"), ".1e"),
            _fmt(r.get("fd_noise"), ".2e"),
            _verdict_word(r),
        ]

    shape = [cells(r) for r in rows if r["kind"] != "alpha"]
    alpha = [cells(r) for r in rows if r["kind"] == "alpha"]
    body = shape + ([None] if shape and alpha else []) + alpha
    lines = [f"[check_totals] {points_text}   {form} FD".rstrip()]
    if verification.judged:
        lines.append(f"  allowed rel diff:  {allowed_text(verification)}")
    lines += ["", *render_table(columns, body, indent=2), ""]
    if verification.judged:
        lines.append("  A row fails when its rel diff exceeds the allowed value by more than its FD noise.")
    if any(r["verdict"] in ("unverifiable", "unverifiable_acknowledged") for r in rows):
        lines.append(
            "  unverifiable: the allowed value exceeds its cap, so a zeroed or sign-flipped derivative would "
            "pass; acknowledge the row in [verification] shape_rows_unverifiable or reduce C_r."
        )
    lines += _geometry_summary(geometric, prefix)
    return lines


def _geometry_summary(rows, prefix=""):
    """One line per geometric constraint: row count, largest ``|adj-FD|``, not judged."""
    if not rows:
        return []
    by_output = {}
    for r in rows:
        by_output.setdefault(readable_response(r["of"], prefix), []).append(r)
    width = max(len(name) for name in by_output)
    lines = ["", "  geometry rows, not judged (every row is in results_check_totals.json)"]
    for name, group in by_output.items():
        largest = max(r["abs_difference"] for r in group)
        lines.append(f"  {name:<{width}}  {len(group):6d} rows   largest |adj-FD| {largest:9.2e}")
    return lines


def _exceeding_table(rows, prefix, point_ids):
    body = [
        [readable_response(r["of"], prefix), _wrt_text(r, point_ids), f"{_metric(r):.2e}", _fmt(r.get("band"), ".1e")]
        for r in rows
    ]
    columns = [("of", "<"), ("wrt", "<"), ("rel diff", ">"), ("allowed", ">")]
    return render_table(columns, body, indent=2)


def summarize_check_totals(rows, verdict, prefix="", point_ids=(), results_name="results_check_totals.json"):
    """The verdict and, for each row that did not pass, its rel diff against what is allowed."""
    judged = [r for r in rows if r.get("band") is not None]
    failed = [r for r in rows if r.get("failure")]
    noisy = [r for r in rows if r["verdict"] == FD_NOISE_VERDICT]
    if verdict == "not judged":
        return [NO_BAND_WARNING, "", f"  rows: {results_name}"]
    if verdict == "pass":
        return [
            f"check_totals passed: all {len(judged)} judged rows are within their allowed rel diff",
            "",
            f"  rows: {results_name}",
        ]
    if verdict == "fail":
        lines = [f"check_totals failed: {len(failed)} of {len(judged)} judged rows exceed their allowed rel diff", ""]
        lines += _exceeding_table(failed, prefix, point_ids)
        if noisy:
            lines += [
                "",
                f"  {len(noisy)} more row(s) exceed it by less than their FD noise (verdict: {FD_NOISE_VERDICT}).",
            ]
    else:
        lines = [
            f"check_totals inconclusive: {len(noisy)} of {len(judged)} judged rows exceed their allowed rel diff "
            "by less than their FD noise",
            "",
            *_exceeding_table(noisy, prefix, point_ids),
            "",
            "  To judge them, converge the primal further ([solver.primal] conv_residual_minval) "
            "or use a larger [verification] step.",
        ]
    return [*lines, "", f"  rows: {results_name}"]
