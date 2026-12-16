"""Checks of ``[verification]``: cancellation-ratio tables, band discriminating
power and stated bands.
"""

from ...geometry.parameterizations import REGISTRY


def param_tag(cfg):
    """The tag a C_r table is keyed by: the kind's tag, or the kind itself when unknown."""
    kind = cfg.geometry.parameterization
    spec = REGISTRY.get(kind)
    return spec.tag(cfg) if spec else kind


def check_cancellation_cr(cfg):
    """A measured C_r table must declare the parameterization it was measured on."""
    v = cfg.verification
    if not v.cancellation_cr or not v.cancellation_cr_param:
        return []
    expected_tag = param_tag(cfg)
    if v.cancellation_cr_param != expected_tag:
        return [
            f"[verification] cancellation_cr_param={v.cancellation_cr_param!r} "
            f"but the running parameterization resolves to {expected_tag!r}. "
            f"C_r is measured per parameterization -- one row is one design "
            f"variable. Measure it for {expected_tag!r}, "
            f'or set cancellation_cr_param = "" to fall back to the flat '
            f"shape_band (assigning an empty cancellation_cr does NOT "
            f"clear an inherited table: tables merge, scalars replace)"
        ]
    return []


def check_band_discriminating_power(cfg):
    """A band must be able to fail: one that cannot reject a row is not a gate."""
    v = cfg.verification
    errors = []
    if v.alpha_band_moment > 0 and v.alpha_band_moment_pivot > 0:
        errors.append(
            "[verification] set alpha_band_moment OR alpha_band_moment_pivot, "
            "not both: they judge the same C_M alpha row by different metrics "
            "(relative error vs chords of equivalent pivot error) and which "
            "one applied would not be readable from the config"
        )
    if v.shape_band_cap < 0:
        errors.append("[verification] shape_band_cap must be >= 0 (0 disables the cap)")
    for func, rows in v.shape_rows_unverifiable.items():
        for i in rows:
            if i < 0:
                errors.append(f"[verification] shape_rows_unverifiable[{func!r}] has a negative row index {i}")
                continue
            crs = v.cancellation_cr.get(func)
            if not crs or i >= len(crs):
                errors.append(
                    f"[verification] shape_rows_unverifiable[{func!r}] names "
                    f"row {i}, but cancellation_cr[{func!r}] has "
                    f"{len(crs) if crs else 0} entries. Only a TIERED band can "
                    f"inflate past the cap, so only a row with a measured C_r "
                    f"can be acknowledged"
                )
                continue
            band = v.shape_row_band(func, i)
            if band is not None and v.shape_band_cap > 0 and band <= v.shape_band_cap:
                errors.append(
                    f"[verification] shape_rows_unverifiable[{func!r}] names "
                    f"row {i}, whose band is {band:.2e} -- inside the "
                    f"{v.shape_band_cap:.1e} cap, so the row IS verifiable. "
                    f"Remove it rather than record a real gate as unverified"
                )
    return errors


def check_verification_bands(cfg):
    """A check_totals run judges every row or none.

    With no band stated the run reports the differences unjudged. A run that states some
    bands must state every band its rows use, or a row nothing tested would
    read as passed. Rows past the end of a C_r table take the flat band at
    run time; the verdict fails such a row when ``shape_band`` is unset.
    """
    if cfg.execution.task != "check_totals":
        return []
    v = cfg.verification
    stated = v.stated_bands
    if not stated:
        return []
    needed = {"alpha_band"}
    tag = param_tag(cfg)
    functionals = [
        "C_D",
        *(["C_L"] if cfg.constraints.lift.enabled else []),
        *(["C_M"] if cfg.constraints.moment.enabled else []),
        *[c.path.rpartition(".")[2] for c in cfg.constraints.linear],
        *v.shape_outputs,
    ]
    groups = [(name, tag if name == "shape" else "twist") for name in cfg.geometry_dvs]
    for _group, group_tag in groups:
        for functional in functionals:
            if v.shape_row_is_tiered(functional, param=group_tag):
                needed |= {"shape_band_floor", "shape_band_slope"}
            else:
                needed.add("shape_band")
    missing = sorted(needed - set(stated))
    if missing:
        return [
            f"[verification] states {', '.join(stated)} but not "
            f"{', '.join(missing)}: a check_totals run that judges must "
            f"state a band for every row it produces, or none"
        ]
    return []
