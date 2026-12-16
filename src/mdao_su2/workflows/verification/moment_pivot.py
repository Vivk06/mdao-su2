"""Moment-transfer identity instrument: dC_M/dalpha checked without a finite difference.

``MomentPivot`` rides on ``task="compute_totals"`` (``tasks/runner.py::execute``) and
adds the identity's rows to the results file under ``MomentPivot.name``.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from ...config.execution_settings import normal_force_slope
from ..model.adjoint_cache import reuse_adjoints

__all__ = ["MomentPivot", "MomentPivotConfig", "check_preconditions", "moment_pivot_responses"]


@dataclass(frozen=True)
class MomentPivotConfig:
    """The exact moment-transfer identity as a gate.

    For any two pivots on the chord line the transfer is algebraically exact::

        dC_M(P)/dalpha = dC_M(ref)/dalpha + (x_ref - x_P)/c * dC_N/dalpha

    with the BODY-frame normal force derivative built from the WIND-frame force
    derivatives the FD check already verifies (6.4e-6 / 8.4e-6 relative)::

        dC_N/dalpha = dC_L/dalpha*cos(a) + dC_D/dalpha*sin(a)
                      + (-C_L*sin(a) + C_D*cos(a)) * pi/180

    That last term is the frame-rotation contribution -- O(C_L*pi/180), the same
    size as dC_L/dalpha itself.  It is what makes this check non-trivial: it ties
    the alpha projection applied on the FORCE side to the NO-projection of the
    body-axis MOMENT (``solver/wall_seam.py::project_alpha``), so the identity holds only if both conventions are right
    together.  That intersection -- moment AND alpha -- is the one path the
    existing evidence never touches: the 17 C_M shape rows are moment-without-
    alpha, and the C_D/C_L alpha rows are alpha-without-moment.

    Cost is one primal plus three adjoints, no FD perturbation solves, because
    the FLOW does not depend on the moment reference point -- only the moment
    integration does.  Moving the pivot to the leading edge amplifies the signal
    74x (3.52e-2 against 4.75e-4), so the check is limited by the force
    adjoint's own 1.17e-6 absolute floor, i.e. 3.3e-5 relative -- 19x sharper
    than the cancellation-limited FD it replaces.
    """

    # Pivot the reference derivatives below were measured at, in chords.
    reference_pivot_x: float = 0.25
    # Reference-run measurements. All at THIS run's primal state, which the
    # pivot cannot change, so the two runs must otherwise be identical configs.
    dcm_dalpha_ref: float = 0.0
    dcl_dalpha: float = 0.0
    dcd_dalpha: float = 0.0
    cl: float = 0.0
    cd: float = 0.0
    alpha_deg: float = 0.0
    # Acceptance, in CHORDS of equivalent pivot error (same units as
    # VerificationConfig.alpha_band_moment_pivot, and the same rationale).
    band_pivot: float = 1.0e-4
    # Provenance of the reference numbers; printed and archived, never parsed.
    reference_run: str = ""

    def dcn_dalpha(self):
        """Body-frame dC_N/dalpha per degree, from the verified wind-frame pair."""
        return normal_force_slope(self.dcl_dalpha, self.dcd_dalpha, self.cl, self.cd, self.alpha_deg)

    def predict(self, pivot_x):
        """dC_M/dalpha this run must reproduce at its own pivot ``pivot_x``."""
        return self.dcm_dalpha_ref + (self.reference_pivot_x - pivot_x) * self.dcn_dalpha()


def check_preconditions(cfg, mp):
    """Error strings for a run the identity cannot judge: an incomplete or untestable reference state."""
    errors = []
    if mp.dcl_dalpha == 0.0:
        errors.append(
            "moment pivot: --dcl-dalpha 0 leaves dC_N/dalpha with no signal; supply the reference run's measured value"
        )
    if mp.band_pivot <= 0:
        errors.append("moment pivot: --band-pivot must be > 0")
    # The pivot SU2 actually integrates about is resolved_pivot(): a
    # [constraints.moment] pivot overrides [case.reference] origin_moment in
    # cfg_file. Checking the case field alone would let the gate
    # proceed with an unmoved pivot and waste a full solve.
    pivot_x = cfg.constraints.moment.resolved_pivot(cfg.case.reference.origin_moment)[0]
    if pivot_x == mp.reference_pivot_x:
        source = (
            "[constraints.moment] pivot"
            if cfg.constraints.moment.pivot is not None
            else "[case.reference] origin_moment"
        )
        errors.append(
            f"moment pivot: this run integrates the moment about "
            f"x = {pivot_x:g} (from {source}, which is what "
            f"REF_ORIGIN_MOMENT_X becomes), the same pivot the reference "
            f"derivatives were measured at. The identity reduces to "
            f"0 == 0 and tests nothing -- move the pivot off the aerodynamic "
            f"center (x=0 amplifies the signal ~74x on a transonic 2D airfoil). Setting only "
            f"origin_moment is NOT enough when constraints.moment.pivot is set"
        )
    if not cfg.verification.alpha_outputs:
        errors.append("moment pivot: needs C_M in [verification] alpha_outputs")
    elif "C_M" not in cfg.verification.alpha_outputs:
        errors.append(
            f'moment pivot: [verification] alpha_outputs={list(cfg.verification.alpha_outputs)} does not contain "C_M"'
        )
    return errors


def moment_pivot_responses(prob, cfg):
    """The responses the moment-pivot identity differentiates: each point's ``C_M``."""
    prefix = prob.model._scenario_prefix
    return [f"{prefix}{p.id}.C_M" for p in cfg.points]


class MomentPivot:
    """Run instrument: judge the two-pivot transfer identity after a ``compute_totals`` task.

    FD-free moment gate.  Verifies dC_M/dalpha where FD cannot.  About the
    aerodynamic center the quantity is ~0 by construction, so C_r is ~10^5 and
    the FD reference is cancellation-limited at ~6e-4 relative regardless of h
    or primal convergence.  Shifting the pivot away from the AC amplifies the
    same physics by ~74x and is not cancellation-limited, so the identity
    referees it against the FD-verified force derivatives instead of against a
    second finite difference.  See ``MomentPivotConfig`` for why the identity
    is not a tautology.

    ``instrument(prob, rundir)`` returns a context manager; on a normal exit
    the yielded dict holds ``rows``, ``failures`` and ``pass``.  A failed
    identity raises nothing: the caller reads ``pass``.
    """

    name = "moment_pivot"

    def __init__(self, config):
        self.config = config

    @contextmanager
    def __call__(self, prob, rundir):
        record = {}
        yield record
        record.update(self.judge(prob, prob.model.options["cfg"]))

    def judge(self, prob, cfg):
        """Differentiate each point's ``C_M`` against alpha and judge the identity."""
        mp = self.config
        rank0 = prob.comm is None or prob.comm.rank == 0
        # resolved_pivot, NOT case.reference.origin_moment: cfg_file emits
        # REF_ORIGIN_MOMENT_* from constraints.moment.resolved_pivot(), so a
        # [constraints.moment] pivot silently overrides the case reference. Reading
        # the case field would report "pivot x=0" while SU2 integrates about 0.25,
        # and the identity would fail by the pivot offset.
        pivot_x = cfg.constraints.moment.resolved_pivot(cfg.case.reference.origin_moment)[0]
        wrt = [f"alpha_{i}" for i in range(cfg.n_points)]
        prefix = prob.model._scenario_prefix
        with reuse_adjoints(prob.model):
            totals = prob.compute_totals(of=moment_pivot_responses(prob, cfg), wrt=wrt)

        dcn = mp.dcn_dalpha()
        results = []
        failures = []
        for i, point in enumerate(cfg.points):
            key = (f"{prefix}{point.id}.C_M", f"alpha_{i}")
            measured = float(np.asarray(totals[key]).ravel()[0])
            predicted = mp.predict(pivot_x)
            # In chords of equivalent pivot error -- the well-posed metric, and the
            # same one alpha_band_moment_pivot uses (VerificationConfig).
            chords = abs(measured - predicted) / abs(dcn)
            ok = bool(np.isfinite(chords) and chords <= mp.band_pivot)
            results.append(
                {
                    "point": point.id,
                    "pivot_x": pivot_x,
                    "reference_pivot_x": mp.reference_pivot_x,
                    "reference_run": mp.reference_run,
                    "dcm_dalpha_measured": measured,
                    "dcm_dalpha_predicted": predicted,
                    "dcn_dalpha": dcn,
                    "absolute_error": abs(measured - predicted),
                    "pivot_chord_error": chords,
                    "band_pivot": mp.band_pivot,
                    "amplification_vs_reference": (abs(predicted / mp.dcm_dalpha_ref) if mp.dcm_dalpha_ref else None),
                    "x_ac_chords": (mp.reference_pivot_x + mp.dcm_dalpha_ref / dcn if dcn else None),
                    "pass": ok,
                }
            )
            if not ok:
                failures.append(
                    f"{point.id}: dC_M/dalpha at pivot x={pivot_x:g} measured "
                    f"{measured: .10e} vs identity {predicted: .10e} -- "
                    f"{chords:.3e} chords of pivot error > {mp.band_pivot:.1e}"
                )

        if rank0:
            print(f"\n=== moment-transfer identity (pivot x={pivot_x:g} vs reference x={mp.reference_pivot_x:g}) ===")
            print(f"  reference run       : {mp.reference_run or '-'}")
            print(
                f"  dC_N/dalpha         : {dcn: .10e} /deg  "
                "(body frame, from the FD-verified dC_L/dalpha and dC_D/dalpha)"
            )
            for r in results:
                print(
                    f"  [{r['point']}] predicted {r['dcm_dalpha_predicted']: .10e}"
                    f"   measured {r['dcm_dalpha_measured']: .10e}"
                )
                print(
                    f"        abs err {r['absolute_error']:.4e}   "
                    f"pivot error {r['pivot_chord_error']:.4e} chords   "
                    f"band {r['band_pivot']:.1e}   "
                    f"{'PASS' if r['pass'] else 'FAIL'}"
                )
                if r["x_ac_chords"] is not None:
                    print(f"        implied x_AC {r['x_ac_chords']:.6f} c")
        return {"rows": results, "failures": failures, "pass": not failures}
