"""The check_totals report: row bands, geometric exclusions and notes."""

import os

os.environ.setdefault("OPENMDAO_REPORTS", "0")
import numpy as np
import pytest
from support import RAE_FD_CHECK


class TestCheckTotalsReport:
    """Adjoint and FD side by side, with the reason for each difference."""

    @staticmethod
    def _verification():
        from mdao_su2.config.toml_processor import load_config

        return load_config(RAE_FD_CHECK).verification

    @staticmethod
    def _data():
        import numpy as np

        shape = {"J_rev": np.array([[1.0, 2.0]]), "J_fd": np.array([[1.01, 2.0]])}
        alpha = {"J_rev": np.array([[0.1]]), "J_fd": np.array([[0.1]])}
        return {("sp0.C_L", "shape"): shape, ("sp0.C_L", "alpha_0"): alpha, ("sp0.C_M", "shape"): dict(shape)}

    def test_report_preserves_row_bands_geometric_exclusions_and_notes(self):
        from mdao_su2.workflows.verification.fd_verdict import judge_rows

        v = self._verification()
        data = self._data()
        rows, _ = judge_rows(data, {("sp0.C_L", "shape"), ("sp0.C_M", "shape")}, v, "ffd10")
        cl = [r for r in rows if r["of"] == "sp0.C_L" and r["kind"] == "shape"]
        assert [(r["analytic"], r["fd"]) for r in cl] == [(1.0, 1.01), (2.0, 2.0)]
        assert cl[0]["abs_difference"] == pytest.approx(0.01)
        assert cl[0]["relative_error"] == pytest.approx(0.01 / 1.01)
        assert cl[0]["cancellation_ratio"] == 12.7
        assert cl[0]["note"] == "tiered band"
        assert cl[1]["derivative"] == "d sp0.C_L / d shape[1]"
        cm = [r for r in rows if r["of"] == "sp0.C_M"]
        assert all(("cancellation_ratio" not in r for r in cm))
        assert cm[0]["note"] == "flat band, C_r not measured"
        other, _ = judge_rows(data, {("sp0.C_L", "shape")}, v, "cst8")
        assert all(("cancellation_ratio" not in r for r in other))
        "The RAE 2822 gate states only the tiered shape band; a flat-band row\n        it never produces must fail by name, not pass on a hidden default."
        from mdao_su2.workflows.verification.fd_verdict import judge_rows

        v = self._verification()
        assert v.shape_band is None
        rows, failures = judge_rows(self._data(), {("sp0.C_L", "shape"), ("sp0.C_M", "shape")}, v, "ffd10")
        assert [r["verdict"] for r in rows if r["of"] == "sp0.C_L"] == ["pass", "pass", "pass"]
        assert [r["verdict"] for r in rows if r["of"] == "sp0.C_M"] == ["fail", "fail"]
        assert len(failures) == 2 and all(("set [verification] shape_band" in f for f in failures))
        "Geometric constraints are reported, unjudged, one row\n        per (output index, DV index), named d <of>[k] / d <wrt>[i]."
        from mdao_su2.workflows.verification.fd_verdict import format_check_totals, judge_rows

        v = self._verification()
        thick = {
            "J_rev": np.array([[0.0, 1.0, 0.0], [0.5, 0.0, 0.0]]),
            "J_fd": np.array([[1e-12, 1.0, 0.0], [0.5, 0.0, 3e-12]]),
        }
        data = {("geometry.thickness", "shape"): thick}
        rows, failures = judge_rows(data, set(data), v, "ffd10", {"geometry.thickness"})
        assert not failures
        assert [(r["output_index"], r["index"]) for r in rows] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
        assert rows[5]["derivative"] == "d geometry.thickness[1] / d shape[2]"
        assert rows[5]["abs_difference"] == pytest.approx(3e-12)
        assert {r["verdict"] for r in rows} == {"not judged"}
        assert all((r["pass"] is None and r["band"] is None for r in rows))
        text = "\n".join(format_check_totals(rows, v))
        assert "d geometry.thickness[1] / d shape[2]" not in text
        summary = [line for line in text.splitlines() if "largest |adj-FD|" in line]
        assert len(summary) == 1 and summary[0].split()[:3] == ["thickness", "6", "rows"]
        assert summary[0].endswith("3.00e-12")
        assert "geometry rows, not judged" in text
        from mdao_su2.workflows.verification.fd_verdict import format_check_totals, judge_rows

        v = self._verification()
        rows, _ = judge_rows(self._data(), {("sp0.C_M", "shape")}, v, "ffd10")
        lines = format_check_totals(rows, v, point_ids=["sp0"], points_text="sp0", form="central")
        assert lines[0] == "[check_totals] sp0   central FD"
        head = next(line for line in lines if line.lstrip().startswith("of "))
        assert head.split() == ["of", "wrt", "adjoint", "FD", "rel", "diff", "allowed", "FD", "noise", "verdict"]
        assert sum("A row fails when its rel diff exceeds" in line for line in lines) == 1
        shape_rows = [line for line in lines if "shape[" in line]
        alpha_rows = [line for line in lines if line.split()[:2] == ["C_L@sp0", "alpha"]]
        assert (
            len(shape_rows) == 4 and len(alpha_rows) == 1 and lines.index(alpha_rows[0]) > lines.index(shape_rows[-1])
        )
