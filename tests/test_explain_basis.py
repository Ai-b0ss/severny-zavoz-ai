from __future__ import annotations

import json
from pathlib import Path

from solver.rolling import _rolling_plan

ROOT = Path(__file__).resolve().parents[1]
REGIONS = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))["regions"]


def test_rolling_plan_marks_explain_basis() -> None:
    plan, _, _, _ = _rolling_plan(REGIONS[0], 14)
    assert plan.explain_basis == "decision_point_plan"
    assert plan.explain_as_of_date is not None
    assert plan.explain_base_cost_mln_rub is not None
    if plan.robustness is not None:
        assert abs(plan.explain_base_cost_mln_rub - plan.robustness.cost_base_mln_rub) < 0.05
