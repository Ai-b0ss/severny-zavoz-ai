"""
Автотест математических и доменных инвариантов (паттерн manufacturing-ai).
Гарантирует, что ни один коммит не нарушит 411-ФЗ, ограничения осадки и детерминизм.
"""

import json
from pathlib import Path
from solver.models import RerouteRequest
from solver.optimizer import compare_2026_retrospective, solve_reroute

DATA = json.loads((Path(__file__).resolve().parent.parent / "data" / "regions_2026.json").read_text(encoding="utf-8"))
REGIONS = {r["region_id"]: r for r in DATA["regions"]}


def test_invariant_determinism():
    req = RerouteRequest(water_drop_cm=15, early_warning_days=14, scenario="baseline")
    for region in REGIONS.values():
        p1 = solve_reroute(region, req)
        p2 = solve_reroute(region, req)
        assert p1.summary == p2.summary
        assert len(p1.actions) == len(p2.actions)


def test_invariant_mass_conservation_and_411fz_cat1():
    req = RerouteRequest(water_drop_cm=30, early_warning_days=14, allow_lighterage=True, allow_winter_road=True)
    for region in REGIONS.values():
        plan = solve_reroute(region, req)
        assert plan.summary.delivered_tons <= plan.summary.total_planned_tons + 0.5
        assert plan.summary.cat1_completion_pct >= 99.0


def test_invariant_lighterage_reduces_cost_or_aviation():
    for region in REGIONS.values():
        with_lgt = solve_reroute(region, RerouteRequest(water_drop_cm=25, allow_lighterage=True))
        no_lgt = solve_reroute(region, RerouteRequest(water_drop_cm=25, allow_lighterage=False))
        assert with_lgt.summary.total_cost_mln_rub <= no_lgt.summary.total_cost_mln_rub + 0.1


def test_invariant_optimistic_dominates_baseline():
    for region in REGIONS.values():
        cmp = compare_2026_retrospective(region)
        assert cmp["deltas"]["optimistic_cost_saving_mln_rub"] >= cmp["deltas"]["baseline_cost_saving_mln_rub"]
