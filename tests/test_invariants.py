import json
from pathlib import Path
from fastapi.testclient import TestClient
from backend.main import app
from solver.models import RerouteRequest
from solver.optimizer import compare_2026_retrospective, solve_reroute

DATA = json.loads((Path(__file__).resolve().parent.parent / "data" / "regions_2026.json").read_text(encoding="utf-8"))
REGIONS = {r["region_id"]: r for r in DATA["regions"]}
client = TestClient(app)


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


def test_invariant_never_assigns_lighterage_below_draft():
    # Фикс главного бага из CODEX_ARCH_AUDIT.md & CODEX_REDTEAM_AUDIT.md!
    for region in REGIONS.values():
        plan = solve_reroute(region, RerouteRequest(water_drop_cm=120, allow_lighterage=True))
        for act in plan.actions:
            if act.measure_type == "LIGHTERAGE":
                assert act.physical_depth_cm >= act.required_draft_cm


def test_invariant_forecast_to_solver_coupling_and_counterfactuals():
    for region in REGIONS.values():
        plan = solve_reroute(region, RerouteRequest(water_drop_cm=10, early_warning_days=14))
        assert plan.forecast_coupled is True
        assert len(plan.counterfactuals) >= 3
        assert plan.fleet_metrics.demurrage_saving_mln_rub > 0


def test_invariant_optimistic_dominates_baseline():
    for region in REGIONS.values():
        cmp = compare_2026_retrospective(region)
        assert cmp["deltas"]["optimistic_cost_saving_mln_rub"] >= cmp["deltas"]["baseline_cost_saving_mln_rub"]


def test_invariant_csv_bom_and_geojson_endpoints():
    for rid in ("yakutia_2026", "evenkia_2026"):
        r_csv = client.get(f"/api/regions/{rid}/export-csv")
        assert r_csv.status_code == 200
        assert r_csv.content.startswith(b"\xef\xbb\xbf")
        r_geo = client.get(f"/api/regions/{rid}/geo")
        assert r_geo.status_code == 200
        assert r_geo.json()["type"] == "FeatureCollection"
