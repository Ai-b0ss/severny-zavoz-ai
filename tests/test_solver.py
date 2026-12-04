from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

def test_health_and_dual_regions():
    assert client.get("/api/health").json()["regions_loaded"] >= 2
    ids = {r["region_id"] for r in client.get("/api/regions").json()}
    assert {"yakutia_2026", "evenkia_2026"}.issubset(ids)

def test_forecast_both_regions():
    for rid in ("yakutia_2026", "evenkia_2026"):
        data = client.get(f"/api/regions/{rid}/forecast").json()
        assert 0.0 <= data["overall_disruption_probability"] <= 1.0
        assert len(data["nodes"]) >= 2

def test_reroute_respects_cat1_priority_and_explanations():
    for rid in ("yakutia_2026", "evenkia_2026"):
        plan = client.post(f"/api/regions/{rid}/reroute", json={"water_drop_cm": 20, "early_warning_days": 14, "storm_disruption": True, "allow_lighterage": True, "allow_winter_road": True, "scenario": "baseline"}).json()
        assert plan["summary"]["cat1_completion_pct"] >= 99.0
        assert all(len(a["explanation_ru"]) > 20 for a in plan["actions"])

def test_compare_2026_positive_savings_and_export_contract():
    for rid in ("yakutia_2026", "evenkia_2026"):
        cmp = client.get(f"/api/regions/{rid}/compare-2026").json()
        assert cmp["deltas"]["baseline_cost_saving_mln_rub"] > 0
        assert cmp["deltas"]["optimistic_cost_saving_mln_rub"] >= cmp["deltas"]["baseline_cost_saving_mln_rub"]
        exp = client.get(f"/api/regions/{rid}/export-contract").json()
        assert exp["fgis_modification_required"] is False
        assert exp["deployment_mode"] == "STANDALONE_SHADOW_MODE"
