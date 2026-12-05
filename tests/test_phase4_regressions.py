from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.main import RIVER_MEASURE_TYPES, app
from ml.forecast_model import build_region_forecast
from scripts.acceptance_gate import _has_numeric_value
from solver.models import RerouteAction, RerouteRequest
from solver.optimizer import solve_reroute

ROOT = Path(__file__).resolve().parent.parent
REGIONS_PATH = ROOT / "data" / "regions_2026.json"


def _load_regions_by_id() -> dict[str, dict[str, Any]]:
    raw = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    return {r["region_id"]: r for r in raw["regions"]}


def test_relative_tariff_robustness_not_uniform_scaling():
    """compute_robustness must perturb relative modal tariffs (not a vacuous uniform scalar)."""
    regions = _load_regions_by_id()

    # Real regions must return valid RobustnessSummary envelopes
    for rid, region in regions.items():
        plan = solve_reroute(
            region,
            RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline"),
            with_counterfactuals=False,
        )
        rob = plan.robustness
        assert rob is not None, f"{rid}: missing robustness summary"
        assert rob.status in {"ROBUST", "SENSITIVE"}
        assert rob.cost_minus_shift_mln_rub <= rob.cost_base_mln_rub + 0.1
        assert rob.cost_base_mln_rub <= rob.cost_plus_shift_mln_rub + 0.1

    # Near-indifference region: LIGHTERAGE (36k) vs WINTER_ROAD (38k) are ~5.5% apart.
    # Uniform scalar scaling can NEVER flip their order, whereas relative ±20% modal shock
    # (lighterage +20% = 43.2k vs winter -20% = 30.4k) MUST change the optimal MILP allocation.
    synth = copy.deepcopy(regions["evenkia_2026"])
    for f in synth["fleet"]:
        if f["type"] == "LIGHTERAGE_BARGE":
            f["tariff_rub_per_ton"] = 36000
        elif f["type"] == "WINTER_ROAD":
            f["tariff_rub_per_ton"] = 38000
            f["max_seasonal_capacity_tons"] = 15000

    plan_sens = solve_reroute(
        synth,
        RerouteRequest(
            water_drop_cm=0,
            as_of_date=synth["historical_2026"]["navigation_start_date"],
            early_warning_days=14,
            scenario="baseline",
        ),
        with_counterfactuals=False,
    )
    assert plan_sens.robustness is not None
    assert plan_sens.robustness.allocation_invariant is False, (
        "Relative ±20% modal tariff shock failed to trigger SENSITIVE allocation flip on near-indifferent tariffs!"
    )
    assert plan_sens.robustness.status == "SENSITIVE"


def test_solver_consumes_conformal_p05_and_p02_from_forecast():
    """LP core must strictly consume route depth_p05_cm for both outbound and empty-return gates."""
    from solver.forecast_stub import build_stub_forecast

    region = copy.deepcopy(_load_regions_by_id()["evenkia_2026"])
    lgt_empty = next(
        int(f["draft_empty_cm"]) for f in region["fleet"] if f["type"] == "LIGHTERAGE_BARGE"
    )
    lgt_loaded = next(
        int(f["draft_loaded_cm"]) for f in region["fleet"] if f["type"] == "LIGHTERAGE_BARGE"
    )
    ukc = int(region.get("navigation_constraints", {}).get("under_keel_clearance_cm", 15))
    lgt_empty_req = lgt_empty + ukc

    nav_start = region["historical_2026"]["navigation_start_date"]
    req = RerouteRequest(
        as_of_date=nav_start,
        water_drop_cm=0,
        early_warning_days=14,
        allow_lighterage=True,
        allow_winter_road=True,
    )
    fc_high = build_stub_forecast(region, water_drop_cm=0, as_of_date=nav_start)
    p05_high = max(lgt_loaded, lgt_empty_req + 35)
    for n in fc_high["nodes"]:
        for seg in n["route"]:
            for row in seg["days"]:
                row["depth_p50_cm"] = p05_high + 20
                row["depth_p10_cm"] = p05_high + 10
                row["depth_p05_cm"] = p05_high
                row["depth_p02_cm"] = p05_high - 10
            for row in seg["decades"]:
                row["min_depth_p50_cm"] = p05_high + 20
                row["min_depth_p10_cm"] = p05_high + 10
                row["min_depth_p05_cm"] = p05_high
            for row in seg["season_curve"]:
                row["depth_p50_cm"] = p05_high + 20
                row["depth_p05_cm"] = p05_high

    fc_low = copy.deepcopy(fc_high)
    p05_low = max(20, lgt_empty_req - 15)
    for n in fc_low["nodes"]:
        for seg in n["route"]:
            for row in seg["days"]:
                row["depth_p05_cm"] = p05_low
                row["depth_p02_cm"] = max(10, p05_low - 10)
            for row in seg["decades"]:
                row["min_depth_p05_cm"] = p05_low
            for row in seg["season_curve"]:
                row["depth_p05_cm"] = p05_low

    p_high = solve_reroute(region, req, forecast=fc_high, with_counterfactuals=False)
    p_low = solve_reroute(region, req, forecast=fc_low, with_counterfactuals=False)

    assert p_high.risk_profile[0].depth_p05_cm == p05_high
    assert p_low.risk_profile[0].depth_p05_cm == p05_low
    assert p_high.summary.lighterage_tons > 0.0
    assert p_low.summary.lighterage_tons == 0.0, (
        "Route depth_p05_cm below lgt_empty_req must block lighterage empty return!"
    )


def test_extreme_stress_aviation_exceeding_cutoff_disables_dead_gap_protection():
    """When aviation lead_time_days exceeds cutoff_gap, dead_gap_cat1_protected must be False."""
    yakutia = _load_regions_by_id()["yakutia_2026"]
    req = RerouteRequest(
        water_drop_cm=120,
        early_warning_days=3,
        storm_disruption=True,
        allow_lighterage=False,
        allow_winter_road=False,
        scenario="baseline",
    )
    plan = solve_reroute(yakutia, req, with_counterfactuals=False)
    avia_actions = [a for a in plan.actions if a.measure_type == "AVIATION_LAST_RESORT"]
    assert len(avia_actions) > 0
    cutoff_gap = int(yakutia["historical_2026"].get("logistics_cutoff_gap_days", 145))
    assert any(a.lead_time_days > cutoff_gap for a in avia_actions) or plan.summary.unmet_tons > 0.0

    diag = plan.solver_diagnostics
    assert diag is not None
    assert diag.dead_gap_cat1_protected is False, (
        "Extreme-stress aviation exceeding cutoff_gap must NOT certify dead_gap_cat1_protected=True"
    )
    assert plan.summary.cat1_timely_pre_freeze_pct < 100.0
    assert any(
        "AIRLIFT_EXCEEDS_DEAD_GAP_WINDOW" in w for w in getattr(diag, "mandate_guard_warnings", [])
    ), f"Expected AIRLIFT_EXCEEDS_DEAD_GAP_WINDOW warning in mandate_guard_warnings, got {diag}"


def test_validate_contract_fail_closed_return_draft_groundings_mandate_guard():
    """Fail-closed /api/validate-contract & RerouteAction reject zero/missing return draft, groundings>0, mandate_guard=False."""
    # Direct Pydantic model guard for empty return draft on river measures
    with pytest.raises(ValidationError):
        RerouteAction(
            node_id="yana_bar",
            node_name="Бар р. Яна",
            river="Яна",
            measure_type="LIGHTERAGE",
            measure_label_ru="Лихтеровка",
            cargo_category=1,
            tons=100.0,
            cost_mln_rub=3.6,
            lead_time_days=14,
            physical_depth_cm=210,
            required_draft_cm=190,
            under_keel_clearance_cm=15,
            return_depth_cm=0,
            required_empty_draft_cm=0,
            voyages_count=1,
            explanation_ru="Тест нулевой осадки возврата на речном действии",
        )

    with TestClient(app) as client:
        base_exp = client.get("/api/regions/yakutia_2026/export-contract").json()
        assert client.post("/api/validate-contract", json=base_exp).json()["valid"] is True

        river_idx = next(
            i
            for i, a in enumerate(base_exp["output_payload"]["recommended_actions"])
            if a["measure_type"] in RIVER_MEASURE_TYPES
        )

        # 1. Deleted return_depth_cm & required_empty_draft_cm
        m_del = copy.deepcopy(base_exp)
        m_del["output_payload"]["recommended_actions"][river_idx].pop("return_depth_cm", None)
        m_del["output_payload"]["recommended_actions"][river_idx].pop("required_empty_draft_cm", None)
        r_del = client.post("/api/validate-contract", json=m_del).json()
        assert r_del["valid"] is False, "Validator failed open on deleted return-draft fields!"

        # 2. Zeroed return_depth_cm & required_empty_draft_cm
        m_zero = copy.deepcopy(base_exp)
        m_zero["output_payload"]["recommended_actions"][river_idx]["return_depth_cm"] = 0
        m_zero["output_payload"]["recommended_actions"][river_idx]["required_empty_draft_cm"] = 0
        r_zero = client.post("/api/validate-contract", json=m_zero).json()
        assert r_zero["valid"] is False, "Validator failed open on zeroed return-draft fields!"

        # 3. groundings_count > 0
        m_grd = copy.deepcopy(base_exp)
        m_grd["output_payload"]["recommended_summary"]["groundings_count"] = 5
        r_grd = client.post("/api/validate-contract", json=m_grd).json()
        assert r_grd["valid"] is False, "Validator failed open on groundings_count=5!"

        # 4. solver_diagnostics.mandate_guard_passed = False
        m_mg = copy.deepcopy(base_exp)
        m_mg["output_payload"]["solver_diagnostics"]["mandate_guard_passed"] = False
        r_mg = client.post("/api/validate-contract", json=m_mg).json()
        assert r_mg["valid"] is False, "Validator failed open on mandate_guard_passed=False!"


def test_simulate_region_malformed_nested_payload_returns_422():
    """POST /api/simulate-region must return HTTP 422 (never 500) on malformed nested region payloads."""
    malformed_bodies = [
        {"region": {"region_id": "bad_1", "historical_2026": "broken", "nodes": [], "fleet": []}},
        {"region": {"region_id": "bad_2", "historical_2026": "broken", "nodes": ["not_a_dict"], "fleet": ["bad"]}},
        {"region": {"region_id": "bad_3", "nodes": "not_a_list", "fleet": None}},
    ]
    with TestClient(app) as client:
        for body in malformed_bodies:
            resp = client.post("/api/simulate-region", json=body)
            assert resp.status_code == 422, (
                f"Expected HTTP 422 for malformed simulate-region payload {body}, got {resp.status_code}: {resp.text}"
            )


def test_parameterized_sentinel_route_evenkia_200_yakutia_and_unknown_404():
    """GET /api/sentinel/{region_id}{,/image} returns 200 for Evenkia and 404 for Yakutia / unknown regions."""
    with TestClient(app) as client:
        r_evk = client.get("/api/sentinel/evenkia_2026")
        assert r_evk.status_code == 200
        assert r_evk.json()["region_id"] == "evenkia_2026"

        r_evk_img = client.get("/api/sentinel/evenkia_2026/image")
        assert r_evk_img.status_code == 200
        assert "image/png" in r_evk_img.headers["content-type"]
        assert r_evk_img.content.startswith(b"\x89PNG\r\n\x1a\n")

        for missing_rid in ("yakutia_2026", "kolyma_2026", "nonexistent_region"):
            assert client.get(f"/api/sentinel/{missing_rid}").status_code == 404
            assert client.get(f"/api/sentinel/{missing_rid}/image").status_code == 404


def test_acceptance_gate_has_numeric_value_strict_sign_and_decimal():
    """_has_numeric_value must reject spaced minus, thousands suffixes, wrong signs & decimal prefixes."""
    assert _has_numeric_value("-353.9 million", 353.9) is False
    assert _has_numeric_value("- 353.9 million", 353.9) is False
    assert _has_numeric_value("−353,9 млн ₽", 353.9) is False
    assert _has_numeric_value("− 353,9 млн ₽", 353.9) is False
    assert _has_numeric_value("–353,9 млн ₽", 353.9) is False
    assert _has_numeric_value("1 353.9 млн ₽", 353.9) is False
    assert _has_numeric_value("1\u00a0353,9 млн ₽", 353.9) is False
    assert _has_numeric_value("1 353.9 млн ₽", 1353.9) is True
    assert _has_numeric_value("+333,3–478,3 млн ₽", 333.3) is True
    assert _has_numeric_value("+333,3–478,3 млн ₽", 478.3) is True
    assert _has_numeric_value("57.9 flights", 57) is False
    assert _has_numeric_value("57,9 рейсов", 57) is False
    assert _has_numeric_value("0.57 share", 57) is False
    assert _has_numeric_value("57 рейсов (225 т)", 57) is True
    assert _has_numeric_value("всего 57.", 57) is True


def test_dockerignore_keeps_data_raw_cache():
    """P1-DOCKER regression: .dockerignore must NOT exclude data/raw_cache required by Dockerfile precompute & ML."""
    dockerignore = ROOT / ".dockerignore"
    assert dockerignore.is_file(), ".dockerignore missing"
    raw_cache_csvs = list((ROOT / "data" / "raw_cache").glob("*.csv"))
    assert len(raw_cache_csvs) >= 3, "Expected >= 3 tracked CSVs in data/raw_cache"

    rules = [
        ln.strip().rstrip("/")
        for ln in dockerignore.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    bad_rules = [r for r in rules if r in {"data/raw_cache", "data/raw_cache/*", "data/raw_cache/**"}]
    assert bad_rules == [], f".dockerignore still excludes required data/raw_cache: {bad_rules}"
    assert any("node_modules" in r for r in rules), ".dockerignore should still exclude frontend/node_modules"


def test_shared_regional_aviation_deadline_across_two_nodes():
    """P1-B2 regression: shared regional avia_daily_cap across 2 nodes cannot over-certify timely Cat 1."""
    base = copy.deepcopy(_load_regions_by_id()["evenkia_2026"])
    assert len(base["nodes"]) == 2
    base["historical_2026"]["dead_gap_days"] = 3
    base["historical_2026"]["logistics_cutoff_gap_days"] = 3
    for f in base["fleet"]:
        if f["type"] == "AVIATION_AN26":
            f["capacity_tons"] = 4.0
            f["max_daily_flights"] = 4  # 16 t/day regional cap -> 48 t in 3 days < 64 t total

    for node in base["nodes"]:
        node["demand_cat1_tons"] = 100.0
        node["demand_cat2_tons"] = 0.0
        node["delivered_fact_tons"] = 68.0
        node["delivered_fact_cat1_tons"] = 68.0
        node["delivered_fact_cat2_tons"] = 0.0
        node["dead_gap_days"] = 3
        node["logistics_cutoff_gap_days"] = 3
    base["planned_tons"] = 200.0
    base["delivered_fact_tons"] = 136.0

    from solver.forecast_stub import build_stub_forecast

    nav_start = base["historical_2026"]["navigation_start_date"]
    fc = build_stub_forecast(base, water_drop_cm=120, as_of_date=nav_start)
    for n in fc["nodes"]:
        for seg in n["route"]:
            for row in seg["days"]:
                row["depth_p50_cm"] = 40
                row["depth_p10_cm"] = 30
                row["depth_p05_cm"] = 20
                row["depth_p02_cm"] = 15
            for row in seg["decades"]:
                row["min_depth_p50_cm"] = 40
                row["min_depth_p10_cm"] = 30
                row["min_depth_p05_cm"] = 20
            for row in seg["season_curve"]:
                row["depth_p50_cm"] = 40
                row["depth_p05_cm"] = 20

    req = RerouteRequest(
        as_of_date=nav_start,
        water_drop_cm=120,
        early_warning_days=3,
        storm_disruption=True,
        allow_lighterage=False,
        allow_winter_road=False,
        scenario="baseline",
    )
    plan = solve_reroute(base, req, forecast=fc, with_counterfactuals=False)
    diag = plan.solver_diagnostics
    assert diag is not None
    assert diag.dead_gap_cat1_protected is False, (
        "Shared regional aviation budget exceeded across 2 nodes (200t > 48t in 3d) must set dead_gap_cat1_protected=False!"
    )
    assert plan.summary.cat1_timely_pre_freeze_pct < 100.0
    assert any("AIRLIFT" in w for w in getattr(diag, "mandate_guard_warnings", []))

    # Also verify 1-day cutoff vs min 3-day airlift service lead time aligns cat1_timely_pre_freeze_pct < 100%
    base_1d = copy.deepcopy(base)
    base_1d["historical_2026"]["dead_gap_days"] = 1
    base_1d["historical_2026"]["logistics_cutoff_gap_days"] = 1
    for node in base_1d["nodes"]:
        node["demand_cat1_tons"] = 100.0
        node["delivered_fact_tons"] = 92.0
        node["delivered_fact_cat1_tons"] = 92.0
        node["dead_gap_days"] = 1
        node["logistics_cutoff_gap_days"] = 1
    plan_1d = solve_reroute(base_1d, req, forecast=fc, with_counterfactuals=False)
    assert plan_1d.solver_diagnostics is not None
    assert plan_1d.solver_diagnostics.dead_gap_cat1_protected is False
    assert plan_1d.summary.cat1_timely_pre_freeze_pct < 100.0


def test_reallocate_vessel_integer_vessel_days_when_std_accel_blocked():
    """P1-B3 regression: REALLOCATE_VESSEL must charge integer voyages * round-trip days even when std_accel_ok=False."""
    base = copy.deepcopy(_load_regions_by_id()["evenkia_2026"])
    std_fleet = next(f for f in base["fleet"] if f["type"] == "RIVER_STANDARD")
    std_draft = int(std_fleet["draft_loaded_cm"])
    std_empty = int(std_fleet["draft_empty_cm"])
    ukc = int(base.get("navigation_constraints", {}).get("under_keel_clearance_cm", 15))
    std_empty_req = std_empty + ukc

    # 1 standard vessel, 10d transit (20 vessel-days per round-trip voyage), 10d window -> 20 vessel-days budget total.
    # Two nodes each needing 300t (< 800t std_cap): fractional charging allowed 2 voyages (40 vessel-days),
    # whereas integer voyage charging allows at most 1 voyage (20 vessel-days) across the 2 nodes.
    base["carrier"]["affected_vessels_count"] = 1
    for node in base["nodes"]:
        node["normal_depth_cm"] = std_draft - 5  # forces std_accel_ok = False
        node["fact_2026_min_depth_cm"] = std_draft + 15
        node["river_transit_days"] = 10
        node["demand_cat1_tons"] = 1000.0
        node["demand_cat2_tons"] = 0.0
        node["delivered_fact_tons"] = 700.0
        node["delivered_fact_cat1_tons"] = 700.0
        node["delivered_fact_cat2_tons"] = 0.0
    base["planned_tons"] = 2000.0
    base["delivered_fact_tons"] = 1400.0

    fc = build_region_forecast(base, water_drop_cm=0)
    for n in fc["nodes"]:
        n["normal_depth_cm"] = std_draft - 5
        n["forecast_min_depth_cm"] = std_draft + 15  # forces realloc_ok = True
        n["forecast_depth_p10_cm"] = std_empty_req + 35
        n["forecast_depth_p05_cm"] = std_empty_req + 25
        n["forecast_depth_p02_cm"] = std_empty_req + 15
        n["navigable_window_days"] = 10

    req = RerouteRequest(
        water_drop_cm=0,
        early_warning_days=10,
        storm_disruption=True,
        allow_lighterage=False,
        allow_winter_road=True,
        scenario="baseline",
    )
    plan = solve_reroute(base, req, forecast=fc, with_counterfactuals=False)
    realloc_actions = [a for a in plan.actions if a.measure_type == "REALLOCATE_VESSEL"]
    used_vessel_days = sum(a.voyages_count * 2 * 10 for a in realloc_actions)
    assert used_vessel_days <= 20, (
        f"REALLOCATE_VESSEL exceeded 20-day integer fleet budget when std_accel_ok=False: "
        f"used {used_vessel_days} vessel-days across {realloc_actions}"
    )


def test_validate_contract_rejects_omitted_or_null_diagnostics_and_groundings():
    """P2-C1-res regression: /api/validate-contract must fail closed when solver_diagnostics or groundings_count is omitted/null."""
    with TestClient(app) as client:
        base_exp = client.get("/api/regions/yakutia_2026/export-contract").json()
        assert client.post("/api/validate-contract", json=base_exp).json()["valid"] is True

        # 1. Omitted solver_diagnostics
        m1 = copy.deepcopy(base_exp)
        m1["output_payload"].pop("solver_diagnostics", None)
        assert client.post("/api/validate-contract", json=m1).json()["valid"] is False

        # 2. Null solver_diagnostics
        m2 = copy.deepcopy(base_exp)
        m2["output_payload"]["solver_diagnostics"] = None
        assert client.post("/api/validate-contract", json=m2).json()["valid"] is False

        # 3. Omitted groundings_count
        m3 = copy.deepcopy(base_exp)
        m3["output_payload"]["recommended_summary"].pop("groundings_count", None)
        assert client.post("/api/validate-contract", json=m3).json()["valid"] is False

        # 4. Null groundings_count
        m4 = copy.deepcopy(base_exp)
        m4["output_payload"]["recommended_summary"]["groundings_count"] = None
        assert client.post("/api/validate-contract", json=m4).json()["valid"] is False


def test_simulate_region_malformed_storm_date_list_returns_422():
    """P2-C2-res & OverflowError regression: POST /api/simulate-region rejects malformed/overflow values with HTTP 422."""
    base = copy.deepcopy(_load_regions_by_id()["evenkia_2026"])
    base["region_id"] = "malformed_storm_date_region"

    with TestClient(app) as client:
        for field, bad_val in (("storm_date", []), ("freeze_up_date", {}), ("disruption_type", 12345)):
            mut = copy.deepcopy(base)
            mut["historical_2026"][field] = bad_val
            resp = client.post("/api/simulate-region", json={"region": mut})
            assert resp.status_code == 422, (
                f"Expected HTTP 422 for historical_2026.{field}={bad_val!r}, got {resp.status_code}: {resp.text}"
            )

        # OverflowError (10**400) must also return clean HTTP 422 (never HTTP 500)
        mut_yr = copy.deepcopy(base)
        mut_yr["year"] = 10**400
        resp_yr = client.post("/api/simulate-region", json={"region": mut_yr})
        assert resp_yr.status_code == 422, (
            f"Expected HTTP 422 for year=10**400, got {resp_yr.status_code}: {resp_yr.text}"
        )

        mut_dem = copy.deepcopy(base)
        mut_dem["nodes"][0]["demand_cat1_tons"] = 10**400
        resp_dem = client.post("/api/simulate-region", json={"region": mut_dem})
        assert resp_dem.status_code == 422, (
            f"Expected HTTP 422 for demand_cat1_tons=10**400, got {resp_dem.status_code}: {resp_dem.text}"
        )


def test_stefan_ice_calendar_handles_missing_freeze_up_date_without_typeerror():
    """P2-REG-1 regression: _compute_region_ice_calendars must not raise TypeError when freeze_up_date is None."""
    from ml.train_forecast import _compute_region_ice_calendars

    regions = [
        {
            "region_id": "synthetic_no_freeze_fact",
            "historical_2026": {
                "navigation_start_date": "2026-06-01",
                "freeze_up_date": None,
                "winter_road_open_date": "2027-02-15",  # >= 14d delta vs Stefan predicted ~mid-Dec
            },
        }
    ]
    region_groups = {"synthetic_no_freeze_fact": ["st_1"]}
    clims = {
        "st_1": {
            "breakup_doy_median": 152,
            "freeze_up_doy_median": 280,
            "winter_road_open_offset_median": 350,
        }
    }
    res = _compute_region_ice_calendars(regions, region_groups, clims, target_year=2026)
    entry = res["synthetic_no_freeze_fact"]
    assert entry["freeze_up_error_days"] is None
    assert entry["winter_road_error_days"] is not None
    assert isinstance(entry["ice_calendar_note_ru"], str) and len(entry["ice_calendar_note_ru"]) > 20

