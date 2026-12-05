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

    plan_sens = solve_reroute(
        synth,
        RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline"),
        with_counterfactuals=False,
    )
    assert plan_sens.robustness is not None
    assert plan_sens.robustness.allocation_invariant is False, (
        "Relative ±20% modal tariff shock failed to trigger SENSITIVE allocation flip on near-indifferent tariffs!"
    )
    assert plan_sens.robustness.status == "SENSITIVE"


def test_solver_consumes_conformal_p05_and_p02_from_forecast():
    """solver/optimizer.py must actually consume forecast_depth_p05_cm (not silently ignore it)."""
    region = copy.deepcopy(_load_regions_by_id()["evenkia_2026"])
    lgt_empty = next(
        int(f["draft_empty_cm"]) for f in region["fleet"] if f["type"] == "LIGHTERAGE_BARGE"
    )
    ukc = int(region.get("navigation_constraints", {}).get("under_keel_clearance_cm", 15))
    lgt_empty_req = lgt_empty + ukc

    req = RerouteRequest(water_drop_cm=0, early_warning_days=14, allow_lighterage=True, allow_winter_road=True)
    fc_high = build_region_forecast(region, water_drop_cm=0)
    assert all("forecast_depth_p05_cm" in n for n in fc_high["nodes"])

    # Keep p50/p10/p90 identical across both runs; vary ONLY conformal p05/p02 around lgt_empty_req
    for n in fc_high["nodes"]:
        n["forecast_min_depth_cm"] = max(int(n["lighterage_draft_cm"]) + 10, int(n["forecast_min_depth_cm"]))
        n["forecast_depth_p10_cm"] = lgt_empty_req + 25
        n["forecast_depth_p05_cm"] = lgt_empty_req + 20
        n["depth_p05_cm"] = lgt_empty_req + 20
        n["forecast_depth_p02_cm"] = lgt_empty_req + 10
        n["depth_p02_cm"] = lgt_empty_req + 10

    fc_low = copy.deepcopy(fc_high)
    for n in fc_low["nodes"]:
        n["forecast_depth_p05_cm"] = max(20, lgt_empty_req - 15)
        n["depth_p05_cm"] = max(20, lgt_empty_req - 15)
        n["forecast_depth_p02_cm"] = max(10, lgt_empty_req - 25)
        n["depth_p02_cm"] = max(10, lgt_empty_req - 25)

    p_high = solve_reroute(region, req, forecast=fc_high, with_counterfactuals=False)
    p_low = solve_reroute(region, req, forecast=fc_low, with_counterfactuals=False)

    assert p_high.risk_profile[0].depth_p05_cm == lgt_empty_req + 20
    assert p_low.risk_profile[0].depth_p05_cm == max(20, lgt_empty_req - 15)
    assert p_high.summary.lighterage_tons > 0.0
    assert p_low.summary.lighterage_tons == 0.0, (
        "Conformal forecast_depth_p05_cm below lgt_empty_req must block lighterage empty return!"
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
    assert any(a.lead_time_days > cutoff_gap for a in avia_actions)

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
    """_has_numeric_value must reject wrong signs and decimal prefixes while accepting ranges & punctuation."""
    assert _has_numeric_value("-353.9 million", 353.9) is False
    assert _has_numeric_value("−353,9 млн ₽", 353.9) is False
    assert _has_numeric_value("–353,9 млн ₽", 353.9) is False
    assert _has_numeric_value("+353,9–585,6 млн ₽", 353.9) is True
    assert _has_numeric_value("+353,9–585,6 млн ₽", 585.6) is True
    assert _has_numeric_value("57.9 flights", 57) is False
    assert _has_numeric_value("57,9 рейсов", 57) is False
    assert _has_numeric_value("0.57 share", 57) is False
    assert _has_numeric_value("57 рейсов (225 т)", 57) is True
    assert _has_numeric_value("всего 57.", 57) is True
