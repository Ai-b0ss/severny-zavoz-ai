from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.main import app, clear_hitl_state
from ml.forecast_model import BUNDLE_PATH as ML_BUNDLE_PATH, build_region_forecast
from solver.models import WATER_VESSEL_MEASURES, RerouteRequest, to_dict
from solver.optimizer import (
    compute_hitl_quote,
    compute_pareto_portfolio,
    compute_plan_sha256,
    solve_reroute,
)

ROOT = Path(__file__).resolve().parent.parent
REGIONS_DATA = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
REGIONS = {r["region_id"]: r for r in REGIONS_DATA["regions"]}
PRECOMPUTED = json.loads((ROOT / "data" / "precomputed_2026.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _reset_hitl_store():
    clear_hitl_state()
    yield
    clear_hitl_state()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# 1. Opt-in excluded_actions & node_caps vs bit-for-bit identical baseline
# ---------------------------------------------------------------------------


def test_default_reroute_is_bit_for_bit_identical_to_precomputed():
    """Default solve_reroute is deterministic and compare_2026 matches data/precomputed_2026.json bit-for-bit."""
    from solver.optimizer import compare_2026_retrospective

    for rid, region in REGIONS.items():
        req_base = RerouteRequest(early_warning_days=14, scenario="baseline")
        plan_a = to_dict(solve_reroute(region, req_base, with_counterfactuals=True))
        plan_b = to_dict(solve_reroute(region, req_base, with_counterfactuals=True))
        assert plan_a == plan_b
        assert "excluded_actions" not in plan_a["request"]
        assert "node_caps" not in plan_a["request"]
        assert "pareto_mode" not in plan_a["request"]
        assert "pareto_portfolio" not in plan_a
        assert compare_2026_retrospective(region) == PRECOMPUTED[rid]["compare_2026"]

    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "precompute.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"precompute.py --check failed: {proc.stdout}\n{proc.stderr}"


def test_opt_in_excluded_actions_and_node_caps_change_highs_allocation(client: TestClient):
    """Opt-in excluded_actions (all 3 key granularities) and node_caps strictly bind HiGHS MILP."""
    yakutia = REGIONS["yakutia_2026"]
    fc = build_region_forecast(yakutia, water_drop_cm=0)
    base_req = RerouteRequest(early_warning_days=14, scenario="baseline")
    base_plan = solve_reroute(yakutia, base_req, forecast=fc, with_counterfactuals=False)

    # 1. Specific action key: node:measure:cat (pick an active non-unmet action from base_plan)
    target_act = next(
        a for a in base_plan.actions if a.measure_type != "UNMET_DEMAND" and a.tons > 1.0
    )
    ex_key = f"{target_act.node_id}:{target_act.measure_type}:{target_act.cargo_category}"
    req_ex_cat = RerouteRequest(
        early_warning_days=14,
        scenario="baseline",
        excluded_actions=[ex_key],
    )
    plan_ex_cat = solve_reroute(yakutia, req_ex_cat, forecast=fc, with_counterfactuals=False)
    assert plan_ex_cat.plan_sha256 is not None and len(plan_ex_cat.plan_sha256) == 64
    assert plan_ex_cat.plan_sha256 != compute_plan_sha256(base_plan)
    assert not any(
        a.node_id == target_act.node_id
        and a.measure_type == target_act.measure_type
        and a.cargo_category == target_act.cargo_category
        for a in plan_ex_cat.actions
    )
    assert plan_ex_cat.summary.groundings_count == 0
    assert plan_ex_cat.summary.total_cost_mln_rub >= base_plan.summary.total_cost_mln_rub - 0.05

    # 2. Measure-level key: node:measure (blocks both Cat 1 and Cat 2 lighterage on yana_bar)
    req_ex_meas = RerouteRequest(
        early_warning_days=14,
        scenario="baseline",
        excluded_actions=["yana_bar:LIGHTERAGE"],
    )
    plan_ex_meas = solve_reroute(yakutia, req_ex_meas, forecast=fc, with_counterfactuals=False)
    assert not any(
        a.node_id == "yana_bar" and a.measure_type == "LIGHTERAGE"
        for a in plan_ex_meas.actions
    )
    assert any(
        r.node_id == "yana_bar" and r.measure_type == "LIGHTERAGE" and r.reason_code == "DISABLED_BY_REQUEST"
        for r in plan_ex_meas.rejected_measures
    )
    assert plan_ex_meas.summary.groundings_count == 0

    # 3. Node-level key: node_id (prevents all transport reroute measures on yana_bar)
    req_ex_node = RerouteRequest(
        early_warning_days=14,
        scenario="baseline",
        excluded_actions=["yana_bar"],
    )
    plan_ex_node = solve_reroute(yakutia, req_ex_node, forecast=fc, with_counterfactuals=False)
    assert not any(
        a.node_id == "yana_bar" and a.measure_type != "UNMET_DEMAND"
        for a in plan_ex_node.actions
    )
    assert plan_ex_node.summary.unmet_tons > 0.0
    assert abs(
        (plan_ex_node.summary.delivered_tons + plan_ex_node.summary.unmet_tons)
        - plan_ex_node.summary.total_planned_tons
    ) <= 0.2

    # Лимит должен ограничивать текущий план, объём лихтеровки зависит от калибровки прогноза.
    base_lighterage_tons = sum(
        action.tons for action in base_plan.actions
        if action.node_id == "yana_bar" and action.measure_type == "LIGHTERAGE"
    )
    assert base_lighterage_tons > 1.0
    cap_tons = round(base_lighterage_tons / 2.0, 3)
    req_cap = RerouteRequest(
        early_warning_days=14,
        scenario="baseline",
        node_caps={"yana_bar": {"LIGHTERAGE": cap_tons}},
    )
    plan_cap = solve_reroute(yakutia, req_cap, forecast=fc, with_counterfactuals=False)
    yana_lgt_tons = sum(
        a.tons for a in plan_cap.actions if a.node_id == "yana_bar" and a.measure_type == "LIGHTERAGE"
    )
    assert yana_lgt_tons <= cap_tons + 0.1
    assert plan_cap.summary.lighterage_tons < base_plan.summary.lighterage_tons
    assert plan_cap.summary.groundings_count == 0

    # 5. HTTP POST /api/regions/{id}/reroute with pareto_mode + node_caps returns live plan_sha256 & pareto_portfolio
    r_api = client.post(
        "/api/regions/yakutia_2026/reroute",
        json={
            "water_drop_cm": 0,
            "early_warning_days": 14,
            "scenario": "baseline",
            "node_caps": {"yana_bar": {"LIGHTERAGE": cap_tons}},
            "pareto_mode": True,
        },
    )
    assert r_api.status_code == 200
    body = r_api.json()
    assert re.fullmatch(r"[0-9a-f]{64}", body["plan_sha256"])
    assert isinstance(body["pareto_portfolio"], list)
    # With dispatcher restrictions all four strategies honour them, plus «План с правками диспетчера».
    assert len(body["pareto_portfolio"]) == 5
    strategy_ids = {s["strategy_id"] for s in body["pareto_portfolio"]}
    assert strategy_ids == {
        "min_budget",
        "max_cat1_pre_freeze",
        "min_aviation",
        "balanced_resilient",
        "dispatcher_override",
    }

    # Invalid negative node_caps -> HTTP 422
    r_bad_cap = client.post(
        "/api/regions/yakutia_2026/reroute",
        json={"node_caps": {"yana_bar": {"LIGHTERAGE": -100.0}}},
    )
    assert r_bad_cap.status_code == 422


# ---------------------------------------------------------------------------
# 2. LATCH 3-Phase HITL Flow + Anti-Approval-Fatigue + Idempotency + Journal
# ---------------------------------------------------------------------------


def test_hitl_latch_full_flow_green_red_tamper_and_idempotency(client: TestClient):
    """Verify full LATCH lifecycle: quote -> SHA-256 tamper 409 -> red 422 -> green 1-click -> red commit -> idempotency."""
    # Unknown region -> 404
    assert client.post("/api/regions/unknown_reg/hitl/quote", json={}).status_code == 404
    assert client.get("/api/regions/unknown_reg/hitl/journal").status_code == 404

    # Initial journal is empty with fgis_write_back == False
    j0 = client.get("/api/regions/yakutia_2026/hitl/journal")
    assert j0.status_code == 200
    assert j0.json()["entries"] == []
    assert j0.json()["fgis_write_back"] is False

    # A. GREEN override: exclude an unused or low-impact Cat-2 measure (0 Cat-1 loss, 0 unmet increase, <5% budget)
    rq_green = client.post(
        "/api/regions/yakutia_2026/hitl/quote",
        json={
            "scenario": "baseline",
            "excluded_actions": ["yana_bar:LIGHTERAGE:1"],
        },
    )
    assert rq_green.status_code == 200
    qg = rq_green.json()
    assert qg["fgis_write_back"] is False
    assert qg["risk_tier"] == "green"
    assert qg["requires_reason_confirmation"] is False
    assert qg["delta_cost_pct"] < 5.0
    assert qg["delta_cat1_timely_pre_freeze_pct"] >= 0.0
    assert qg["delta_unmet_tons"] <= 0.0
    assert qg["slo_411fz_status"] in {"PASS", "WARN", "BREACH"}
    assert re.fullmatch(r"[0-9a-f]{64}", qg["plan_sha256"])
    assert re.fullmatch(r"[0-9a-f]{64}", qg["baseline_sha256"])
    assert qg["compute_ms"] < 500.0

    # Tampered SHA-256 -> HTTP 409 Conflict
    tampered_hash = ("0" if qg["plan_sha256"][0] != "0" else "1") + qg["plan_sha256"][1:]
    r_tamper = client.post(
        "/api/regions/yakutia_2026/hitl/commit",
        json={
            "quote_id": qg["quote_id"],
            "expected_plan_sha256": tampered_hash,
            "idempotency_key": "idem-tamper-1",
        },
    )
    assert r_tamper.status_code == 409

    # Green 1-click commit (no reason_code, confirm_red_override=False) -> HTTP 200
    rc_green = client.post(
        "/api/regions/yakutia_2026/hitl/commit",
        json={
            "quote_id": qg["quote_id"],
            "expected_plan_sha256": qg["plan_sha256"],
            "idempotency_key": "idem-green-001",
            "approved_by": "Старший диспетчер ЛОРП",
        },
    )
    assert rc_green.status_code == 200
    cg = rc_green.json()
    assert cg["committed"] is True
    assert cg["idempotent_replay"] is False
    assert cg["fgis_write_back"] is False
    assert cg["plan_sha256"] == qg["plan_sha256"]
    assert cg["risk_tier"] == "green"

    # Idempotent double commit returns exact same commit_id without duplicating journal!
    rc_green_dup = client.post(
        "/api/regions/yakutia_2026/hitl/commit",
        json={
            "quote_id": qg["quote_id"],
            "expected_plan_sha256": qg["plan_sha256"],
            "idempotency_key": "idem-green-001",
            "approved_by": "Старший диспетчер ЛОРП",
        },
    )
    assert rc_green_dup.status_code == 200
    cg2 = rc_green_dup.json()
    assert cg2["idempotent_replay"] is True
    assert cg2["commit_id"] == cg["commit_id"]
    assert cg2["entry"] == cg["entry"]

    j1 = client.get("/api/regions/yakutia_2026/hitl/journal").json()
    assert j1["entries_count"] == 1
    assert len(j1["entries"]) == 1

    # B. RED override: exclude WINTER_ROAD on evenkia_2026 (forces aviation/unmet -> red tier)
    rq_red = client.post(
        "/api/regions/evenkia_2026/hitl/quote",
        json={
            "scenario": "baseline",
            "excluded_actions": ["WINTER_ROAD", "LIGHTERAGE", "ACCELERATE_RIVER"],
        },
    )
    assert rq_red.status_code == 200
    qr = rq_red.json()
    assert qr["risk_tier"] == "red"
    assert qr["requires_reason_confirmation"] is True
    assert qr["delta_cost_pct"] >= 5.0 or qr["delta_unmet_tons"] > 0.0
    assert qr["fgis_write_back"] is False

    # Red commit without confirm_red_override / reason_code -> HTTP 422
    r_red_no_reason = client.post(
        "/api/regions/evenkia_2026/hitl/commit",
        json={
            "quote_id": qr["quote_id"],
            "expected_plan_sha256": qr["plan_sha256"],
            "idempotency_key": "idem-red-fail-1",
            "confirm_red_override": True,
        },
    )
    assert r_red_no_reason.status_code == 422

    r_red_no_confirm = client.post(
        "/api/regions/evenkia_2026/hitl/commit",
        json={
            "quote_id": qr["quote_id"],
            "expected_plan_sha256": qr["plan_sha256"],
            "idempotency_key": "idem-red-fail-2",
            "reason_code": "FLEET_CONSTRAINT",
            "confirm_red_override": False,
        },
    )
    assert r_red_no_confirm.status_code == 422

    # Red commit with reason_code + confirm_red_override=True -> HTTP 200
    rc_red = client.post(
        "/api/regions/evenkia_2026/hitl/commit",
        json={
            "quote_id": qr["quote_id"],
            "expected_plan_sha256": qr["plan_sha256"],
            "idempotency_key": "idem-red-ok-1",
            "approved_by": "Начальник штаба Эвенкии",
            "reason_code": "ICE_FAIRWAY_CONSTRAINT",
            "reason_text": "Мелкосидящая баржа в ремонте на Туре",
            "confirm_red_override": True,
        },
    )
    assert rc_red.status_code == 200
    cr = rc_red.json()
    assert cr["committed"] is True
    assert cr["risk_tier"] == "red"
    assert cr["fgis_write_back"] is False
    assert cr["entry"]["reason_code"] == "ICE_FAIRWAY_CONSTRAINT"

    j_evk = client.get("/api/regions/evenkia_2026/hitl/journal").json()
    assert j_evk["entries_count"] == 1
    assert j_evk["entries"][0]["plan_sha256"] == qr["plan_sha256"]
    assert j_evk["fgis_write_back"] is False

    # C. Critical budget impact (>= 10% delta) on excluding winter road in Yakutia
    rq_crit = client.post(
        "/api/regions/yakutia_2026/hitl/quote",
        json={
            "scenario": "baseline",
            "excluded_actions": ["WINTER_ROAD"],
        },
    )
    assert rq_crit.status_code == 200
    qc = rq_crit.json()
    assert qc["risk_tier"] == "red"
    assert qc["critical_budget_impact"] is True
    assert qc["delta_cost_pct"] >= 10.0


# ---------------------------------------------------------------------------
# 3. QD-Rec Pareto Portfolio (3-4 distinct strategies, LP dual explanations, <200 ms)
# ---------------------------------------------------------------------------


def test_qd_rec_pareto_portfolio_diversity_duals_and_speed(client: TestClient):
    """Pareto portfolio returns 4 structurally diverse strategies with LP dual explanations in <200 ms."""
    # Warm up HiGHS once
    client.post("/api/regions/yakutia_2026/pareto", json={"scenario": "baseline"})

    for rid in ("yakutia_2026", "evenkia_2026"):
        t0 = time.perf_counter()
        resp = client.post(f"/api/regions/{rid}/pareto", json={"scenario": "baseline"})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert resp.status_code == 200
        body = resp.json()
        assert body["region_id"] == rid
        assert body["fgis_write_back"] is False
        assert body["provenance"] == "MODEL"
        assert elapsed_ms < 200.0, f"{rid} /pareto took {elapsed_ms:.1f} ms (>= 200 ms)"
        assert body["compute_ms"] < 200.0

        strategies = body["strategies"]
        assert len(strategies) == 4
        ids = [s["strategy_id"] for s in strategies]
        assert ids == [
            "min_budget",
            "max_cat1_pre_freeze",
            "min_aviation",
            "balanced_resilient",
        ]

        # Distinct plans only where a real trade-off exists: Yakutia (cat-1 before freeze-up costs
        # extra An-26 flights). In Evenkia cat-1 is already 100% timely with 0 flights, so strategies
        # honestly coincide with «Мин. бюджет» instead of a dominated, costlier copy.
        hashes = {s["plan_sha256"] for s in strategies}
        min_distinct = 2 if rid == "yakutia_2026" else 1
        assert len(hashes) >= min_distinct, f"{rid}: expected >={min_distinct} distinct Pareto plans, got {len(hashes)}"

        by_id = {s["strategy_id"]: s for s in strategies}
        assert by_id["min_budget"]["is_dominated"] is False
        # Допуск 0,1 п.п.: при цене риска в плане LP может иметь почти равноценные решения.
        assert by_id["max_cat1_pre_freeze"]["summary"]["cat1_timely_pre_freeze_pct"] >= (
            by_id["min_budget"]["summary"]["cat1_timely_pre_freeze_pct"] - 0.1
        )
        assert by_id["min_aviation"]["summary"]["aviation_flights_count"] <= (
            by_id["min_budget"]["summary"]["aviation_flights_count"]
        )

        for s in strategies:
            assert s["summary"]["groundings_count"] == 0
            assert s["slo_411fz_status"] in {"PASS", "WARN", "BREACH"}
            assert len(s["hypothesis_ru"]) >= 30
            assert len(s["tradeoff_ru"]) >= 25
            assert len(s["shadow_price_highlights"]) >= 1
            assert len(s["actions"]) >= 1
            for act in s["actions"]:
                if act["measure_type"] in WATER_VESSEL_MEASURES:
                    assert act["physical_depth_cm"] >= act["required_draft_cm"] > 0
                    assert act["return_depth_cm"] >= act["required_empty_draft_cm"] > 0

    # With excluded_actions, dispatcher_override is added and balanced_resilient stays
    r_ov = client.post(
        "/api/regions/yakutia_2026/pareto",
        json={"scenario": "baseline", "excluded_actions": ["yana_bar:LIGHTERAGE:1"]},
    )
    assert r_ov.status_code == 200
    ov_ids = [s["strategy_id"] for s in r_ov.json()["strategies"]]
    assert "dispatcher_override" in ov_ids
    assert "balanced_resilient" in ov_ids


# ---------------------------------------------------------------------------
# 4. Provenance SHA-256 + 4 Applicability Boundaries (/api/provenance, /health, /forecast)
# ---------------------------------------------------------------------------


def test_provenance_model_bundle_sha256_and_applicability_boundaries(client: TestClient):
    """Verify dynamic model_bundle_sha256 (64 hex) and 4 applicability boundaries across endpoints."""
    expected_sha256 = hashlib.sha256(ML_BUNDLE_PATH.read_bytes()).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{64}", expected_sha256)

    # 1. GET /api/provenance
    rp = client.get("/api/provenance")
    assert rp.status_code == 200
    prov = rp.json()
    assert prov["model_bundle_sha256"] == expected_sha256
    assert prov["fgis_write_back"] is False
    assert prov["pdn_152fz_processed"] is False
    assert prov["offline_capable"] is True
    assert isinstance(prov["applicability_boundaries_ru"], list)
    assert len(prov["applicability_boundaries_ru"]) == 4
    assert all(isinstance(x, str) and len(x) >= 20 for x in prov["applicability_boundaries_ru"])

    # 2. GET /api/health
    rh = client.get("/api/health")
    assert rh.status_code == 200
    h = rh.json()
    assert h["model_bundle_sha256"] == expected_sha256
    assert len(h["applicability_boundaries_ru"]) == 4

    # 3. GET /api/regions/{id}/forecast
    for rid in ("yakutia_2026", "evenkia_2026"):
        rf = client.get(f"/api/regions/{rid}/forecast")
        assert rf.status_code == 200
        fc = rf.json()
        assert fc["model_bundle_sha256"] == expected_sha256
        assert len(fc["applicability_boundaries_ru"]) == 4


# ---------------------------------------------------------------------------
# 5. Sentinel-1 SAR Shoals GeoJSON API (RFC 7946 + clean fallback for unseen regions)
# ---------------------------------------------------------------------------


def test_shoals_sar_rfc7946_and_unseen_region_fallback(client: TestClient):
    """GET /api/regions/{id}/shoals-sar returns valid RFC 7946 FeatureCollection and never 404s."""
    for rid in ("yakutia_2026", "evenkia_2026", "kolyma_2026", "unseen_arctic_basin"):
        r = client.get(f"/api/regions/{rid}/shoals-sar")
        assert r.status_code == 200
        assert "application/geo+json" in r.headers.get("content-type", "")
        body = r.json()
        assert body["type"] == "FeatureCollection"
        assert isinstance(body["available"], bool)
        assert isinstance(body["features"], list)
        assert body["features_count"] == len(body["features"])
        if rid in ("kolyma_2026", "unseen_arctic_basin"):
            assert body["available"] is False
            assert body["features"] == []
        else:
            for feat in body["features"]:
                assert feat["type"] == "Feature"
                assert "geometry" in feat and "type" in feat["geometry"]
                assert "properties" in feat and isinstance(feat["properties"], dict)


# ---------------------------------------------------------------------------
# 6. Stateless MCP JSON-RPC 2.0 (/api/mcp)
# ---------------------------------------------------------------------------


def test_stateless_mcp_jsonrpc_endpoints(client: TestClient):
    """Verify GET /api/mcp discovery and POST /api/mcp JSON-RPC 2.0 initialize, tools/list, tools/call."""
    r_disc = client.get("/api/mcp")
    assert r_disc.status_code == 200
    disc = r_disc.json()
    assert disc["stateless"] is True
    assert disc["fgis_write_back"] is False
    assert disc["tools_count"] == 5
    tool_names = {t["name"] for t in disc["tools"]}
    assert tool_names == {
        "run_stress_test",
        "find_breaking_point",
        "explain_decision",
        "compare_counterfactuals",
        "report_data_gap",
    }

    # 1. initialize
    r_init = client.post(
        "/api/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    assert r_init.status_code == 200
    init_body = r_init.json()
    assert init_body["jsonrpc"] == "2.0"
    assert init_body["id"] == 1
    assert "result" in init_body
    assert "serverInfo" in init_body["result"]

    # 2. tools/list
    r_list = client.post(
        "/api/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    )
    assert r_list.status_code == 200
    list_body = r_list.json()
    assert list_body["id"] == 2
    assert len(list_body["result"]["tools"]) == 5

    # 3. tools/call -> run_stress_test
    r_call = client.post(
        "/api/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "run_stress_test",
                "arguments": {
                    "region_id": "yakutia_2026",
                    "depth_shift_cm": -15,
                    "freeze_shift_days": 0,
                    "aviation_tariff_pct": 0,
                    "scenario": "baseline",
                },
            },
        },
    )
    assert r_call.status_code == 200
    call_body = r_call.json()
    assert call_body["id"] == 3
    assert "result" in call_body
    assert call_body["result"].get("isError") is not True

    # 4. tools/call -> unknown tool returns JSON-RPC error or isError
    r_unk = client.post(
        "/api/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        },
    )
    assert r_unk.status_code == 200
    unk_body = r_unk.json()
    assert "error" in unk_body or unk_body.get("result", {}).get("isError") is True
