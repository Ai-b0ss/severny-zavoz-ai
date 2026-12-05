from __future__ import annotations

import copy
import json
import math
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import backend.main as backend_main
import solver.optimizer as optimizer
from backend.main import RegionCenter, _csv_safe, app
from solver.models import (
    NodeRiskProfile,
    RerouteAction,
    RerouteRequest,
    RerouteSummary,
)

ROOT = Path(__file__).resolve().parent.parent
REGIONS_PATH = ROOT / "data" / "regions_2026.json"


def _load_regions_by_id() -> dict[str, dict[str, Any]]:
    raw = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    return {r["region_id"]: r for r in raw["regions"]}


def _strict_json_loads(text: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON token emitted: {token}")

    return json.loads(text, parse_constant=_reject_constant)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# A1: Non-finite JSON (NaN / Infinity / -Infinity) -> clean HTTP 422, never 500
# ---------------------------------------------------------------------------


def test_a1_non_finite_json_returns_clean_422(client: TestClient):
    raw_reroute_bodies = [
        b'{"water_drop_cm": NaN}',
        b'{"water_drop_cm": Infinity}',
        b'{"early_warning_days": -Infinity}',
    ]
    for endpoint in (
        "/api/regions/yakutia_2026/reroute",
        "/api/regions/yakutia_2026/counterfactuals",
    ):
        for body in raw_reroute_bodies:
            resp = client.post(
                endpoint,
                content=body,
                headers={"Content-Type": "application/json"},
            )
            assert resp.status_code == 422, f"{endpoint} with {body!r} returned {resp.status_code}: {resp.text}"
            parsed = _strict_json_loads(resp.text)
            assert "detail" in parsed

    # Non-finite values in /api/simulate-region (both request block and nested region dict)
    base = _load_regions_by_id()["evenkia_2026"]
    sim_payload_req_nan = (
        '{"region": ' + json.dumps(base, ensure_ascii=False) + ', "request": {"water_drop_cm": NaN}}'
    ).encode("utf-8")
    r1 = client.post(
        "/api/simulate-region",
        content=sim_payload_req_nan,
        headers={"Content-Type": "application/json"},
    )
    assert r1.status_code == 422, f"Expected 422 for request NaN, got {r1.status_code}: {r1.text}"
    assert "detail" in _strict_json_loads(r1.text)

    mut_lat = copy.deepcopy(base)
    mut_lat["region_id"] = "nan_lat_region"
    mut_lat["nodes"][0]["lat"] = 999.0
    raw_lat_nan = json.dumps({"region": mut_lat}, ensure_ascii=False).replace("999.0", "NaN").encode("utf-8")
    r2 = client.post(
        "/api/simulate-region",
        content=raw_lat_nan,
        headers={"Content-Type": "application/json"},
    )
    assert r2.status_code == 422, f"Expected 422 for nested node lat=NaN, got {r2.status_code}: {r2.text}"
    assert "detail" in _strict_json_loads(r2.text)

    mut_inf = copy.deepcopy(base)
    mut_inf["region_id"] = "inf_tariff_region"
    mut_inf["fleet"][0]["tariff_rub_per_ton"] = 777777.0
    raw_tariff_inf = (
        json.dumps({"region": mut_inf}, ensure_ascii=False).replace("777777.0", "Infinity").encode("utf-8")
    )
    r3 = client.post(
        "/api/simulate-region",
        content=raw_tariff_inf,
        headers={"Content-Type": "application/json"},
    )
    assert r3.status_code == 422, f"Expected 422 for nested tariff=Infinity, got {r3.status_code}: {r3.text}"
    assert "detail" in _strict_json_loads(r3.text)


# ---------------------------------------------------------------------------
# A2: _allocate_units_decimal precision & zero blocked-measure leakage
# ---------------------------------------------------------------------------


def test_a2_allocate_units_decimal_never_leaks_to_zero_slots():
    # Huge float scale where naive float sum could lose precision; zero slots must stay strictly 0.0
    alloc_huge = optimizer._allocate_units_decimal([0.0, 1e12, 0.0, 0.0], 1e12)
    assert alloc_huge[0] == 0.0
    assert alloc_huge[2] == 0.0
    assert alloc_huge[3] == 0.0
    assert alloc_huge[1] == 1e12

    # Positive remainder distributed only across active (>0) indices
    alloc_pos = optimizer._allocate_units_decimal([0.0, 33.33, 66.67, 0.0], 100.2)
    assert alloc_pos[0] == 0.0 and alloc_pos[3] == 0.0
    assert Decimal(str(alloc_pos[1])) + Decimal(str(alloc_pos[2])) == Decimal("100.2")

    # Negative remainder distributed only across active (>0) indices
    alloc_neg = optimizer._allocate_units_decimal([0.0, 33.34, 66.66, 0.0], 99.8)
    assert alloc_neg[0] == 0.0 and alloc_neg[3] == 0.0
    assert Decimal(str(alloc_neg[1])) + Decimal(str(alloc_neg[2])) == Decimal("99.8")

    # All blocked/zero raw slots: never leak tonnage onto zero slots
    alloc_zero = optimizer._allocate_units_decimal([0.0, 0.0, 0.0], 50.0)
    assert alloc_zero == [0.0, 0.0, 0.0]

    # Non-finite target must raise ValueError
    with pytest.raises(ValueError):
        optimizer._allocate_units_decimal([10.0, 20.0], float("nan"))

    # End-to-end solver verification with lighterage & winter road disabled
    evk = copy.deepcopy(_load_regions_by_id()["evenkia_2026"])
    req = RerouteRequest(
        water_drop_cm=30,
        early_warning_days=14,
        allow_lighterage=False,
        allow_winter_road=False,
        scenario="baseline",
    )
    plan = optimizer.solve_reroute(evk, req, with_counterfactuals=False)
    assert plan.summary.lighterage_tons == 0.0
    assert plan.summary.winter_road_tons == 0.0
    assert all(a.measure_type not in {"LIGHTERAGE", "WINTER_ROAD"} for a in plan.actions)


# ---------------------------------------------------------------------------
# A3: Zero tariff / zero capacity rejected with 422 & solver division guards
# ---------------------------------------------------------------------------


def test_a3_zero_tariff_and_zero_capacity_rejected_and_guarded(client: TestClient):
    base = _load_regions_by_id()["evenkia_2026"]

    # 1. API rejects zero lighterage tariff with 422
    m_lgt_zero = copy.deepcopy(base)
    m_lgt_zero["region_id"] = "zero_lgt_tariff"
    for f in m_lgt_zero["fleet"]:
        if f["type"] == "LIGHTERAGE_BARGE":
            f["tariff_rub_per_ton"] = 0
    r1 = client.post("/api/simulate-region", json={"region": m_lgt_zero})
    assert r1.status_code == 422, f"Expected 422 for zero lighterage tariff, got {r1.status_code}: {r1.text}"

    # 2. API rejects zero aviation capacity with 422
    m_avia_zero = copy.deepcopy(base)
    m_avia_zero["region_id"] = "zero_avia_cap"
    for f in m_avia_zero["fleet"]:
        if f["type"] == "AVIATION_AN26":
            f["capacity_tons"] = 0
    r2 = client.post("/api/simulate-region", json={"region": m_avia_zero})
    assert r2.status_code == 422, f"Expected 422 for zero aviation capacity, got {r2.status_code}: {r2.text}"

    # 3. Direct solver division guards: no ZeroDivisionError even if called directly in Python
    req = RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline")
    plan_direct = optimizer.solve_reroute(m_lgt_zero, req, with_counterfactuals=False)
    assert math.isfinite(plan_direct.summary.total_cost_mln_rub)

    m_avia_direct = copy.deepcopy(base)
    for f in m_avia_direct["fleet"]:
        if f["type"] == "AVIATION_AN26":
            f["capacity_tons"] = 0.0
    m_avia_direct["historical_2026"]["fact_emergency_aviation_flights"] = 0
    cmp = optimizer.compare_2026_retrospective(m_avia_direct)
    assert math.isfinite(cmp["as_was_2026"]["estimated_total_cost_mln_rub"])


# ---------------------------------------------------------------------------
# A4: Strict domain bounds in /api/simulate-region & Pydantic allow_inf_nan=False
# ---------------------------------------------------------------------------


def test_a4_simulate_region_physical_bounds_and_pydantic_non_finite(client: TestClient):
    base = _load_regions_by_id()["evenkia_2026"]

    def _mut(fn) -> dict[str, Any]:
        c = copy.deepcopy(base)
        c["region_id"] = "bounds_test_region"
        fn(c)
        return c

    invalid_cases = [
        ("lat > 90", _mut(lambda r: r["nodes"][0].__setitem__("lat", 95.0))),
        ("lon < -180", _mut(lambda r: r["nodes"][0].__setitem__("lon", -185.0))),
        ("normal_depth <= 0", _mut(lambda r: r["nodes"][0].__setitem__("normal_depth_cm", -10))),
        ("normal_depth == 0", _mut(lambda r: r["nodes"][0].__setitem__("normal_depth_cm", 0))),
        ("demand_cat1 < 0", _mut(lambda r: r["nodes"][0].__setitem__("demand_cat1_tons", -500))),
        ("demand_cat2 < 0", _mut(lambda r: r["nodes"][0].__setitem__("demand_cat2_tons", -1))),
        ("tariff overflow 1e308", _mut(lambda r: r["fleet"][0].__setitem__("tariff_rub_per_ton", 1e308))),
        ("max_seasonal_cap < 0", _mut(lambda r: r["fleet"][1].__setitem__("max_seasonal_capacity_tons", -100))),
        ("river draft == 0", _mut(lambda r: r["fleet"][0].__setitem__("draft_loaded_cm", 0))),
        (
            "cat1_perishable_aviation_share > 1",
            _mut(lambda r: r["navigation_constraints"].__setitem__("cat1_perishable_aviation_share", 1.5)),
        ),
        (
            "cat1_perishable_aviation_share < 0",
            _mut(lambda r: r["navigation_constraints"].__setitem__("cat1_perishable_aviation_share", -0.1)),
        ),
        (
            "calm_navigation_recovery_share > 1",
            _mut(lambda r: r["navigation_constraints"].__setitem__("calm_navigation_recovery_share", 1.2)),
        ),
        ("dead_gap_days < 0", _mut(lambda r: r["historical_2026"].__setitem__("dead_gap_days", -30))),
        (
            "inverted freeze/winter dates",
            _mut(
                lambda r: r["historical_2026"].update(
                    {"freeze_up_date": "2026-11-15", "winter_road_open_date": "2026-10-01"}
                )
            ),
        ),
        (
            "bad ISO freeze_up_date",
            _mut(lambda r: r["historical_2026"].__setitem__("freeze_up_date", "not-a-date")),
        ),
        (
            "missing required fleet type",
            _mut(lambda r: r.__setitem__("fleet", [f for f in r["fleet"] if f["type"] != "AVIATION_AN26"])),
        ),
        ("huge int overflow", _mut(lambda r: r["nodes"][0].__setitem__("demand_cat2_tons", 10**400))),
    ]

    for label, region_cfg in invalid_cases:
        resp = client.post("/api/simulate-region", json={"region": region_cfg})
        assert resp.status_code == 422, f"[{label}] expected HTTP 422, got {resp.status_code}: {resp.text}"

    # Direct Pydantic allow_inf_nan=False checks
    with pytest.raises(ValidationError):
        RerouteAction(
            node_id="n1",
            node_name="Node 1",
            river="River 1",
            measure_type="WINTER_ROAD",
            measure_label_ru="Автозимник",
            cargo_category=2,
            tons=100.0,
            cost_mln_rub=float("inf"),
            lead_time_days=10,
            physical_depth_cm=0,
            required_draft_cm=0,
            under_keel_clearance_cm=0,
            explanation_ru="Тест",
        )

    with pytest.raises(ValidationError):
        RerouteSummary(
            total_planned_tons=100.0,
            delivered_tons=100.0,
            unmet_tons=0.0,
            completion_pct=100.0,
            cat1_planned_tons=50.0,
            cat1_delivered_tons=50.0,
            cat1_completion_pct=100.0,
            total_cost_mln_rub=float("nan"),
        )

    with pytest.raises(ValidationError):
        RegionCenter(lat=float("nan"), lon=100.0, zoom=5.0)


# ---------------------------------------------------------------------------
# A8: MandateGuard lighterage + acc_shallow cap & UNMET_DEMAND Cat 1 emission
# ---------------------------------------------------------------------------


def test_a8_mandate_guard_lighterage_plus_acc_shallow_and_unmet_cat1_action(monkeypatch: pytest.MonkeyPatch):
    summary = RerouteSummary(
        total_planned_tons=4000.0,
        delivered_tons=4000.0,
        unmet_tons=0.0,
        completion_pct=100.0,
        cat1_planned_tons=2000.0,
        cat1_delivered_tons=2000.0,
        cat1_completion_pct=100.0,
        cat1_timely_pre_freeze_tons=2000.0,
        cat1_timely_pre_freeze_pct=100.0,
        total_cost_mln_rub=120.0,
        lighterage_tons=2000.0,
        winter_road_tons=0.0,
        aviation_tons=0.0,
        aviation_flights_count=0,
        groundings_count=0,
    )
    risk = [
        NodeRiskProfile(
            node_id="n1",
            node_name="Узел 1",
            river="Река 1",
            normal_depth_cm=240,
            forecast_min_depth_cm=150,
            depth_p50_cm=165,
            depth_p10_cm=150,
            depth_p05_cm=145,
            depth_p02_cm=140,
            effective_trough_p05_cm=145,
            effective_trough_p02_cm=140,
            accel_return_depth_cm=160,
            lgt_return_depth_cm=145,
            std_loaded_req_cm=230,
            std_empty_req_cm=110,
            lgt_loaded_req_cm=140,
            lgt_empty_req_cm=90,
            tpc_load_ratio=1.0,
            dead_gap_protected_cat1_pct=100.0,
            required_loaded_draft_cm=210,
            lighterage_draft_cm=120,
            depth_deficit_cm=60,
            risk_level="HIGH",
            recommended_primary_measure="LIGHTERAGE",
        )
    ]

    # Combined lighterage_tons (2000) + acc_shallow_tons (2000) = 4000 > lgt_cap (3500) + 1 -> breach!
    ok_breach, breaches, _g, _rc, _err = optimizer._run_mandate_guard(
        summary=summary,
        actions=[],
        contexts=[],
        params={"lgt_seasonal_cap": 3500.0},
        acc_shallow_tons=2000.0,
    )
    assert ok_breach is False
    assert any("lighterage_cap_exceeded" in b for b in breaches)

    # Combined 2000 + 1000 = 3000 <= 3500 -> PASS
    ok_pass, breaches_pass, _g2, _rc2, _err2 = optimizer._run_mandate_guard(
        summary=summary,
        actions=[],
        contexts=[],
        params={"lgt_seasonal_cap": 3500.0},
        acc_shallow_tons=1000.0,
    )
    assert ok_pass is True
    assert breaches_pass == []

    # Force unmet_c1 > 0 via synthetic MILP solution stub -> must emit UNMET_DEMAND (cargo_category=1)
    evk = copy.deepcopy(_load_regions_by_id()["evenkia_2026"])
    req = RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline")

    def _stub_unmet_c1(*, region, req, contexts, fleet, params, extract_duals=False):
        per_node = []
        for idx, ctx in enumerate(contexts):
            unmet1 = 250.0 if idx == 0 else 0.0
            per_node.append(
                {
                    "acc_std": 0.0,
                    "acc_sh": 0.0,
                    "realloc": 0.0,
                    "lgt_1": 0.0,
                    "win_1": max(0.0, ctx.c1_sf - unmet1),
                    "av_1": 0.0,
                    "unmet_1": unmet1,
                    "lgt_2": 0.0,
                    "win_2": ctx.c2_sf,
                    "av_2": 0.0,
                    "unmet_2": 0.0,
                    "y_std_voyages": 0,
                    "y_lgt_voyages": 0,
                    "y_avia_flights": 0,
                }
            )
        return per_node, {
            "backend": "scipy_highs_milp",
            "status": "OPTIMAL",
            "solve_ms": 1.0,
            "objective_rub": 1.0,
            "mip_gap": 0.0,
            "n_vars": 1,
            "n_int_vars": 0,
            "n_constraints": 1,
        }, {}

    monkeypatch.setattr(optimizer, "_solve_milp_and_duals", _stub_unmet_c1)
    plan = optimizer.solve_reroute(evk, req, with_counterfactuals=False)
    unmet_c1_actions = [
        a for a in plan.actions if a.measure_type == "UNMET_DEMAND" and a.cargo_category == 1
    ]
    assert len(unmet_c1_actions) == 1
    assert unmet_c1_actions[0].tons == 250.0
    assert plan.solver_diagnostics is not None
    assert plan.solver_diagnostics.mandate_guard_passed is False


# ---------------------------------------------------------------------------
# A10 + Concurrency: _csv_safe, copy-safe caches, sentinel delegation, threads
# ---------------------------------------------------------------------------


def test_a10_csv_safe_leading_whitespace_and_normal_values():
    for dangerous in (
        "=CMD()",
        "  =CMD()",
        "\t+SUM(A1:A2)",
        "\n@HYPERLINK()",
        " \r -1+1",
    ):
        escaped = _csv_safe(dangerous)
        assert isinstance(escaped, str) and escaped.startswith("'"), f"Failed to escape {dangerous!r}: {escaped!r}"

    assert _csv_safe("Якутия (Яна)") == "Якутия (Яна)"
    assert _csv_safe("123.45") == "123.45"
    assert _csv_safe(42.5) == 42.5


def test_a10_cache_mutation_safety_and_invalidation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # 1. Mutating returned region dict must NEVER corrupt cache
    reg1 = backend_main._get("yakutia_2026")
    reg1["name"] = "CORRUPTED_NAME"
    reg1["nodes"][0]["demand_cat1_tons"] = -999999
    reg2 = backend_main._get("yakutia_2026")
    assert reg2["name"] != "CORRUPTED_NAME"
    assert reg2["nodes"][0]["demand_cat1_tons"] > 0

    # 2. Mutating precomputed status dict must NEVER corrupt cache, and file update invalidates cache
    tmp_pre = tmp_path / "precomputed_test.json"
    tmp_pre.write_text(
        json.dumps({"regions": {"yakutia_2026": {"forecast": {}, "compare_2026": {}}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(backend_main, "PRECOMPUTED_PATH", tmp_pre)
    st1 = backend_main._load_precomputed_status()
    assert st1["valid_json"] is True
    sha1 = st1["sha256"]
    st1["regions"].append("MUTATED")
    st2 = backend_main._load_precomputed_status()
    assert st2["regions"] == ["yakutia_2026"]
    assert st2["sha256"] == sha1

    # Modify file content & size -> cache must immediately recompute SHA-256
    tmp_pre.write_text(
        json.dumps(
            {
                "regions": {
                    "yakutia_2026": {"forecast": {}, "compare_2026": {}},
                    "evenkia_2026": {"forecast": {}, "compare_2026": {}},
                }
            }
        ),
        encoding="utf-8",
    )
    st3 = backend_main._load_precomputed_status()
    assert st3["sha256"] != sha1
    assert st3["regions"] == ["evenkia_2026", "yakutia_2026"]

    # 3. Sentinel delegation enforces sentinel_available=False on /api/sentinel/evenkia_2026{,/image}
    raw_regions = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    for r in raw_regions["regions"]:
        if r["region_id"] == "evenkia_2026":
            r["sentinel_available"] = False
    tmp_reg = tmp_path / "regions_no_sentinel.json"
    tmp_reg.write_text(json.dumps(raw_regions, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(backend_main, "DATA_PATH", tmp_reg)

    assert client.get("/api/sentinel/evenkia_2026").status_code == 404
    assert client.get("/api/sentinel/evenkia_2026/image").status_code == 404


def test_a10_concurrent_requests_deterministic_and_cache_isolated():
    with TestClient(app) as client:

        def _worker(idx: int) -> tuple[int, float, float, int]:
            wd = 0 if idx % 2 == 0 else 20
            r_h = client.get("/api/health")
            assert r_h.status_code == 200
            r_fc = client.get(f"/api/regions/yakutia_2026/forecast?water_drop_cm={wd}")
            assert r_fc.status_code == 200
            r_rr = client.post(
                "/api/regions/yakutia_2026/reroute",
                json={"water_drop_cm": wd, "early_warning_days": 14, "scenario": "baseline"},
            )
            assert r_rr.status_code == 200
            r_cmp = client.get("/api/regions/evenkia_2026/compare-2026")
            assert r_cmp.status_code == 200
            return (
                wd,
                r_rr.json()["summary"]["total_cost_mln_rub"],
                r_cmp.json()["deltas"]["baseline_cost_saving_mln_rub"],
                r_fc.json()["nodes"][0]["forecast_min_depth_cm"],
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, range(4)))

    even_res = {r for r in results if r[0] == 0}
    odd_res = {r for r in results if r[0] == 20}
    assert len(even_res) == 1, f"Non-deterministic results for wd=0 across threads: {even_res}"
    assert len(odd_res) == 1, f"Non-deterministic results for wd=20 across threads: {odd_res}"
    assert next(iter(even_res))[3] >= next(iter(odd_res))[3]
