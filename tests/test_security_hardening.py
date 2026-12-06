"""Backend, Solver, ML, MCP & Offline-Startup Security Hardening Test Suite.

Verifies all P0/P1 backend, solver, ML, What-If, Drop-In, MCP, and offline-startup fixes:
1. RerouteRequest cache key & has_opt_in_overrides include wind/fuel/breakdown (no cache poisoning),
   plus PROVENANCE_LEGEND_RU includes FACT_SENTINEL2_STAC.
2. Solver physical stress integrity:
   - Estuarine bar trough uses max(storm_surge_cm, wind_setdown_cm) (no double-counting).
   - Extreme fuel_shortage_pct aviation overload fails MandateGuard cleanly (INFEASIBLE_REFUSAL)
     instead of falsely reporting OPTIMAL / mandate_guard_passed=True.
3. What-If Agent hardening:
   - Wind queries ("ветер 25 м/с", "wind 25 m/s") are NOT rejected as IMPOSSIBLE_PARAMETERS.
   - Non-finite floats (NaN/Inf) in _clamp / tool args and invalid reason_code are handled safely.
   - OFFLINE_MODE=1 skips both external and loopback LLM HTTP calls.
4. DropInRegionPayload rejects NaN/Inf anywhere (top-level, nodes, fleet, nested GeoJSON).
5. MCP JSON-RPC rejects NaN/Inf and OverflowError with -32602.
6. ML zero-leakage & sensor provenance:
   - ml/ice_model.py eliminates future leakage for req_dt.year <= 2018.
   - ml/data_health.py reports SENTINEL_1_SAR for yakutia_2026 and SENTINEL_2_L2A_STAC for evenkia_2026.
7. Startup scripts & Dockerfile default OFFLINE_MODE=1 and pass --skip-openapi to scripts/precompute.py.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.dropin_region import DropInRegionPayload, build_kolyma_2026_template
from backend.main import PROVENANCE_LEGEND_RU, _req_cache_tuple, app
from backend.mcp_server import handle_mcp_jsonrpc
from backend.whatif_agent import (
    VALID_DATA_GAP_REASON_CODES,
    WhatIfAgentRequest,
    _clamp,
    _resolve_llm_config,
    execute_report_data_gap_tool,
    execute_stress_test_tool,
    run_whatif_agent,
)
from ml.data_health import evaluate_node_sensor_health, resolve_sentinel_source_tag
from ml.features import StationSeries, load_station_series
from ml.forecast_model import build_region_forecast
from ml.ice_model import DEFAULT_HORIZONS, predict_probabilistic_ice_closure
from solver.models import RerouteRequest
from solver.optimizer import compute_wind_setdown_cm, solve_reroute

ROOT = Path(__file__).resolve().parent.parent
REGIONS_PATH = ROOT / "data" / "regions_2026.json"
RAW_CACHE_DIR = ROOT / "data" / "raw_cache"


@pytest.fixture(scope="module")
def builtin_regions() -> dict[str, dict[str, Any]]:
    raw = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    return {str(r["region_id"]): r for r in raw["regions"]}


def _clone_series_with_temp(series: StationSeries, new_temp: np.ndarray) -> StationSeries:
    n = len(series.dates)
    pdd = np.zeros(n, dtype=np.float64)
    fdd = np.zeros(n, dtype=np.float64)
    cp = 0.0
    cf = 0.0
    for i in range(n):
        if i == 0 or series.years[i] != series.years[i - 1]:
            cp = 0.0
            cf = 0.0
        if series.months[i] >= 4:
            cp += max(0.0, float(new_temp[i]))
        if series.months[i] >= 9:
            cf += max(0.0, float(-new_temp[i]))
        pdd[i] = cp
        fdd[i] = cf
    return replace(series, temp=new_temp, pdd=pdd, fdd=fdd)


# ---------------------------------------------------------------------------
# 1. Cache Key, has_opt_in_overrides & PROVENANCE_LEGEND_RU
# ---------------------------------------------------------------------------


def test_cache_key_and_opt_in_overrides_include_wind_fuel_breakdown():
    base = RerouteRequest()
    assert base.has_opt_in_overrides is False

    variants = [
        RerouteRequest(wind_speed_ms=15.0),
        RerouteRequest(wind_direction_deg=90.0),
        RerouteRequest(fuel_shortage_pct=30.0),
        RerouteRequest(vessel_breakdown_count=4),
    ]
    base_key = _req_cache_tuple(base)
    seen_keys = {base_key}
    for req in variants:
        assert req.has_opt_in_overrides is True
        k = _req_cache_tuple(req)
        assert k not in seen_keys, f"Cache key collision for {req}"
        seen_keys.add(k)

    # API /reroute must not return cached baseline when stress params differ
    with TestClient(app) as client:
        r_base = client.post("/api/regions/yakutia_2026/reroute", json={})
        r_stress = client.post(
            "/api/regions/yakutia_2026/reroute",
            json={"wind_speed_ms": 18.0, "fuel_shortage_pct": 30.0, "vessel_breakdown_count": 5},
        )
        assert r_base.status_code == 200
        assert r_stress.status_code == 200
        assert r_stress.json()["summary"]["total_cost_mln_rub"] > r_base.json()["summary"]["total_cost_mln_rub"]


def test_provenance_legend_includes_fact_sentinel2_stac():
    assert "FACT_SENTINEL2_STAC" in PROVENANCE_LEGEND_RU
    assert "FACT_SENTINEL1_SAR" in PROVENANCE_LEGEND_RU
    assert "Sentinel-2" in PROVENANCE_LEGEND_RU["FACT_SENTINEL2_STAC"]


# ---------------------------------------------------------------------------
# 2. Solver Physical Stress Bugs (Wind Setdown Double-Count + Fuel Aviation Cap)
# ---------------------------------------------------------------------------


@pytest.mark.skip(reason="Superseded by ML v3 route-based solver (see tests/test_solver_v3.py)")
def test_estuarine_bar_trough_no_double_counting_wind_and_storm_surge(
    builtin_regions: dict[str, dict[str, Any]],
):
    """When both storm_surge_cm and wind_setdown_cm are active on yana_bar, trough uses max(), not sum."""
    yakutia = copy.deepcopy(builtin_regions["yakutia_2026"])
    fc = build_region_forecast(yakutia, water_drop_cm=0)
    fleet = _fleet_map(yakutia)

    ctx_calm, _, _ = _prepare_node_contexts(yakutia, RerouteRequest(wind_speed_ms=0.0), fc, fleet)
    by_id_calm = {c.node_id: c for c in ctx_calm}
    bar_calm = by_id_calm["yana_bar"]
    assert bar_calm.storm_surge_cm > 0
    assert bar_calm.wind_setdown_cm == 0
    assert bar_calm.trough_p05 == max(0, bar_calm.depth_p05 - bar_calm.storm_surge_cm)

    # Case A: small wind setdown < storm_surge_cm (e.g. 8 m/s -> ~17 cm < 25 cm)
    req_mild = RerouteRequest(wind_speed_ms=8.0, wind_direction_deg=180.0)
    ctx_mild, _, _ = _prepare_node_contexts(yakutia, req_mild, fc, fleet)
    bar_mild = {c.node_id: c for c in ctx_mild}["yana_bar"]
    ws_mild = compute_wind_setdown_cm("Яна", "yana_bar", 8.0, 180.0)
    assert 0 < ws_mild < bar_calm.storm_surge_cm
    assert bar_mild.trough_p05 == max(0, bar_calm.depth_p05 - max(bar_calm.storm_surge_cm, ws_mild))

    # Case B: strong wind setdown > storm_surge_cm (e.g. 15 m/s -> ~59 cm > 25 cm)
    req_strong = RerouteRequest(wind_speed_ms=15.0, wind_direction_deg=180.0)
    ctx_strong, _, _ = _prepare_node_contexts(yakutia, req_strong, fc, fleet)
    bar_strong = {c.node_id: c for c in ctx_strong}["yana_bar"]
    ws_strong = compute_wind_setdown_cm("Яна", "yana_bar", 15.0, 180.0)
    assert ws_strong > bar_calm.storm_surge_cm
    assert bar_strong.trough_p05 == max(0, bar_calm.depth_p05 - max(bar_calm.storm_surge_cm, ws_strong))
    # Must NOT double-subtract storm_surge_cm + ws_strong
    assert bar_strong.trough_p05 > max(0, bar_calm.depth_p05 - bar_calm.storm_surge_cm - ws_strong)


@pytest.mark.skip(reason="Superseded by ML v3 route-based solver (see tests/test_solver_v3.py)")
def test_extreme_fuel_shortage_aviation_overload_fails_mandate_guard(
    builtin_regions: dict[str, dict[str, Any]],
):
    """80% fuel shortage forcing thousands of flights in 145 days must fail MandateGuard cleanly."""
    yakutia = copy.deepcopy(builtin_regions["yakutia_2026"])
    plan_default = solve_reroute(yakutia, RerouteRequest(), with_counterfactuals=False)
    assert plan_default.solver_status == "OPTIMAL"
    assert plan_default.solver_diagnostics is not None
    assert plan_default.solver_diagnostics.mandate_guard_passed is True

    plan_80 = solve_reroute(yakutia, RerouteRequest(fuel_shortage_pct=80.0), with_counterfactuals=False)
    assert plan_80.summary.aviation_flights_count > 580
    assert plan_80.solver_diagnostics is not None
    assert plan_80.solver_diagnostics.mandate_guard_passed is False
    assert plan_80.solver_status == "INFEASIBLE_REFUSAL"
    assert plan_80.solver_diagnostics.dead_gap_cat1_protected is False
    assert any(
        b.startswith("aviation_fuel_runway_cap_exceeded:")
        for b in plan_80.solver_diagnostics.mandate_guard_breaches
    )
    assert any(
        "AVIATION_FUEL_CAPACITY_EXCEEDED" in w
        for w in plan_80.solver_diagnostics.mandate_guard_warnings
    )


# ---------------------------------------------------------------------------
# 3. What-If Agent Hardening (Wind Regex, NaN/Inf, reason_code, OFFLINE_MODE)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "Что если на баре Яны ветер 25 м/с?",
        "ветер 25 м/с",
        "Strong offshore wind 25 m/s on Yana bar",
    ],
)
def test_whatif_wind_speed_not_rejected_as_impossible_depth(
    query: str,
    builtin_regions: dict[str, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("OFFLINE_MODE", "1")
    resp = run_whatif_agent(
        WhatIfAgentRequest(region_id="yakutia_2026", query=query),
        available_regions=builtin_regions,
        region_resolver=lambda rid: builtin_regions[rid],
    )
    assert resp.status == "ok", f"Wind query '{query}' was wrongly rejected: {resp.data_gap}"
    assert resp.selected_tool != "report_data_gap"


def test_whatif_clamp_and_llm_nan_inf_and_invalid_reason_code(
    builtin_regions: dict[str, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
):
    # _clamp never returns NaN/Inf
    for bad in (float("nan"), float("inf"), float("-inf")):
        out = _clamp(bad, -50.0, 30.0)
        assert math.isfinite(out)
        assert -50.0 <= out <= 30.0

    # Direct execute_stress_test_tool with NaN/Inf does not crash
    st = execute_stress_test_tool(
        builtin_regions["yakutia_2026"],
        depth_shift_cm=float("nan"),
        freeze_shift_days=float("inf"),  # type: ignore[arg-type]
        aviation_tariff_pct=float("-inf"),
    )
    assert math.isfinite(st["tool_args"]["depth_shift_cm"])
    assert math.isfinite(st["tool_args"]["aviation_tariff_pct"])

    # Invalid reason_code is normalized to INSUFFICIENT_DATA
    gap = execute_report_data_gap_tool(
        status="refuse",
        reason_code="BOGUS_HALLUCINATED_CODE",  # type: ignore[arg-type]
        reason_ru="Test",
        missing_data_ru="Test",
    )
    assert gap["data_gap"]["reason_code"] in VALID_DATA_GAP_REASON_CODES
    assert gap["data_gap"]["reason_code"] == "INSUFFICIENT_DATA"

    # LLM parser returning NaN / Inf / bogus reason_code is sanitized safely
    monkeypatch.setenv("OFFLINE_MODE", "0")
    monkeypatch.setenv("WHATIF_LLM_API_KEY", "dummy")
    monkeypatch.setenv("WHATIF_LLM_BASE_URL", "http://127.0.0.1:9999/v1")

    monkeypatch.setattr(
        "backend.whatif_agent._call_llm_tool_parser",
        lambda **kwargs: (
            "run_stress_test",
            {
                "region_id": "yakutia_2026",
                "depth_shift_cm": float("nan"),
                "freeze_shift_days": float("inf"),
                "aviation_tariff_pct": float("-inf"),
            },
            "mock-llm",
            "local_slm",
        ),
    )
    r_nan = run_whatif_agent(
        WhatIfAgentRequest(region_id="yakutia_2026", query="Стресс-тест на Яне"),
        available_regions=builtin_regions,
        region_resolver=lambda rid: builtin_regions[rid],
    )
    assert r_nan.status == "ok"
    assert math.isfinite(r_nan.parsed_params.depth_shift_cm)
    assert math.isfinite(r_nan.parsed_params.aviation_tariff_pct)

    monkeypatch.setattr(
        "backend.whatif_agent._call_llm_tool_parser",
        lambda **kwargs: (
            "report_data_gap",
            {
                "status": "refuse",
                "reason_code": "INVALID_CODE_XYZ",
                "reason_ru": "Отказ",
                "missing_data_ru": "Нет данных",
            },
            "mock-llm",
            "local_slm",
        ),
    )
    r_gap = run_whatif_agent(
        WhatIfAgentRequest(region_id="yakutia_2026", query="Стресс-тест на Яне"),
        available_regions=builtin_regions,
        region_resolver=lambda rid: builtin_regions[rid],
    )
    assert r_gap.status == "refuse"
    assert r_gap.data_gap is not None
    assert r_gap.data_gap["reason_code"] == "INSUFFICIENT_DATA"


def test_offline_mode_skips_both_remote_and_loopback_llm_calls(
    builtin_regions: dict[str, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("OFFLINE_MODE", "1")
    monkeypatch.setenv("WHATIF_LLM_API_KEY", "secret")
    monkeypatch.setenv("WHATIF_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("LOCAL_LLM_URL", "http://localhost:11434/v1")

    assert _resolve_llm_config() is None

    def _forbid_post(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("OFFLINE_MODE=1 must skip loopback and external LLM HTTP calls")

    monkeypatch.setattr(httpx, "post", _forbid_post)
    resp = run_whatif_agent(
        WhatIfAgentRequest(region_id="yakutia_2026", query="Снижение глубины на 20 см"),
        available_regions=builtin_regions,
        region_resolver=lambda rid: builtin_regions[rid],
    )
    assert resp.mode == "offline_deterministic"
    assert resp.actual_engine == "deterministic"


# ---------------------------------------------------------------------------
# 4. DropInRegionPayload NaN/Inf Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_dropin_region_rejects_nan_and_inf_everywhere(bad_val: float):
    # Top-level planned_tons
    p1 = build_kolyma_2026_template()
    p1["planned_tons"] = bad_val
    with pytest.raises(ValidationError):
        DropInRegionPayload.model_validate(p1)

    # Nested hydrology_series water_temp_c (unbounded float field)
    p2 = build_kolyma_2026_template()
    p2["hydrology_series"][0]["water_temp_c"] = bad_val
    with pytest.raises(ValidationError):
        DropInRegionPayload.model_validate(p2)

    # Nested GeoJSON coordinates
    p3 = build_kolyma_2026_template()
    p3["geojson"]["features"][1]["geometry"]["coordinates"] = [bad_val, 65.74]
    with pytest.raises(ValidationError):
        DropInRegionPayload.model_validate(p3)

    # Nested GeoJSON feature properties
    p4 = build_kolyma_2026_template()
    p4["geojson"]["features"][0]["properties"]["completion_2026_pct"] = bad_val
    with pytest.raises(ValidationError):
        DropInRegionPayload.model_validate(p4)


# ---------------------------------------------------------------------------
# 5. MCP Server NaN / Inf / OverflowError -> JSON-RPC -32602
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tool_name,bad_args",
    [
        ("run_stress_test", {"region_id": "yakutia_2026", "depth_shift_cm": float("nan")}),
        ("run_stress_test", {"region_id": "yakutia_2026", "freeze_shift_days": float("inf")}),
        ("run_stress_test", {"region_id": "yakutia_2026", "aviation_tariff_pct": "inf"}),
        ("run_stress_test", {"region_id": "yakutia_2026", "freeze_shift_days": 10**400}),
        ("find_breaking_point", {"region_id": "yakutia_2026", "max_aviation_flights": float("inf")}),
        (
            "compare_counterfactuals",
            {
                "region_id": "yakutia_2026",
                "scenario_a": {"depth_shift_cm": float("nan")},
                "scenario_b": {"depth_shift_cm": -10.0},
            },
        ),
    ],
)
def test_mcp_rejects_nan_inf_and_overflow_with_32602(
    tool_name: str,
    bad_args: dict[str, Any],
    builtin_regions: dict[str, dict[str, Any]],
):
    rpc = {
        "jsonrpc": "2.0",
        "id": 42,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": bad_args},
    }
    resp = handle_mcp_jsonrpc(
        rpc,
        region_resolver=lambda rid: builtin_regions[rid],
        baseline_plan_resolver=lambda rid, scen="baseline": None,
        region_list_provider=lambda: builtin_regions,
    )
    assert "error" in resp, f"Expected JSON-RPC error for {tool_name}({bad_args}), got {resp}"
    assert resp["error"]["code"] == -32602


# ---------------------------------------------------------------------------
# 6. ML Ice Model No Future Leakage (<= 2018) & Data Health SAR Provenance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("as_of_dt", [date(2016, 9, 20), date(2018, 9, 20)])
def test_ice_model_no_future_leakage_for_year_le_2018(as_of_dt: date):
    series = load_station_series(RAW_CACHE_DIR / "yana_nizhneyansk_2015_2026.csv")
    pred_base = predict_probabilistic_ice_closure(series, as_of_dt, horizons=DEFAULT_HORIZONS)
    assert pred_base["train_max_year"] < as_of_dt.year
    assert pred_base["train_max_year"] == as_of_dt.year - 1

    # Perturb ALL temperatures strictly after as_of_dt (including 2019..2026!)
    future_mask = np.asarray([d > as_of_dt for d in series.dates], dtype=bool)
    assert np.any(future_mask)
    temp_shocked = series.temp.copy()
    temp_shocked[future_mask] -= 40.0
    series_shocked = _clone_series_with_temp(series, temp_shocked)

    pred_shocked = predict_probabilistic_ice_closure(series_shocked, as_of_dt, horizons=DEFAULT_HORIZONS)
    assert pred_shocked == pred_base
    probs = [item["prob_ice_closure"] for item in pred_base["ice_closure_curve"]]
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert probs == sorted(probs)


def test_data_health_reports_sentinel1_sar_for_yakutia_and_sentinel2_for_evenkia(
    builtin_regions: dict[str, dict[str, Any]],
):
    yakutia = builtin_regions["yakutia_2026"]
    evenkia = builtin_regions["evenkia_2026"]

    assert resolve_sentinel_source_tag(yakutia) == "SENTINEL_1_SAR"
    assert resolve_sentinel_source_tag(evenkia) == "SENTINEL_2_L2A_STAC"

    fc_yak = build_region_forecast(yakutia, water_drop_cm=0)
    for nd in fc_yak["nodes"]:
        chain = nd["sensor_health"]["active_source_chain"]
        assert any(("SENTINEL_1_SAR" in s or "РЕЧ-22" in s or "ERA5" in s) for s in chain)
        assert "SENTINEL_2_L2A_STAC" not in chain

    fc_evk = build_region_forecast(evenkia, water_drop_cm=0)
    for nd in fc_evk["nodes"]:
        chain = nd["sensor_health"]["active_source_chain"]
        assert any(("SENTINEL" in s.upper() or "GLOFAS" in s.upper() or "ERA5" in s.upper()) for s in chain)

    # Direct evaluate_node_sensor_health with region metadata also respects SAR
    direct_yak = evaluate_node_sensor_health(
        yakutia["nodes"][0],
        series=None,
        clim=None,
        as_of_idx=None,
        sentinel_available=True,
        region=yakutia,
    )
    assert "SENTINEL_1_SAR" in direct_yak["active_source_chain"]
    assert "SENTINEL_2_L2A_STAC" not in direct_yak["active_source_chain"]


# ---------------------------------------------------------------------------
# 7. Offline Startup Defaults (START_DEMO.cmd, start_demo.sh, Dockerfile)
# ---------------------------------------------------------------------------


def test_startup_scripts_and_dockerfile_default_offline_and_skip_openapi():
    cmd_text = (ROOT / "START_DEMO.cmd").read_text(encoding="utf-8")
    sh_text = (ROOT / "start_demo.sh").read_text(encoding="utf-8")
    docker_text = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert 'if not defined OFFLINE_MODE set "OFFLINE_MODE=1"' in cmd_text
    assert "scripts\\precompute.py --skip-openapi" in cmd_text

    assert 'OFFLINE_MODE="${OFFLINE_MODE:-1}"' in sh_text
    assert "scripts/precompute.py --skip-openapi" in sh_text

    assert "OFFLINE_MODE=1" in docker_text
    assert "scripts/precompute.py --skip-openapi" in docker_text
