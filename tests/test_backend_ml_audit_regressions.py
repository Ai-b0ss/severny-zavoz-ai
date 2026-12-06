"""Regression tests for backend, Ops DB, ML v3, and LP solver hardening."""

from __future__ import annotations

import copy
import json
import math
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import main as backend_main
from backend.dropin_region import DropInHistorical, build_geojson_for_region
from backend.ops import alerts as ops_alerts
from backend.ops import bootstrap as ops_bootstrap
from backend.ops import common as ops_common
from backend.ops import db as ops_db_mod
from backend.ops import hitl as ops_hitl
from backend.ops import jobs as ops_jobs
from backend.ops import materialized as ops_materialized
from backend.ops import planning as ops_planning
from backend.ops import views as ops_views
from backend.stress_test import StressTestRequest, _apply_perturbations, _region_fingerprint
from backend.whatif_agent import execute_explain_decision_tool, execute_find_breaking_point_tool
from ml.features import StationSeries
from ml.forecast_model import build_region_forecast
from ml.ice_model import _extract_thermal_state, aggregate_region_ice_closure
from solver.lp_engine import _extract_lp_duals, optimize
from solver.models import RerouteRequest, to_dict
from solver.optimizer import solve_reroute
from solver.rolling import cached_region_forecast, clear_rolling_cache

ROOT = Path(__file__).resolve().parent.parent
REGIONS = {
    r["region_id"]: r
    for r in json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))["regions"]
}


def _minimal_region_payload(region_id: str = "sim_audit_2026") -> dict[str, Any]:
    return {
        "region_id": region_id,
        "name": "Тестовый арктический бассейн",
        "short_name": "Тест-Бассейн",
        "rivers": ["Тестовая"],
        "planned_tons": 1000.0,
        "fleet": [
            {
                "type": "RIVER_STANDARD",
                "name": "Сухогруз речной",
                "capacity_tons": 500.0,
                "draft_loaded_cm": 240,
                "draft_empty_cm": 100,
                "tariff_rub_per_ton": 5000.0,
            },
            {
                "type": "LIGHTERAGE_BARGE",
                "name": "Баржа мелкосидящая",
                "capacity_tons": 200.0,
                "draft_loaded_cm": 150,
                "draft_empty_cm": 80,
                "tariff_rub_per_ton": 8500.0,
                "max_seasonal_capacity_tons": 1000.0,
            },
            {
                "type": "WINTER_ROAD",
                "name": "Автозимник",
                "capacity_tons": 25.0,
                "draft_loaded_cm": 0,
                "draft_empty_cm": 0,
                "tariff_rub_per_ton": 18000.0,
            },
            {
                "type": "AVIATION_AN26",
                "name": "Ан-26",
                "capacity_tons": 5.0,
                "draft_loaded_cm": 0,
                "draft_empty_cm": 0,
                "tariff_rub_per_ton": 120000.0,
            },
        ],
        "nodes": [
            {
                "id": "sim_node_1",
                "name": "п. Тестовый",
                "river": "Тестовая",
                "lat": 68.5,
                "lon": 161.2,
                "limiting_shoal": "Перекат Тестовый",
                "normal_depth_cm": 290,
                "fact_min_depth_cm": 195,
                "demand_cat1_tons": 500.0,
                "demand_cat2_tons": 500.0,
                # river_transit_days and lighterage_transit_days intentionally omitted
            }
        ],
    }


# ---------------------------------------------------------------------------
# 1. Ops DB resilience without psycopg / OPS_DATABASE_URL & pool cleanup
# ---------------------------------------------------------------------------


def test_ops_db_unavailable_without_psycopg_or_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPS_DATABASE_URL", raising=False)
    monkeypatch.setattr(ops_db_mod, "_POOL", None)
    monkeypatch.setattr(ops_db_mod, "_POOL_URL", None)

    with pytest.raises(ops_db_mod.StorageUnavailable):
        ops_db_mod.get_pool()

    monkeypatch.setenv("OPS_DATABASE_URL", "postgresql://ops@127.0.0.1:5432/unused")
    monkeypatch.setattr(ops_db_mod, "psycopg", None)
    monkeypatch.setattr(ops_db_mod, "ConnectionPool", None)
    with pytest.raises(ops_db_mod.StorageUnavailable, match="psycopg"):
        ops_db_mod.get_pool()


def test_ops_db_pool_closed_and_not_cached_when_migration_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    closed_pools: list[Any] = []

    class _FakePool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.opened = False

        def open(self, wait: bool = True, timeout: float = 5) -> None:
            self.opened = True

        def close(self) -> None:
            closed_pools.append(self)

    monkeypatch.setenv("OPS_DATABASE_URL", "postgresql://ops@127.0.0.1:5432/test")
    monkeypatch.setattr(ops_db_mod, "psycopg", object())
    monkeypatch.setattr(ops_db_mod, "ConnectionPool", _FakePool)
    monkeypatch.setattr(ops_db_mod, "_POOL", None)
    monkeypatch.setattr(ops_db_mod, "_POOL_URL", None)
    monkeypatch.setattr(ops_db_mod, "_migrate", lambda _pool: (_ for _ in ()).throw(RuntimeError("migration boom")))

    with pytest.raises(RuntimeError, match="migration boom"):
        ops_db_mod.get_pool()

    assert len(closed_pools) == 1
    assert ops_db_mod._POOL is None
    assert ops_db_mod._POOL_URL is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("8", 8),
        ("not-an-int", 8),
        ("0", 1),
        ("-3", 1),
        ("500", 64),
    ],
)
def test_ops_db_pool_max_size_sanitized(monkeypatch: pytest.MonkeyPatch, raw: str, expected: int) -> None:
    monkeypatch.setenv("OPS_DB_POOL_MAX", raw)
    assert ops_db_mod._pool_max_size() == expected


def test_legacy_endpoints_work_and_ops_return_503_without_db(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPS_DATABASE_URL", raising=False)
    monkeypatch.setattr(ops_db_mod, "_POOL", None)
    monkeypatch.setattr(ops_db_mod, "_POOL_URL", None)

    with TestClient(backend_main.app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/regions").status_code == 200
        assert client.get("/api/regions/yakutia_2026/forecast").status_code == 200
        assert client.post("/api/stress-test", json={"region_id": "yakutia_2026", "depth_shift_cm": -10}).status_code == 200

        for path in ("/api/ops/snapshot", "/api/alerts", "/api/jobs", "/api/recommendations", "/api/ops/audit"):
            resp = client.get(path)
            assert resp.status_code == 503, f"{path} returned {resp.status_code}"
            assert resp.json().get("error_code") == "storage_unavailable"


# ---------------------------------------------------------------------------
# 2. Ops cursor validation, whitespace idempotency keys, views & metrics NaN
# ---------------------------------------------------------------------------


def test_decode_cursor_fields_rejects_malformed_payloads_with_422() -> None:
    assert ops_common.decode_cursor_fields(None, ("t", "id"), datetime_keys=("t",)) is None

    valid_cur = ops_common.encode_cursor({"d": "2026-08-14", "t": "2026-08-14T12:00:00Z", "id": "rec-1"})
    parsed = ops_common.decode_cursor_fields(valid_cur, ("d", "t", "id"), date_keys=("d",), datetime_keys=("t",))
    assert parsed == {"d": "2026-08-14", "t": "2026-08-14T12:00:00Z", "id": "rec-1"}

    bad_payloads = [
        ops_common.encode_cursor({"id": "only-id"}),
        ops_common.encode_cursor({"t": 12345, "id": "a"}),
        ops_common.encode_cursor({"t": "   ", "id": "a"}),
        ops_common.encode_cursor({"t": "not-a-timestamp", "id": "a"}),
    ]
    for cur in bad_payloads:
        with pytest.raises(ops_common.OpsError) as exc_info:
            ops_common.decode_cursor_fields(cur, ("t", "id"), datetime_keys=("t",))
        assert exc_info.value.status_code == 422
        assert exc_info.value.error_code == "invalid_cursor"

    bad_date_cur = ops_common.encode_cursor({"d": "2026-02-30", "t": "2026-08-14T00:00:00Z", "id": "r1"})
    with pytest.raises(ops_common.OpsError) as exc_info:
        ops_common.decode_cursor_fields(bad_date_cur, ("d", "t", "id"), date_keys=("d",), datetime_keys=("t",))
    assert exc_info.value.status_code == 422
    assert exc_info.value.error_code == "invalid_cursor"


def test_ops_list_functions_reject_bad_cursors_before_db() -> None:
    bad_cur = ops_common.encode_cursor({"unexpected": "keys"})
    bad_alert_date = ops_common.encode_cursor({"o": "2026-02-30", "id": "al-1"})

    with pytest.raises(ops_common.OpsError) as e_al1:
        ops_alerts.list_alerts(
            as_of_date="2026-08-14",
            region_id=None,
            region=None,
            river=None,
            severity=None,
            status=None,
            alert_type=None,
            active_only=False,
            cursor=bad_cur,
            limit=10,
        )
    assert e_al1.value.status_code == 422 and e_al1.value.error_code == "invalid_cursor"

    with pytest.raises(ops_common.OpsError) as e_al2:
        ops_alerts.list_alerts(
            as_of_date="2026-08-14",
            region_id=None,
            region=None,
            river=None,
            severity=None,
            status=None,
            alert_type=None,
            active_only=False,
            cursor=bad_alert_date,
            limit=10,
        )
    assert e_al2.value.status_code == 422 and e_al2.value.error_code == "invalid_cursor"

    with pytest.raises(ops_common.OpsError) as e_job:
        ops_jobs.list_jobs(kind=None, status=None, region_id=None, cursor=bad_cur, limit=10)
    assert e_job.value.status_code == 422 and e_job.value.error_code == "invalid_cursor"

    with pytest.raises(ops_common.OpsError) as e_rec:
        ops_planning.list_recommendations(
            region=None,
            as_of_date="2026-08-14",
            river=None,
            node_id=None,
            status=None,
            plan_id=None,
            cursor=bad_cur,
            limit=10,
        )
    assert e_rec.value.status_code == 422 and e_rec.value.error_code == "invalid_cursor"


def test_whitespace_idempotency_keys_rejected_with_422(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ops_common.OpsError) as e_key:
        ops_common.require_non_empty_key("   \t ")
    assert e_key.value.status_code == 422
    assert e_key.value.error_code == "invalid_idempotency_key"

    monkeypatch.setattr(ops_jobs, "inference_capability", lambda: {"available": True})
    monkeypatch.setattr(ops_jobs, "_REGION_RESOLVER", lambda _rid: REGIONS["yakutia_2026"])
    with pytest.raises(ops_common.OpsError) as e_sub:
        ops_jobs.submit_job(
            "forecast_inference",
            region_id="yakutia_2026",
            as_of_date="2026-08-14",
            parameters={},
            idempotency_key="   ",
        )
    assert e_sub.value.status_code == 422
    assert e_sub.value.error_code == "invalid_idempotency_key"

    with pytest.raises(ops_common.OpsError) as e_hitl:
        ops_hitl._commit(
            None,
            "yakutia_2026",
            "q-1",
            "a" * 64,
            "   ",
            None,
            None,
            None,
            False,
        )
    assert e_hitl.value.status_code == 422
    assert e_hitl.value.error_code == "invalid_idempotency_key"


def test_decide_recommendation_reject_race_checks_payload_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    rec_row = {
        "recommendation_id": "rec-race-1",
        "plan_id": "pl-1",
        "baseline_plan_id": None,
        "region_id": "yakutia_2026",
        "as_of_date": date(2026, 8, 14),
        "river": "Яна",
        "node_id": "yana_bar",
        "cargo_category": 1,
        "status": "proposed",
        "version": 1,
        "action_summary": {},
        "description_ru": "Тест",
        "alert_ids": [],
        "created_at": ops_common.now_utc(),
    }
    tx_idx = {"n": 0}

    class _FakeRes:
        def __init__(self, row: Any) -> None:
            self._row = row

        def fetchone(self) -> Any:
            return self._row

    class _FakeConn:
        def execute(self, sql: str, params: Any = None) -> _FakeRes:
            if "FROM decisions" in sql:
                # 1st tx sees no decision; 2nd tx sees concurrent decision with DIFFERENT payload_hash
                if tx_idx["n"] == 1:
                    return _FakeRes(None)
                return _FakeRes({"decision_id": "dc-other", "payload_hash": "different-hash"})
            if "FROM recommendations" in sql:
                return _FakeRes(rec_row)
            return _FakeRes(None)

    @contextmanager
    def _fake_tx():
        tx_idx["n"] += 1
        yield _FakeConn()

    monkeypatch.setattr(ops_planning, "transaction", _fake_tx)
    body = SimpleNamespace(
        decision="reject",
        reason="Отклонить по погоде",
        actor="dispatcher",
        idempotency_key="idem-race-1",
        expected_version=1,
    )
    with pytest.raises(ops_common.OpsError) as exc_info:
        ops_planning.decide_recommendation("rec-race-1", body, lambda rid: REGIONS[rid])
    assert exc_info.value.status_code == 409
    assert exc_info.value.error_code == "idempotency_conflict"


def test_ops_jobs_metrics_rejects_nan_inf_and_bool() -> None:
    report = {
        "layers": {
            "daily": {
                "cv_2012_2025": {"pinball_mean": float("nan")},
                "test_2026_glofas": {"pinball_mean": True},
            }
        }
    }
    km = ops_jobs._key_metrics(report)
    assert km["daily_cv_2012_2025_pinball"] is None
    assert km["daily_test_2026_glofas_pinball"] is None

    ok, checks = ops_jobs.compare_metrics(
        {"a": 0.1, "b": 0.2},
        {"a": float("nan"), "b": float("inf")},
    )
    assert ok is False
    # Must serialize strictly with allow_nan=False
    serialized = json.dumps(checks, allow_nan=False)
    assert "null" in serialized


def test_ops_views_snapshot_zero_has_season_demand_and_timeline_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. build_timeline rejects river without region_id with 422 invalid_scope
    with pytest.raises(ops_common.OpsError) as e_tl:
        ops_views.build_timeline(
            list(REGIONS.values()),
            date_from="2026-08-01",
            date_to="2026-08-05",
            region_id=None,
            river="Яна",
            scrubber=None,
        )
    assert e_tl.value.status_code == 422
    assert e_tl.value.error_code == "invalid_scope"

    # 2. build_snapshot does not raise ZeroDivisionError when has_season part has 0 demand
    part_zero_season = {
        "region": REGIONS["evenkia_2026"],
        "nodes": [],
        "entry": None,
        "mstatus": "ok",
        "state": {},
        "sq_state": None,
        "season_cov": "available",
        "season_reason": None,
        "sc_row": None,
        "fc_cov": "no_data",
        "fc_reason": "нет прогноза",
        "demand": {("n0", 1): 0.0},
        "delivered": {("n0", 1): 0.0},
        "delivered_mode": {},
        "in_transit": {},
        "remaining": {("n0", 1): 0.0},
        "probs": {},
        "at_risk_nodes": [],
        "seg_states": [],
        "_scrubber_rows": {},
    }
    part_no_season = {
        **part_zero_season,
        "region": REGIONS["yakutia_2026"],
        "season_cov": "no_data",
        "demand": {("n1", 1): 5000.0},
    }
    parts_iter = iter([part_zero_season, part_no_season])
    monkeypatch.setattr(ops_views, "_region_snapshot_parts", lambda *a, **kw: next(parts_iter))
    monkeypatch.setattr(ops_views, "_alert_rows_on", lambda *a, **kw: [])

    class _EmptyRes:
        def fetchone(self) -> dict[str, Any]:
            return {"n": 0}

        def fetchall(self) -> list[Any]:
            return []

    class _FakeConn:
        def execute(self, sql: str, params: Any = None) -> _EmptyRes:
            return _EmptyRes()

    @contextmanager
    def _fake_tx():
        yield _FakeConn()

    monkeypatch.setattr(ops_views, "transaction", _fake_tx)
    snap = ops_views.build_snapshot(
        [REGIONS["evenkia_2026"], REGIONS["yakutia_2026"]],
        "2026-08-14",
        region_id=None,
        river=None,
        node_id=None,
        scrubber=None,
    )
    assert snap["kpis"]["plan_completion_pct"] is None


# ---------------------------------------------------------------------------
# 3. Drop-in, Simulate-Region, Stress-Test, What-If & Scrubber cache fixes
# ---------------------------------------------------------------------------


def test_dropin_historical_rejects_impossible_calendar_dates_and_bad_chronology() -> None:
    with pytest.raises(ValueError, match="календарная дата"):
        DropInHistorical(freeze_up_date="2026-02-30")

    with pytest.raises(ValueError, match="календарная дата"):
        DropInHistorical(disruption_date="2026-04-31")

    with pytest.raises(ValueError, match="navigation_start_date"):
        DropInHistorical(navigation_start_date="2026-10-15", freeze_up_date="2026-10-01")

    with pytest.raises(ValueError, match="freeze_up_date"):
        DropInHistorical(freeze_up_date="2026-10-10", winter_road_open_date="2026-09-20")

    valid = DropInHistorical(
        navigation_start_date="2026-06-05",
        freeze_up_date="2026-10-08",
        winter_road_open_date="2026-12-20",
    )
    assert valid.freeze_up_date == "2026-10-08"


def test_dropin_geojson_clamps_single_node_coords_near_antimeridian() -> None:
    region = _minimal_region_payload("edge_geo_2026")
    region["nodes"][0]["lon"] = 179.8
    region["nodes"][0]["lat"] = 89.9
    geo = build_geojson_for_region(region)
    river_feat = next(f for f in geo["features"] if f["geometry"]["type"] == "LineString")
    for lon, lat in river_feat["geometry"]["coordinates"]:
        assert -180.0 <= lon <= 180.0
        assert -90.0 <= lat <= 90.0


def test_simulate_region_optional_transit_days_and_as_of_date() -> None:
    region = _minimal_region_payload("sim_no_transit_2026")
    with TestClient(backend_main.app) as client:
        resp = client.post(
            "/api/simulate-region",
            json={
                "region": region,
                "request": {"early_warning_days": 14, "as_of_date": "2026-08-20"},
                "with_counterfactuals": False,
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["region_id"] == "sim_no_transit_2026"
    assert body["forecast"]["as_of_date"] == "2026-08-20"
    assert body["plan"]["summary"]["groundings_count"] == 0


def test_stress_test_fingerprint_and_partial_freeze_forecast() -> None:
    reg = copy.deepcopy(REGIONS["evenkia_2026"])
    reg["_meta_date"] = date(2026, 8, 14)
    fp = _region_fingerprint(reg)
    assert isinstance(fp, str) and len(fp) == 24

    fc = build_region_forecast(REGIONS["evenkia_2026"], water_drop_cm=0)
    fc_partial = copy.deepcopy(fc)
    fc_partial["freeze_up_forecast"] = {"p50": "2026-10-12"}
    req = StressTestRequest(region_id="evenkia_2026", freeze_shift_days=-5)
    _, fc_out, _, _, _ = _apply_perturbations(REGIONS["evenkia_2026"], fc_partial, req)
    assert fc_out["freeze_up_forecast"]["p50"] == "2026-10-07"


def test_whatif_tools_handle_non_finite_direct_arguments() -> None:
    evenkia = REGIONS["evenkia_2026"]
    bp = execute_find_breaking_point_tool(
        evenkia,
        max_aviation_flights=float("nan"),  # type: ignore[arg-type]
        freeze_shift_days=float("inf"),  # type: ignore[arg-type]
        aviation_tariff_pct=float("-inf"),
    )
    assert bp["tool_args"]["max_aviation_flights"] == 40
    assert bp["tool_args"]["freeze_shift_days"] == 0
    assert bp["tool_args"]["aviation_tariff_pct"] == 0.0

    exp = execute_explain_decision_tool(
        evenkia,
        depth_shift_cm=float("nan"),
        freeze_shift_days=float("-inf"),  # type: ignore[arg-type]
        aviation_tariff_pct=float("inf"),
    )
    assert exp["tool_args"]["depth_shift_cm"] == 0.0
    assert exp["tool_args"]["freeze_shift_days"] == 0
    assert exp["tool_args"]["aviation_tariff_pct"] == 0.0


def test_scrubber_cache_key_includes_path_and_model_publish_clears_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p1 = tmp_path / "scr1.json"
    p2 = tmp_path / "scr2.json"
    p1.write_text(json.dumps({"regions": {"r1": {"dates": []}}}), encoding="utf-8")
    p2.write_text(json.dumps({"regions": {"r2": {"dates": []}}}), encoding="utf-8")

    monkeypatch.setattr(backend_main, "_SCRUBBER_CACHE_STATE", None)
    monkeypatch.setattr(backend_main, "SCRUBBER_PATH", p1)
    assert "r1" in (backend_main._load_scrubber_payload() or {})["regions"]

    monkeypatch.setattr(backend_main, "SCRUBBER_PATH", p2)
    assert "r2" in (backend_main._load_scrubber_payload() or {})["regions"]

    # Calling _ops_on_model_published must cleanly clear all caches without error
    backend_main._ops_on_model_published()


# ---------------------------------------------------------------------------
# 4. Solver & ML edge-case regressions
# ---------------------------------------------------------------------------


def test_lp_engine_duplicate_case_insensitive_node_caps_uses_minimum() -> None:
    yakutia = REGIONS["yakutia_2026"]
    fc = build_region_forecast(yakutia, water_drop_cm=0, as_of_date="2026-08-14")
    res = optimize(
        yakutia,
        fc,
        date(2026, 8, 14),
        node_caps={"yana_ust_kuyga": {"lighterage": 5000.0, "LIGHTERAGE": 100.0}},
    )
    lgt_tons = sum(
        sh.tons
        for sh in res.shipments
        if sh.node_id == "yana_ust_kuyga" and sh.mode == "LIGHTERAGE_BARGE"
    )
    assert lgt_tons <= 100.0 + 1e-6


def test_lp_engine_extract_duals_sanitizes_non_finite_values() -> None:
    fake_res = SimpleNamespace(
        ineqlin=SimpleNamespace(marginals=[float("nan"), float("-inf")], residual=[float("inf"), float("nan")]),
        eqlin=SimpleNamespace(marginals=[float("nan")]),
        upper=SimpleNamespace(marginals=[float("nan")]),
        x=[float("nan")],
    )
    duals = _extract_lp_duals(
        region={"nodes": [{"id": "n1", "name": "N1"}]},
        variables=[{"mode": "WINTER_ROAD", "category": 1, "upper": 100.0, "node": "n1"}],
        row_keys=[("n1", 1)],
        upper_rows=[("season", "LIGHTERAGE_BARGE"), ("daily", ("RIVER_STANDARD", date(2026, 8, 14)))],
        upper_row_idx={("season", "LIGHTERAGE_BARGE"): 0, ("daily", ("RIVER_STANDARD", date(2026, 8, 14))): 1},
        bounds=[100.0, 5.0],
        result=fake_res,
    )
    # Must serialize strictly without NaN/Inf
    json.dumps(duals, allow_nan=False)
    assert duals["lighterage_fleet_capacity"]["shadow_price_rub"] == 0.0
    assert duals["node_cat1_marginals"][0]["shadow_price_rub"] == 0.0


def test_rolling_forecast_cache_distinguishes_mutated_synthetic_regions() -> None:
    clear_rolling_cache()
    reg_a = _minimal_region_payload("synth_cache_test")
    reg_b = copy.deepcopy(reg_a)
    reg_b["nodes"][0]["fact_min_depth_cm"] = 120
    reg_b["nodes"][0]["normal_depth_cm"] = 210

    fc_a = cached_region_forecast(reg_a, "2026-08-14")
    fc_b = cached_region_forecast(reg_b, "2026-08-14")
    assert fc_a["nodes"][0]["normal_depth_cm"] != fc_b["nodes"][0]["normal_depth_cm"]

    # Deterministic solve_reroute across repeated calls using cached reactive forecast
    yak = REGIONS["yakutia_2026"]
    req = RerouteRequest(early_warning_days=14, scenario="baseline")
    p1 = to_dict(solve_reroute(yak, req, with_counterfactuals=True))
    p2 = to_dict(solve_reroute(yak, req, with_counterfactuals=True))
    assert p1 == p2


def test_ice_model_nan_thermal_state_and_delta_vs_climatology_consistency() -> None:
    n = 20
    dates = [date(2026, 9, 1) + timedelta(days=i) for i in range(n)]
    temp = np.full(n, -1.0, dtype=np.float64)
    temp[-3:] = np.nan
    fdd = np.full(n, 25.0, dtype=np.float64)
    fdd[-1] = np.nan
    series = StationSeries(
        station_id="test_st",
        csv_path=Path("test.csv"),
        sha256="0" * 64,
        dates=dates,
        years=np.full(n, 2026, dtype=np.int32),
        months=np.full(n, 9, dtype=np.int32),
        doys=np.arange(244, 244 + n, dtype=np.int32),
        q=np.full(n, 100.0, dtype=np.float64),
        log_q=np.log1p(np.full(n, 100.0, dtype=np.float64)),
        temp=temp,
        precip=np.zeros(n, dtype=np.float64),
        wind_ms=np.zeros(n, dtype=np.float64),
        pdd=np.zeros(n, dtype=np.float64),
        fdd=fdd,
        wind_unit_source="ms",
    )
    state = _extract_thermal_state(series, n - 1)
    assert all(math.isfinite(v) for v in state.values())
    assert state["fdd_raw_c_days"] == 0.0

    # Synthetic decreasing probabilities across horizons force monotonicity clamp
    sp = [
        {
            "station_id": "s1",
            "as_of_date": "2026-09-20",
            "already_frozen": False,
            "expected_freeze_up_date": "2026-10-08",
            "horizons_days": [14, 21, 30],
            "ice_closure_prob": {"14d": 0.60, "21d": 0.55, "30d": 0.80},
            "ice_closure_curve": [
                {"horizon_days": 14, "target_date": "2026-10-04", "prob_ice_closure": 0.60, "climatology_prob": 0.40},
                {"horizon_days": 21, "target_date": "2026-10-11", "prob_ice_closure": 0.55, "climatology_prob": 0.50},
                {"horizon_days": 30, "target_date": "2026-10-20", "prob_ice_closure": 0.80, "climatology_prob": 0.70},
            ],
            "thermal_drivers": {"fdd_cum_h": 0.2, "temp_min_7d_c": -2.0, "temp_mean_14d_c": -1.5},
        }
    ]
    agg = aggregate_region_ice_closure(sp)
    assert agg is not None
    for item in agg["ice_closure_curve"]:
        expected_delta = round(item["prob_ice_closure"] - item["climatology_prob"], 4)
        assert item["delta_vs_climatology"] == expected_delta
    assert agg["ice_closure_curve"][1]["prob_ice_closure"] == 0.60
    assert agg["ice_closure_curve"][1]["delta_vs_climatology"] == 0.10


# ---------------------------------------------------------------------------
# 5. Wave 2 hardening: health ops_storage_ready, region stress-test alias,
#    OpenAPI canonicalization, Windows precompute worker cap & bootstrap/cache
# ---------------------------------------------------------------------------


def test_health_reports_ops_storage_ready_and_survives_probe_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPS_DATABASE_URL", raising=False)
    monkeypatch.setattr(ops_db_mod, "_POOL", None)
    monkeypatch.setattr(ops_db_mod, "_POOL_URL", None)

    with TestClient(backend_main.app) as client:
        r_off = client.get("/api/health")
        assert r_off.status_code == 200
        assert r_off.json()["ops_storage_ready"] is False

        monkeypatch.setattr(backend_main, "_ops_db_available", lambda: True)
        r_on = client.get("/api/health")
        assert r_on.status_code == 200
        assert r_on.json()["ops_storage_ready"] is True

    # Direct db.is_available() must never raise even on unexpected driver errors
    monkeypatch.setattr(
        ops_db_mod,
        "transaction",
        lambda: (_ for _ in ()).throw(RuntimeError("unexpected probe failure")),
    )
    assert ops_db_mod.is_available() is False


def test_region_stress_test_alias_parity_and_validation() -> None:
    with TestClient(backend_main.app) as client:
        params = {"depth_shift_cm": -20, "freeze_shift_days": -4, "wind_speed_ms": 15.0}
        r_direct = client.post("/api/stress-test", json={"region_id": "yakutia_2026", **params})
        r_alias = client.post("/api/regions/yakutia_2026/stress-test", json=params)
        r_alias_same_id = client.post(
            "/api/regions/yakutia_2026/stress-test",
            json={"region_id": "yakutia_2026", **params},
        )
        assert r_direct.status_code == 200
        assert r_alias.status_code == 200
        assert r_alias_same_id.status_code == 200

        body_direct = r_direct.json()
        body_alias = r_alias.json()
        body_same = r_alias_same_id.json()
        for key in (
            "region_id",
            "total_cost_mln_rub",
            "baseline_cost_mln_rub",
            "river_tons",
            "aviation_flights",
            "groundings_count",
            "max_wind_setdown_cm",
            "status_badge",
        ):
            assert body_alias[key] == body_direct[key]
            assert body_same[key] == body_direct[key]

        # Empty body and empty JSON object both fall back to baseline defaults
        r_no_body = client.post("/api/regions/evenkia_2026/stress-test")
        r_empty_json = client.post("/api/regions/evenkia_2026/stress-test", json={})
        assert r_no_body.status_code == 200
        assert r_empty_json.status_code == 200
        assert r_no_body.json()["total_cost_mln_rub"] == r_empty_json.json()["total_cost_mln_rub"]

        # Mismatched region_id -> 422; unknown region -> 404
        r_mismatch = client.post(
            "/api/regions/yakutia_2026/stress-test",
            json={"region_id": "evenkia_2026"},
        )
        assert r_mismatch.status_code == 422

        r_unknown = client.post("/api/regions/unknown_basin_999/stress-test", json={})
        assert r_unknown.status_code == 404


def test_canonicalize_openapi_spec_strips_only_minor_version_noise() -> None:
    sample = {
        "paths": {},
        "components": {
            "schemas": {
                "FreeMap": {"type": "object", "additionalProperties": True, "title": "FreeMap"},
                "StrictMap": {"type": "object", "additionalProperties": False},
                "TypedMap": {"type": "object", "additionalProperties": {"type": "number"}},
                "TypedObj": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "additionalProperties": True,
                },
                "ValidationError": {
                    "type": "object",
                    "properties": {
                        "loc": {"type": "array"},
                        "msg": {"type": "string"},
                        "type": {"type": "string"},
                        "ctx": {"type": "object", "additionalProperties": True},
                        "input": {},
                    },
                },
            }
        },
    }
    original = copy.deepcopy(sample)
    norm = backend_main.canonicalize_openapi_spec(sample)
    assert sample == original  # non-mutating

    schemas = norm["components"]["schemas"]
    assert "additionalProperties" not in schemas["FreeMap"]
    assert schemas["StrictMap"]["additionalProperties"] is False
    assert schemas["TypedMap"]["additionalProperties"] == {"type": "number"}
    assert schemas["TypedObj"]["additionalProperties"] is True
    assert set(schemas["ValidationError"]["properties"].keys()) == {"loc", "msg", "type"}


def test_precompute_worker_cap_and_memory_error_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.precompute as precompute_mod

    monkeypatch.delenv("PRECOMPUTE_WORKERS", raising=False)
    monkeypatch.setattr(precompute_mod.os, "name", "nt")
    monkeypatch.setattr(precompute_mod.os, "cpu_count", lambda: 16)
    assert precompute_mod._select_warm_workers(12) <= 4
    assert precompute_mod._select_warm_workers(2) == 2

    monkeypatch.setenv("PRECOMPUTE_WORKERS", "2")
    assert precompute_mod._select_warm_workers(12) == 2
    monkeypatch.setenv("PRECOMPUTE_WORKERS", "invalid")
    assert precompute_mod._select_warm_workers(12) == 4
    monkeypatch.delenv("PRECOMPUTE_WORKERS", raising=False)

    # Verify graceful sequential fallback if ProcessPoolExecutor raises MemoryError
    class _ExplodingPool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_ExplodingPool":
            raise MemoryError("spawn OOM")

        def __exit__(self, *args: Any) -> bool:
            return False

    calls: list[list[str]] = []

    def _fake_worker(args: tuple[dict[str, Any], list[str]]) -> list[tuple[str, dict[str, Any]]]:
        _, dates_iso = args
        calls.append(list(dates_iso))
        return [(iso, {"as_of_date": iso, "nodes": []}) for iso in dates_iso]

    reg = copy.deepcopy(_minimal_region_payload("precompute_fallback_2026"))
    reg["historical_2026"] = {"navigation_start_date": "2026-08-10", "freeze_up_date": "2026-08-12"}
    clear_rolling_cache()
    monkeypatch.setattr(precompute_mod, "ProcessPoolExecutor", _ExplodingPool)
    monkeypatch.setattr(precompute_mod, "_forecast_chunk_worker", _fake_worker)

    precompute_mod._warm_all_forecasts_parallel(
        {"precompute_fallback_2026": reg},
        start_date=date(2026, 8, 10),
        end_date=date(2026, 8, 12),
    )
    assert sorted(d for chunk in calls for d in chunk) == ["2026-08-10", "2026-08-11", "2026-08-12"]
    clear_rolling_cache()


def test_ops_bootstrap_try_startup_survives_migration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ops_bootstrap,
        "ensure_ready",
        lambda: (_ for _ in ()).throw(RuntimeError("db permission denied")),
    )
    # Must log and return cleanly rather than aborting app lifespan startup
    ops_bootstrap.try_startup()


def test_ops_materialized_cache_key_includes_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p1 = tmp_path / "mat1.json"
    p2 = tmp_path / "mat2.json"
    p1.write_text(json.dumps({"regions": {"r1": {}}}), encoding="utf-8")
    p2.write_text(json.dumps({"regions": {"r2": {}}}), encoding="utf-8")

    monkeypatch.setattr(ops_materialized, "_CACHE", None)
    monkeypatch.setattr(ops_materialized, "MATERIALIZED_PATH", p1)
    assert "r1" in (ops_materialized.load_materialized() or {})["regions"]

    monkeypatch.setattr(ops_materialized, "MATERIALIZED_PATH", p2)
    assert "r2" in (ops_materialized.load_materialized() or {})["regions"]
