from __future__ import annotations

import copy
import json
import math
import time
from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from solver.forecast_stub import build_stub_forecast
from solver.lp_engine import F_MIN, _passage, required_depth_cm
from solver.models import RerouteAction, RerouteRequest, to_dict
from solver.optimizer import solve_reroute


ROOT = Path(__file__).resolve().parent.parent
REGIONS = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))["regions"]


def _region() -> dict:
    return copy.deepcopy(REGIONS[1])


def _flat_forecast(region: dict, depth: float) -> dict:
    forecast = build_stub_forecast(region)
    for node in forecast["nodes"]:
        for segment in node["route"]:
            for row in segment["days"]:
                row["depth_p05_cm"] = depth
                row["p_below_std_draft"] = 0.0
            for row in segment["decades"]:
                row["min_depth_p05_cm"] = depth
                row["p_below_std_draft"] = 0.0
            for row in segment["season_curve"]:
                row["depth_p05_cm"] = depth
    return forecast


def test_partial_load_formula_and_floor() -> None:
    region = _region()
    vessel = next(item for item in region["fleet"] if item["type"] == "RIVER_STANDARD")
    ukc = region["navigation_constraints"]["under_keel_clearance_cm"]
    assert required_depth_cm(vessel, 0.5, ukc) == 172.5
    forecast = _flat_forecast(region, 173)
    issued = date.fromisoformat(forecast["as_of_date"])
    fraction, checks, _ = _passage(forecast["nodes"][0]["route"], vessel, issued, issued, ukc, True)
    assert F_MIN < fraction < 1
    assert all(check["depth_p05_cm"] >= check["required_cm"] for check in checks)
    plan = solve_reroute(region, RerouteRequest(), forecast, with_counterfactuals=False)
    assert any(action.measure_type == "PARTIAL_LOAD" for action in plan.actions)


def test_gate_uses_passage_date_and_every_segment() -> None:
    region = _region()
    forecast = _flat_forecast(region, 230)
    issued = date.fromisoformat(forecast["as_of_date"])
    vessel = next(item for item in region["fleet"] if item["type"] == "RIVER_STANDARD")
    route = forecast["nodes"][0]["route"]
    departure = issued + timedelta(days=1)
    second = route[1]
    passage_date = departure + timedelta(days=second["transit_offset_days"])
    next(row for row in second["days"] if row["date"] == passage_date.isoformat())["depth_p05_cm"] = 120
    fraction, checks, _ = _passage(route, vessel, departure, issued, 15, True)
    assert fraction == 0
    assert len(checks) == 0
    # На дате отправления глубина всех участков ещё достаточна.
    assert all(next(row for row in segment["days"] if row["date"] == departure.isoformat())["depth_p05_cm"] == 230
               for segment in route)


def test_freeze_fleet_road_and_aviation_limits() -> None:
    region = _region()
    forecast = _flat_forecast(region, 180)
    req = RerouteRequest()
    plan = solve_reroute(region, req, forecast, with_counterfactuals=False)
    fleet = {item["type"]: item for item in region["fleet"]}
    freeze = date.fromisoformat(forecast["freeze_up_forecast"]["p10"])
    winter_open = date.fromisoformat(region["historical_2026"]["winter_road_open_date"])
    decision = date.fromisoformat(forecast["as_of_date"])
    assert plan.summary.lighterage_tons <= fleet["LIGHTERAGE_BARGE"]["max_seasonal_capacity_tons"] + 1e-5
    assert plan.summary.winter_road_tons <= fleet["WINTER_ROAD"]["max_seasonal_capacity_tons"] + 1e-5
    assert plan.summary.aviation_flights_count <= fleet["AVIATION_AN26"]["max_daily_flights"] * region["historical_2026"]["dead_gap_days"]
    for action in plan.actions:
        if action.measure_type in {"PARTIAL_LOAD", "ACCELERATE_RIVER", "LIGHTERAGE"}:
            assert date.fromisoformat(action.arrival_date) <= freeze
            assert len(action.passage_checks) == len(next(node for node in region["nodes"] if node["id"] == action.node_id)["route"])
        if action.measure_type == "WINTER_ROAD":
            assert date.fromisoformat(action.departure_date) >= winter_open


def test_determinism_monotonicity_and_speed() -> None:
    for region in REGIONS:
        base_forecast = build_stub_forecast(region)
        dropped_forecast = build_stub_forecast(region, 30)
        start = time.perf_counter()
        base = solve_reroute(region, RerouteRequest(), base_forecast, with_counterfactuals=False)
        assert time.perf_counter() - start < 2.0
        repeat = solve_reroute(region, RerouteRequest(), base_forecast, with_counterfactuals=False)
        dropped = solve_reroute(region, RerouteRequest(water_drop_cm=30), dropped_forecast, with_counterfactuals=False)
        assert to_dict(base) == to_dict(repeat)
        assert dropped.summary.total_cost_mln_rub + 1e-4 >= base.summary.total_cost_mln_rub


def test_validator_and_region_independence() -> None:
    region = _region()
    region["region_id"] = "synthetic_region"
    plan = solve_reroute(region, RerouteRequest(), build_stub_forecast(region), with_counterfactuals=False)
    assert plan.region_id == "synthetic_region"
    for path in (ROOT / "solver").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "yakutia" not in source.lower() and "evenkia" not in source.lower()
    with pytest.raises(ValidationError):
        RerouteRequest(as_of_date="bad-date")
    with pytest.raises(ValidationError):
        RerouteAction(node_id="a", node_name="a", river="a", measure_type="PARTIAL_LOAD",
                      measure_label_ru="a", cargo_category=1, tons=1, cost_mln_rub=1,
                      lead_time_days=1, physical_depth_cm=100, required_draft_cm=110,
                      explanation_ru="a")


def test_fleet_vessel_days_respect_node_cycles():
    """Σ tons·(2·transit_n+loading)/(f·capacity) per departure day ≤ vessels_count (разные плечи узлов)."""
    from collections import defaultdict

    from solver.lp_engine import optimize

    region = copy.deepcopy(REGIONS[0])
    forecast = _flat_forecast(region, 400.0)
    decision = date.fromisoformat(forecast["as_of_date"])
    result = optimize(region, forecast, decision)
    fleet = {item["type"]: item for item in region["fleet"]}
    nodes = {node["id"]: node for node in region["nodes"]}
    used: dict[tuple[str, date], float] = defaultdict(float)
    for item in result.shipments:
        if item.mode not in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
            continue
        vessel = fleet[item.mode]
        node = nodes[item.node_id]
        transit = node["river_transit_days"] if item.mode == "RIVER_STANDARD" else node["lighterage_transit_days"]
        cycle = 2 * transit + float(vessel.get("loading_days") or 2)
        used[(item.mode, item.departure_date)] += item.tons * cycle / (item.load_fraction * vessel["capacity_tons"])
    assert used, "ожидались речные отправления"
    for (mode, _day), vessel_cycles in used.items():
        assert vessel_cycles <= float(fleet[mode]["vessels_count"]) + 1e-6
