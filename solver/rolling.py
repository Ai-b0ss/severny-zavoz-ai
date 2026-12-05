from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from ml.forecast_model import build_region_forecast
from solver.forecast_stub import (
    POINTS_DIR,
    RATING_EXPONENT,
    _seasonal_depth,
    build_stub_forecast,
    synthesize_default_route,
)
from solver.lp_engine import (
    CAT1_UNMET_PENALTY_RUB_PER_TON,
    LPResult,
    Shipment,
    optimize,
)
from solver.models import ReroutePlan, RerouteRequest, to_dict


ROOT = Path(__file__).resolve().parent.parent
# ASSUMPTION: измерение бюллетеня старше трёх суток не представляет дату прохода.
MAX_BULLETIN_AGE_DAYS = 3


@lru_cache(maxsize=1)
def _bulletin_depths() -> dict[tuple[str, str], tuple[tuple[date, float], ...]]:
    path = ROOT / "data" / "raw_cache" / "lena_bulletins" / "depths_2026.csv"
    observations: dict[tuple[str, str], list[tuple[date, float]]] = defaultdict(list)
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("depth_cm") and row.get("censored") != "gt":
                observations[(row["river"], row["section"])].append(
                    (date.fromisoformat(row["date"]), float(row["depth_cm"]))
                )
    return {key: tuple(sorted(values)) for key, values in observations.items()}


@lru_cache(maxsize=64)
def _point_discharge(point_id: str) -> dict[date, float]:
    path = POINTS_DIR / f"{point_id}.csv"
    if not path.is_file():
        return {}
    values: dict[date, float] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = row.get("river_discharge_m3s")
            if raw:
                values[date.fromisoformat(row["date"])] = float(raw)
    return values


@lru_cache(maxsize=64)
def _point_open_water_median(point_id: str, target_year: int) -> float | None:
    """Open-water (May-Oct) median discharge strictly before target_year (rating curve reference)."""
    values = _point_discharge(point_id)
    if not values:
        return None
    ow = sorted(
        val for observed, val in values.items()
        if observed.year < target_year and 5 <= observed.month <= 10 and val > 0
    )
    if not ow:
        return None
    mid = len(ow) // 2
    return ow[mid] if len(ow) % 2 == 1 else 0.5 * (ow[mid - 1] + ow[mid])


def _actual_depth(
    segment: dict[str, Any],
    passage_date: date,
    bulletin: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    max_bulletin_age_days: int,
) -> tuple[float, str]:
    section = segment.get("bulletin_section")
    if section:
        values = bulletin.get((segment["bulletin_river"], section), ())
        recent = [
            depth
            for observed, depth in values
            if 0 <= (passage_date - observed).days <= max_bulletin_age_days
        ]
        if recent:
            return min(recent), "FACT_2026"
    point_id = str(segment.get("point_id", ""))
    if point_id:
        values = _point_discharge(point_id)
        discharge = values.get(passage_date)
        if discharge and discharge > 0:
            reference = _point_open_water_median(point_id, passage_date.year)
            if reference and reference > 0:
                return (
                    float(segment["normal_depth_cm"]) * (discharge / reference) ** RATING_EXPONENT,
                    "ASSUMPTION_GLOFAS",
                )
    return _seasonal_depth(float(segment["normal_depth_cm"]), passage_date), "ASSUMPTION_CLIMATOLOGY"


def _pre_decision_cache_key(region: dict[str, Any]) -> str:
    """Canonical structural fingerprint for pre-decision historical rolling trajectory.

    Excludes post-decision tariff, dead-gap, and freeze-up perturbations so robustness
    and live stress-test probes reuse the cached historical delivery trajectory in O(1) time.
    """
    hist = region.get("historical_2026") or {}
    constraints = region.get("navigation_constraints") or {}
    carrier = region.get("carrier") or {}
    payload = {
        "region_id": str(region.get("region_id", "")),
        "nav_start": str(hist.get("navigation_start_date", "2026-06-05")),
        "ukc": int(constraints.get("under_keel_clearance_cm", 15)),
        "min_f": float(constraints.get("minimum_load_fraction", 0.35)),
        "season_risk": float(constraints.get("seasonal_risk_probability", 0.25)),
        "max_age": int(constraints.get("max_bulletin_age_days", MAX_BULLETIN_AGE_DAYS)),
        "affected_vessels": carrier.get("affected_vessels_count"),
        "nodes": [
            {
                "id": str(n["id"]),
                "c1": float(n["demand_cat1_tons"]),
                "c2": float(n["demand_cat2_tons"]),
                "rt": int(n.get("river_transit_days", 8)),
                "lt": int(n.get("lighterage_transit_days", 12)),
                "ready": str(n.get("cargo_ready_date", hist.get("navigation_start_date", "2026-06-05"))),
                "normal": float(n.get("normal_depth_cm", 240)),
                "route": [
                    {
                        "id": s["segment_id"],
                        "pt": s.get("point_id"),
                        "br": s.get("bulletin_river"),
                        "bs": s.get("bulletin_section"),
                        "off": int(s.get("transit_offset_days", 1)),
                        "nd": float(s.get("normal_depth_cm", n.get("normal_depth_cm", 240))),
                    }
                    for s in synthesize_default_route(n)
                ],
            }
            for n in region.get("nodes", [])
        ],
        "fleet": [
            {
                "type": f["type"],
                "cap": float(f["capacity_tons"]),
                "de": float(f.get("draft_empty_cm", 0)),
                "dh": f.get("draft_hull_cm"),
                "dl": float(f.get("draft_loaded_cm", 0)),
                "vc": f.get("vessels_count"),
                "ld": f.get("loading_days"),
            }
            for f in region.get("fleet", [])
            if f["type"] in ("RIVER_STANDARD", "LIGHTERAGE_BARGE")
        ],
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


_ROLLING_TRAJECTORY_CACHE: dict[
    str, dict[str, tuple[tuple[tuple[tuple[str, int], float], ...], float, float]]
] = {}
_MAX_ROLLING_CACHE_ENTRIES = 64


def _rolling_forecast(region: dict[str, Any], as_of_iso: str) -> dict[str, Any]:
    """Строит причинный прогноз ML v3 на дату ретроспективы (fallback в stub только вне диапазона рядов)."""
    try:
        fc = build_region_forecast(region, water_drop_cm=0, as_of_date=as_of_iso)
        if fc.get("nodes") and all(isinstance(n, dict) and n.get("route") for n in fc["nodes"]):
            return fc
    except (FileNotFoundError, ValueError):
        pass
    return build_stub_forecast(region, water_drop_cm=0, as_of_date=as_of_iso)


def _compute_rolling_trajectory(
    region: dict[str, Any],
) -> dict[str, tuple[tuple[tuple[tuple[str, int], float], ...], float, float]]:
    """Simulate daily rolling dispatches from navigation_start to freeze_up and snapshot every day.

    Returns mapping: date_iso -> (delivered_by_node_cat_items, delivered_std_equiv_tons, delivered_lgt_equiv_tons).
    """
    history = region.get("historical_2026") or {}
    start = date.fromisoformat(str(history.get("navigation_start_date", "2026-06-05")))
    freeze = date.fromisoformat(str(history.get("freeze_up_date", "2026-10-10")))
    winter_open = date.fromisoformat(str(history.get("winter_road_open_date", "2027-01-15")))

    orig_demand = {
        (node["id"], category): float(node[f"demand_cat{category}_tons"])
        for node in region["nodes"]
        for category in (1, 2)
    }
    demand = dict(orig_demand)
    bulletin = _bulletin_depths()
    routes = {
        node["id"]: {segment["segment_id"]: segment for segment in synthesize_default_route(node)}
        for node in region["nodes"]
    }
    max_bulletin_age_days = int(
        (region.get("navigation_constraints") or {}).get("max_bulletin_age_days", MAX_BULLETIN_AGE_DAYS)
    )
    pending: list[Shipment] = []
    # Track cumulative cost-weighted equivalent tons by mode (tons / load_fraction) for clean repricing
    std_equiv_tons = 0.0
    lgt_equiv_tons = 0.0
    snapshots: dict[str, tuple[tuple[tuple[tuple[str, int], float], ...], float, float]] = {}

    current = start
    while current <= freeze:
        # Resolve trips whose outbound/return checks have completed by `current`
        still_pending: list[Shipment] = []
        for shipment in pending:
            all_checks = shipment.passage_checks + shipment.return_passage_checks
            if any(date.fromisoformat(str(check["date"])) > current for check in all_checks):
                still_pending.append(shipment)
                continue
            passed = True
            for check in all_checks:
                segment = routes[shipment.node_id][str(check["segment_id"])]
                actual, _ = _actual_depth(
                    segment,
                    date.fromisoformat(str(check["date"])),
                    bulletin,
                    max_bulletin_age_days,
                )
                if actual + 1e-8 < float(check["required_cm"]):
                    passed = False
                    break
            if not passed:
                demand[(shipment.node_id, shipment.category)] += shipment.tons
                equiv = shipment.tons / max(0.01, shipment.load_fraction)
                if shipment.mode == "RIVER_STANDARD":
                    std_equiv_tons = max(0.0, std_equiv_tons - equiv)
                elif shipment.mode == "LIGHTERAGE_BARGE":
                    lgt_equiv_tons = max(0.0, lgt_equiv_tons - equiv)
        pending = still_pending

        # Snapshot cumulative dispatched-and-not-failed cargo BEFORE day `current`
        delivered_now = tuple(
            (key, round(max(0.0, orig_demand[key] - demand[key]), 6))
            for key in orig_demand
        )
        snapshots[current.isoformat()] = (delivered_now, std_equiv_tons, lgt_equiv_tons)

        remaining = sum(demand.values())
        if remaining > 1e-6:
            forecast = _rolling_forecast(region, current.isoformat())
            result = optimize(region, forecast, current, demand_override=demand)
            for shipment in result.shipments:
                if shipment.mode not in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
                    continue
                if shipment.departure_date != current:
                    continue
                amount = min(shipment.tons, demand[(shipment.node_id, shipment.category)])
                if amount <= 1e-6:
                    continue
                demand[(shipment.node_id, shipment.category)] -= amount
                equiv = amount / max(0.01, shipment.load_fraction)
                if shipment.mode == "RIVER_STANDARD":
                    std_equiv_tons += equiv
                else:
                    lgt_equiv_tons += equiv
                if abs(amount - shipment.tons) > 1e-6:
                    shipment = Shipment(
                        shipment.node_id,
                        shipment.category,
                        shipment.mode,
                        amount,
                        shipment.cost_rub * amount / shipment.tons,
                        shipment.departure_date,
                        shipment.arrival_date,
                        shipment.load_fraction,
                        shipment.passage_checks,
                        shipment.return_passage_checks,
                        shipment.return_depth_cm,
                        shipment.required_empty_draft_cm,
                    )
                pending.append(shipment)
        current += timedelta(days=1)

    # Also store final end-of-season snapshot
    delivered_end = tuple(
        (key, round(max(0.0, orig_demand[key] - demand[key]), 6))
        for key in orig_demand
    )
    snapshots[(freeze + timedelta(days=1)).isoformat()] = (delivered_end, std_equiv_tons, lgt_equiv_tons)
    return snapshots


def get_already_delivered(
    region: dict[str, Any],
    as_of_date: date,
) -> tuple[dict[tuple[str, int], float], float]:
    """Return (already_delivered_by_node_cat, already_delivered_cost_rub) before as_of_date (F19).

    If as_of_date <= navigation_start_date, returns all zeros (full seasonal demand planned).
    """
    history = region.get("historical_2026") or {}
    nav_start_str = history.get("navigation_start_date")
    zero_map = {
        (node["id"], category): 0.0
        for node in region.get("nodes", [])
        for category in (1, 2)
    }
    if not nav_start_str:
        return zero_map, 0.0
    nav_start = date.fromisoformat(str(nav_start_str))
    if as_of_date <= nav_start:
        return zero_map, 0.0

    cache_key = _pre_decision_cache_key(region)
    snapshots = _ROLLING_TRAJECTORY_CACHE.get(cache_key)
    if snapshots is None:
        snapshots = _compute_rolling_trajectory(region)
        if len(_ROLLING_TRAJECTORY_CACHE) >= _MAX_ROLLING_CACHE_ENTRIES:
            _ROLLING_TRAJECTORY_CACHE.clear()
        _ROLLING_TRAJECTORY_CACHE[cache_key] = snapshots

    iso = as_of_date.isoformat()
    if iso in snapshots:
        deliv_items, std_equiv, lgt_equiv = snapshots[iso]
    else:
        # Clamp to the latest available snapshot date if as_of_date > freeze_up_date
        last_key = max(snapshots.keys())
        deliv_items, std_equiv, lgt_equiv = snapshots[last_key]

    delivered = {key: val for key, val in deliv_items}
    fleet = {f["type"]: f for f in region.get("fleet", [])}
    std_tariff = float(fleet.get("RIVER_STANDARD", {}).get("tariff_rub_per_ton", 20000.0))
    lgt_tariff = float(fleet.get("LIGHTERAGE_BARGE", {}).get("tariff_rub_per_ton", 36000.0))
    cost_rub = std_equiv * std_tariff + lgt_equiv * lgt_tariff
    return delivered, cost_rub


def clear_rolling_cache() -> None:
    _ROLLING_TRAJECTORY_CACHE.clear()


def _rolling_plan(region: dict[str, Any], warning_days: int) -> tuple[ReroutePlan, int, int, str]:
    from solver.optimizer import (
        _action,
        _build_diagnostics,
        _build_risk_profiles,
        _compute_plan_core,
        _decision_date,
        _fleet_metrics,
        _scenario_label_ru,
        _summary,
    )

    history = region.get("historical_2026") or {}
    start = date.fromisoformat(str(history.get("navigation_start_date", "2026-06-05")))
    freeze = date.fromisoformat(str(history.get("freeze_up_date", "2026-10-10")))
    winter_open = date.fromisoformat(str(history.get("winter_road_open_date", "2027-01-15")))
    demand = {
        (node["id"], category): float(node[f"demand_cat{category}_tons"])
        for node in region["nodes"]
        for category in (1, 2)
    }
    bulletin = _bulletin_depths()
    routes = {
        node["id"]: {segment["segment_id"]: segment for segment in synthesize_default_route(node)}
        for node in region["nodes"]
    }
    successful: list[Shipment] = []
    pending: list[Shipment] = []
    failed_trips = 0
    failure_cost = 0.0
    sources: set[str] = set()
    constraints = region.get("navigation_constraints") or {}
    max_bulletin_age_days = int(constraints.get("max_bulletin_age_days", MAX_BULLETIN_AGE_DAYS))
    air_fleet = next(item for item in region["fleet"] if item["type"] == "AVIATION_AN26")
    air_cap = float(air_fleet["capacity_tons"])
    air_flight_cost = float(
        air_fleet.get("cost_per_flight_rub", float(air_fleet["tariff_rub_per_ton"]) * air_cap)
    )
    daily_air_tons = air_cap * int(air_fleet.get("max_daily_flights", 4))
    seasonal_air_tons = daily_air_tons * int(history.get("dead_gap_days", 90))
    air_used_tons = 0.0
    demurrage_rate = float((region.get("carrier") or {}).get("demurrage_rate_rub_per_day", 220000.0))

    current = start
    while current <= freeze:
        still_pending: list[Shipment] = []
        for shipment in pending:
            all_checks = shipment.passage_checks + shipment.return_passage_checks
            if any(date.fromisoformat(str(check["date"])) > current for check in all_checks):
                still_pending.append(shipment)
                continue
            passed = True
            for check in all_checks:
                segment = routes[shipment.node_id][str(check["segment_id"])]
                actual, source = _actual_depth(
                    segment,
                    date.fromisoformat(str(check["date"])),
                    bulletin,
                    max_bulletin_age_days,
                )
                sources.add(source)
                if actual + 1e-8 < float(check["required_cm"]):
                    passed = False
            if passed:
                successful.append(shipment)
            else:
                failed_trips += 1
                demand[(shipment.node_id, shipment.category)] += shipment.tons
                failure_cost += shipment.cost_rub + demurrage_rate
        pending = still_pending

        remaining = sum(demand.values())
        if remaining > 1e-6:
            forecast = _rolling_forecast(region, current.isoformat())
            result = optimize(region, forecast, current, demand_override=demand)
            for shipment in result.shipments:
                if shipment.mode not in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
                    continue
                if shipment.departure_date != current:
                    continue
                amount = min(shipment.tons, demand[(shipment.node_id, shipment.category)])
                if amount <= 1e-6:
                    continue
                demand[(shipment.node_id, shipment.category)] -= amount
                pending.append(
                    Shipment(
                        shipment.node_id,
                        shipment.category,
                        shipment.mode,
                        amount,
                        shipment.cost_rub * amount / shipment.tons,
                        shipment.departure_date,
                        shipment.arrival_date,
                        shipment.load_fraction,
                        shipment.passage_checks,
                        shipment.return_passage_checks,
                        shipment.return_depth_cm,
                        shipment.required_empty_draft_cm,
                    )
                )
        current += timedelta(days=1)

    for shipment in pending:
        demand[(shipment.node_id, shipment.category)] += shipment.tons
        failed_trips += 1
        failure_cost += shipment.cost_rub

    # После ледостава расписание авиации занимает мёртвый зазор, затем открывается зимник.
    working_hist = dict(history)
    working_hist["dead_gap_days"] = max(
        0, math.floor((seasonal_air_tons - air_used_tons) / max(1e-6, daily_air_tons))
    )
    working_region = dict(region)
    working_region["historical_2026"] = working_hist
    final_forecast = _rolling_forecast(working_region, freeze.isoformat())
    final_result = optimize(working_region, final_forecast, freeze, demand_override=demand)

    air_dispatch_date = freeze + timedelta(days=1)
    air_daily_remaining = daily_air_tons
    for shipment in final_result.shipments:
        if shipment.mode == "WINTER_ROAD":
            amt = min(shipment.tons, demand[(shipment.node_id, shipment.category)])
            if amt > 1e-6:
                demand[(shipment.node_id, shipment.category)] -= amt
                successful.append(
                    Shipment(
                        shipment.node_id,
                        shipment.category,
                        shipment.mode,
                        amt,
                        shipment.cost_rub * amt / shipment.tons,
                        shipment.departure_date,
                        shipment.arrival_date,
                        1.0,
                    )
                )
        elif shipment.mode == "AVIATION_AN26":
            remaining_air = min(shipment.tons, demand[(shipment.node_id, shipment.category)])
            while remaining_air > 1e-6:
                if air_daily_remaining < 1e-6:
                    air_dispatch_date += timedelta(days=1)
                    air_daily_remaining = daily_air_tons
                if air_dispatch_date > winter_open:
                    break
                amount = min(remaining_air, air_daily_remaining)
                successful.append(
                    Shipment(
                        shipment.node_id,
                        shipment.category,
                        shipment.mode,
                        amount,
                        shipment.cost_rub * amount / shipment.tons,
                        air_dispatch_date,
                        air_dispatch_date,
                        1.0,
                    )
                )
                demand[(shipment.node_id, shipment.category)] -= amount
                remaining_air -= amount
                air_daily_remaining -= amount

    unmet_shipments = [
        Shipment(node_id, category, "UNMET_DEMAND", amount, 0.0, None, None, 1.0)
        for (node_id, category), amount in demand.items()
        if amount > 1e-6
    ]
    all_shipments = tuple(successful + unmet_shipments)
    transport = sum(item.cost_rub for item in successful) + failure_cost
    for node in region["nodes"]:
        node_air = sum(
            item.tons for item in successful if item.mode == "AVIATION_AN26" and item.node_id == node["id"]
        )
        if node_air > 1e-8:
            transport += (
                math.ceil((node_air - 1e-8) / air_cap) * air_flight_cost
                - node_air / air_cap * air_flight_cost
            )
    cat2_penalty = float(constraints.get("unmet_cat2_penalty_rub_per_ton", 120_000.0))
    cat1_penalty = float(constraints.get("unmet_cat1_penalty_rub_per_ton", CAT1_UNMET_PENALTY_RUB_PER_TON))
    penalty = sum(
        item.tons * (cat1_penalty if item.category == 1 else cat2_penalty)
        for item in unmet_shipments
    )
    rolling_lp = LPResult(
        shipments=all_shipments,
        objective_rub=transport + penalty,
        transport_rub=transport,
        penalty_rub=penalty,
        n_vars=final_result.n_vars,
        n_constraints=final_result.n_constraints,
    )
    req = RerouteRequest(
        early_warning_days=warning_days,
        scenario="baseline" if warning_days == 14 else "optimistic",
    )
    # Build representative decision-point explain layer (robustness, shadow prices, risk profile)
    rep_plan = _compute_plan_core(region, req, forecast=None, include_explain=True)

    actions = [_action(region, item, start) for item in all_shipments]
    summary = _summary(region, rolling_lp, already_delivered=None, already_cost_rub=0.0)
    diagnostics = _build_diagnostics(region, rolling_lp, summary, actions)
    if diagnostics.groundings_count > 0:
        summary = summary.model_copy(update={"groundings_count": diagnostics.groundings_count})

    plan = ReroutePlan(
        region_id=region["region_id"],
        region_name=region["name"],
        scenario=req.scenario,
        scenario_label_ru=_scenario_label_ru(
            req.scenario, warning_days, bool(region.get("sentinel_available", False))
        ),
        scenario_uplift_provenance="MODEL",
        forecast_coupled=True,
        solver_backend="scipy_highs_milp",
        solver_status=diagnostics.status,
        request=req,
        summary=summary,
        fleet_metrics=_fleet_metrics(region, rolling_lp),
        counterfactuals=list(rep_plan.counterfactuals),
        shadow_prices=list(rep_plan.shadow_prices),
        rejected_measures=list(rep_plan.rejected_measures),
        risk_profile=list(rep_plan.risk_profile),
        robustness=rep_plan.robustness,
        explain_basis="decision_point_plan",
        explain_as_of_date=_decision_date(region, req).isoformat(),
        explain_base_cost_mln_rub=float(rep_plan.summary.total_cost_mln_rub),
        solver_diagnostics=diagnostics,
        actions=actions,
    )
    source_label = ",".join(sorted(sources)) if sources else "ASSUMPTION_CLIMATOLOGY"
    return plan, (freeze - start).days + 1, failed_trips, source_label


def compare_region_rolling(region: dict[str, Any]) -> dict[str, Any]:
    history = region.get("historical_2026") or {}
    fleet = {item["type"]: item for item in region["fleet"]}
    river_tariff = float(fleet["RIVER_STANDARD"]["tariff_rub_per_ton"])
    winter_tariff = float(fleet["WINTER_ROAD"]["tariff_rub_per_ton"])
    avia_cap = float(fleet["AVIATION_AN26"]["capacity_tons"])
    avia_flight_cost = float(
        fleet["AVIATION_AN26"].get(
            "cost_per_flight_rub",
            float(fleet["AVIATION_AN26"]["tariff_rub_per_ton"]) * avia_cap,
        )
    )

    river_cost = float(region["delivered_fact_tons"]) * river_tariff / 1e6
    fact_flights = int(
        history.get("fact_emergency_aviation_flights")
        if history.get("fact_emergency_aviation_flights") is not None
        else math.ceil(float(history.get("fact_emergency_aviation_tons", 0.0)) / max(0.5, avia_cap))
    )
    if history.get("fact_emergency_aviation_cost_mln_rub") is not None:
        aviation_cost = float(history["fact_emergency_aviation_cost_mln_rub"])
    else:
        aviation_cost = float(fact_flights) * avia_flight_cost / 1e6
    winter_cost = float(history.get("fact_emergency_winter_road_tons", 0.0)) * winter_tariff / 1e6
    fact_cost = river_cost + aviation_cost + winter_cost

    factual_final_unmet = max(
        0.0,
        float(region["planned_tons"])
        - float(region["delivered_fact_tons"])
        - float(history.get("fact_emergency_aviation_tons", 0.0))
        - float(history.get("fact_emergency_winter_road_tons", 0.0)),
    )
    # ASSUMPTION: категория остаточного недовоза не дана, применяем меньший штраф второй категории.
    cat2_pen = float((region.get("navigation_constraints") or {}).get("unmet_cat2_penalty_rub_per_ton", 120_000.0))
    factual_penalty = factual_final_unmet * cat2_pen / 1e6
    factual_generalized_cost = fact_cost + factual_penalty

    baseline, days, failed, source = _rolling_plan(region, 14)
    optimistic, _, optimistic_failed, optimistic_source = _rolling_plan(region, 21)

    base_avia_cost = baseline.summary.aviation_flights_count * avia_flight_cost / 1e6
    opt_avia_cost = optimistic.summary.aviation_flights_count * avia_flight_cost / 1e6

    field_prov = history.get(
        "field_provenance",
        {
            "planned_tons": region.get("provenance", "ASSUMPTION"),
            "river_delivered_tons": region.get("provenance", "ASSUMPTION"),
            "river_completion_pct": region.get("provenance", "ASSUMPTION"),
            "shortfall_tons": region.get("provenance", "ASSUMPTION"),
            "emergency_aviation_tons": "ASSUMPTION",
            "emergency_aviation_flights": "ASSUMPTION",
            "emergency_winter_road_tons": "ASSUMPTION",
            "estimated_total_cost_mln_rub": "MODEL",
            "extra_emergency_cost_mln_rub": "MODEL",
        },
    )

    return {
        "region_id": region["region_id"],
        "region_name": region["name"],
        "scenario_labels_ru": {
            "baseline": baseline.scenario_label_ru,
            "optimistic": optimistic.scenario_label_ru,
        },
        "as_was_2026": {
            "summary_ru": history.get("summary", ""),
            "planned_tons": region["planned_tons"],
            "river_delivered_tons": region["delivered_fact_tons"],
            "river_completion_pct": region["fact_completion_pct"],
            "shortfall_tons": history.get("fact_shortfall_tons", 0.0),
            "emergency_aviation_tons": history.get("fact_emergency_aviation_tons", 0.0),
            "emergency_aviation_flights": fact_flights,
            "emergency_aviation_cost_mln_rub": round(aviation_cost, 3),
            "estimated_total_cost_mln_rub": round(fact_cost, 3),
            "generalized_total_cost_mln_rub": round(factual_generalized_cost, 3),
            "unmet_penalty_mln_rub": round(factual_penalty, 3),
            "extra_emergency_cost_mln_rub": round(aviation_cost + winter_cost, 3),
            "climate_dead_gap_days": history.get("climate_dead_gap_days", history.get("dead_gap_days", 90)),
            "logistics_cutoff_gap_days": history.get("logistics_cutoff_gap_days", history.get("dead_gap_days", 90)),
            "field_provenance": field_prov,
            "provenance": "MODEL",
            "provenance_notes": history.get("provenance_notes", ""),
        },
        "baseline_scenario": to_dict(baseline),
        "optimistic_scenario": to_dict(optimistic),
        "deltas": {
            "baseline_cost_saving_mln_rub": round(factual_generalized_cost - baseline.summary.total_cost_mln_rub, 3),
            "optimistic_cost_saving_mln_rub": round(factual_generalized_cost - optimistic.summary.total_cost_mln_rub, 3),
            "cost_comparison_basis_ru": "Транспорт и одинаковый модельный штраф за недовоз в обоих сценариях",
            "baseline_aviation_cost_saving_mln_rub": round(aviation_cost - base_avia_cost, 3),
            "optimistic_aviation_cost_saving_mln_rub": round(aviation_cost - opt_avia_cost, 3),
            "baseline_avia_flights_avoided": fact_flights - baseline.summary.aviation_flights_count,
            "optimistic_avia_flights_avoided": fact_flights - optimistic.summary.aviation_flights_count,
            "cat1_completion_baseline_pct": baseline.summary.cat1_completion_pct,
            "cat1_timely_baseline_pct": baseline.summary.cat1_timely_pre_freeze_pct,
            "cat1_completion_optimistic_pct": optimistic.summary.cat1_completion_pct,
            "cat1_timely_optimistic_pct": optimistic.summary.cat1_timely_pre_freeze_pct,
            "demurrage_saving_baseline_mln_rub": baseline.fleet_metrics.demurrage_saving_mln_rub,
            "demurrage_saving_optimistic_mln_rub": optimistic.fleet_metrics.demurrage_saving_mln_rub,
            "provenance": "MODEL",
        },
        "rolling_days": days,
        "failed_trips": failed,
        "actual_depth_source": source,
        "optimistic_failed_trips": optimistic_failed,
        "optimistic_actual_depth_source": optimistic_source,
    }
