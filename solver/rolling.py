from __future__ import annotations

import copy
import csv
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from solver.forecast_stub import POINTS_DIR, RATING_EXPONENT, _seasonal_depth, build_stub_forecast
from solver.lp_engine import LPResult, Shipment, optimize
from solver.models import ReroutePlan, RerouteRequest, to_dict


ROOT = Path(__file__).resolve().parent.parent
# ASSUMPTION: измерение бюллетеня старше трёх суток не представляет дату прохода.
MAX_BULLETIN_AGE_DAYS = 3


def _bulletin_depths() -> dict[tuple[str, str], list[tuple[date, float]]]:
    path = ROOT / "data" / "raw_cache" / "lena_bulletins" / "depths_2026.csv"
    observations: dict[tuple[str, str], list[tuple[date, float]]] = defaultdict(list)
    if not path.is_file():
        return observations
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("depth_cm") and row.get("censored") != "gt":
                observations[(row["river"], row["section"])].append(
                    (date.fromisoformat(row["date"]), float(row["depth_cm"])))
    for values in observations.values():
        values.sort()
    return observations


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


def _actual_depth(
    segment: dict[str, Any], passage_date: date,
    bulletin: dict[tuple[str, str], list[tuple[date, float]]],
    point_values: dict[str, dict[date, float]],
    max_bulletin_age_days: int,
) -> tuple[float, str]:
    section = segment.get("bulletin_section")
    if section:
        values = bulletin.get((segment["bulletin_river"], section), [])
        recent = [depth for observed, depth in values if 0 <= (passage_date - observed).days <= max_bulletin_age_days]
        if recent:
            return min(recent), "FACT_2026"
    point_id = segment["point_id"]
    values = point_values.setdefault(point_id, _point_discharge(point_id))
    discharge = values.get(passage_date)
    historical = [value for observed, value in values.items() if observed.year < passage_date.year
                  and abs(observed.timetuple().tm_yday - passage_date.timetuple().tm_yday) <= 15]
    if discharge and historical:
        reference = sum(historical) / len(historical)
        return float(segment["normal_depth_cm"]) * (discharge / reference) ** RATING_EXPONENT, "ASSUMPTION_GLOFAS"
    return _seasonal_depth(float(segment["normal_depth_cm"]), passage_date), "ASSUMPTION_CLIMATOLOGY"


def _rolling_plan(region: dict[str, Any], warning_days: int) -> tuple[ReroutePlan, int, int, str]:
    from solver.optimizer import _action, _fleet_metrics, _summary

    history = region["historical_2026"]
    start = date.fromisoformat(history["navigation_start_date"])
    freeze = date.fromisoformat(history["freeze_up_date"])
    winter_open = date.fromisoformat(history["winter_road_open_date"])
    demand = {(node["id"], category): float(node[f"demand_cat{category}_tons"])
              for node in region["nodes"] for category in (1, 2)}
    bulletin = _bulletin_depths()
    point_values: dict[str, dict[date, float]] = {}
    routes = {node["id"]: {segment["segment_id"]: segment for segment in node["route"]}
              for node in region["nodes"]}
    successful: list[Shipment] = []
    pending: list[Shipment] = []
    failed_trips = 0
    failure_cost = 0.0
    sources: set[str] = set()
    max_bulletin_age_days = int(region["navigation_constraints"].get("max_bulletin_age_days", MAX_BULLETIN_AGE_DAYS))
    air_fleet = next(item for item in region["fleet"] if item["type"] == "AVIATION_AN26")
    daily_air_tons = float(air_fleet["capacity_tons"]) * int(air_fleet["max_daily_flights"])
    seasonal_air_tons = daily_air_tons * int(history["dead_gap_days"])
    air_used_tons = 0.0

    current = start
    while current <= freeze:
        still_pending: list[Shipment] = []
        for shipment in pending:
            if any(date.fromisoformat(check["date"]) > current for check in shipment.passage_checks):
                still_pending.append(shipment)
                continue
            passed = True
            for check in shipment.passage_checks:
                segment = routes[shipment.node_id][str(check["segment_id"])]
                actual, source = _actual_depth(segment, date.fromisoformat(str(check["date"])), bulletin,
                                               point_values, max_bulletin_age_days)
                sources.add(source)
                if actual + 1e-8 < float(check["required_cm"]):
                    passed = False
            if passed:
                successful.append(shipment)
            else:
                failed_trips += 1
                demand[(shipment.node_id, shipment.category)] += shipment.tons
                failure_cost += shipment.cost_rub + float(region["carrier"]["demurrage_rate_rub_per_day"])
        pending = still_pending
        remaining = sum(demand.values())
        if remaining > 1e-6:
            working = copy.deepcopy(region)
            for node in working["nodes"]:
                for category in (1, 2):
                    node[f"demand_cat{category}_tons"] = max(0.0, demand[(node["id"], category)])
            forecast = build_stub_forecast(working, as_of_date=current.isoformat())
            result = optimize(working, forecast, current)
            air_remaining = min(daily_air_tons, max(0.0, seasonal_air_tons - air_used_tons))
            for shipment in result.shipments:
                if shipment.mode == "UNMET_DEMAND":
                    continue
                if shipment.mode == "WINTER_ROAD" and current < winter_open:
                    continue
                if shipment.mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE") and shipment.departure_date != current:
                    continue
                if shipment.mode == "AVIATION_AN26":
                    amount = min(shipment.tons, air_remaining)
                    if amount <= 1e-6:
                        continue
                    air_remaining -= amount
                    air_used_tons += amount
                    shipment = Shipment(shipment.node_id, shipment.category, shipment.mode, amount,
                                        shipment.cost_rub * amount / shipment.tons, shipment.departure_date,
                                        shipment.arrival_date, shipment.load_fraction, shipment.passage_checks)
                amount = min(shipment.tons, demand[(shipment.node_id, shipment.category)])
                if amount <= 1e-6:
                    continue
                demand[(shipment.node_id, shipment.category)] -= amount
                if shipment.mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
                    pending.append(shipment)
                else:
                    successful.append(shipment)
        current += timedelta(days=1)
    for shipment in pending:
        demand[(shipment.node_id, shipment.category)] += shipment.tons
        failed_trips += 1
        failure_cost += shipment.cost_rub
    # После ледостава расписание авиации занимает мёртвый зазор, затем открывается зимник.
    working = copy.deepcopy(region)
    for node in working["nodes"]:
        for category in (1, 2):
            node[f"demand_cat{category}_tons"] = max(0.0, demand[(node["id"], category)])
    working["historical_2026"]["dead_gap_days"] = max(0, math.floor((seasonal_air_tons - air_used_tons) / daily_air_tons))
    final_forecast = build_stub_forecast(working, as_of_date=freeze.isoformat())
    final_result = optimize(working, final_forecast, freeze)
    air_dispatch_date = freeze + timedelta(days=1)
    air_daily_remaining = daily_air_tons
    for shipment in final_result.shipments:
        if shipment.mode == "WINTER_ROAD":
            demand[(shipment.node_id, shipment.category)] -= shipment.tons
            successful.append(shipment)
        elif shipment.mode == "AVIATION_AN26":
            remaining_air = shipment.tons
            while remaining_air > 1e-6:
                if air_daily_remaining < 1e-6:
                    air_dispatch_date += timedelta(days=1)
                    air_daily_remaining = daily_air_tons
                if air_dispatch_date > winter_open:
                    break
                amount = min(remaining_air, air_daily_remaining)
                successful.append(Shipment(shipment.node_id, shipment.category, shipment.mode, amount,
                                           shipment.cost_rub * amount / shipment.tons,
                                           air_dispatch_date, air_dispatch_date, 1.0))
                demand[(shipment.node_id, shipment.category)] -= amount
                remaining_air -= amount
                air_daily_remaining -= amount
    unmet_shipments = [Shipment(node_id, category, "UNMET_DEMAND", amount, 0.0, None, None, 1.0)
                       for (node_id, category), amount in demand.items() if amount > 1e-6]
    all_shipments = tuple(successful + unmet_shipments)
    transport = sum(item.cost_rub for item in successful) + failure_cost
    for node in region["nodes"]:
        node_air = sum(item.tons for item in successful if item.mode == "AVIATION_AN26" and item.node_id == node["id"])
        if node_air > 1e-8:
            transport += (math.ceil((node_air - 1e-8) / float(air_fleet["capacity_tons"]))
                          * float(air_fleet["cost_per_flight_rub"]) -
                          node_air / float(air_fleet["capacity_tons"]) * float(air_fleet["cost_per_flight_rub"]))
    cat2_penalty = float(region["navigation_constraints"]["unmet_cat2_penalty_rub_per_ton"])
    from solver.lp_engine import CAT1_UNMET_PENALTY_RUB_PER_TON

    cat1_penalty = float(region["navigation_constraints"].get("unmet_cat1_penalty_rub_per_ton", CAT1_UNMET_PENALTY_RUB_PER_TON))
    penalty = sum(item.tons * (cat1_penalty if item.category == 1 else cat2_penalty)
                  for item in unmet_shipments)
    result = LPResult(all_shipments, transport + penalty, transport, penalty)
    req = RerouteRequest(early_warning_days=warning_days, scenario="baseline" if warning_days == 14 else "optimistic")
    plan = ReroutePlan(region_id=region["region_id"], region_name=region["name"], scenario=req.scenario,
                       request=req, summary=_summary(region, result), fleet_metrics=_fleet_metrics(region, result),
                       actions=[_action(region, item, start) for item in all_shipments])
    source_label = ",".join(sorted(sources)) if sources else "ASSUMPTION_CLIMATOLOGY"
    return plan, (freeze - start).days + 1, failed_trips, source_label


def compare_region_rolling(region: dict[str, Any]) -> dict[str, Any]:
    history = region["historical_2026"]
    fleet = {item["type"]: item for item in region["fleet"]}
    river_cost = float(region["delivered_fact_tons"]) * float(fleet["RIVER_STANDARD"]["tariff_rub_per_ton"]) / 1e6
    aviation_cost = float(history.get("fact_emergency_aviation_cost_mln_rub") or (
        float(history["fact_emergency_aviation_flights"]) * float(fleet["AVIATION_AN26"]["cost_per_flight_rub"]) / 1e6))
    winter_cost = float(history["fact_emergency_winter_road_tons"]) * float(fleet["WINTER_ROAD"]["tariff_rub_per_ton"]) / 1e6
    fact_cost = river_cost + aviation_cost + winter_cost
    factual_final_unmet = max(0.0, float(region["planned_tons"]) - float(region["delivered_fact_tons"])
                               - float(history["fact_emergency_aviation_tons"])
                               - float(history["fact_emergency_winter_road_tons"]))
    # ASSUMPTION: категория остаточного недовоза не дана, применяем меньший штраф второй категории.
    factual_penalty = factual_final_unmet * float(region["navigation_constraints"]["unmet_cat2_penalty_rub_per_ton"]) / 1e6
    factual_generalized_cost = fact_cost + factual_penalty
    baseline, days, failed, source = _rolling_plan(region, 14)
    optimistic, _, optimistic_failed, optimistic_source = _rolling_plan(region, 21)
    fact_flights = int(history["fact_emergency_aviation_flights"])
    return {
        "region_id": region["region_id"], "region_name": region["name"],
        "as_was_2026": {"summary_ru": history["summary"], "planned_tons": region["planned_tons"],
                        "river_delivered_tons": region["delivered_fact_tons"],
                        "river_completion_pct": region["fact_completion_pct"],
                        "shortfall_tons": history["fact_shortfall_tons"],
                        "emergency_aviation_tons": history["fact_emergency_aviation_tons"],
                        "emergency_aviation_flights": fact_flights,
                        "emergency_aviation_cost_mln_rub": round(aviation_cost, 3),
                        "estimated_total_cost_mln_rub": round(fact_cost, 3),
                        "generalized_total_cost_mln_rub": round(factual_generalized_cost, 3),
                        "unmet_penalty_mln_rub": round(factual_penalty, 3),
                        "extra_emergency_cost_mln_rub": round(aviation_cost + winter_cost, 3),
                        "climate_dead_gap_days": history.get("climate_dead_gap_days", history["dead_gap_days"]),
                        "logistics_cutoff_gap_days": history.get("logistics_cutoff_gap_days", history["dead_gap_days"]),
                        "field_provenance": history.get("field_provenance", {}), "provenance": "MODEL",
                        "provenance_notes": history["provenance_notes"]},
        "baseline_scenario": to_dict(baseline), "optimistic_scenario": to_dict(optimistic),
        "deltas": {"baseline_cost_saving_mln_rub": round(factual_generalized_cost - baseline.summary.total_cost_mln_rub, 3),
                   "optimistic_cost_saving_mln_rub": round(factual_generalized_cost - optimistic.summary.total_cost_mln_rub, 3),
                   "cost_comparison_basis_ru": "Транспорт и одинаковый модельный штраф за недовоз в обоих сценариях",
                   "baseline_aviation_cost_saving_mln_rub": round(aviation_cost - baseline.summary.aviation_tons * float(fleet["AVIATION_AN26"]["cost_per_flight_rub"]) / float(fleet["AVIATION_AN26"]["capacity_tons"]) / 1e6, 3),
                   "optimistic_aviation_cost_saving_mln_rub": round(aviation_cost - optimistic.summary.aviation_tons * float(fleet["AVIATION_AN26"]["cost_per_flight_rub"]) / float(fleet["AVIATION_AN26"]["capacity_tons"]) / 1e6, 3),
                   "baseline_avia_flights_avoided": fact_flights - baseline.summary.aviation_flights_count,
                   "optimistic_avia_flights_avoided": fact_flights - optimistic.summary.aviation_flights_count,
                   "cat1_completion_baseline_pct": baseline.summary.cat1_completion_pct,
                   "cat1_timely_baseline_pct": baseline.summary.cat1_timely_pre_freeze_pct,
                   "cat1_completion_optimistic_pct": optimistic.summary.cat1_completion_pct,
                   "cat1_timely_optimistic_pct": optimistic.summary.cat1_timely_pre_freeze_pct,
                   "demurrage_saving_baseline_mln_rub": baseline.fleet_metrics.demurrage_saving_mln_rub,
                   "demurrage_saving_optimistic_mln_rub": optimistic.fleet_metrics.demurrage_saving_mln_rub,
                   "provenance": "MODEL"},
        "rolling_days": days, "failed_trips": failed, "actual_depth_source": source,
        "optimistic_failed_trips": optimistic_failed, "optimistic_actual_depth_source": optimistic_source,
    }
