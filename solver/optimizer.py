from __future__ import annotations

import math
import warnings
from datetime import date, timedelta
from typing import Any

from solver.forecast_stub import build_stub_forecast
from solver.lp_engine import LPResult, Shipment, optimize
from solver.models import CorporateFleetMetrics, CounterfactualImpact, CounterfactualReport, RerouteAction, ReroutePlan, RerouteRequest, RerouteSummary

_STUB_WARNING_EMITTED = False


def _decision_date(region: dict[str, Any], req: RerouteRequest) -> date:
    if req.as_of_date:
        return date.fromisoformat(req.as_of_date)
    return date.fromisoformat(region["historical_2026"]["disruption_date"]) - timedelta(days=req.early_warning_days)


def _forecast(region: dict[str, Any], req: RerouteRequest, forecast: dict[str, Any] | None) -> dict[str, Any]:
    global _STUB_WARNING_EMITTED
    if forecast is None:
        from ml.forecast_model import build_region_forecast

        forecast = build_region_forecast(region, water_drop_cm=req.water_drop_cm,
                                         as_of_date=_decision_date(region, req).isoformat())
    if any(not item.get("route") for item in forecast.get("nodes", [])) or not forecast.get("nodes"):
        if not _STUB_WARNING_EMITTED:
            warnings.warn("Прогноз не содержит route; используется solver.forecast_stub", RuntimeWarning, stacklevel=2)
            _STUB_WARNING_EMITTED = True
        return build_stub_forecast(region, req.water_drop_cm, _decision_date(region, req).isoformat())
    return forecast


def _action(region: dict[str, Any], shipment: Shipment, decision: date) -> RerouteAction:
    node = next(item for item in region["nodes"] if item["id"] == shipment.node_id)
    ukc = int(region["navigation_constraints"]["under_keel_clearance_cm"])
    labels = {"ACCELERATE_RIVER": "Речной рейс", "PARTIAL_LOAD": "Недогруз судна",
              "LIGHTERAGE": "Лихтеровка", "WINTER_ROAD": "Автозимник",
              "AVIATION_LAST_RESORT": "Авиамост", "UNMET_DEMAND": "Недовоз"}
    mode = shipment.mode
    measure = ("PARTIAL_LOAD" if shipment.load_fraction < 1.0 - 1e-6 else "ACCELERATE_RIVER") if mode == "RIVER_STANDARD" else (
        "LIGHTERAGE" if mode == "LIGHTERAGE_BARGE" else "AVIATION_LAST_RESORT" if mode == "AVIATION_AN26" else mode)
    depth = min((float(item["depth_p05_cm"]) for item in shipment.passage_checks), default=0.0)
    required = max((float(item["required_cm"]) for item in shipment.passage_checks), default=0.0)
    departure = shipment.departure_date.isoformat() if shipment.departure_date else None
    arrival = shipment.arrival_date.isoformat() if shipment.arrival_date else None
    if shipment.passage_checks:
        explanation = (f"Отправление {departure}, прибытие {arrival}: {shipment.tons:.1f} т, "
                       f"загрузка {shipment.load_fraction:.2f}, минимум p05 {depth:.1f} см, "
                       f"нужно {required:.1f} см, стоимость {shipment.cost_rub / 1e6:.2f} млн ₽. "
                       f"Проверено участков: {len(shipment.passage_checks)}.")
    else:
        explanation = (f"{shipment.tons:.1f} т с {departure or 'без даты'}; "
                       f"стоимость {shipment.cost_rub / 1e6:.2f} млн ₽; режим {labels[measure]}.")
    return RerouteAction(
        node_id=shipment.node_id, node_name=node["name"], river=node["river"], measure_type=measure,
        measure_label_ru=labels[measure], cargo_category=shipment.category, tons=round(shipment.tons, 5),
        cost_mln_rub=round(shipment.cost_rub / 1e6, 6),
        lead_time_days=max(0, (shipment.arrival_date - decision).days) if shipment.arrival_date else 0,
        physical_depth_cm=math.floor(depth + 1e-6), required_draft_cm=math.floor(required + 1e-6),
        under_keel_clearance_cm=ukc if shipment.passage_checks else 0, explanation_ru=explanation,
        departure_date=departure, arrival_date=arrival, load_fraction=round(shipment.load_fraction, 6),
        passage_checks=[dict(item) for item in shipment.passage_checks], provenance="MODEL",
    )


def _summary(region: dict[str, Any], result: LPResult) -> RerouteSummary:
    total = sum(float(node[f"demand_cat{category}_tons"]) for node in region["nodes"] for category in (1, 2))
    cat1 = sum(float(node["demand_cat1_tons"]) for node in region["nodes"])
    unmet = sum(item.tons for item in result.shipments if item.mode == "UNMET_DEMAND")
    unmet_cat1 = sum(item.tons for item in result.shipments if item.mode == "UNMET_DEMAND" and item.category == 1)
    freeze = date.fromisoformat(region["historical_2026"]["freeze_up_date"])
    timely = sum(item.tons for item in result.shipments if item.category == 1 and item.mode != "UNMET_DEMAND"
                 and item.arrival_date is not None and item.arrival_date <= freeze)
    avia_capacity = next(float(item["capacity_tons"]) for item in region["fleet"] if item["type"] == "AVIATION_AN26")
    flights = sum(math.ceil(max(0.0, sum(item.tons for item in result.shipments if item.node_id == node["id"]
                                        and item.mode == "AVIATION_AN26") - 1e-8) / avia_capacity) for node in region["nodes"])
    return RerouteSummary(
        total_planned_tons=round(total, 5), delivered_tons=round(total - unmet, 5),
        completion_pct=round(100 * (total - unmet) / total, 5) if total else 100.0,
        unmet_tons=round(unmet, 5), unmet_cat2_tons=round(unmet - unmet_cat1, 5),
        cat1_planned_tons=round(cat1, 5), cat1_delivered_tons=round(cat1 - unmet_cat1, 5),
        cat1_completion_pct=round(100 * (cat1 - unmet_cat1) / cat1, 5) if cat1 else 100.0,
        cat1_timely_pre_freeze_tons=round(timely, 5),
        cat1_timely_pre_freeze_pct=round(100 * timely / cat1, 5) if cat1 else 100.0,
        transport_cost_mln_rub=round(result.transport_rub / 1e6, 6),
        unmet_penalty_mln_rub=round(result.penalty_rub / 1e6, 6),
        risk_penalty_mln_rub=round(max(0.0, result.objective_rub - result.transport_rub - result.penalty_rub) / 1e6, 6),
        total_cost_mln_rub=round(result.objective_rub / 1e6, 6),
        accelerated_river_tons=round(sum(item.tons for item in result.shipments if item.mode == "RIVER_STANDARD"), 5),
        lighterage_tons=round(sum(item.tons for item in result.shipments if item.mode == "LIGHTERAGE_BARGE"), 5),
        winter_road_tons=round(sum(item.tons for item in result.shipments if item.mode == "WINTER_ROAD"), 5),
        aviation_tons=round(sum(item.tons for item in result.shipments if item.mode == "AVIATION_AN26"), 5),
        aviation_flights_count=flights, provenance="MODEL",
    )


def _fleet_metrics(region: dict[str, Any], result: LPResult) -> CorporateFleetMetrics:
    fleet = {item["type"]: item for item in region["fleet"]}
    vessel_days = loaded_days = 0.0
    for shipment in result.shipments:
        if shipment.mode not in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
            continue
        vessel = fleet[shipment.mode]
        node = next(item for item in region["nodes"] if item["id"] == shipment.node_id)
        transit = float(node["river_transit_days"] if shipment.mode == "RIVER_STANDARD" else node["lighterage_transit_days"])
        days = (2 * transit + float(vessel.get("loading_days", 2))) * shipment.tons / (
            float(vessel["capacity_tons"]) * shipment.load_fraction)
        vessel_days += days
        loaded_days += days * shipment.load_fraction
    rate = int(region["carrier"]["demurrage_rate_rub_per_day"])
    standard = fleet["RIVER_STANDARD"]
    factual_vessel_days = 0.0
    factual_load_fraction = float(region["carrier"]["base_load_factor_pct"]) / 100.0
    for node in region["nodes"]:
        factual_vessel_days += (float(node.get("delivered_fact_tons", 0.0))
                                * (2 * float(node["river_transit_days"]) + float(standard.get("loading_days", 2)))
                                / (float(standard["capacity_tons"]) * factual_load_fraction))
    saved_vessel_days = max(0.0, factual_vessel_days - vessel_days)
    return CorporateFleetMetrics(
        carrier_name=region["carrier"]["name"], demurrage_rate_rub_per_day=rate,
        saved_vessel_days=round(saved_vessel_days, 4),
        demurrage_saving_mln_rub=round(saved_vessel_days * rate / 1e6, 6),
        fleet_load_factor_pct=round(100 * loaded_days / vessel_days, 4) if vessel_days else 0.0,
        cost_basis_ru=(f"Факт: {factual_vessel_days:.1f} судо-суток; план LP: {vessel_days:.1f}; "
                       f"ставка {rate} ₽/сут."),
        provenance="MODEL",
    )


def solve_reroute(region: dict[str, Any], req: RerouteRequest, forecast: dict[str, Any] | None = None,
                  with_counterfactuals: bool = True) -> ReroutePlan:
    decision = _decision_date(region, req)
    fc = _forecast(region, req, forecast)
    result = optimize(region, fc, decision, req.allow_lighterage, req.allow_winter_road)
    plan = ReroutePlan(region_id=region["region_id"], region_name=region["name"], scenario=req.scenario,
                       forecast_coupled=True, request=req, summary=_summary(region, result),
                       fleet_metrics=_fleet_metrics(region, result),
                       actions=[_action(region, item, decision) for item in result.shipments])
    if with_counterfactuals:
        plan.counterfactuals = compute_counterfactuals(region, req, fc, plan).levers
    return plan


def compute_counterfactuals(region: dict[str, Any], req: RerouteRequest,
                            forecast: dict[str, Any] | None = None,
                            base_plan: ReroutePlan | None = None) -> CounterfactualReport:
    base = base_plan or solve_reroute(region, req, forecast, with_counterfactuals=False)
    fc = _forecast(region, req, forecast)
    decision = _decision_date(region, req)
    scenarios: list[tuple[str, str, dict[str, Any]]] = [
        ("no_forecast", "Климатология вместо прогноза", {"forecast": build_stub_forecast(region, req.water_drop_cm, decision.isoformat())}),
        ("no_partial_load", "Без недогруза", {"permit_partial": False}),
        ("no_lighterage", "Без лихтеровки", {"allow_lighterage": False}),
        ("no_winter_deferral", "Без зимника", {"allow_winter_road": False}),
    ]
    for warning_days in (3, 7, 21):
        shifted = req.model_copy(update={"early_warning_days": warning_days, "as_of_date": None})
        shifted_decision = _decision_date(region, shifted)
        scenarios.append((f"warning_{warning_days}d", f"Предупреждение за {warning_days} суток",
                          {"forecast": build_stub_forecast(region, req.water_drop_cm, shifted_decision.isoformat()),
                           "decision": shifted_decision}))
    if req.water_drop_cm < 120:
        added_drop = min(120, req.water_drop_cm + 20)
        scenarios.append(("water_drop_cm", f"Просадка воды {added_drop} см",
                          {"forecast": build_stub_forecast(region, added_drop, decision.isoformat())}))
    levers: list[CounterfactualImpact] = []
    for key, title, overrides in scenarios:
        alternate = optimize(region, overrides.get("forecast", fc), overrides.get("decision", decision),
                             overrides.get("allow_lighterage", req.allow_lighterage),
                             overrides.get("allow_winter_road", req.allow_winter_road),
                             overrides.get("permit_partial", True))
        summary = _summary(region, alternate)
        delta = summary.total_cost_mln_rub - base.summary.total_cost_mln_rub
        flight_delta = summary.aviation_flights_count - base.summary.aviation_flights_count
        levers.append(CounterfactualImpact(
            id=key, lever=key, title_ru=title, label_ru=title, counterfactual_label_ru=title,
            cost_saving_mln_rub=round(delta, 6), cost_delta_mln_rub=round(delta, 6),
            avia_flights_saved=flight_delta, aviation_flights_delta=flight_delta,
            avia_tons_saved=round(summary.aviation_tons - base.summary.aviation_tons, 5),
            unmet_tons_delta=round(summary.unmet_tons - base.summary.unmet_tons, 5),
            counterfactual_cost_mln_rub=summary.total_cost_mln_rub,
            direction="saving" if delta >= 0 else "disruption_cost",
            explanation_ru=(f"{title}: стоимость {summary.total_cost_mln_rub:.2f} млн ₽ против "
                            f"{base.summary.total_cost_mln_rub:.2f} млн ₽; разница {delta:+.2f} млн ₽, "
                            f"рейсов {flight_delta:+d}."), provenance="MODEL"))
    return CounterfactualReport(region_id=region["region_id"], scenario=req.scenario,
                                base_summary=base.summary, fleet_metrics=base.fleet_metrics, levers=levers)


def compare_2026_retrospective(region: dict[str, Any]) -> dict[str, Any]:
    from solver.rolling import compare_region_rolling

    return compare_region_rolling(region)
