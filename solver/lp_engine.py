from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


# ASSUMPTION: рейс с меньшей загрузкой не выпускается из-за операционных потерь.
F_MIN = 0.35
# ASSUMPTION: цена недовоза первой категории выше самой дорогой доставки.
CAT1_UNMET_PENALTY_RUB_PER_TON = 2_000_000.0
# ASSUMPTION: при равной цене выбираем более раннее отправление.
EARLY_DISPATCH_TIE_BREAK_RUB_PER_TON_DAY = 0.01
# ASSUMPTION: если в конфиге нет числа судов, используется одно судно.
DEFAULT_VESSELS_COUNT = 1
# ASSUMPTION: если в конфиге нет времени погрузки, берём двое суток.
DEFAULT_LOADING_DAYS = 2
# ASSUMPTION: сезонная ёмкость зимника без поля ограничена нулём.
DEFAULT_WINTER_CAPACITY_TONS = 0.0
# ASSUMPTION: риск сезонной кривой без вероятности из модели.
DEFAULT_SEASON_RISK = 0.25


@dataclass(frozen=True)
class Shipment:
    node_id: str
    category: int
    mode: str
    tons: float
    cost_rub: float
    departure_date: date | None
    arrival_date: date | None
    load_fraction: float
    passage_checks: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class LPResult:
    shipments: tuple[Shipment, ...]
    objective_rub: float
    transport_rub: float
    penalty_rub: float


def required_depth_cm(vessel: dict[str, Any], fraction: float, ukc_cm: int) -> float:
    return float(vessel["draft_empty_cm"]) + fraction * (
        float(vessel["draft_hull_cm"]) - float(vessel["draft_empty_cm"])
    ) + ukc_cm


def _depth_at(segment: dict[str, Any], passage_date: date, issued: date, mode: str,
              default_season_risk: float) -> tuple[float, float]:
    horizon = (passage_date - issued).days
    risk_field = "p_below_lgt_draft" if mode == "LIGHTERAGE_BARGE" else "p_below_std_draft"
    if horizon <= 14:
        values = {row["date"]: row for row in segment.get("days", [])}
        row = values.get(passage_date.isoformat())
        if row is None:
            raise ValueError(f"Нет дневной глубины для участка {segment['segment_id']} на {passage_date}")
        return float(row["depth_p05_cm"]), float(row.get(risk_field, 0.0))
    if horizon <= 60:
        for row in segment.get("decades", []):
            if date.fromisoformat(row["start"]) <= passage_date <= date.fromisoformat(row["end"]):
                return float(row["min_depth_p05_cm"]), float(row.get(risk_field, 0.0))
        raise ValueError(f"Нет декадной глубины для участка {segment['segment_id']} на {passage_date}")
    values = {row["date"]: row for row in segment.get("season_curve", [])}
    row = values.get(passage_date.isoformat())
    if row is None:
        raise ValueError(f"Нет сезонной глубины для участка {segment['segment_id']} на {passage_date}")
    return float(row["depth_p05_cm"]), float(row.get(risk_field, default_season_risk))


def _passage(
    route: list[dict[str, Any]], vessel: dict[str, Any], departure: date,
    issued: date, ukc_cm: int, permit_partial: bool, minimum_load_fraction: float = F_MIN,
    default_season_risk: float = DEFAULT_SEASON_RISK,
) -> tuple[float, tuple[dict[str, Any], ...], float]:
    checks: list[dict[str, Any]] = []
    margin = float("inf")
    maximum_risk = 0.0
    empty = float(vessel["draft_empty_cm"]) + ukc_cm
    span = float(vessel["draft_hull_cm"]) - float(vessel["draft_empty_cm"])
    if span <= 0:
        raise ValueError(f"Неверная осадка судна {vessel['type']}: draft_hull_cm <= draft_empty_cm")
    for segment in route:
        passage_date = departure + timedelta(days=int(segment["transit_offset_days"]))
        depth, risk = _depth_at(segment, passage_date, issued, vessel["type"], default_season_risk)
        margin = min(margin, (math.floor(depth) - empty) / span)
        if (passage_date - issued).days > 14:
            maximum_risk = max(maximum_risk, risk)
        checks.append({"segment_id": segment["segment_id"], "date": passage_date.isoformat(),
                       "depth_p05_cm": depth, "required_cm": 0.0})
    fraction = min(1.0, max(0.0, margin))
    if not permit_partial and fraction < 1.0 - 1e-8:
        return 0.0, (), 0.0
    if fraction < minimum_load_fraction - 1e-8:
        return 0.0, (), 0.0
    required = required_depth_cm(vessel, fraction, ukc_cm)
    for check in checks:
        check["required_cm"] = round(required, 4)
    return fraction, tuple(checks), maximum_risk


def optimize(
    region: dict[str, Any], forecast: dict[str, Any], decision_date: date,
    allow_lighterage: bool = True, allow_winter_road: bool = True,
    permit_partial: bool = True,
) -> LPResult:
    fleet = {item["type"]: item for item in region["fleet"]}
    for name in ("RIVER_STANDARD", "LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26"):
        if name not in fleet:
            raise ValueError(f"Нет обязательного типа флота {name}")
    forecast_nodes = {item["node_id"]: item for item in forecast["nodes"]}
    issued = date.fromisoformat(forecast["as_of_date"])
    freeze = date.fromisoformat(forecast["freeze_up_forecast"]["p10"])
    winter_open = date.fromisoformat(region["historical_2026"]["winter_road_open_date"])
    ukc_cm = int(region["navigation_constraints"]["under_keel_clearance_cm"])
    constraints = region["navigation_constraints"]
    cat2_penalty = float(constraints["unmet_cat2_penalty_rub_per_ton"])
    cat1_penalty = float(constraints.get("unmet_cat1_penalty_rub_per_ton", CAT1_UNMET_PENALTY_RUB_PER_TON))
    minimum_load_fraction = float(constraints.get("minimum_load_fraction", F_MIN))
    default_season_risk = float(constraints.get("seasonal_risk_probability", DEFAULT_SEASON_RISK))
    if not 0 < minimum_load_fraction <= 1:
        raise ValueError("navigation_constraints.minimum_load_fraction должен быть в (0, 1]")
    if not 0 <= default_season_risk <= 1:
        raise ValueError("navigation_constraints.seasonal_risk_probability должен быть в [0, 1]")
    perishable_share = float(constraints["cat1_perishable_aviation_share"])

    variables: list[dict[str, Any]] = []
    demand_rows: dict[tuple[str, int], float] = {}
    daily_rows: dict[tuple[str, date], float] = {}
    for node in region["nodes"]:
        node_id = node["id"]
        if node_id not in forecast_nodes or not forecast_nodes[node_id].get("route"):
            raise ValueError(f"Нет прогноза маршрута для узла {node_id}")
        route = forecast_nodes[node_id]["route"]
        ready = max(decision_date, date.fromisoformat(node.get("cargo_ready_date", region["historical_2026"]["navigation_start_date"])))
        for category in (1, 2):
            demand = float(node[f"demand_cat{category}_tons"])
            demand_rows[(node_id, category)] = demand
            for mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
                if mode == "LIGHTERAGE_BARGE" and not allow_lighterage:
                    continue
                vessel = fleet[mode]
                transit = int(node["river_transit_days"] if mode == "RIVER_STANDARD" else node["lighterage_transit_days"])
                last_departure = freeze - timedelta(days=transit)
                current = ready
                while current <= last_departure:
                    fraction, checks, risk = _passage(route, vessel, current, issued, ukc_cm, permit_partial,
                                                     minimum_load_fraction, default_season_risk)
                    if fraction:
                        capacity = float(vessel["capacity_tons"])
                        # Флот как поток судо-суток: рейс узла n с загрузкой f занимает судно на цикл
                        # 2*transit_n + loading; в день отправления суммарно ≤ vessels_count судо-циклов.
                        # Это обобщает «vessels*capacity/cycle» на узлы с разным плечом (раньше ёмкость дня
                        # перезаписывалась плечом последнего узла).
                        cycle_days = 2 * transit + float(vessel.get("loading_days") or DEFAULT_LOADING_DAYS)
                        daily_rows[(mode, current)] = float(vessel.get("vessels_count") or DEFAULT_VESSELS_COUNT)
                        tariff = float(vessel["tariff_rub_per_ton"])
                        fallback = float(fleet["AVIATION_AN26"]["tariff_rub_per_ton"])
                        cost = tariff / fraction + risk * max(0.0, fallback - tariff) + (
                            current - decision_date).days * EARLY_DISPATCH_TIE_BREAK_RUB_PER_TON_DAY
                        variables.append({"node": node_id, "category": category, "mode": mode,
                                          "date": current, "arrival": current + timedelta(days=transit),
                                          "fraction": fraction, "checks": checks, "cost": cost,
                                          "transport_cost": tariff / fraction,
                                          "daily_coef": cycle_days / (fraction * capacity),
                                          "upper": None})
                    current += timedelta(days=1)
            if allow_winter_road:
                variables.append({"node": node_id, "category": category, "mode": "WINTER_ROAD",
                                  "date": winter_open, "arrival": winter_open, "fraction": 1.0, "checks": (),
                                  "cost": float(fleet["WINTER_ROAD"]["tariff_rub_per_ton"]),
                                  "transport_cost": float(fleet["WINTER_ROAD"]["tariff_rub_per_ton"]),
                                  "daily_coef": 0.0, "upper": demand * (1.0 - perishable_share) if category == 1 else None})
            variables.append({"node": node_id, "category": category, "mode": "AVIATION_AN26",
                              "date": decision_date, "arrival": decision_date, "fraction": 1.0, "checks": (),
                              "cost": float(fleet["AVIATION_AN26"]["cost_per_flight_rub"]) / float(fleet["AVIATION_AN26"]["capacity_tons"]),
                              "transport_cost": float(fleet["AVIATION_AN26"]["cost_per_flight_rub"]) / float(fleet["AVIATION_AN26"]["capacity_tons"]),
                              "daily_coef": 0.0, "upper": None})
            variables.append({"node": node_id, "category": category, "mode": "UNMET_DEMAND",
                              "date": None, "arrival": None, "fraction": 1.0, "checks": (),
                              "cost": cat1_penalty if category == 1 else cat2_penalty,
                              "transport_cost": 0.0, "daily_coef": 0.0, "upper": None})

    row_keys = list(demand_rows)
    eq = lil_matrix((len(row_keys), len(variables)), dtype=float)
    for index, variable in enumerate(variables):
        eq[row_keys.index((variable["node"], variable["category"])), index] = 1.0
    upper_rows: list[tuple[str, Any]] = [("daily", key) for key in daily_rows]
    upper_rows.extend(("season", mode) for mode in ("LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26"))
    upper = lil_matrix((len(upper_rows), len(variables)), dtype=float)
    bounds = [0.0] * len(upper_rows)
    for row_index, (kind, key) in enumerate(upper_rows):
        if kind == "daily":
            bounds[row_index] = daily_rows[key]
        elif key == "LIGHTERAGE_BARGE":
            bounds[row_index] = float(fleet[key].get("max_seasonal_capacity_tons", 0.0))
        elif key == "WINTER_ROAD":
            bounds[row_index] = float(fleet[key].get("max_seasonal_capacity_tons", DEFAULT_WINTER_CAPACITY_TONS))
        else:
            flights = int(fleet[key]["max_daily_flights"]) * int(region["historical_2026"]["dead_gap_days"])
            # ASSUMPTION: резерв по одному слоту на узел покрывает округление ceil после LP.
            bounds[row_index] = max(0, flights - len(region["nodes"])) * float(fleet[key]["capacity_tons"])
        for column, variable in enumerate(variables):
            if kind == "daily" and (variable["mode"], variable["date"]) == key:
                upper[row_index, column] = variable["daily_coef"]
            elif kind == "season" and variable["mode"] == key:
                upper[row_index, column] = 1.0
    result = linprog(
        np.array([variable["cost"] for variable in variables]), A_ub=upper.tocsr(), b_ub=bounds,
        A_eq=eq.tocsr(), b_eq=np.array(list(demand_rows.values())),
        bounds=[(0.0, variable["upper"]) for variable in variables], method="highs",
        options={"presolve": True, "primal_feasibility_tolerance": 1e-7, "dual_feasibility_tolerance": 1e-7},
    )
    if not result.success:
        raise RuntimeError(f"LP не нашёл план: {result.message}")
    shipments: list[Shipment] = []
    transport = penalty = 0.0
    for variable, amount in zip(variables, result.x):
        if amount <= 1e-6:
            continue
        base_cost = float(amount) * variable["transport_cost"]
        transport += base_cost
        if variable["mode"] == "UNMET_DEMAND":
            penalty += float(amount) * variable["cost"]
        shipments.append(Shipment(variable["node"], variable["category"], variable["mode"],
                                  float(amount), base_cost, variable["date"], variable["arrival"],
                                  variable["fraction"], variable["checks"]))
    aircraft = fleet["AVIATION_AN26"]
    flight_capacity = float(aircraft["capacity_tons"])
    flight_cost = float(aircraft["cost_per_flight_rub"])
    flight_rounding_cost = 0.0
    for node in region["nodes"]:
        node_tons = sum(item.tons for item in shipments if item.mode == "AVIATION_AN26" and item.node_id == node["id"])
        if node_tons > 1e-8:
            flight_rounding_cost += math.ceil((node_tons - 1e-8) / flight_capacity) * flight_cost - node_tons * flight_cost / flight_capacity
    transport += flight_rounding_cost
    return LPResult(tuple(shipments), float(result.fun) + flight_rounding_cost, transport, penalty)
