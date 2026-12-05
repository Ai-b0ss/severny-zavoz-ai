from __future__ import annotations

import math
from dataclasses import dataclass, field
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
# ASSUMPTION: риск сезонной кривой без вероятности из модели.
DEFAULT_SEASON_RISK = 0.25
# Горизонт дневного слоя прогноза (сут): только здесь p05 даётся по дням и проверка прохода жёсткая.
# Дальше (декады, сезон) — мягкое ограничение с ценой риска (§4.1 архитектуры v3).
DAILY_HORIZON_DAYS = 14
# ASSUMPTION: если порожний возврат за горизонтом не пройдёт, судно ждёт воды около одного транзита.
EMPTY_RETURN_WAIT_TRANSITS = 1.0
# ASSUMPTION: ставка простоя судна, если в конфиге нет carrier.demurrage_rate_rub_per_day.
DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY = 220_000.0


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
    return_passage_checks: tuple[dict[str, Any], ...] = ()
    return_depth_cm: float = 0.0
    required_empty_draft_cm: float = 0.0


@dataclass(frozen=True)
class LPResult:
    shipments: tuple[Shipment, ...]
    objective_rub: float
    transport_rub: float
    penalty_rub: float
    n_vars: int = 0
    n_constraints: int = 0
    duals: dict[str, Any] = field(default_factory=dict)
    rejected_modes: tuple[dict[str, Any], ...] = ()
    node_mode_stats: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)


def _vessel_hull_cm(vessel: dict[str, Any], ukc_cm: int) -> float:
    if vessel.get("draft_hull_cm") is not None:
        return float(vessel["draft_hull_cm"])
    return max(float(vessel.get("draft_empty_cm", 0)) + 1.0, float(vessel["draft_loaded_cm"]) - ukc_cm)


def required_depth_cm(vessel: dict[str, Any], fraction: float, ukc_cm: int) -> float:
    hull = _vessel_hull_cm(vessel, ukc_cm)
    empty = float(vessel["draft_empty_cm"])
    return empty + fraction * (hull - empty) + ukc_cm


def required_empty_depth_cm(vessel: dict[str, Any], ukc_cm: int) -> float:
    return float(vessel["draft_empty_cm"]) + ukc_cm


def _segment_lookup_maps(
    route: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, dict[str, Any]], list[tuple[date, date, dict[str, Any]]], dict[str, dict[str, Any]], dict[str, Any] | None]]:
    prepared = []
    for segment in route:
        days_map = {row["date"]: row for row in segment.get("days", [])}
        decades_list = [
            (date.fromisoformat(row["start"]), date.fromisoformat(row["end"]), row)
            for row in segment.get("decades", [])
        ]
        season_rows = segment.get("season_curve", [])
        season_map = {row["date"]: row for row in season_rows}
        fallback_tail = season_rows[-1] if season_rows else (
            segment["decades"][-1] if segment.get("decades") else (
                segment["days"][-1] if segment.get("days") else None
            )
        )
        prepared.append((segment, days_map, decades_list, season_map, fallback_tail))
    return prepared


def _depth_at_fast(
    segment: dict[str, Any],
    days_map: dict[str, dict[str, Any]],
    decades_list: list[tuple[date, date, dict[str, Any]]],
    season_map: dict[str, dict[str, Any]],
    fallback_tail: dict[str, Any] | None,
    passage_date: date,
    issued: date,
    mode: str,
    default_season_risk: float,
) -> tuple[float, float]:
    horizon = (passage_date - issued).days
    risk_field = "p_below_lgt_draft" if mode == "LIGHTERAGE_BARGE" else "p_below_std_draft"
    iso = passage_date.isoformat()
    if horizon <= 14:
        row = days_map.get(iso)
        if row is None and horizon <= 0 and segment.get("days"):
            row = segment["days"][0]
        if row is None:
            raise ValueError(f"Нет дневной глубины для участка {segment['segment_id']} на {passage_date}")
        return float(row["depth_p05_cm"]), float(row.get(risk_field, 0.0))
    if horizon <= 60:
        for start_d, end_d, row in decades_list:
            if start_d <= passage_date <= end_d:
                return float(row["min_depth_p05_cm"]), float(row.get(risk_field, 0.0))
        if fallback_tail is not None:
            depth = float(fallback_tail.get("depth_p05_cm", fallback_tail.get("min_depth_p05_cm", 0.0)))
            return depth, float(fallback_tail.get(risk_field, default_season_risk))
        raise ValueError(f"Нет декадной глубины для участка {segment['segment_id']} на {passage_date}")
    row = season_map.get(iso)
    if row is not None:
        return float(row["depth_p05_cm"]), float(row.get(risk_field, default_season_risk))
    if fallback_tail is not None:
        depth = float(fallback_tail.get("depth_p05_cm", fallback_tail.get("min_depth_p05_cm", 0.0)))
        return depth, float(fallback_tail.get(risk_field, default_season_risk))
    raise ValueError(f"Нет сезонной глубины для участка {segment['segment_id']} на {passage_date}")


def _passage(
    route: list[dict[str, Any]],
    vessel: dict[str, Any],
    departure: date,
    issued: date,
    ukc_cm: int,
    permit_partial: bool,
    minimum_load_fraction: float = F_MIN,
    default_season_risk: float = DEFAULT_SEASON_RISK,
) -> tuple[float, tuple[dict[str, Any], ...], float]:
    """Check outbound loaded passage on every route segment at departure + transit_offset_days."""
    prepared = _segment_lookup_maps(route)
    fraction, checks, _, risk, _, _, _, _ = _passage_with_return(
        prepared,
        vessel,
        departure,
        issued,
        ukc_cm,
        permit_partial,
        transit_days=None,
        loading_days=int(vessel.get("loading_days") or DEFAULT_LOADING_DAYS),
        minimum_load_fraction=minimum_load_fraction,
        default_season_risk=default_season_risk,
    )
    return fraction, checks, risk


def _passage_with_return(
    prepared_route: list[tuple[dict[str, Any], dict[str, dict[str, Any]], list[tuple[date, date, dict[str, Any]]], dict[str, dict[str, Any]], dict[str, Any] | None]],
    vessel: dict[str, Any],
    departure: date,
    issued: date,
    ukc_cm: int,
    permit_partial: bool,
    transit_days: int | None,
    loading_days: int,
    minimum_load_fraction: float = F_MIN,
    default_season_risk: float = DEFAULT_SEASON_RISK,
) -> tuple[float, tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], float, str | None, float, float, float]:
    """Check outbound loaded passage (p05 + partial load) AND empty return passage (p05 >= empty + UKC).

    Return date for segment s: departure + transit_days + loading_days + (transit_days - offset_s).
    Empty-return checks inside the daily horizon (≤ DAILY_HORIZON_DAYS from issue) are hard; beyond it
    the forecast has only decade minima / the season curve, so the check is advisory (``binding: False``)
    and its risk ``p_below`` is returned for pricing. The returned return depth is the minimum over the
    binding evidence for this route: binding return checks, or — when the whole return leg is beyond the
    horizon — the loaded passage checks of the same segments (which already exceed the empty draft).
    """
    checks: list[dict[str, Any]] = []
    margin = float("inf")
    maximum_risk = 0.0
    empty_req = required_empty_depth_cm(vessel, ukc_cm)
    hull = _vessel_hull_cm(vessel, ukc_cm)
    span = hull - float(vessel["draft_empty_cm"])
    if span <= 0:
        raise ValueError(f"Неверная осадка судна {vessel['type']}: draft_hull_cm <= draft_empty_cm")

    min_out_depth = float("inf")
    for seg, days_map, decades_list, season_map, fallback_tail in prepared_route:
        offset = int(seg["transit_offset_days"])
        passage_date = departure + timedelta(days=offset)
        depth, risk = _depth_at_fast(
            seg, days_map, decades_list, season_map, fallback_tail,
            passage_date, issued, vessel["type"], default_season_risk,
        )
        min_out_depth = min(min_out_depth, depth)
        margin = min(margin, (math.floor(depth) - empty_req) / span)
        if (passage_date - issued).days > 14:
            maximum_risk = max(maximum_risk, risk)
        checks.append(
            {
                "segment_id": seg["segment_id"],
                "date": passage_date.isoformat(),
                "depth_p05_cm": depth,
                "required_cm": 0.0,
            }
        )

    fraction = min(1.0, max(0.0, margin))
    if not permit_partial and fraction < 1.0 - 1e-8:
        return 0.0, (), (), 0.0, "LOADED_DRAFT_BLOCKED", min_out_depth, 0.0, 0.0
    if fraction < minimum_load_fraction - 1e-8:
        return 0.0, (), (), 0.0, "LOADED_DRAFT_BLOCKED", min_out_depth, 0.0, 0.0

    required = required_depth_cm(vessel, fraction, ukc_cm)
    for check in checks:
        check["required_cm"] = round(required, 4)

    # Empty return passage check on p05 at d + transit + loading + (transit - offset)
    return_checks: list[dict[str, Any]] = []
    min_ret_depth = float("inf")
    return_risk = 0.0
    if transit_days is not None:
        for seg, days_map, decades_list, season_map, fallback_tail in reversed(prepared_route):
            offset = int(seg["transit_offset_days"])
            return_offset = transit_days + loading_days + max(0, transit_days - offset)
            return_date = departure + timedelta(days=return_offset)
            # p_below of the 190-cm (barge) draft bounds the probability to miss the lower empty draft.
            ret_depth, ret_risk = _depth_at_fast(
                seg, days_map, decades_list, season_map, fallback_tail,
                return_date, issued, "LIGHTERAGE_BARGE", default_season_risk,
            )
            binding = (return_date - issued).days <= DAILY_HORIZON_DAYS
            if binding:
                min_ret_depth = min(min_ret_depth, ret_depth)
                if math.floor(ret_depth) + 1e-8 < empty_req:
                    return 0.0, (), (), 0.0, "EMPTY_RETURN_DRAFT_BLOCKED", min_out_depth, min_ret_depth, 0.0
            else:
                return_risk = max(return_risk, ret_risk)
            return_checks.append(
                {
                    "segment_id": seg["segment_id"],
                    "date": return_date.isoformat(),
                    "depth_p05_cm": ret_depth,
                    "required_cm": round(empty_req, 4),
                    "binding": binding,
                }
            )
        if min_ret_depth == float("inf"):
            # Whole empty leg beyond the daily horizon: binding evidence = loaded passage of the same route.
            min_ret_depth = min_out_depth
    else:
        min_ret_depth = min_out_depth

    return (
        fraction,
        tuple(checks),
        tuple(return_checks),
        maximum_risk,
        None,
        min_out_depth,
        min_ret_depth,
        return_risk,
    )


def _vessels_count_for_mode(
    region: dict[str, Any], vessel: dict[str, Any], mode: str
) -> float:
    explicit = vessel.get("vessels_count")
    if explicit is not None and float(explicit) > 0:
        return float(explicit)
    carrier = region.get("carrier") or {}
    if mode == "RIVER_STANDARD":
        return float(carrier.get("affected_vessels_count") or DEFAULT_VESSELS_COUNT)
    if mode == "LIGHTERAGE_BARGE":
        max_cap = float(vessel.get("max_seasonal_capacity_tons") or 0.0)
        cap = max(1.0, float(vessel.get("capacity_tons") or 500.0))
        if max_cap > 0:
            # ASSUMPTION: оценка числа лихтерных барж из сезонного лимита при ~3 рейсах за сезон.
            return float(max(4, math.ceil(max_cap / (cap * 3.0))))
        return float(max(2, int(carrier.get("affected_vessels_count") or 4) // 3))
    return float(DEFAULT_VESSELS_COUNT)


def optimize(
    region: dict[str, Any],
    forecast: dict[str, Any],
    decision_date: date,
    allow_lighterage: bool = True,
    allow_winter_road: bool = True,
    permit_partial: bool = True,
    demand_override: dict[tuple[str, int], float] | None = None,
    lighterage_cap_override: float | None = None,
    excluded_actions: list[str] | None = None,
    node_caps: dict[str, dict[str, float]] | None = None,
) -> LPResult:
    """Solve the multi-day LP.

    ``lighterage_cap_override`` — remaining seasonal barge capacity (the daily retrospective passes
    ``max_seasonal_capacity_tons`` minus tonnage already dispatched, so the seasonal limit is not
    renewed every day).
    """
    fleet = {item["type"]: item for item in region["fleet"]}
    for name in ("RIVER_STANDARD", "LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26"):
        if name not in fleet:
            raise ValueError(f"Нет обязательного типа флота {name}")

    for node in region["nodes"]:
        for category in (1, 2):
            raw = float(node[f"demand_cat{category}_tons"])
            if not math.isfinite(raw) or raw < 0.0:
                raise ValueError(f"Узел {node.get('id')}: некорректный спрос кат. {category}: {raw!r}")
    if not region.get("nodes"):
        raise ValueError("Список узлов региона пуст")
    for item in fleet.values():
        for key in ("tariff_rub_per_ton", "capacity_tons"):
            if item.get(key) is not None and not math.isfinite(float(item[key])):
                raise ValueError(f"Флот {item['type']}: нечисловое значение {key}")
        if item.get("capacity_tons") is not None and float(item["capacity_tons"]) <= 0.0:
            raise ValueError(f"Флот {item['type']}: capacity_tons должен быть > 0")
        if item.get("tariff_rub_per_ton") is not None and float(item["tariff_rub_per_ton"]) < 0.0:
            raise ValueError(f"Флот {item['type']}: tariff_rub_per_ton не может быть отрицательным")
        if item.get("max_seasonal_capacity_tons") is not None and float(item["max_seasonal_capacity_tons"]) < 0.0:
            raise ValueError(f"Флот {item['type']}: max_seasonal_capacity_tons не может быть отрицательным")
        if item.get("loading_days") is not None and float(item["loading_days"]) < 0.0:
            raise ValueError(f"Флот {item['type']}: loading_days не может быть отрицательным")

    forecast_nodes = {item["node_id"]: item for item in forecast["nodes"]}
    issued = date.fromisoformat(forecast["as_of_date"])
    freeze = date.fromisoformat(forecast["freeze_up_forecast"]["p10"])
    freeze_by_river = forecast.get("freeze_up_by_river") or {}
    history = region.get("historical_2026") or {}
    winter_open = date.fromisoformat(str(history.get("winter_road_open_date", "2027-01-15")))
    nav_start_str = str(history.get("navigation_start_date", decision_date.isoformat()))
    constraints = region.get("navigation_constraints") or {}
    ukc_cm = int(constraints.get("under_keel_clearance_cm", 15))
    cat2_penalty = float(constraints.get("unmet_cat2_penalty_rub_per_ton", 120_000.0))
    cat1_penalty = float(constraints.get("unmet_cat1_penalty_rub_per_ton", CAT1_UNMET_PENALTY_RUB_PER_TON))
    minimum_load_fraction = float(constraints.get("minimum_load_fraction", F_MIN))
    default_season_risk = float(constraints.get("seasonal_risk_probability", DEFAULT_SEASON_RISK))
    if not 0 < minimum_load_fraction <= 1:
        raise ValueError("navigation_constraints.minimum_load_fraction должен быть в (0, 1]")
    if not 0 <= default_season_risk <= 1:
        raise ValueError("navigation_constraints.seasonal_risk_probability должен быть в [0, 1]")
    perishable_share = float(constraints.get("cat1_perishable_aviation_share", 0.025))
    if not 0.0 <= perishable_share <= 1.0:
        raise ValueError("navigation_constraints.cat1_perishable_aviation_share должен быть в [0, 1]")
    if ukc_cm < 0:
        raise ValueError("navigation_constraints.under_keel_clearance_cm не может быть отрицательным")
    demurrage_rate = float(
        (region.get("carrier") or {}).get("demurrage_rate_rub_per_day", DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY)
    )

    variables: list[dict[str, Any]] = []
    demand_rows: dict[tuple[str, int], float] = {}
    daily_rows: dict[tuple[str, date], float] = {}
    rejected_modes: list[dict[str, Any]] = []
    node_mode_stats: dict[tuple[str, str], dict[str, Any]] = {}
    total_demand_all = 0.0

    for node in region["nodes"]:
        node_id = node["id"]
        if node_id not in forecast_nodes or not forecast_nodes[node_id].get("route"):
            raise ValueError(f"Нет прогноза маршрута для узла {node_id}")
        prepared_route = _segment_lookup_maps(forecast_nodes[node_id]["route"])
        ready = max(decision_date, date.fromisoformat(str(node.get("cargo_ready_date", nav_start_str))))
        # ML #9: ледостав по реке узла (если присутствует в прогнозе), иначе общий ранний p10.
        node_freeze_entry = freeze_by_river.get(str(node.get("river", "")))
        node_freeze = (
            date.fromisoformat(str(node_freeze_entry["p10"]))
            if isinstance(node_freeze_entry, dict) and node_freeze_entry.get("p10")
            else freeze
        )

        # Precompute feasible passages per (node, mode) once across categories 1 and 2
        passages_by_mode: dict[str, list[dict[str, Any]]] = {}
        for mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
            vessel = fleet[mode]
            transit = int(node["river_transit_days"] if mode == "RIVER_STANDARD" else node["lighterage_transit_days"])
            loading = int(vessel.get("loading_days") or DEFAULT_LOADING_DAYS)
            empty_req = required_empty_depth_cm(vessel, ukc_cm)
            min_loaded_req = required_depth_cm(vessel, minimum_load_fraction if permit_partial else 1.0, ukc_cm)
            if mode == "LIGHTERAGE_BARGE" and not allow_lighterage:
                passages_by_mode[mode] = []
                rejected_modes.append(
                    {
                        "node_id": node_id,
                        "node_name": node["name"],
                        "mode": mode,
                        "reason_code": "DISABLED_BY_REQUEST",
                        "available_depth_cm": 0,
                        "required_depth_cm": int(math.ceil(min_loaded_req)),
                    }
                )
                node_mode_stats[(node_id, mode)] = {"feasible_days": 0, "max_fraction": 0.0, "min_return_depth": 0.0}
                continue

            last_departure = node_freeze - timedelta(days=transit)
            feasible: list[dict[str, Any]] = []
            best_out_depth = 0.0
            best_ret_depth = 0.0
            saw_loaded_block = False
            saw_return_block = False
            current = ready
            while current <= last_departure:
                fraction, checks, ret_checks, risk, block_reason, min_out, min_ret, ret_risk = _passage_with_return(
                    prepared_route,
                    vessel,
                    current,
                    issued,
                    ukc_cm,
                    permit_partial,
                    transit_days=transit,
                    loading_days=loading,
                    minimum_load_fraction=minimum_load_fraction,
                    default_season_risk=default_season_risk,
                )
                best_out_depth = max(best_out_depth, min_out)
                if min_ret > 0:
                    best_ret_depth = max(best_ret_depth, min_ret)
                if fraction > 0.0:
                    feasible.append(
                        {
                            "date": current,
                            "arrival": current + timedelta(days=transit),
                            "fraction": fraction,
                            "checks": checks,
                            "return_checks": ret_checks,
                            "return_depth": min_ret,
                            "risk": risk,
                            "return_risk": ret_risk,
                        }
                    )
                elif block_reason == "EMPTY_RETURN_DRAFT_BLOCKED":
                    saw_return_block = True
                elif block_reason == "LOADED_DRAFT_BLOCKED":
                    saw_loaded_block = True
                current += timedelta(days=1)

            passages_by_mode[mode] = feasible
            node_mode_stats[(node_id, mode)] = {
                "feasible_days": len(feasible),
                "max_fraction": max((p["fraction"] for p in feasible), default=0.0),
                "min_return_depth": min((p["return_depth"] for p in feasible), default=best_ret_depth),
                "best_out_depth": best_out_depth,
            }
            if not feasible:
                if saw_return_block and not saw_loaded_block:
                    code = "EMPTY_RETURN_DRAFT_BLOCKED"
                    avail_cm = int(math.floor(best_ret_depth))
                    req_cm = int(math.ceil(empty_req))
                elif saw_return_block and best_out_depth >= min_loaded_req:
                    code = "EMPTY_RETURN_DRAFT_BLOCKED"
                    avail_cm = int(math.floor(best_ret_depth))
                    req_cm = int(math.ceil(empty_req))
                else:
                    code = "LOADED_DRAFT_BLOCKED"
                    avail_cm = int(math.floor(best_out_depth))
                    req_cm = int(math.ceil(min_loaded_req))
                rejected_modes.append(
                    {
                        "node_id": node_id,
                        "node_name": node["name"],
                        "mode": mode,
                        "reason_code": code,
                        "available_depth_cm": max(0, avail_cm),
                        "required_depth_cm": max(0, req_cm),
                    }
                )

        if not allow_winter_road:
            rejected_modes.append(
                {
                    "node_id": node_id,
                    "node_name": node["name"],
                    "mode": "WINTER_ROAD",
                    "reason_code": "DISABLED_BY_REQUEST",
                    "available_depth_cm": 0,
                    "required_depth_cm": 0,
                }
            )

        for category in (1, 2):
            if demand_override is not None:
                demand = float(demand_override.get((node_id, category), 0.0))
                if not math.isfinite(demand):
                    raise ValueError(f"Узел {node_id}: нечисловой остаток спроса кат. {category}")
                demand = max(0.0, demand)
            else:
                demand = max(0.0, float(node[f"demand_cat{category}_tons"]))
            demand_rows[(node_id, category)] = demand
            total_demand_all += demand
            for mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
                feasible = passages_by_mode[mode]
                if not feasible:
                    continue
                vessel = fleet[mode]
                transit = int(node["river_transit_days"] if mode == "RIVER_STANDARD" else node["lighterage_transit_days"])
                capacity = float(vessel["capacity_tons"])
                loading = float(vessel.get("loading_days") or DEFAULT_LOADING_DAYS)
                cycle_days = 2 * transit + loading
                vessels_cnt = _vessels_count_for_mode(region, vessel, mode)
                tariff = float(vessel["tariff_rub_per_ton"])
                avia_tariff = float(fleet["AVIATION_AN26"]["tariff_rub_per_ton"])
                winter_tariff = float(fleet["WINTER_ROAD"]["tariff_rub_per_ton"])
                # ASSUMPTION (R4 #9 + Zone B #7): при срыве прохода запасной тариф — авиация для кат. 1
                # (скоропорт); для кат. 2 — min(авиация, зимник) при разрешённом зимнике, иначе min(авиация, штраф).
                if category == 1:
                    fallback = avia_tariff
                elif allow_winter_road:
                    fallback = min(avia_tariff, winter_tariff)
                else:
                    fallback = min(avia_tariff, cat2_penalty)
                empty_req = required_empty_depth_cm(vessel, ukc_cm)
                for p in feasible:
                    current = p["date"]
                    fraction = p["fraction"]
                    # Флот как поток судо-суток: рейс узла n с загрузкой f занимает судно на цикл
                    # 2*transit_n + loading; в день отправления суммарно ≤ vessels_count судо-циклов.
                    daily_rows[(mode, current)] = vessels_cnt
                    # ASSUMPTION: приоритет 411-ФЗ — грузы 1-й категории отгружаются раньше 2-й при равной цене.
                    priority_tie = (10.0 if category == 1 else 1.0) * EARLY_DISPATCH_TIE_BREAK_RUB_PER_TON_DAY
                    # Advisory empty return beyond the daily horizon: expected idle time of the vessel
                    # (p_below × wait ≈ one transit × demurrage) per ton carried.
                    return_risk_cost = (
                        p["return_risk"] * EMPTY_RETURN_WAIT_TRANSITS * transit * demurrage_rate
                        / (capacity * fraction)
                    )
                    effective_tariff = tariff / fraction
                    cost = (
                        effective_tariff
                        + p["risk"] * max(0.0, fallback - effective_tariff)
                        + return_risk_cost
                        + (current - decision_date).days * priority_tie
                    )
                    variables.append(
                        {
                            "node": node_id,
                            "category": category,
                            "mode": mode,
                            "date": current,
                            "arrival": p["arrival"],
                            "fraction": fraction,
                            "checks": p["checks"],
                            "return_checks": p["return_checks"],
                            "return_depth": p["return_depth"],
                            "empty_req": empty_req,
                            "cost": cost,
                            "transport_cost": tariff / fraction,
                            "daily_coef": cycle_days / (fraction * capacity),
                            "upper": None,
                        }
                    )
            if allow_winter_road:
                variables.append(
                    {
                        "node": node_id,
                        "category": category,
                        "mode": "WINTER_ROAD",
                        "date": winter_open,
                        "arrival": winter_open,
                        "fraction": 1.0,
                        "checks": (),
                        "return_checks": (),
                        "return_depth": 0.0,
                        "empty_req": 0.0,
                        "cost": float(fleet["WINTER_ROAD"]["tariff_rub_per_ton"]),
                        "transport_cost": float(fleet["WINTER_ROAD"]["tariff_rub_per_ton"]),
                        "daily_coef": 0.0,
                        "upper": demand * (1.0 - perishable_share) if category == 1 else None,
                    }
                )
            # Guard: zero aircraft capacity must not divide by zero (API rejects it with 422 upstream).
            avia_cap = max(0.1, float(fleet["AVIATION_AN26"]["capacity_tons"]))
            avia_flight_cost = float(
                fleet["AVIATION_AN26"].get(
                    "cost_per_flight_rub",
                    float(fleet["AVIATION_AN26"]["tariff_rub_per_ton"]) * avia_cap,
                )
            )
            avia_unit_cost = avia_flight_cost / avia_cap
            variables.append(
                {
                    "node": node_id,
                    "category": category,
                    "mode": "AVIATION_AN26",
                    "date": decision_date,
                    "arrival": decision_date,
                    "fraction": 1.0,
                    "checks": (),
                    "return_checks": (),
                    "return_depth": 0.0,
                    "empty_req": 0.0,
                    "cost": avia_unit_cost,
                    "transport_cost": avia_unit_cost,
                    "daily_coef": 0.0,
                    "upper": None,
                }
            )
            variables.append(
                {
                    "node": node_id,
                    "category": category,
                    "mode": "UNMET_DEMAND",
                    "date": None,
                    "arrival": None,
                    "fraction": 1.0,
                    "checks": (),
                    "return_checks": (),
                    "return_depth": 0.0,
                    "empty_req": 0.0,
                    "cost": cat1_penalty if category == 1 else cat2_penalty,
                    "transport_cost": 0.0,
                    "daily_coef": 0.0,
                    "upper": None,
                }
            )

    # Optional HITL overrides (excluded_actions & node_caps)
    def _var_measure(v: dict[str, Any]) -> str:
        m = v["mode"]
        if m == "RIVER_STANDARD":
            return "PARTIAL_LOAD" if float(v.get("fraction", 1.0)) < 1.0 - 1e-6 else "ACCELERATE_RIVER"
        if m == "LIGHTERAGE_BARGE":
            return "LIGHTERAGE"
        if m == "WINTER_ROAD":
            return "WINTER_ROAD"
        if m == "AVIATION_AN26":
            return "AVIATION_LAST_RESORT"
        return "UNMET_DEMAND"

    if excluded_actions:
        excl_set = {str(x).strip().upper() for x in excluded_actions if str(x).strip()}
        node_names_by_id = {str(n["id"]): str(n["name"]) for n in region["nodes"]}
        recorded_rej: set[tuple[str, str]] = set()
        for v in variables:
            if v["mode"] == "UNMET_DEMAND":
                continue
            meas = _var_measure(v)
            nid_u = str(v["node"]).upper()
            cat_s = str(v["category"])
            meas_aliases = {meas, "ACCELERATE_RIVER"} if meas == "PARTIAL_LOAD" else {meas}
            if nid_u in excl_set or any(
                key in excl_set
                for m_name in meas_aliases
                for key in (m_name, f"{nid_u}:{m_name}", f"{nid_u}:{m_name}:{cat_s}")
            ):
                v["upper"] = 0.0
                rk = (str(v["node"]), str(v["mode"]))
                if rk not in recorded_rej and (nid_u in excl_set or any(
                    key in excl_set for m_name in meas_aliases for key in (m_name, f"{nid_u}:{m_name}")
                )):
                    recorded_rej.add(rk)
                    rejected_modes.append(
                        {
                            "node_id": str(v["node"]),
                            "node_name": node_names_by_id.get(str(v["node"]), str(v["node"])),
                            "mode": str(v["mode"]),
                            "reason_code": "DISABLED_BY_REQUEST",
                            "available_depth_cm": 0,
                            "required_depth_cm": 0,
                        }
                    )

    row_keys = list(demand_rows)
    row_key_idx = {key: idx for idx, key in enumerate(row_keys)}
    eq = lil_matrix((len(row_keys), len(variables)), dtype=float)
    for index, variable in enumerate(variables):
        eq[row_key_idx[(variable["node"], variable["category"])], index] = 1.0

    upper_rows: list[tuple[str, Any]] = [("daily", key) for key in daily_rows]
    upper_rows.extend(("season", mode) for mode in ("LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26"))
    cap_specs: list[tuple[str, str, float]] = []
    if node_caps:
        for nid, measures in node_caps.items():
            for m_key, cap_val in measures.items():
                cap_specs.append((str(nid), str(m_key).strip().upper(), max(0.0, float(cap_val))))
                upper_rows.append(("node_cap", (str(nid), str(m_key).strip().upper())))
    upper_row_idx = {row: idx for idx, row in enumerate(upper_rows)}
    upper = lil_matrix((len(upper_rows), len(variables)), dtype=float)
    bounds = [0.0] * len(upper_rows)
    for row_index, (kind, key) in enumerate(upper_rows):
        if kind == "daily":
            bounds[row_index] = daily_rows[key]
        elif kind == "node_cap":
            bounds[row_index] = next(c for n_id, mk, c in cap_specs if (n_id, mk) == key)
        elif key == "LIGHTERAGE_BARGE":
            lgt_cap = float(fleet[key].get("max_seasonal_capacity_tons", 0.0))
            if lighterage_cap_override is not None:
                lgt_cap = max(0.0, min(lgt_cap, float(lighterage_cap_override)))
            bounds[row_index] = lgt_cap
        elif key == "WINTER_ROAD":
            # ASSUMPTION: если сезонный лимит зимника не задан (подключаемый регион), он покрывает спрос.
            raw_wcap = fleet[key].get("max_seasonal_capacity_tons")
            bounds[row_index] = float(raw_wcap) if raw_wcap is not None else max(0.0, total_demand_all)
        else:
            dead_gap = int(history.get("dead_gap_days", 90))
            max_daily_fl = int(fleet[key].get("max_daily_flights", 4))
            flights = max_daily_fl * dead_gap
            # ASSUMPTION: резерв по одному слоту на узел покрывает округление ceil после LP.
            bounds[row_index] = max(0, flights - len(region["nodes"])) * float(fleet[key]["capacity_tons"])

    for column, variable in enumerate(variables):
        if cap_specs and variable["mode"] != "UNMET_DEMAND":
            meas = _var_measure(variable)
            meas_aliases = {meas, "ACCELERATE_RIVER"} if meas == "PARTIAL_LOAD" else {meas}
            for m_name in meas_aliases:
                cap_row = upper_row_idx.get(("node_cap", (str(variable["node"]), m_name)))
                if cap_row is not None:
                    upper[cap_row, column] = 1.0
        mode = variable["mode"]
        if mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
            d_idx = upper_row_idx.get(("daily", (mode, variable["date"])))
            if d_idx is not None:
                upper[d_idx, column] = variable["daily_coef"]
        s_idx = upper_row_idx.get(("season", mode))
        if s_idx is not None:
            upper[s_idx, column] = 1.0

    result = linprog(
        np.array([variable["cost"] for variable in variables], dtype=float),
        A_ub=upper.tocsr(),
        b_ub=np.array(bounds, dtype=float),
        A_eq=eq.tocsr(),
        b_eq=np.array(list(demand_rows.values()), dtype=float),
        bounds=[(0.0, variable["upper"]) for variable in variables],
        method="highs",
        options={
            "presolve": True,
            "primal_feasibility_tolerance": 1e-7,
            "dual_feasibility_tolerance": 1e-7,
        },
    )
    if not result.success:
        raise RuntimeError(f"LP не нашёл план: {result.message}")

    # Extract HiGHS dual shadow prices for explain layer
    duals = _extract_lp_duals(
        region=region,
        variables=variables,
        row_keys=row_keys,
        upper_rows=upper_rows,
        upper_row_idx=upper_row_idx,
        bounds=bounds,
        result=result,
    )

    shipments: list[Shipment] = []
    transport = penalty = 0.0
    for variable, amount in zip(variables, result.x):
        if amount <= 1e-6:
            continue
        base_cost = float(amount) * variable["transport_cost"]
        transport += base_cost
        if variable["mode"] == "UNMET_DEMAND":
            penalty += float(amount) * variable["cost"]
        shipments.append(
            Shipment(
                node_id=variable["node"],
                category=variable["category"],
                mode=variable["mode"],
                tons=float(amount),
                cost_rub=base_cost,
                departure_date=variable["date"],
                arrival_date=variable["arrival"],
                load_fraction=variable["fraction"],
                passage_checks=variable["checks"],
                return_passage_checks=variable["return_checks"],
                return_depth_cm=variable["return_depth"],
                required_empty_draft_cm=variable["empty_req"],
            )
        )

    aircraft = fleet["AVIATION_AN26"]
    flight_capacity = max(0.1, float(aircraft["capacity_tons"]))
    flight_cost = float(
        aircraft.get("cost_per_flight_rub", float(aircraft["tariff_rub_per_ton"]) * flight_capacity)
    )
    flight_rounding_cost = 0.0
    for node in region["nodes"]:
        node_tons = sum(
            item.tons for item in shipments if item.mode == "AVIATION_AN26" and item.node_id == node["id"]
        )
        if node_tons > 1e-8:
            flight_rounding_cost += (
                math.ceil((node_tons - 1e-8) / flight_capacity) * flight_cost
                - node_tons * flight_cost / flight_capacity
            )
    transport += flight_rounding_cost
    return LPResult(
        shipments=tuple(shipments),
        objective_rub=float(result.fun) + flight_rounding_cost,
        transport_rub=transport,
        penalty_rub=penalty,
        n_vars=len(variables),
        n_constraints=len(row_keys) + len(upper_rows),
        duals=duals,
        rejected_modes=tuple(rejected_modes),
        node_mode_stats=node_mode_stats,
    )


def _extract_lp_duals(
    region: dict[str, Any],
    variables: list[dict[str, Any]],
    row_keys: list[tuple[str, int]],
    upper_rows: list[tuple[str, Any]],
    upper_row_idx: dict[tuple[str, Any], int],
    bounds: list[float],
    result: Any,
) -> dict[str, Any]:
    ineq_marginals = getattr(getattr(result, "ineqlin", None), "marginals", None)
    ineq_residuals = getattr(getattr(result, "ineqlin", None), "residual", None)
    eq_marginals = getattr(getattr(result, "eqlin", None), "marginals", None)
    upper_marginals = getattr(getattr(result, "upper", None), "marginals", None)

    node_names = {n["id"]: n["name"] for n in region["nodes"]}
    duals: dict[str, Any] = {
        "expedite_window_caps": [],
        "dead_gap_411fz": [],
        "node_cat1_marginals": [],
    }

    if ineq_marginals is not None and ineq_residuals is not None:
        lgt_idx = upper_row_idx.get(("season", "LIGHTERAGE_BARGE"))
        if lgt_idx is not None:
            sp = max(0.0, -float(ineq_marginals[lgt_idx]))
            slack = max(0.0, float(ineq_residuals[lgt_idx]))
            duals["lighterage_fleet_capacity"] = {
                "shadow_price_rub": sp,
                "slack": slack,
                "is_binding": slack <= 1e-3 and bounds[lgt_idx] > 0.0,
            }

        # Aggregate standard river daily vessel-cycle shadow prices across binding departure days
        # Строка дня d: Σ x·cycle/(f·cap) ≤ N_d (судов в работе). Её двойственная — ₽ за +1 судно в день d;
        # сумма по дням = ₽ за +1 судно на весь горизонт решения (R4 #6), отдельно — максимум за день.
        std_sp_total = 0.0
        std_sp_max_day = 0.0
        std_active_days = 0
        std_slack_min = float("inf")
        std_binding = False
        for row_idx, (kind, key) in enumerate(upper_rows):
            if kind == "daily" and key[0] == "RIVER_STANDARD":
                sp = max(0.0, -float(ineq_marginals[row_idx]))
                slack = max(0.0, float(ineq_residuals[row_idx]))
                std_slack_min = min(std_slack_min, slack)
                if slack <= 1e-4 or sp > 1e-3:
                    std_binding = True
                    std_sp_total += sp
                    if sp > 1e-3:
                        std_active_days += 1
                        std_sp_max_day = max(std_sp_max_day, sp)
        if std_slack_min < float("inf"):
            duals["standard_fleet_vessel_days"] = {
                "shadow_price_rub": std_sp_total,
                "max_day_shadow_price_rub": std_sp_max_day,
                "active_days": std_active_days,
                "slack": 0.0 if std_binding else std_slack_min,
                "is_binding": std_binding,
            }

    if upper_marginals is not None:
        for col_idx, var in enumerate(variables):
            if var["mode"] == "WINTER_ROAD" and var["category"] == 1 and var["upper"] is not None:
                sp = max(0.0, -float(upper_marginals[col_idx]))
                slack = max(0.0, float(var["upper"]) - float(result.x[col_idx]))
                duals["dead_gap_411fz"].append(
                    {
                        "node_id": var["node"],
                        "node_name": node_names.get(var["node"], var["node"]),
                        "shadow_price_rub": sp,
                        "slack": slack,
                        "is_binding": slack <= 1e-3 and float(var["upper"]) > 0.0 and sp > 1e-3,
                    }
                )

    if eq_marginals is not None:
        for idx, (nid, cat) in enumerate(row_keys):
            if cat == 1:
                mc = max(0.0, float(eq_marginals[idx]))
                duals["node_cat1_marginals"].append(
                    {
                        "node_id": nid,
                        "node_name": node_names.get(nid, nid),
                        "shadow_price_rub": mc,
                    }
                )

    return duals
