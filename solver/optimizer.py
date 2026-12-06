"""Unified multi-day, multi-segment HiGHS LP solver + explainability layer.

Core optimization (`solver/lp_engine.py`):
- Deterministic SciPy HiGHS LP over departure days and ordered route segments.
- Hard physical draft constraints on BOTH outbound loaded passage (conservative p05
  with linear partial-load fraction f in [F_MIN, 1.0]) AND empty return passage
  (conservative p05 >= draft_empty_cm + UKC on return passage dates) -> 0 groundings.
- Remaining seasonal demand at decision date (F19) via cached daily rolling trajectory.
- Integer voyage/flight counters rounded up (`ceil`), aviation cost rounded to integer flights.

Product & explainability layer (`solver/explain.py`):
- Exact HiGHS LP dual shadow prices + deterministic +1 cm shoal finite difference.
- 4-scenario counterfactual ablations, relative +/-20% modal tariff robustness,
  per-node risk profiles, rejected measures, and fail-closed MandateGuard diagnostics.
- 100% region-agnostic: zero hardcoded basin IDs; all parameters read from region config.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
import warnings
from datetime import date, timedelta
from typing import Any

from ml.forecast_model import build_region_forecast
from solver.explain import (
    build_shadow_prices,
    compute_counterfactuals as _compute_counterfactuals_impl,
    compute_robustness,
    compute_shadow_prices,
    explain_pareto_strategy,
    extract_lp_dual_items,
)
from solver.forecast_stub import build_stub_forecast
from solver.lp_engine import (
    LPResult,
    Shipment,
    optimize,
    required_depth_cm,
    required_empty_depth_cm,
)
from solver.models import (
    WATER_VESSEL_MEASURES,
    BudgetInfo,
    CorporateFleetMetrics,
    ObjectiveResult,
    CounterfactualReport,
    HitlRiskTier,
    NodeRiskProfile,
    ParetoStrategy,
    RejectedMeasure,
    RerouteAction,
    ReroutePlan,
    RerouteRequest,
    RerouteSummary,
    Slo411fzStatus,
    SolverDiagnostics,
    to_dict,
)
from solver.rolling import compare_region_rolling, get_already_delivered

_STUB_WARNING_EMITTED = False

# Steady-state shallow-water estuarine wind-setdown physical constants (Stage 2)
WIND_DRAG_COEFF_CD: float = 2.6e-3
AIR_DENSITY_KG_M3: float = 1.25
ESTUARY_WATER_DENSITY_KG_M3: float = 1005.0
GRAVITY_M_S2: float = 9.81
MAX_WIND_SETDOWN_CM: int = 120

ESTUARINE_BAR_PROFILES: dict[str, dict[str, float]] = {
    "yana": {
        "bar_fetch_km": 25.0,
        "mean_bar_depth_m": 3.15,
        "offshore_direction_deg": 180.0,
    },
    "indigirka": {
        "bar_fetch_km": 28.0,
        "mean_bar_depth_m": 2.85,
        "offshore_direction_deg": 170.0,
    },
    "default_arctic_bar": {
        "bar_fetch_km": 25.0,
        "mean_bar_depth_m": 3.0,
        "offshore_direction_deg": 180.0,
    },
}

_NON_ESTUARINE_INLAND_RIVER_TOKENS: tuple[str, ...] = (
    "тунгуск",
    "tunguska",
    "вилюй",
    "vilyuy",
    "алдан",
    "aldan",
    "витим",
    "vitim",
    "ангара",
    "angara",
)

_BAR_RU_RE = re.compile(r"(?:^|[_\-\s/«\"(])бар(?:а|у|ом|е|ы)?(?:$|[_\-\s/»\",.)])")
_BAR_EN_RE = re.compile(r"(?:^|[_\-\s/(])bar(?:$|[_\-\s/,.)])")
_ESTUARY_EXTRA_TOKENS: tuple[str, ...] = (
    "estuar",
    "эстуар",
    "нижнеянск",
    "русское устье",
    "табор",
    "mouth",
    "delta",
    "дельт",
)


def _match_estuary_profile_key(
    river: str,
    node_id: str,
    node_name: str = "",
    limiting_shoal: str = "",
) -> str:
    combined = f"{river} {node_id} {node_name} {limiting_shoal}".lower()
    if "яна" in combined or "yana" in combined:
        return "yana"
    if "индигирк" in combined or "indigirka" in combined:
        return "indigirka"
    return "default_arctic_bar"


def is_estuarine_bar_node(
    river: str,
    node_id: str,
    *,
    node_name: str = "",
    limiting_shoal: str = "",
    explicit_flag: bool | None = None,
    node_storm_surge_cm: int = 0,
) -> bool:
    """Determine whether a node is an Arctic estuarine bar subject to wind setdown."""
    if explicit_flag is not None:
        return bool(explicit_flag)
    if node_storm_surge_cm > 0:
        return True
    river_l = str(river or "").lower()
    if any(tok in river_l for tok in _NON_ESTUARINE_INLAND_RIVER_TOKENS):
        return False
    node_text = f"{node_id} {node_name} {limiting_shoal}".lower()
    if _BAR_RU_RE.search(node_text) or _BAR_EN_RE.search(node_text):
        return True
    return any(tok in node_text for tok in _ESTUARY_EXTRA_TOKENS)


def compute_wind_setdown_cm(
    river: str,
    node_id: str,
    wind_speed_ms: float,
    wind_direction_deg: float = 180.0,
    bar_fetch_km: float | None = None,
    mean_bar_depth_m: float | None = None,
    *,
    offshore_direction_deg: float | None = None,
    is_estuary_bar: bool | None = None,
    node_name: str = "",
    limiting_shoal: str = "",
    node_storm_surge_cm: int = 0,
) -> int:
    """Compute steady-state shallow-water estuarine wind setdown (cm).

    Physics (1D steady-state shallow-water wind-stress balance):
        Delta_h [m] = C_d * (rho_a / rho_w) * (L_fetch / (g * H)) * U^2
                      * max(0, cos(theta - theta_offshore))

    Offshore winds (southerly-to-southeasterly on Laptev / East Siberian Arctic estuaries)
    blow water seawards and reduce bar depth. Onshore winds strictly return 0 cm so
    navigable depth is NEVER artificially inflated. Non-estuarine inland rivers and calm
    winds (wind_speed_ms <= 0) always return 0 cm. Clamped to [0, MAX_WIND_SETDOWN_CM].
    """
    if not math.isfinite(wind_speed_ms) or wind_speed_ms <= 0.0:
        return 0
    if not math.isfinite(wind_direction_deg):
        return 0

    estuarine = is_estuarine_bar_node(
        river=river,
        node_id=node_id,
        node_name=node_name,
        limiting_shoal=limiting_shoal,
        explicit_flag=is_estuary_bar,
        node_storm_surge_cm=node_storm_surge_cm,
    )
    if not estuarine:
        return 0

    profile_key = _match_estuary_profile_key(river, node_id, node_name, limiting_shoal)
    profile = ESTUARINE_BAR_PROFILES[profile_key]

    fetch_km = float(bar_fetch_km) if bar_fetch_km is not None else profile["bar_fetch_km"]
    depth_m = float(mean_bar_depth_m) if mean_bar_depth_m is not None else profile["mean_bar_depth_m"]
    theta_offshore = (
        float(offshore_direction_deg)
        if offshore_direction_deg is not None
        else profile["offshore_direction_deg"]
    )
    if not (math.isfinite(fetch_km) and fetch_km > 0.0 and math.isfinite(depth_m) and depth_m > 0.0):
        return 0

    angle_rad = math.radians(float(wind_direction_deg) - theta_offshore)
    offshore_cos = max(0.0, math.cos(angle_rad))
    if offshore_cos <= 0.0:
        return 0

    fetch_m = fetch_km * 1000.0
    delta_h_m = (
        WIND_DRAG_COEFF_CD
        * (AIR_DENSITY_KG_M3 / ESTUARY_WATER_DENSITY_KG_M3)
        * (fetch_m / (GRAVITY_M_S2 * depth_m))
        * (float(wind_speed_ms) ** 2)
        * offshore_cos
    )
    delta_h_cm = int(round(delta_h_m * 100.0))
    return max(0, min(MAX_WIND_SETDOWN_CM, delta_h_cm))


def compute_nonhydro_capacity_factors(
    region: dict[str, Any],
    fuel_shortage_pct: float = 0.0,
    vessel_breakdown_count: int = 0,
) -> tuple[float, float, float]:
    """Compute (vessel_factor, fuel_factor, water_capacity_factor) in [0.0, 1.0].

    - vessel_factor = max(0, affected_vessels_count - vessel_breakdown_count) / affected_vessels_count
    - fuel_factor   = 1.0 - clamp(fuel_shortage_pct, 0, 80) / 100.0
    - water_capacity_factor = vessel_factor * fuel_factor
    """
    carrier_cfg = region.get("carrier", {})
    n_vessels = max(1, int(carrier_cfg.get("affected_vessels_count", 15)))
    bd = max(0, int(vessel_breakdown_count))
    vessel_factor = max(0.0, float(n_vessels - bd) / float(n_vessels))
    fuel_pct = min(80.0, max(0.0, float(fuel_shortage_pct)))
    fuel_factor = 1.0 - (fuel_pct / 100.0)
    water_factor = vessel_factor * fuel_factor
    return vessel_factor, fuel_factor, water_factor


def _node_wind_setdown_map(
    region: dict[str, Any],
    req: RerouteRequest,
) -> dict[str, int]:
    if req.wind_speed_ms <= 0.0:
        return {}
    result: dict[str, int] = {}
    for node in region.get("nodes", []):
        nid = str(node["id"])
        ws = compute_wind_setdown_cm(
            river=str(node.get("river", "")),
            node_id=nid,
            wind_speed_ms=req.wind_speed_ms,
            wind_direction_deg=req.wind_direction_deg,
            bar_fetch_km=node.get("bar_fetch_km"),
            mean_bar_depth_m=node.get("mean_bar_depth_m"),
            offshore_direction_deg=node.get("offshore_direction_deg"),
            is_estuary_bar=node.get("is_estuary_bar"),
            node_name=str(node.get("name", "")),
            limiting_shoal=str(node.get("limiting_shoal", "")),
            node_storm_surge_cm=int(node.get("storm_surge_cm", 0) or 0),
        )
        if ws > 0:
            result[nid] = ws
    return result


def _apply_wind_setdown_to_route_forecast(
    region: dict[str, Any],
    forecast: dict[str, Any],
    req: RerouteRequest,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Apply physical estuarine wind setdown to bar nodes of a route-level forecast (idempotent)."""
    ws_map = _node_wind_setdown_map(region, req)
    if not ws_map or forecast.get("wind_setdown_applied"):
        return forecast, ws_map

    out = copy.deepcopy(forecast)
    out["wind_setdown_applied"] = True
    for fn in out.get("nodes", []):
        nid = str(fn.get("node_id", ""))
        ws_cm = ws_map.get(nid, 0)
        if ws_cm <= 0:
            continue
        if fn.get("forecast_min_depth_cm") is not None:
            p50 = max(0, int(fn["forecast_min_depth_cm"]) - ws_cm)
            fn["forecast_min_depth_cm"] = p50
            for qk in ("forecast_depth_p10_cm", "forecast_depth_p05_cm", "forecast_depth_p02_cm", "depth_p05_cm", "depth_p02_cm"):
                if fn.get(qk) is not None:
                    fn[qk] = max(0, min(p50, int(fn[qk]) - ws_cm))
            if fn.get("forecast_depth_p90_cm") is not None:
                fn["forecast_depth_p90_cm"] = max(p50, int(fn["forecast_depth_p90_cm"]) - ws_cm)
            tl = fn.get("timeline")
            if isinstance(tl, list) and tl and isinstance(tl[-1], dict):
                for tk in ("depth_cm", "depth_p50_cm", "depth_p10_cm", "depth_p05_cm", "depth_p02_cm", "depth_p90_cm"):
                    if tl[-1].get(tk) is not None:
                        tl[-1][tk] = max(0, int(tl[-1][tk]) - ws_cm)
        for seg in fn.get("route", []):
            for row in seg.get("days", []):
                for k in ("depth_p75_cm", "depth_p50_cm", "depth_p25_cm", "depth_p10_cm", "depth_p05_cm", "depth_p02_cm", "depth_p01_cm"):
                    if row.get(k) is not None:
                        row[k] = round(max(0.0, float(row[k]) - ws_cm), 2)
    return out, ws_map


def _fmt_num(val: float, decimals: int = 0) -> str:
    return f"{val:,.{decimals}f}".replace(",", " ")


def _decision_date(region: dict[str, Any], req: RerouteRequest) -> date:
    if req.as_of_date:
        return date.fromisoformat(req.as_of_date)
    hist = region.get("historical_2026") or {}
    disruption = hist.get("disruption_date") or hist.get("freeze_up_date") or "2026-08-15"
    return date.fromisoformat(str(disruption)) - timedelta(days=req.early_warning_days)


def _has_valid_route(forecast: dict[str, Any] | None, region: dict[str, Any]) -> bool:
    if not forecast or not forecast.get("nodes"):
        return False
    fc_by_id = {str(n.get("node_id")): n for n in forecast["nodes"] if isinstance(n, dict)}
    for node in region.get("nodes", []):
        fn = fc_by_id.get(str(node["id"]))
        if not fn or not fn.get("route"):
            return False
    return bool(forecast.get("freeze_up_forecast", {}).get("p10") and forecast.get("as_of_date"))


def _apply_calm_to_route_forecast(
    region: dict[str, Any],
    forecast: dict[str, Any],
) -> dict[str, Any]:
    """Сценарий «спокойная навигация»: восстановление доли разрыва до нормы участка.

    Идемпотентна (R4 #1): прогноз помечается ``calm_applied`` и повторно не обрабатывается —
    иначе вложенные вызовы (контрфактуал no_storm → _compute_plan_core) восстанавливали 87,75 % вместо 65 %.
    """
    import copy

    if forecast.get("calm_applied"):
        return forecast
    recovery = float(
        (region.get("navigation_constraints") or {}).get("calm_navigation_recovery_share", 0.65)
    )
    node_norms = {str(n["id"]): float(n.get("normal_depth_cm", 240)) for n in region.get("nodes", [])}
    seg_norms = {
        str(seg["segment_id"]): float(seg["normal_depth_cm"])
        for n in region.get("nodes", [])
        for seg in n.get("route", [])
        if seg.get("normal_depth_cm") is not None
    }
    out = copy.deepcopy(forecast)
    out["calm_applied"] = True
    for fn in out.get("nodes", []):
        node_norm = node_norms.get(str(fn.get("node_id")), float(fn.get("normal_depth_cm", 240)))
        for seg in fn.get("route", []):
            # Норма — свойство участка (R2 #2), узловая — только запасной вариант.
            norm = seg_norms.get(str(seg.get("segment_id")), node_norm)
            for row in seg.get("days", []):
                for k in ("depth_p75_cm", "depth_p50_cm", "depth_p25_cm", "depth_p10_cm", "depth_p05_cm", "depth_p02_cm", "depth_p01_cm"):
                    if row.get(k) is not None and float(row[k]) < norm:
                        row[k] = round(float(row[k]) + recovery * (norm - float(row[k])), 2)
    return out


def _ensure_route_forecast(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None,
    decision: date,
) -> dict[str, Any]:
    """Return a route-level forecast suitable for lp_engine (ML v3 primary, stub only for fallback).

    - If ``forecast`` already contains ``route`` (ML v3, stress-test, or test fixture), use it directly.
    - If ``forecast is None``, build the real ML v3 forecast via ``build_region_forecast``.
    - Fall back to ``solver.forecast_stub`` only when a caller passes a legacy forecast without
      ``route`` or when ``decision`` falls outside available point series.
    """
    global _STUB_WARNING_EMITTED
    if _has_valid_route(forecast, region):
        assert forecast is not None
        if not req.storm_disruption:
            return _apply_calm_to_route_forecast(region, forecast)
        return forecast

    if forecast is None:
        try:
            from ml import forecast_model as _ml_fm

            if req.water_drop_cm == 0 and build_region_forecast is _ml_fm.build_region_forecast:
                from solver.rolling import cached_region_forecast

                ml_fc = cached_region_forecast(region, decision.isoformat())
            else:
                ml_fc = build_region_forecast(
                    region,
                    water_drop_cm=req.water_drop_cm,
                    as_of_date=decision.isoformat(),
                )
            if _has_valid_route(ml_fc, region):
                if not req.storm_disruption:
                    return _apply_calm_to_route_forecast(region, ml_fc)
                return ml_fc
        except (FileNotFoundError, ValueError):
            pass

    if forecast is not None and not _STUB_WARNING_EMITTED:
        warnings.warn(
            "Прогноз не содержит route; используется solver.forecast_stub",
            RuntimeWarning,
            stacklevel=2,
        )
        _STUB_WARNING_EMITTED = True

    stub = build_stub_forecast(
        region,
        water_drop_cm=req.water_drop_cm,
        as_of_date=decision.isoformat(),
        storm_disruption=req.storm_disruption,
    )
    if not req.storm_disruption:
        stub["calm_applied"] = True
    return stub


def _scenario_label_ru(early_warning_days: int) -> str:
    return f"Прогноз 14 сут (решение за {early_warning_days} сут до срыва)"


def _action(region: dict[str, Any], shipment: Shipment, decision: date) -> RerouteAction:
    node = next(item for item in region["nodes"] if item["id"] == shipment.node_id)
    fleet = {item["type"]: item for item in region["fleet"]}
    constraints = region.get("navigation_constraints") or {}
    ukc = int(constraints.get("under_keel_clearance_cm", 15))
    labels = {
        "ACCELERATE_RIVER": "Ускоренный речной рейс",
        "PARTIAL_LOAD": "Речной рейс с недогрузом",
        "LIGHTERAGE": "Мелкосидящая лихтеровка (паузка)",
        "REALLOCATE_VESSEL": "Переброска судна",
        "WINTER_ROAD": "Перенос на автозимник",
        "AVIATION_LAST_RESORT": "Аварийный авиамост",
        "UNMET_DEMAND": "Недопоставка (дефицит мощности)",
        "DEFERRED": "Отложено до следующего прогноза",
    }
    mode = shipment.mode
    if mode == "RIVER_STANDARD":
        measure = "PARTIAL_LOAD" if shipment.load_fraction < 1.0 - 1e-6 else "ACCELERATE_RIVER"
    elif mode == "LIGHTERAGE_BARGE":
        measure = "LIGHTERAGE"
    elif mode == "AVIATION_AN26":
        measure = "AVIATION_LAST_RESORT"
    else:
        measure = mode

    depth = min(
        (float(item.get("depth_cm", item["depth_p05_cm"])) for item in shipment.passage_checks if item.get("binding") is not False),
        default=0.0,
    )
    required = max((float(item["required_cm"]) for item in shipment.passage_checks), default=0.0)
    ret_depth = shipment.return_depth_cm
    req_empty = shipment.required_empty_draft_cm
    if measure in WATER_VESSEL_MEASURES and req_empty <= 0.0:
        vessel = fleet[mode]
        req_empty = required_empty_depth_cm(vessel, ukc)
        if ret_depth <= 0.0:
            ret_depth = depth

    if mode in fleet:
        cap = max(0.5, float(fleet[mode]["capacity_tons"]))
        eff_cap = cap * max(0.01, shipment.load_fraction) if mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE") else cap
        voyages = max(1, int(math.ceil((shipment.tons - 1e-8) / eff_cap)))
    else:
        voyages = 0

    departure = shipment.departure_date.isoformat() if shipment.departure_date else None
    arrival = shipment.arrival_date.isoformat() if shipment.arrival_date else None
    hist = region.get("historical_2026") or {}
    if mode == "AVIATION_AN26":
        avia_fleet = fleet["AVIATION_AN26"]
        daily_cap_tons = max(0.5, float(avia_fleet["capacity_tons"]) * int(avia_fleet.get("max_daily_flights", 4)))
        lead_days = max(3, int(math.ceil(shipment.tons / daily_cap_tons)))
    elif mode == "WINTER_ROAD":
        lead_days = max(
            0,
            (shipment.arrival_date - decision).days if shipment.arrival_date else int(hist.get("dead_gap_days", 90)),
        )
    elif shipment.arrival_date is not None:
        lead_days = max(0, (shipment.arrival_date - decision).days)
    else:
        lead_days = 0

    cost_mln = round(shipment.cost_rub / 1e6, 4)
    if mode == "AVIATION_AN26":
        avia_flight_cost = float(
            fleet["AVIATION_AN26"].get(
                "cost_per_flight_rub",
                float(fleet["AVIATION_AN26"]["tariff_rub_per_ton"]) * float(fleet["AVIATION_AN26"]["capacity_tons"]),
            )
        )
        cost_mln = round((voyages * avia_flight_cost) / 1e6, 4)
    elif mode == "UNMET_DEMAND":
        cat2_pen = float(constraints.get("unmet_cat2_penalty_rub_per_ton", 120_000.0))
        cat1_pen = float(constraints.get("unmet_cat1_penalty_rub_per_ton", 2_000_000.0))
        pen = cat1_pen if shipment.category == 1 else cat2_pen
        cost_mln = round((shipment.tons * pen) / 1e6, 4)

    gate = str(next((c.get("gate_quantile") for c in shipment.passage_checks), "p05") or "p05")
    rq = next((c.get("risk_quantile") for c in shipment.passage_checks if c.get("risk_quantile") is not None), None)
    if rq is not None:
        gate = f"p{int(round(float(rq) * 100)):02d}"
    if shipment.passage_checks:
        advisory = [c for c in shipment.return_passage_checks if c.get("binding") is False]
        later_loaded = sum(1 for c in shipment.passage_checks if c.get("binding") is False)
        if advisory:
            adv_min = min(float(c.get("depth_cm", c["depth_p05_cm"])) for c in advisory)
            return_note = (
                f"возврат порожнём {advisory[0]['date']} за 14-сут горизонтом: по состоянию на 14-е сутки {gate} "
                f"{adv_min:.1f} см при нужных {req_empty:.1f} см — риск оценён простоем и проверяется "
                f"ежедневно; маршрут подтверждён на {ret_depth:.1f} см (УКЦ {ukc} см)"
            )
        else:
            return_note = f"возврат порожнём {gate} {ret_depth:.1f} ≥ {req_empty:.1f} см (УКЦ {ukc} см)"
        explanation = (
            f"Отправление {departure}, прибытие {arrival}: {_fmt_num(shipment.tons, 1)} т "
            f"({voyages} рейс., загрузка {shipment.load_fraction * 100:.0f}%), "
            f"гружёный {gate} {depth:.1f} ≥ {required:.1f} см, {return_note}, стоимость {cost_mln:.2f} млн ₽. "
            f"Проверено участков: {len(shipment.passage_checks)}, из них за горизонтом {later_loaded}."
        )
    elif mode == "AVIATION_AN26":
        explanation = (
            f"Авиамост с {departure or 'даты решения'}: {_fmt_num(shipment.tons, 1)} т ({voyages} рейс.) "
            f"для защиты скоропортящегося груза 411-ФЗ; стоимость {cost_mln:.2f} млн ₽."
        )
    elif mode == "DEFERRED":
        explanation = (
            f"{_fmt_num(shipment.tons, 1)} т не отправляются в ближайшие 14 суток: решение переносится на "
            f"следующий прогноз; ожидаемая стоимость с учётом риска {cost_mln:.2f} млн ₽."
        )
    elif mode == "WINTER_ROAD":
        explanation = (
            f"Перенос {_fmt_num(shipment.tons, 1)} т ({voyages} авторейс.) на автозимник с {departure}; "
            f"стоимость {cost_mln:.2f} млн ₽."
        )
    else:
        explanation = (
            f"Недопоставка {_fmt_num(shipment.tons, 1)} т (Кат. {shipment.category}) из-за физического "
            f"исчерпания провозной способности; расчётный штраф {cost_mln:.2f} млн ₽."
        )

    return RerouteAction(
        node_id=shipment.node_id,
        node_name=node["name"],
        river=node["river"],
        measure_type=measure,
        measure_label_ru=labels[measure],
        cargo_category=shipment.category,
        tons=round(shipment.tons, 4),
        cost_mln_rub=cost_mln,
        lead_time_days=lead_days,
        physical_depth_cm=math.floor(depth + 1e-6) if shipment.passage_checks else 0,
        required_draft_cm=math.floor(required + 1e-6) if shipment.passage_checks else 0,
        under_keel_clearance_cm=ukc if shipment.passage_checks else 0,
        return_depth_cm=math.floor(ret_depth + 1e-6) if measure in WATER_VESSEL_MEASURES else 0,
        required_empty_draft_cm=math.floor(req_empty + 1e-6) if measure in WATER_VESSEL_MEASURES else 0,
        voyages_count=voyages,
        explanation_ru=explanation,
        departure_date=departure,
        arrival_date=arrival,
        load_fraction=round(shipment.load_fraction, 6),
        passage_checks=[dict(item) for item in shipment.passage_checks],
        return_passage_checks=[dict(item) for item in shipment.return_passage_checks],
        provenance="MODEL",
    )


def _summary(
    region: dict[str, Any],
    result: LPResult,
    already_delivered: dict[tuple[str, int], float] | None = None,
    already_cost_rub: float = 0.0,
) -> RerouteSummary:
    total = sum(
        float(node[f"demand_cat{category}_tons"])
        for node in region["nodes"]
        for category in (1, 2)
    )
    cat1 = sum(float(node["demand_cat1_tons"]) for node in region["nodes"])
    already_c1 = sum(
        val for (_, cat), val in (already_delivered or {}).items() if cat == 1
    )
    unmet = sum(item.tons for item in result.shipments if item.mode == "UNMET_DEMAND")
    unmet_cat1 = sum(
        item.tons for item in result.shipments if item.mode == "UNMET_DEMAND" and item.category == 1
    )
    deferred = sum(item.tons for item in result.shipments if item.mode == "DEFERRED")
    deferred_cat1 = sum(item.tons for item in result.shipments if item.mode == "DEFERRED" and item.category == 1)
    hist = region.get("historical_2026") or {}
    freeze = date.fromisoformat(str(hist.get("freeze_up_date", "2026-10-10")))
    timely_lp = sum(
        item.tons
        for item in result.shipments
        if item.category == 1
        and item.mode != "UNMET_DEMAND"
        and item.arrival_date is not None
        and item.arrival_date <= freeze
    )
    timely = min(cat1, already_c1 + timely_lp)

    avia_fleet = next(item for item in region["fleet"] if item["type"] == "AVIATION_AN26")
    avia_capacity = max(0.1, float(avia_fleet["capacity_tons"]))
    flights = sum(
        math.ceil(
            max(
                0.0,
                sum(
                    item.tons
                    for item in result.shipments
                    if item.node_id == node["id"] and item.mode == "AVIATION_AN26"
                )
                - 1e-8,
            )
            / avia_capacity
        )
        for node in region["nodes"]
    )
    already_total = sum(float(v) for v in (already_delivered or {}).values())
    committed = max(0.0, total - unmet - deferred)
    transport_total_rub = already_cost_rub + result.transport_rub
    objective_total_rub = already_cost_rub + result.objective_rub
    risk_rub = max(0.0, result.objective_rub - result.transport_rub - result.penalty_rub)
    # delivered = всё, что не в недовозе; отложенное (deferred_tons) входит сюда и показывается отдельно.
    delivered = max(0.0, total - unmet)
    cat1_delivered = max(0.0, cat1 - unmet_cat1)
    return RerouteSummary(
        total_planned_tons=round(total, 4),
        delivered_tons=round(delivered, 4),
        completion_pct=round(min(100.0, 100.0 * delivered / total), 4) if total else 100.0,
        unmet_tons=round(unmet, 4),
        deferred_tons=round(deferred, 4),
        unmet_cat2_tons=round(max(0.0, unmet - unmet_cat1), 4),
        cat1_planned_tons=round(cat1, 4),
        cat1_delivered_tons=round(cat1_delivered, 4),
        cat1_deferred_tons=round(deferred_cat1, 4),
        cat1_completion_pct=round(min(100.0, 100.0 * cat1_delivered / cat1), 4) if cat1 else 100.0,
        cat1_timely_pre_freeze_tons=round(timely, 4),
        cat1_timely_pre_freeze_pct=round(min(100.0, 100.0 * timely / cat1), 4) if cat1 else 100.0,
        transport_cost_mln_rub=round(transport_total_rub / 1e6, 4),
        committed_tons=round(committed, 4),
        prior_delivered_tons=round(already_total, 4),
        unmet_penalty_mln_rub=round(result.penalty_rub / 1e6, 4),
        risk_penalty_mln_rub=round(risk_rub / 1e6, 4),
        total_cost_mln_rub=round(objective_total_rub / 1e6, 4),
        accelerated_river_tons=round(
            sum(item.tons for item in result.shipments if item.mode == "RIVER_STANDARD"), 4
        ),
        reallocated_vessel_tons=0.0,
        lighterage_tons=round(
            sum(item.tons for item in result.shipments if item.mode == "LIGHTERAGE_BARGE"), 4
        ),
        winter_road_tons=round(
            sum(item.tons for item in result.shipments if item.mode == "WINTER_ROAD"), 4
        ),
        aviation_tons=round(
            sum(item.tons for item in result.shipments if item.mode == "AVIATION_AN26"), 4
        ),
        aviation_flights_count=flights,
        groundings_count=0,
        provenance="MODEL",
    )


def _fleet_metrics(
    region: dict[str, Any],
    result: LPResult,
    already_delivered: dict[tuple[str, int], float] | None = None,
) -> CorporateFleetMetrics:
    fleet = {item["type"]: item for item in region["fleet"]}
    carrier = region.get("carrier") or {}
    vessel_days = loaded_days = 0.0

    standard = fleet["RIVER_STANDARD"]
    std_cap = max(1.0, float(standard["capacity_tons"]))
    std_load_days = float(standard.get("loading_days") or 2)
    base_lf = float(carrier.get("base_load_factor_pct", 85.0)) / 100.0

    # Account for already-delivered baseline river vessel-days before decision_date
    for node in region["nodes"]:
        nid = node["id"]
        pre_tons = sum(
            val for (n, _), val in (already_delivered or {}).items() if n == nid
        )
        if pre_tons > 0:
            transit = float(node.get("river_transit_days", 10))
            days = (2 * transit + std_load_days) * pre_tons / (std_cap * max(0.1, base_lf))
            vessel_days += days
            loaded_days += days * base_lf

    for shipment in result.shipments:
        if shipment.mode not in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
            continue
        vessel = fleet[shipment.mode]
        node = next(item for item in region["nodes"] if item["id"] == shipment.node_id)
        transit = float(
            node.get("river_transit_days", 10)
            if shipment.mode == "RIVER_STANDARD"
            else node.get("lighterage_transit_days", 14)
        )
        days = (2 * transit + float(vessel.get("loading_days") or 2)) * shipment.tons / (
            max(1.0, float(vessel["capacity_tons"])) * max(0.01, shipment.load_fraction)
        )
        vessel_days += days
        loaded_days += days * shipment.load_fraction

    rate = int(carrier.get("demurrage_rate_rub_per_day", carrier.get("daily_operating_cost_rub", 220_000)))
    # Idle vessel-days (waiting for water, aborted trips) exist only when trips meet actual depths, i.e. in
    # the daily retrospective (compare-2026), where they are compared with the status quo on the same basis.
    # The former «fact vessel-days − plan vessel-days» mixed transport work with idle time and is not used.
    return CorporateFleetMetrics(
        carrier_name=str(carrier.get("name", "Региональный речной перевозчик")),
        demurrage_rate_rub_per_day=rate,
        saved_vessel_days=0.0,
        demurrage_saving_mln_rub=0.0,
        fleet_load_factor_pct=round(min(100.0, max(0.0, 100.0 * loaded_days / vessel_days)), 2)
        if vessel_days > 0
        else 0.0,
        cost_basis_ru=(
            f"План на дату решения: {vessel_days:.1f} судо-суток рейсов, загрузка по весу "
            f"{(100.0 * loaded_days / vessel_days) if vessel_days > 0 else 0.0:.1f}%. Простой судов считается только "
            f"в ретроспективе по фактическим глубинам против статус-кво (compare-2026); ставка {_fmt_num(rate)} ₽/сут."
        ),
        provenance="MODEL",
    )


def _build_risk_profiles(
    region: dict[str, Any],
    fc: dict[str, Any],
    lp_result: LPResult,
    already_delivered: dict[tuple[str, int], float] | None = None,
) -> list[NodeRiskProfile]:
    fleet = {f["type"]: f for f in region["fleet"]}
    constraints = region.get("navigation_constraints") or {}
    ukc = int(constraints.get("under_keel_clearance_cm", 15))
    std_v = fleet["RIVER_STANDARD"]
    lgt_v = fleet["LIGHTERAGE_BARGE"]
    std_loaded_req = int(math.ceil(required_depth_cm(std_v, 1.0, ukc)))
    std_empty_req = int(math.ceil(required_empty_depth_cm(std_v, ukc)))
    lgt_loaded_req = int(math.ceil(required_depth_cm(lgt_v, 1.0, ukc)))
    lgt_empty_req = int(math.ceil(required_empty_depth_cm(lgt_v, ukc)))
    freeze = date.fromisoformat(str((region.get("historical_2026") or {}).get("freeze_up_date", "2026-10-10")))
    fc_nodes = {str(n["node_id"]): n for n in fc.get("nodes", [])}

    profiles: list[NodeRiskProfile] = []
    for node in region["nodes"]:
        nid = str(node["id"])
        fn = fc_nodes.get(nid, {})
        route = fn.get("route") or []
        if route:
            day_p50 = [float(r["depth_p50_cm"]) for s in route for r in s.get("days", [])]
            day_p10 = [float(r["depth_p10_cm"]) for s in route for r in s.get("days", [])]
            day_p05 = [float(r["depth_p05_cm"]) for s in route for r in s.get("days", [])]
            day_p02 = [float(r.get("depth_p02_cm", r["depth_p05_cm"])) for s in route for r in s.get("days", [])]
            p50 = int(round(min(day_p50))) if day_p50 else int(node.get("normal_depth_cm", 200))
            p10 = int(round(min(day_p10))) if day_p10 else p50
            p05 = int(round(min(day_p05))) if day_p05 else p10
            p02 = int(round(min(day_p02))) if day_p02 else p05
        else:
            p50 = int(fn.get("forecast_min_depth_cm", node.get("normal_depth_cm", 200)))
            p10 = int(fn.get("forecast_depth_p10_cm", p50))
            p05 = int(fn.get("forecast_depth_p05_cm", p10))
            p02 = int(fn.get("forecast_depth_p02_cm", p05))

        std_stats = lp_result.node_mode_stats.get((nid, "RIVER_STANDARD"), {})
        lgt_stats = lp_result.node_mode_stats.get((nid, "LIGHTERAGE_BARGE"), {})
        lgt_frac = float(lgt_stats.get("max_fraction", 0.0))
        std_frac = float(std_stats.get("max_fraction", 0.0))
        eff_ratio = lgt_frac if lgt_frac > 0 else (std_frac if std_frac > 0 else 0.0)
        derated_cm = int(math.ceil(required_depth_cm(lgt_v, eff_ratio, ukc))) if eff_ratio > 0 else lgt_loaded_req

        accel_ret = int(math.floor(float(std_stats.get("min_return_depth", p05)))) if std_stats.get("min_return_depth") else p05
        lgt_ret = int(math.floor(float(lgt_stats.get("min_return_depth", p05)))) if lgt_stats.get("min_return_depth") else p05

        c1_demand = float(node["demand_cat1_tons"])
        pre_c1 = float((already_delivered or {}).get((nid, 1), 0.0))
        lp_c1_timely = sum(
            s.tons
            for s in lp_result.shipments
            if s.node_id == nid
            and s.category == 1
            and s.mode != "UNMET_DEMAND"
            and s.arrival_date is not None
            and s.arrival_date <= freeze
        )
        dg_pct = round(min(100.0, (pre_c1 + lp_c1_timely) / c1_demand * 100.0), 1) if c1_demand > 0 else 100.0

        profiles.append(
            NodeRiskProfile(
                node_id=nid,
                node_name=str(node["name"]),
                normal_depth_cm=int(node.get("normal_depth_cm", p50)),
                depth_p50_cm=max(0, p50),
                depth_p10_cm=max(0, min(p50, p10)),
                depth_p05_cm=max(0, min(p10, p05)),
                depth_p02_cm=max(0, min(p05, p02)),
                storm_surge_cm=int(node.get("storm_surge_cm", 0)),
                effective_trough_p05_cm=max(0, min(p10, p05)),
                effective_trough_p02_cm=max(0, min(p05, p02)),
                accel_return_depth_cm=max(0, accel_ret),
                lgt_return_depth_cm=max(0, lgt_ret),
                std_loaded_req_cm=std_loaded_req,
                std_empty_req_cm=std_empty_req,
                lgt_loaded_req_cm=lgt_loaded_req,
                lgt_empty_req_cm=lgt_empty_req,
                tpc_load_ratio=round(min(1.0, max(0.0, eff_ratio)), 3),
                tpc_derated_loaded_draft_cm=max(0, derated_cm),
                outbound_depth_basis="p05_conformal",
                return_depth_basis="p05_conformal",
                dead_gap_protected_cat1_pct=dg_pct,
                provenance="MODEL",
            )
        )
    return profiles


def _build_rejected_measures(lp_result: LPResult) -> list[RejectedMeasure]:
    mode_to_measure = {
        "RIVER_STANDARD": "ACCELERATE_RIVER",
        "LIGHTERAGE_BARGE": "LIGHTERAGE",
        "WINTER_ROAD": "WINTER_ROAD",
        "AVIATION_AN26": "AVIATION_LAST_RESORT",
    }
    reason_texts = {
        "DISABLED_BY_REQUEST": "Мера отключена параметрами запроса пользователя.",
        "LOADED_DRAFT_BLOCKED": (
            "Заблокировано по гружёной осадке p05 (с учётом недогруза ≥ F_MIN и УКЦ): "
            "доступная глубина {avail} см < требуемой {req} см на датах прохода маршрута."
        ),
        "EMPTY_RETURN_DRAFT_BLOCKED": (
            "Заблокировано по порожнему возврату: глубина обратного прохода "
            "{avail} см < порожней осадки с УКЦ {req} см (риск запирания судна на перекате)."
        ),
        "STORM_SURGE_BLOCKED": (
            "Заблокировано с учётом ветрового сгона на устьевом баре (сгон −{ws} см): "
            "доступная глубина {avail} см < требуемой {req} см."
        ),
        "CAPACITY_EXHAUSTED": "Провозная способность флота исчерпана в окне навигации.",
    }
    rejected: list[RejectedMeasure] = []
    for entry in lp_result.rejected_modes:
        measure = mode_to_measure.get(str(entry["mode"]))
        if not measure:
            continue
        code = str(entry["reason_code"])
        avail = int(entry.get("available_depth_cm", 0))
        req_cm = int(entry.get("required_depth_cm", 0))
        ws_cm = int(entry.get("wind_setdown_cm", 0))
        rejected.append(
            RejectedMeasure(
                node_id=str(entry["node_id"]),
                node_name=str(entry["node_name"]),
                measure_type=measure,
                reason_code=code,
                available_depth_cm=max(0, avail),
                required_depth_cm=max(0, req_cm),
                reason_ru=reason_texts[code].format(avail=avail, req=req_cm, ws=ws_cm),
                provenance="MODEL",
            )
        )
    return rejected


def _build_diagnostics(
    region: dict[str, Any],
    lp_result: LPResult,
    summary: RerouteSummary,
    actions: list[RerouteAction],
    *,
    already_lgt_used_tons: float = 0.0,
) -> SolverDiagnostics:
    breaches: list[str] = []
    warnings_list: list[str] = []
    groundings = 0
    ret_checks_passed = 0

    for act in actions:
        if act.measure_type in WATER_VESSEL_MEASURES:
            out_ok = (
                act.required_draft_cm > 0
                and act.physical_depth_cm >= act.required_draft_cm
                and all(
                    float(c.get("depth_cm", c["depth_p05_cm"])) + 1e-6 >= float(c["required_cm"])
                    for c in act.passage_checks
                    if c.get("binding") is not False
                )
            )
            ret_ok = (
                act.required_empty_draft_cm > 0
                and act.return_depth_cm >= act.required_empty_draft_cm
                and all(
                    float(c.get("depth_cm", c["depth_p05_cm"])) + 1e-6 >= float(c["required_cm"])
                    for c in act.return_passage_checks
                    if c.get("binding") is not False
                )
            )
            if not out_ok or not ret_ok:
                groundings += max(1, act.voyages_count)
                breaches.append(
                    f"GROUNDING_BREACH:{act.node_id}:{act.measure_type}"
                )
            else:
                ret_checks_passed += max(1, len(act.return_passage_checks))

    mass_err = abs((summary.delivered_tons + summary.unmet_tons) - summary.total_planned_tons)
    if mass_err > 0.5:
        breaches.append(f"MASS_BALANCE_ERROR:{mass_err:.3f}t")

    # Regional shallow-draft barge seasonal capacity (all lighterage voyages share one barge pool, R4 #8)
    lgt_fleet = next((f for f in region["fleet"] if f["type"] == "LIGHTERAGE_BARGE"), None)
    if lgt_fleet is not None and lgt_fleet.get("max_seasonal_capacity_tons") is not None:
        lgt_cap = float(lgt_fleet["max_seasonal_capacity_tons"])
        total_lgt_tons = float(summary.lighterage_tons) + float(already_lgt_used_tons)
        if total_lgt_tons > lgt_cap + 1.0:
            breaches.append(f"lighterage_cap_exceeded:{total_lgt_tons:.1f}>{lgt_cap:.1f}")

    # Finite non-negative numeric sanity (fail closed instead of serialising NaN/Inf)
    for val in (
        summary.total_cost_mln_rub,
        summary.transport_cost_mln_rub,
        summary.delivered_tons,
        summary.unmet_tons,
        *(a.tons for a in actions),
        *(a.cost_mln_rub for a in actions),
    ):
        if not math.isfinite(float(val)) or float(val) < 0.0:
            breaches.append("NON_FINITE_OR_NEGATIVE_VALUE")
            break

    # Dead-gap 411-FZ Cat 1 protection & aviation window check
    hist = region.get("historical_2026") or {}
    cutoff_gap = int(hist.get("logistics_cutoff_gap_days", hist.get("dead_gap_days", 90)))
    dead_gap = int(hist.get("dead_gap_days", cutoff_gap))
    avia_fleet = next(f for f in region["fleet"] if f["type"] == "AVIATION_AN26")
    max_daily_fl = int(avia_fleet.get("max_daily_flights", 4))
    avia_daily_tons = max(0.5, float(avia_fleet["capacity_tons"]) * max_daily_fl)
    total_avia_days_needed = math.ceil(summary.aviation_tons / avia_daily_tons) if summary.aviation_tons > 1e-6 else 0

    unmet_cat1 = sum(a.tons for a in actions if a.measure_type == "UNMET_DEMAND" and a.cargo_category == 1)
    airlift_exceeds = (
        unmet_cat1 > 1e-3
        or total_avia_days_needed > min(dead_gap, cutoff_gap)
        or any(a.measure_type == "AVIATION_LAST_RESORT" and a.lead_time_days > cutoff_gap for a in actions)
    )
    if airlift_exceeds:
        warnings_list.append(
            f"AIRLIFT_EXCEEDS_DEAD_GAP_WINDOW: unmet_cat1={unmet_cat1:.1f}t, "
            f"avia_days={total_avia_days_needed}/{min(dead_gap, cutoff_gap)}d"
        )

    dead_gap_protected = (not airlift_exceeds) and summary.cat1_completion_pct >= 99.0
    guard_ok = groundings == 0 and len(breaches) == 0
    integer_counters = max(len(region.get("nodes", [])), sum(1 for a in actions if a.voyages_count > 0))

    return SolverDiagnostics(
        backend="scipy_highs_milp",
        status="OPTIMAL" if guard_ok else "INFEASIBLE_REFUSAL",
        milp_variables_count=max(1, lp_result.n_vars),
        milp_integer_variables_count=integer_counters,
        milp_constraints_count=max(1, lp_result.n_constraints),
        mip_gap=0.0,
        groundings_count=groundings,
        empty_return_checks_passed=ret_checks_passed,
        dead_gap_cat1_protected=dead_gap_protected,
        mass_balance_error_tons=round(mass_err, 4),
        mandate_guard_passed=guard_ok,
        mandate_guard_breaches=breaches,
        mandate_guard_warnings=warnings_list,
        provenance="MODEL",
    )


def _compute_plan_core(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
    include_explain: bool = True,
    extract_lp_duals_only: bool = False,
    transport_budget_total_rub: float | None = None,
    lp_objective: str | None = None,
) -> ReroutePlan:
    """Core unified LP solver + diagnostics + optional explain layer (shadow prices & robustness).

    ``lp_objective`` — internal LP goal (``lp_engine.INTERNAL_OBJECTIVES``) for Pareto strategies;
    overrides ``req.objective`` for the LP only.

    ``transport_budget_total_rub`` — лимит транспортных затрат всего плана (как summary.transport_cost),
    включая уже понесённые до даты решения; LP получает остаток лимита.
    """
    decision = _decision_date(region, req)
    fc = _ensure_route_forecast(region, req, forecast, decision)
    fc, wind_setdown_map = _apply_wind_setdown_to_route_forecast(region, fc, req)
    _vessel_factor, fuel_factor, water_capacity_factor = compute_nonhydro_capacity_factors(
        region,
        fuel_shortage_pct=req.fuel_shortage_pct,
        vessel_breakdown_count=req.vessel_breakdown_count,
    )

    # F19 + R4 #8: remaining seasonal demand and remaining seasonal lighterage pool after pre-decision dispatches
    from solver.rolling import get_already_delivered_and_lighterage

    already_delivered, already_cost_rub, already_lgt_used = get_already_delivered_and_lighterage(region, decision)
    lgt_fleet = next((f for f in region.get("fleet", []) if f["type"] == "LIGHTERAGE_BARGE"), None)
    lgt_cap_override: float | None = None
    if lgt_fleet is not None and lgt_fleet.get("max_seasonal_capacity_tons") is not None:
        base_lgt_cap = float(lgt_fleet["max_seasonal_capacity_tons"])
        eff_lgt_cap = round(base_lgt_cap * water_capacity_factor, 4) if water_capacity_factor < 1.0 else base_lgt_cap
        lgt_cap_override = max(0.0, eff_lgt_cap - already_lgt_used)
    remaining_demand: dict[tuple[str, int], float] = {}
    already_by_node: dict[str, float] = {}
    remaining_by_node: dict[str, float] = {}
    for node in region["nodes"]:
        nid = str(node["id"])
        pre_sum = 0.0
        rem_sum = 0.0
        for cat in (1, 2):
            orig = float(node[f"demand_cat{cat}_tons"])
            pre = min(orig, max(0.0, float(already_delivered.get((nid, cat), 0.0))))
            rem = max(0.0, orig - pre)
            already_delivered[(nid, cat)] = pre
            remaining_demand[(nid, cat)] = rem
            pre_sum += pre
            rem_sum += rem
        already_by_node[nid] = round(pre_sum, 3)
        remaining_by_node[nid] = round(rem_sum, 3)

    lp_budget_rub: float | None = None
    if transport_budget_total_rub is not None:
        lp_budget_rub = max(0.0, float(transport_budget_total_rub) - float(already_cost_rub))
    lp_result = optimize(
        region,
        fc,
        decision,
        allow_lighterage=req.allow_lighterage,
        allow_winter_road=req.allow_winter_road,
        allow_aviation=req.allow_aviation,
        objective=lp_objective or req.objective,
        transport_budget_rub=lp_budget_rub,
        permit_partial=req.allow_partial_load,
        demand_override=remaining_demand,
        lighterage_cap_override=lgt_cap_override,
        excluded_actions=req.excluded_actions or None,
        node_caps=req.node_caps or None,
        water_capacity_factor=water_capacity_factor,
        fuel_capacity_factor=fuel_factor,
        wind_setdown_by_node=wind_setdown_map or None,
    )
    actions = [_action(region, item, decision) for item in lp_result.shipments]
    summary = _summary(region, lp_result, already_delivered=already_delivered, already_cost_rub=already_cost_rub)
    diagnostics = _build_diagnostics(
        region, lp_result, summary, actions, already_lgt_used_tons=already_lgt_used
    )
    if diagnostics.groundings_count > 0:
        summary = summary.model_copy(update={"groundings_count": diagnostics.groundings_count})

    risk_profiles = _build_risk_profiles(region, fc, lp_result, already_delivered=already_delivered)
    rejected_measures = _build_rejected_measures(lp_result)
    fleet_metrics = _fleet_metrics(region, lp_result, already_delivered=already_delivered)

    plan = ReroutePlan(
        region_id=region["region_id"],
        region_name=region["name"],
        scenario=req.scenario,
        scenario_label_ru=_scenario_label_ru(req.early_warning_days),
        scenario_uplift_provenance="MODEL",
        forecast_coupled=True,
        solver_backend="scipy_highs_milp",
        solver_status=diagnostics.status,
        request=req,
        summary=summary,
        fleet_metrics=fleet_metrics,
        counterfactuals=[],
        shadow_prices=[],
        rejected_measures=rejected_measures,
        risk_profile=risk_profiles,
        robustness=None,
        solver_diagnostics=diagnostics,
        already_delivered_tons=already_by_node,
        remaining_demand_tons=remaining_by_node,
        actions=actions,
    )

    if req.has_sprint4_fields or transport_budget_total_rub is not None:
        plan = plan.model_copy(
            update={
                "objective_result": _objective_result(req, lp_result, summary, transport_budget_total_rub),
                "forecast_issue_date": str(fc.get("as_of_date") or decision.isoformat()),
            }
        )

    if include_explain:
        shadow_prices = build_shadow_prices(
            region=region,
            req=req,
            fc_base=fc,
            base_plan=plan,
            lp_duals=lp_result.duals,
            solve_core_fn=_compute_plan_core,
        )
        robustness = compute_robustness(
            region=region,
            req=req,
            fc_base=fc,
            base_plan=plan,
            solve_core_fn=_compute_plan_core,
        )
        plan = plan.model_copy(
            update={
                "shadow_prices": shadow_prices,
                "robustness": robustness,
            }
        )
    elif extract_lp_duals_only:
        plan = plan.model_copy(update={"shadow_prices": extract_lp_dual_items(lp_result.duals)})

    return plan


OBJECTIVE_DEFINITIONS_RU: dict[str | None, str] = {
    None: (
        "Legacy: минимум обобщённой стоимости = транспорт + ожидаемая цена срыва/простоя + штраф недовоза "
        "(единая денежная шкала), без лексикографических уровней."
    ),
    "min_cost": (
        "Уровень 0: минимум недовоза кат. 1. Уровень 1: минимум (транспортные затраты + штраф недовоза) — "
        "штраф не даёт «экономить» отказом от груза. Уровень 2: минимум ожидаемой цены срыва. Далее legacy tie-break."
    ),
    "min_risk": (
        "Уровень 0: минимум недовоза кат. 1. Уровень 1: минимум (ожидаемая цена срыва и простоя по калиброванным "
        "квантилям глубины + штраф недовоза). Уровень 2: минимум транспортных затрат. Далее legacy tie-break."
    ),
    "max_delivery": (
        "Уровень 0: минимум недовоза кат. 1. Уровень 1: минимум взвешенного недовоза (кат. 1 ×10, кат. 2 ×1). "
        "Уровень 2: минимум взвешенного тоннажа, не доставленного в срок (DEFERRED и зимник после ледостава). "
        "Далее минимум обобщённой стоимости."
    ),
    "balanced": (
        "Уровень 0: минимум недовоза кат. 1. Затем минимум суммы трёх нормированных метрик с равными весами: "
        "(транспорт + штраф), (риск + штраф), взвешенный недовоз/несвоевременность; нормировка — размах "
        "между утопией и надиром якорных решений min_cost/min_risk/max_delivery. Далее legacy tie-break."
    ),
}

REALLOCATION_CAPABILITY = {
    "available": False,
    "reason_ru": (
        "Мера REALLOCATE_VESSEL (переброска судна между бассейнами) не имеет переменной и ресурсной логики в LP: "
        "reallocated_vessel_tons всегда 0. Параметр allow_reallocation не меняет расчёт."
    ),
}


def plan_capabilities() -> dict[str, dict[str, Any]]:
    return {
        "lighterage": {"available": True, "request_field": "allow_lighterage"},
        "winter_road": {"available": True, "request_field": "allow_winter_road"},
        "aviation": {"available": True, "request_field": "allow_aviation"},
        "partial_load": {"available": True, "request_field": "allow_partial_load"},
        "reallocate_vessel": {**REALLOCATION_CAPABILITY, "request_field": "allow_reallocation"},
        "deferred": {
            "available": True,
            "note_ru": "DEFERRED подчиняется запретам вида перевозки (лихтеровка, недогруз, excluded_actions).",
        },
    }


def _objective_result(
    req: RerouteRequest,
    lp_result: LPResult,
    summary: RerouteSummary,
    transport_budget_total_rub: float | None,
) -> ObjectiveResult:
    info = lp_result.objective_info or {}
    metrics = info.get("metrics") or {}
    risk_rub = float(metrics.get("expected_risk_rub", summary.risk_penalty_mln_rub * 1e6))
    budget = BudgetInfo(status="not_requested")
    if transport_budget_total_rub is not None:
        limit = transport_budget_total_rub / 1e6
        actual = summary.transport_cost_mln_rub
        budget = BudgetInfo(
            status="applied",
            max_budget_increase_pct=req.max_budget_increase_pct,
            limit_transport_cost_mln_rub=round(limit, 4),
            actual_transport_cost_mln_rub=round(actual, 4),
            # Допуск 2e-4 млн ₽ = 2×BUDGET_ABS_TOL_RUB (точность хранения затрат в DTO).
            within_limit=bool(actual <= limit + 2e-4),
            binding=bool(actual >= limit * (1.0 - 1e-4)),
        )
    return ObjectiveResult(
        objective=req.objective,
        definition_ru=OBJECTIVE_DEFINITIONS_RU[req.objective],
        stages=list(info.get("stages") or []),
        transport_cost_mln_rub=summary.transport_cost_mln_rub,
        expected_risk_mln_rub=round(risk_rub / 1e6, 4),
        unmet_penalty_mln_rub=summary.unmet_penalty_mln_rub,
        generalized_cost_mln_rub=summary.total_cost_mln_rub,
        unmet_tons_by_category=dict(metrics.get("unmet_tons_by_category") or {}),
        deferred_tons_by_category=dict(metrics.get("deferred_tons_by_category") or {}),
        late_tons_by_category=dict(metrics.get("late_tons_by_category") or {}),
        normalization=info.get("normalization"),
        budget=budget,
        capabilities=plan_capabilities(),
        ignored_parameters=["allow_reallocation"] if not req.allow_reallocation else [],
        provenance="MODEL",
    )


def legacy_budget_baseline_request(req: RerouteRequest) -> RerouteRequest:
    """Сопоставимый расчётный baseline бюджета: тот же запрос (дата, ресурсы, запреты), legacy-цель, без лимита."""
    return req.model_copy(update={"objective": None, "max_budget_increase_pct": None, "baseline_plan_id": None})


def solve_objective_plan(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
    *,
    baseline_plan: ReroutePlan | None = None,
    include_explain: bool = False,
) -> ReroutePlan:
    """Единая точка Sprint 4B: цель + бюджетный лимит поверх существующего LP.

    База бюджета: сохранённый ``baseline_plan`` (вызывающий проверяет сопоставимость) либо расчётный
    legacy-baseline того же запроса без цели и лимита (не зависит от нового лимита).
    """
    decision = _decision_date(region, req)
    fc = _ensure_route_forecast(region, req, forecast, decision)
    budget_total_rub: float | None = None
    basis: str | None = None
    base_cost: float | None = None
    if req.max_budget_increase_pct is not None:
        if baseline_plan is not None:
            basis = "saved_plan"
            base_cost = float(baseline_plan.summary.transport_cost_mln_rub)
        else:
            basis = "computed_legacy_baseline"
            base_plan = _compute_plan_core(region, legacy_budget_baseline_request(req), forecast=fc, include_explain=False)
            base_cost = float(base_plan.summary.transport_cost_mln_rub)
        budget_total_rub = base_cost * 1e6 * (1.0 + float(req.max_budget_increase_pct) / 100.0)
    plan = _compute_plan_core(
        region, req, forecast=fc, include_explain=include_explain, transport_budget_total_rub=budget_total_rub
    )
    if plan.objective_result is not None and basis is not None:
        b = plan.objective_result.budget.model_copy(
            update={
                "basis": basis,
                "basis_plan_id": baseline_plan.plan_id if baseline_plan is not None else None,
                "base_transport_cost_mln_rub": round(float(base_cost or 0.0), 4),
            }
        )
        plan = plan.model_copy(update={"objective_result": plan.objective_result.model_copy(update={"budget": b})})
    return plan.model_copy(update={"plan_sha256": compute_plan_sha256(plan)})


def compute_plan_sha256(plan: ReroutePlan) -> str:
    """Compute canonical deterministic SHA-256 over region, scenario, sorted actions, and summary KPIs."""
    sorted_actions = sorted(
        (
            {
                "node_id": str(a.node_id),
                "measure_type": str(a.measure_type),
                "cargo_category_411fz": int(a.cargo_category),
                "tons": round(float(a.tons), 3),
                "cost_mln_rub": round(float(a.cost_mln_rub), 3),
            }
            for a in plan.actions
        ),
        key=lambda item: (
            item["node_id"],
            item["measure_type"],
            item["cargo_category_411fz"],
            item["tons"],
            item["cost_mln_rub"],
        ),
    )
    s = plan.summary
    canonical_payload = {
        "region_id": str(plan.region_id),
        "scenario": str(plan.scenario),
        "actions": sorted_actions,
        "summary": {
            "total_planned_tons": round(float(s.total_planned_tons), 3),
            "delivered_tons": round(float(s.delivered_tons), 3),
            "unmet_tons": round(float(s.unmet_tons), 3),
            "cat1_completion_pct": round(float(s.cat1_completion_pct), 3),
            "cat1_timely_pre_freeze_pct": round(float(s.cat1_timely_pre_freeze_pct), 3),
            "total_cost_mln_rub": round(float(s.total_cost_mln_rub), 3),
            "accelerated_river_tons": round(float(s.accelerated_river_tons), 3),
            "reallocated_vessel_tons": round(float(s.reallocated_vessel_tons), 3),
            "lighterage_tons": round(float(s.lighterage_tons), 3),
            "winter_road_tons": round(float(s.winter_road_tons), 3),
            "aviation_tons": round(float(s.aviation_tons), 3),
            "aviation_flights_count": int(s.aviation_flights_count),
            "groundings_count": int(s.groundings_count),
        },
    }
    raw = json.dumps(
        canonical_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def evaluate_slo_411fz(plan: ReroutePlan, *, delta_cost_pct: float = 0.0) -> Slo411fzStatus:
    """Evaluate 411-FZ business SLO status: PASS | WARN | BREACH."""
    s = plan.summary
    diag = plan.solver_diagnostics
    dead_gap_ok = True if diag is None else bool(diag.dead_gap_cat1_protected)
    if s.unmet_tons > 0.0 or s.groundings_count > 0 or s.cat1_completion_pct < 95.0 or not dead_gap_ok:
        return "BREACH"
    if s.cat1_timely_pre_freeze_pct >= 99.5 and s.cat1_completion_pct >= 99.5 and delta_cost_pct < 10.0:
        return "PASS"
    if s.cat1_completion_pct >= 95.0:
        return "WARN"
    return "BREACH"


def compute_hitl_quote(
    region: dict[str, Any],
    baseline_plan: ReroutePlan,
    *,
    excluded_actions: list[str] | None = None,
    node_caps: dict[str, dict[str, float]] | None = None,
    scenario: str = "baseline",
    forecast: dict[str, Any] | None = None,
    budget_baseline_plan: ReroutePlan | None = None,
) -> dict[str, Any]:
    """Run live HiGHS LP for dispatcher overrides and compute LATCH price-of-override quote."""
    t0 = time.perf_counter()
    base_req = baseline_plan.request
    eff_scenario = "baseline"
    # Все поля базового запроса (в т.ч. цель/бюджет/запреты Sprint 4B) + правки диспетчера.
    override_req = base_req.model_copy(
        update={
            "scenario": eff_scenario,
            "excluded_actions": list(excluded_actions or []),
            "node_caps": {k: dict(v) for k, v in (node_caps or {}).items()},
            "pareto_mode": False,
        }
    )
    decision = _decision_date(region, override_req)
    fc = _ensure_route_forecast(region, override_req, forecast, decision)
    if override_req.has_sprint4_fields:
        quoted_plan = solve_objective_plan(region, override_req, fc, baseline_plan=budget_baseline_plan)
    else:
        quoted_plan = _compute_plan_core(region, override_req, forecast=fc, include_explain=False)
    return quote_from_plans(
        region,
        baseline_plan,
        quoted_plan,
        t0=t0,
        excluded_actions=list(override_req.excluded_actions),
        node_caps={k: dict(v) for k, v in override_req.node_caps.items()},
    )


def quote_from_plans(
    region: dict[str, Any],
    baseline_plan: ReroutePlan,
    quoted_plan: ReroutePlan,
    *,
    t0: float | None = None,
    excluded_actions: list[str] | None = None,
    node_caps: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """LATCH-котировка двух готовых планов (без пересчёта): дельты, риск-шлюз, SLO 411-ФЗ, SHA-256.

    Используется и ручными правками (после пересчёта), и принятием уже сохранённого неизменяемого плана.
    """
    t0 = time.perf_counter() if t0 is None else t0
    eff_scenario = "baseline"
    plan_sha256 = compute_plan_sha256(quoted_plan)
    baseline_sha256 = compute_plan_sha256(baseline_plan)
    quoted_plan = quoted_plan.model_copy(update={"plan_sha256": plan_sha256})
    compute_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    bs = baseline_plan.summary
    qs = quoted_plan.summary
    delta_cost_mln_rub = round(qs.total_cost_mln_rub - bs.total_cost_mln_rub, 1)
    delta_cost_pct = (
        round((delta_cost_mln_rub / bs.total_cost_mln_rub) * 100.0, 2)
        if bs.total_cost_mln_rub > 0.0
        else 0.0
    )
    delta_aviation_flights = int(qs.aviation_flights_count - bs.aviation_flights_count)
    delta_cat1_pre = round(qs.cat1_timely_pre_freeze_pct - bs.cat1_timely_pre_freeze_pct, 1)
    delta_unmet_tons = round(qs.unmet_tons - bs.unmet_tons, 1)

    is_green = delta_cost_pct < 5.0 and delta_cat1_pre >= 0.0 and delta_unmet_tons <= 0.0
    risk_tier: HitlRiskTier = "green" if is_green else "red"
    critical_budget_impact = delta_cost_pct >= 10.0
    requires_reason_confirmation = not is_green
    slo_411fz_status = evaluate_slo_411fz(quoted_plan, delta_cost_pct=delta_cost_pct)

    risk_reasons_ru: list[str] = []
    if critical_budget_impact:
        risk_reasons_ru.append(
            f"Критический бюджетный удар: +{delta_cost_mln_rub:.1f} млн ₽ (+{delta_cost_pct:.2f}% ≥ 10%)."
        )
    elif delta_cost_pct >= 5.0:
        risk_reasons_ru.append(
            f"Рост затрат превышает порог 5%: +{delta_cost_mln_rub:.1f} млн ₽ (+{delta_cost_pct:.2f}%)."
        )
    if delta_cat1_pre < 0.0:
        risk_reasons_ru.append(
            f"Снижение своевременного завоза 1-й кат. до ледостава: {delta_cat1_pre:.1f} п.п."
        )
    if delta_unmet_tons > 0.0:
        risk_reasons_ru.append(f"Возникает дополнительный недовоз: +{delta_unmet_tons:.1f} т.")
    if not risk_reasons_ru:
        risk_reasons_ru.append(
            f"Правка в зелёной зоне: Δ бюджета {delta_cost_pct:+.2f}% (<5%), "
            "без потерь Cat-1 до ледостава и без роста недовоза — допускается коммит в 1 клик."
        )

    sign_cost = "+" if delta_cost_mln_rub > 0 else ("−" if delta_cost_mln_rub < 0 else "")
    sign_fl = "+" if delta_aviation_flights > 0 else ("−" if delta_aviation_flights < 0 else "")
    sign_c1 = "+" if delta_cat1_pre > 0 else ("−" if delta_cat1_pre < 0 else "")
    price_of_override_ru = (
        f"Цена ручного вмешательства: {sign_cost}{abs(delta_cost_mln_rub):.1f} млн ₽ "
        f"({delta_cost_pct:+.2f}%), {sign_fl}{abs(delta_aviation_flights)} авиарейс., "
        f"Cat-1 до ледостава {sign_c1}{abs(delta_cat1_pre):.1f} п.п."
    )

    return {
        "region_id": str(region["region_id"]),
        "scenario": eff_scenario,
        "excluded_actions": list(excluded_actions or []),
        "node_caps": {k: dict(v) for k, v in (node_caps or {}).items()},
        "delta_cost_mln_rub": delta_cost_mln_rub,
        "delta_cost_pct": delta_cost_pct,
        "delta_aviation_flights": delta_aviation_flights,
        "delta_cat1_timely_pre_freeze_pct": delta_cat1_pre,
        "delta_unmet_tons": delta_unmet_tons,
        "plan_sha256": plan_sha256,
        "baseline_sha256": baseline_sha256,
        "compute_ms": compute_ms,
        "risk_tier": risk_tier,
        "critical_budget_impact": critical_budget_impact,
        "requires_reason_confirmation": requires_reason_confirmation,
        "slo_411fz_status": slo_411fz_status,
        "risk_reasons_ru": risk_reasons_ru,
        "price_of_override_ru": price_of_override_ru,
        "baseline_summary": to_dict(bs),
        "quoted_summary": to_dict(qs),
        "quoted_plan": quoted_plan,
        "fgis_write_back": False,
        "provenance": "MODEL",
    }


def _region_with_fleet_mults(region: dict[str, Any], mults: dict[str, float], lgt_cap_scale: float = 1.0) -> dict[str, Any]:
    """Region copy for a Pareto strategy.

    ``mults`` are steering weights for the LP objective only (``_steering_cost_mults``): the fleet
    tariffs stay real, so the strategy's reported costs are comparable with «Мин. бюджет».
    ``lgt_cap_scale`` is a real constraint (reserve of barge capacity).
    """
    reg_copy = dict(region)
    steering = dict(region.get("_steering_cost_mults") or {})
    for mode, mult in mults.items():
        steering[mode] = float(steering.get(mode, 1.0)) * float(mult)
    reg_copy["_steering_cost_mults"] = steering
    if lgt_cap_scale != 1.0:
        new_fleet: list[dict[str, Any]] = []
        for f in region.get("fleet", []):
            fc = dict(f)
            if str(fc.get("type", "")) == "LIGHTERAGE_BARGE" and fc.get("max_seasonal_capacity_tons") is not None:
                fc["max_seasonal_capacity_tons"] = round(float(fc["max_seasonal_capacity_tons"]) * lgt_cap_scale, 1)
            new_fleet.append(fc)
        reg_copy["fleet"] = new_fleet
    return reg_copy


def compute_pareto_portfolio(
    region: dict[str, Any],
    base_request: RerouteRequest,
    *,
    forecast: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compute QD-Rec 4-strategy Pareto portfolio via unified HiGHS LP.

    Every strategy honours the dispatcher's restrictions (``excluded_actions``/``node_caps``), so
    whichever strategy the UI picks for the goal never brings back a measure the dispatcher removed.
    Strategy steering changes only the LP objective; all costs are reported at real tariffs.
    With restrictions, a fifth strategy ``dispatcher_override`` (= «Мин. бюджет» under the
    restrictions) is appended: its trade-off shows the cost of the manual edits against the
    unrestricted minimum budget.
    """
    req = base_request.model_copy(update={"pareto_mode": False})
    decision = _decision_date(region, req)
    fc = _ensure_route_forecast(region, req, forecast, decision)

    plan_min_budget = _compute_plan_core(
        region, req, forecast=fc, include_explain=False, extract_lp_duals_only=True
    )
    base_shadow_prices = list(plan_min_budget.shadow_prices)

    # Lexicographic: max cat-1 delivered before freeze-up, then the cheapest such plan.
    plan_max_cat1 = _compute_plan_core(
        region, req, forecast=fc, include_explain=False, lp_objective="max_cat1_timely"
    )

    reg_min_avia = _region_with_fleet_mults(region, {"AVIATION_AN26": 2.5})
    plan_min_avia = _compute_plan_core(reg_min_avia, req, forecast=fc, include_explain=False)

    reg_bal = _region_with_fleet_mults(region, {"AVIATION_AN26": 1.4}, lgt_cap_scale=0.80)
    plan_balanced = _compute_plan_core(reg_bal, req, forecast=fc, include_explain=False)

    candidates: list[tuple[str, str, ReroutePlan]] = [
        ("min_budget", "Мин. бюджет", plan_min_budget),
        ("max_cat1_pre_freeze", "Макс. Cat-1 до ледостава", plan_max_cat1),
        ("min_aviation", "Мин. авиарейсов", plan_min_avia),
        ("balanced_resilient", "Сбалансированный резерв", plan_balanced),
    ]

    has_override = bool(base_request.excluded_actions or base_request.node_caps)
    clean_min_budget: ReroutePlan | None = None
    if has_override:
        clean_req = req.model_copy(update={"excluded_actions": [], "node_caps": {}})
        clean_min_budget = _compute_plan_core(region, clean_req, forecast=fc, include_explain=False)
        candidates.append(("dispatcher_override", "План с правками диспетчера", plan_min_budget))

    raw_items: list[ParetoStrategy] = []
    for sid, label_ru, pl in candidates:
        s = pl.summary
        # dispatcher_override is compared with the unrestricted minimum budget (price of manual edits).
        ref_plan = clean_min_budget if (sid == "dispatcher_override" and clean_min_budget is not None) else plan_min_budget
        bs = ref_plan.summary
        delta_cost = round(s.total_cost_mln_rub - bs.total_cost_mln_rub, 1)
        delta_cost_pct = round((delta_cost / bs.total_cost_mln_rub) * 100.0, 2) if bs.total_cost_mln_rub > 0.0 else 0.0
        delta_fl = int(s.aviation_flights_count - bs.aviation_flights_count)
        delta_c1_pre = round(s.cat1_timely_pre_freeze_pct - bs.cat1_timely_pre_freeze_pct, 1)
        delta_unmet = round(s.unmet_tons - bs.unmet_tons, 1)
        hyp_ru, trade_ru, highlights = explain_pareto_strategy(
            strategy_id=sid,
            label_ru=label_ru,
            plan=pl,
            base_plan=ref_plan,
            shadow_prices=base_shadow_prices,
            excluded_actions=base_request.excluded_actions if sid == "dispatcher_override" else None,
            node_caps=base_request.node_caps if sid == "dispatcher_override" else None,
        )
        raw_items.append(
            ParetoStrategy(
                strategy_id=sid,
                label_ru=label_ru,
                hypothesis_ru=hyp_ru,
                tradeoff_ru=trade_ru,
                is_dominated=False,
                is_recommended_default=(sid == "min_budget"),
                slo_411fz_status=evaluate_slo_411fz(pl, delta_cost_pct=delta_cost_pct),
                plan_sha256=compute_plan_sha256(pl),
                delta_cost_mln_rub=delta_cost,
                delta_cost_pct=delta_cost_pct,
                delta_aviation_flights=delta_fl,
                delta_cat1_timely_pre_freeze_pct=delta_c1_pre,
                delta_unmet_tons=delta_unmet,
                summary=s,
                actions=list(pl.actions),
                shadow_price_highlights=highlights,
                provenance="MODEL",
            )
        )

    for i, cand in enumerate(raw_items):
        if cand.strategy_id in ("dispatcher_override", "balanced_resilient"):
            continue
        ci = (
            cand.summary.total_cost_mln_rub,
            -cand.summary.cat1_timely_pre_freeze_pct,
            float(cand.summary.aviation_flights_count),
            cand.summary.unmet_tons,
        )
        for j, other in enumerate(raw_items):
            if i == j:
                continue
            cj = (
                other.summary.total_cost_mln_rub,
                -other.summary.cat1_timely_pre_freeze_pct,
                float(other.summary.aviation_flights_count),
                other.summary.unmet_tons,
            )
            if all(a <= b + 1e-6 for a, b in zip(cj, ci)) and any(a < b - 1e-6 for a, b in zip(cj, ci)):
                raw_items[i] = cand.model_copy(update={"is_dominated": True})
                break

    return [to_dict(item) for item in raw_items]



OBJECTIVE_LABELS_RU: dict[str, str] = {
    "max_delivery": "Макс. доставка (кат. 1 → своевременность)",
    "min_cost": "Мин. транспортные затраты",
    "min_risk": "Мин. ожидаемый риск срыва",
    "balanced": "Сбалансированный (нормированная сумма)",
}


def compute_objective_portfolio(
    region: dict[str, Any],
    base_request: RerouteRequest,
    *,
    forecast: dict[str, Any] | None = None,
    baseline_plan: ReroutePlan | None = None,
) -> list[ReroutePlan]:
    """portfolio_mode=objectives: по одному плану на каждую цель (тот же прогноз, запреты и бюджет)."""
    decision = _decision_date(region, base_request)
    fc = _ensure_route_forecast(region, base_request, forecast, decision)
    return [
        solve_objective_plan(region, base_request.model_copy(update={"objective": obj, "pareto_mode": False}), fc,
                             baseline_plan=baseline_plan)
        for obj in ("max_delivery", "min_cost", "min_risk", "balanced")
    ]


def objective_portfolio_strategies(plans: list[ReroutePlan], reference: ReroutePlan) -> list[dict[str, Any]]:
    """ParetoStrategy для планов по целям; дельты — к legacy-плану того же запроса (reference)."""
    bs = reference.summary
    items: list[ParetoStrategy] = []
    for pl in plans:
        obj = pl.request.objective
        s = pl.summary
        orr = pl.objective_result
        delta_cost = round(s.total_cost_mln_rub - bs.total_cost_mln_rub, 1)
        delta_cost_pct = round((delta_cost / bs.total_cost_mln_rub) * 100.0, 2) if bs.total_cost_mln_rub > 0.0 else 0.0
        risk = orr.expected_risk_mln_rub if orr else 0.0
        items.append(
            ParetoStrategy(
                strategy_id=f"objective_{obj}",
                label_ru=OBJECTIVE_LABELS_RU.get(str(obj), str(obj)),
                hypothesis_ru=OBJECTIVE_DEFINITIONS_RU[obj],
                tradeoff_ru=(
                    f"Транспорт {s.transport_cost_mln_rub:.1f} млн ₽, ожидаемый риск {risk:.1f} млн ₽, "
                    f"недовоз {s.unmet_tons:.1f} т, отложено {s.deferred_tons:.1f} т (не доставлено), "
                    f"авиа {s.aviation_flights_count} рейс."
                ),
                is_dominated=False,
                is_recommended_default=(obj == "balanced"),
                slo_411fz_status=evaluate_slo_411fz(pl, delta_cost_pct=delta_cost_pct),
                plan_sha256=pl.plan_sha256 or compute_plan_sha256(pl),
                delta_cost_mln_rub=delta_cost,
                delta_cost_pct=delta_cost_pct,
                delta_aviation_flights=int(s.aviation_flights_count - bs.aviation_flights_count),
                delta_cat1_timely_pre_freeze_pct=round(s.cat1_timely_pre_freeze_pct - bs.cat1_timely_pre_freeze_pct, 1),
                delta_unmet_tons=round(s.unmet_tons - bs.unmet_tons, 1),
                summary=s,
                actions=list(pl.actions),
                shadow_price_highlights=[],
                provenance="MODEL",
                objective=obj,
                plan_id=pl.plan_id,
                objective_result=orr,
            )
        )
    # Доминирование по (транспорт, ожидаемый риск, недовоз, отложено).
    def vec(it: ParetoStrategy) -> tuple[float, ...]:
        r = it.objective_result.expected_risk_mln_rub if it.objective_result else 0.0
        return (it.summary.transport_cost_mln_rub, r, it.summary.unmet_tons, it.summary.deferred_tons)

    out = []
    for i, it in enumerate(items):
        vi = vec(it)
        dom = any(
            all(a <= b + 1e-6 for a, b in zip(vec(o), vi)) and any(a < b - 1e-6 for a, b in zip(vec(o), vi))
            for j, o in enumerate(items) if j != i
        )
        out.append(to_dict(it.model_copy(update={"is_dominated": dom})))
    return out

def solve_reroute(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
    with_counterfactuals: bool = True,
) -> ReroutePlan:
    decision = _decision_date(region, req)
    fc = _ensure_route_forecast(region, req, forecast, decision)
    plan = _compute_plan_core(region, req, forecast=fc, include_explain=True)
    if with_counterfactuals:
        cf_report = compute_counterfactuals(region, req, forecast=fc, base_plan=plan)
        plan = plan.model_copy(update={"counterfactuals": cf_report.levers})
    updates: dict[str, Any] = {"plan_sha256": compute_plan_sha256(plan)}
    if req.pareto_mode:
        updates["pareto_portfolio"] = [
            ParetoStrategy(**item) for item in compute_pareto_portfolio(region, req, forecast=fc)
        ]
    return plan.model_copy(update=updates)


def compute_counterfactuals(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
    base_plan: ReroutePlan | None = None,
) -> CounterfactualReport:
    """Canonical unified 4-scenario counterfactual engine (delegates to solver.explain)."""
    return _compute_counterfactuals_impl(
        region=region,
        req=req,
        forecast=forecast,
        base_plan=base_plan,
        solve_core_fn=_compute_plan_core,
    )


def compare_2026_retrospective(region: dict[str, Any]) -> dict[str, Any]:
    return compare_region_rolling(region)


__all__ = [
    "ESTUARINE_BAR_PROFILES",
    "MAX_WIND_SETDOWN_CM",
    "_compute_plan_core",
    "compare_2026_retrospective",
    "compute_counterfactuals",
    "compute_hitl_quote",
    "compute_nonhydro_capacity_factors",
    "compute_pareto_portfolio",
    "compute_plan_sha256",
    "compute_shadow_prices",
    "compute_wind_setdown_cm",
    "evaluate_slo_411fz",
    "is_estuarine_bar_node",
    "solve_reroute",
]
