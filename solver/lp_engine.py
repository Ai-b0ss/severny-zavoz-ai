from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, lil_matrix, vstack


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
# Горизонт прогноза (сут). Проход внутри него проверяется жёстко по p05 дня. Проход позже не имеет
# своего прогноза: берётся состояние на 14-е сутки как мягкая оценка с ценой риска, без запрета.
DAILY_HORIZON_DAYS = 14
# ASSUMPTION: отложенная до следующего прогноза тонна дороже такой же отправленной сейчас на эту долю тарифа.
DEFER_PREMIUM_SHARE = 0.02
# Квантиль, по которому проход внутри горизонта проверяется жёстко. p10 после калибровки по участкам
# (ml.bundle.compute_online_depth_shifts) действительно оставляет ниже себя около 10 % фактов;
# оставшийся риск входит в цену рейса. Переопределяется navigation_constraints.passage_gate_quantile.
PASSAGE_GATE_QUANTILE = "p10"
# ASSUMPTION: цена срыва гружёного рейса в плане = простой судна на цикл рейса, как в ретроспективе.
# Фактическую цену срыва (топливо, частичный фрахт) нужно получить у перевозчика.
FAILED_TRIP_COST_BASIS = "idle"
GATE_KEYS = {"p05": "depth_p05_cm", "p10": "depth_p10_cm"}
GATE_QUANTILE_VALUES = {"p05": 0.05, "p10": 0.10}
# ASSUMPTION: откладывать нечего, если по состоянию на 14-е сутки рейс скорее не пройдёт, чем пройдёт.
DEFER_MAX_RISK = 0.5
# ASSUMPTION: если порожний возврат за горизонтом не пройдёт, судно ждёт воды около одного транзита.
EMPTY_RETURN_WAIT_TRANSITS = 1.0
# ASSUMPTION: ставка простоя судна, если в конфиге нет carrier.demurrage_rate_rub_per_day.
DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY = 220_000.0
# ASSUMPTION: в ежедневной замкнутой ретроспективе квантиль прохода выбирается по правилу
# Ньюсвендора из соотношения цены переноса на зимник (c_u) и цены срыва рейса (1.5·c_u + демередж),
# ограниченному коридором [0.10, 0.45], и интерполируется поверх откалиброванных по участкам квантилей (p01–p25, p50).
NEWSVENDOR_SAFETY_MULTIPLIER = 1.5
ROLLING_RISK_QUANTILE_MIN = 0.10
ROLLING_RISK_QUANTILE_MAX = 0.45
_STD_NORM = NormalDist(0.0, 1.0)
_Z_P10 = _STD_NORM.inv_cdf(0.10)
_Z_P25 = _STD_NORM.inv_cdf(0.25)
# Безразмерные коэффициенты продолжения (DP continuation value) для скользящего горизонта (allow_defer=False):
# опционная стоимость ожидания более глубокой воды при запасе дней и приоритет узлов с более ранним закрытием (EDF).
ROLLING_WAIT_BETA = 1.5
ROLLING_TREND_GAMMA = 1.0
ROLLING_EDF_ALPHA = 1.5
ROLLING_CAT1_PROTECT_SHARE = 0.8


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
    # Заполняется только при явной цели (objective) или бюджетном лимите; legacy-вызов оставляет пустым.
    objective_info: dict[str, Any] = field(default_factory=dict)


# Цели оптимизации Sprint 4B (см. CONTRACT.md §Objectives). None = прежняя (legacy) обобщённая стоимость.
OBJECTIVES = ("max_delivery", "min_cost", "min_risk", "balanced")
# Internal goals used by the Pareto portfolio only (not part of the public API ``objective``).
# ``max_cat1_timely``: min cat-1 unmet → min cat-1 deferred/late (after freeze-up) → min generalized cost.
INTERNAL_OBJECTIVES = ("max_cat1_timely",)
# ASSUMPTION: вес категории 1 (жизнеобеспечение, 411-ФЗ) в тоннажных целях — в 10 раз выше категории 2;
# совпадает с соотношением существующего приоритетного tie-break EARLY_DISPATCH (10 : 1).
CATEGORY_PRIORITY_WEIGHT = {1: 10.0, 2: 1.0}
# Допуск фиксации уровня лексикографической цели (относительный + абсолютный), чтобы следующий
# уровень не стал недопустимым из-за численной погрешности HiGHS.
LEX_REL_TOL = 1e-7
LEX_ABS_TOL = 1e-4
MAX_BUDGET_TIGHTEN_ITERATIONS = 5
# Абсолютный допуск бюджетного лимита (₽): точность хранения затрат в DTO — 1e-4 млн ₽ = 100 ₽ (округление, не резерв).
BUDGET_ABS_TOL_RUB = 100.0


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
) -> list[tuple[dict[str, Any], dict[str, dict[str, Any]]]]:
    prepared = []
    for segment in route:
        if not segment.get("days"):
            raise ValueError(f"Нет дневного прогноза для участка {segment.get('segment_id')}")
        prepared.append((segment, {row["date"]: row for row in segment["days"]}))
    return prepared


def _forecast_row(
    segment: dict[str, Any],
    days_map: dict[str, dict[str, Any]],
    passage_date: date,
    issued: date,
) -> tuple[dict[str, Any], bool]:
    """Строка прогноза на дату прохода и признак, что дата внутри 14-суточного горизонта.

    За горизонтом возвращается строка последнего (14-го) дня.
    """
    horizon = (passage_date - issued).days
    if horizon > DAILY_HORIZON_DAYS:
        return segment["days"][-1], False
    row = days_map.get(passage_date.isoformat())
    if row is None and horizon <= 0:
        row = segment["days"][0]
    if row is None:
        raise ValueError(f"Нет дневной глубины для участка {segment['segment_id']} на {passage_date}")
    return row, True


def _below_probability(row: dict[str, Any], required_cm: float) -> float:
    """P(глубина < required_cm) линейной интерполяцией квантилей строки прогноза."""
    points = [
        (float(row[key]), tau)
        for key, tau in (
            ("depth_p01_cm", 0.01),
            ("depth_p02_cm", 0.02),
            ("depth_p05_cm", 0.05),
            ("depth_p10_cm", 0.10),
            ("depth_p25_cm", 0.25),
            ("depth_p50_cm", 0.50),
            ("depth_p75_cm", 0.75),
        )
        if row.get(key) is not None
    ]
    is_flat_base = (
        row.get("depth_p01_cm") is not None
        and row.get("depth_p50_cm") is not None
        and abs(float(row["depth_p50_cm"]) - float(row["depth_p01_cm"])) <= 1e-9
    )
    if is_flat_base or (len(points) > 1 and any(d1 < d0 - 1e-9 for (d0, _), (d1, _) in zip(points, points[1:]))):
        points = [
            (float(row[key]), tau)
            for key, tau in (
                ("depth_p01_cm", 0.01),
                ("depth_p02_cm", 0.02),
                ("depth_p05_cm", 0.05),
                ("depth_p10_cm", 0.10),
                ("depth_p50_cm", 0.50),
            )
            if row.get(key) is not None
        ]
    low_depth, low_tau = points[0]
    high_depth, high_tau = points[-1]
    if len(points) > 1 and high_depth - low_depth <= 1e-9:
        return 0.0 if required_cm <= high_depth + 1e-9 else 1.0
    if required_cm <= low_depth:
        return low_tau
    for (d0, t0), (d1, t1) in zip(points, points[1:]):
        if required_cm <= d1:
            return t1 if d1 - d0 <= 1e-9 else t0 + (t1 - t0) * (required_cm - d0) / (d1 - d0)
    spread = high_depth - float(row.get("depth_p10_cm", low_depth))
    if spread <= 1e-9:
        return 1.0
    return min(0.999, high_tau + 0.4 * (required_cm - high_depth) / spread)


def calibrated_rolling_risk_quantile(region: dict[str, Any]) -> float:
    """Strictly causal Newsvendor risk quantile for daily rolling river dispatch.

    Balances congestion-adjusted underage cost ``c_u = rho_eff * (winter_tariff - std_tariff)``
    (marginal winter-road diversion premium weighted by static seasonal fleet utilization at
    midpoint partial-load factor ``(1 + F_MIN) / 2``) against overage cost
    ``c_o = NEWSVENDOR_SAFETY_MULTIPLIER * c_u + c_dem`` (lost vessel cycle + operational safety
    buffer + turnaround demurrage per ton of an aborted loaded trip):
        tau* = clamp(c_u / ((1 + NEWSVENDOR_SAFETY_MULTIPLIER) * c_u + c_dem), ROLLING_RISK_QUANTILE_MIN, ROLLING_RISK_QUANTILE_MAX).
    Uses only static region fleet/tariff/carrier/demand/season config (zero observations, zero region IDs).
    """
    fleet = {item["type"]: item for item in region.get("fleet", [])}
    std = fleet.get("RIVER_STANDARD")
    winter = fleet.get("WINTER_ROAD")
    if std is None or winter is None:
        return ROLLING_RISK_QUANTILE_MIN
    std_tariff = float(std.get("tariff_rub_per_ton") or 0.0)
    winter_tariff = float(winter.get("tariff_rub_per_ton") or 0.0)
    raw_diversion = max(1.0, winter_tariff - std_tariff)
    cap = max(1.0, float(std.get("capacity_tons") or 1000.0))
    loading = float(std.get("loading_days") or DEFAULT_LOADING_DAYS)
    nodes = region.get("nodes") or []
    avg_transit = (
        sum(float(n.get("river_transit_days", 10)) for n in nodes) / len(nodes)
        if nodes
        else 10.0
    )
    cycle_days = 2.0 * avg_transit + loading
    rate = float(
        (region.get("carrier") or {}).get("demurrage_rate_rub_per_day", DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY)
    )
    c_dem = max(0.0, cycle_days * rate / cap)

    # Static seasonal fleet utilization rho_eff in (0, 1]: congested basins face winter-road
    # diversion on skipped cycles, while slack basins can reschedule within the open river window.
    rho_eff = 1.0
    hist = region.get("historical_2026") or {}
    nav_start_s = hist.get("navigation_start_date")
    freeze_s = hist.get("freeze_up_date")
    if nodes and nav_start_s and freeze_s:
        try:
            nav_days = (date.fromisoformat(str(freeze_s)) - date.fromisoformat(str(nav_start_s))).days
        except ValueError:
            nav_days = 0
        if nav_days > 0:
            n_vessels = _vessels_count_for_mode(region, std, "RIVER_STANDARD")
            min_f = float((region.get("navigation_constraints") or {}).get("minimum_load_fraction", F_MIN))
            mid_load_factor = 0.5 * (1.0 + max(0.1, min(1.0, min_f)))
            req_vd = sum(
                (float(n.get("demand_cat1_tons", 0.0)) + float(n.get("demand_cat2_tons", 0.0)))
                / (cap * mid_load_factor)
                * (2.0 * float(n.get("river_transit_days", 10)) + loading)
                for n in nodes
            )
            avail_vd = max(1.0, n_vessels * float(nav_days))
            if req_vd > 0.0:
                rho_eff = min(1.0, req_vd / avail_vd)

    c_under = max(1.0, rho_eff * raw_diversion)
    c_over = NEWSVENDOR_SAFETY_MULTIPLIER * c_under + c_dem
    tau = c_under / (c_under + c_over)
    return max(ROLLING_RISK_QUANTILE_MIN, min(ROLLING_RISK_QUANTILE_MAX, tau))


def _interpolate_quantile_depth(
    p05: float,
    p10: float,
    p50: float,
    risk_quantile: float,
    *,
    p01: float | None = None,
    p02: float | None = None,
    p25: float | None = None,
) -> float:
    """Monotone causal interpolation across per-segment calibrated lower quantiles (p01..p25) and p50."""
    q05 = float(p05)
    q10 = max(q05, float(p10))
    q50 = max(q10, float(p50))
    if risk_quantile <= 0.05 + 1e-9:
        if risk_quantile >= 0.05 - 1e-9 or (p01 is None and p02 is None):
            return q05
        knots: list[tuple[float, float]] = []
        if p01 is not None:
            knots.append((0.01, min(q05, float(p01))))
        if p02 is not None:
            lo = knots[-1][1] if knots else float(p02)
            knots.append((0.02, min(q05, max(lo, float(p02)))))
        knots.append((0.05, q05))
        if risk_quantile <= knots[0][0]:
            return knots[0][1]
        for (t0, d0), (t1, d1) in zip(knots, knots[1:]):
            if risk_quantile <= t1:
                w = (risk_quantile - t0) / max(1e-12, t1 - t0)
                return d0 + w * (d1 - d0)
        return q05
    if risk_quantile <= 0.10 + 1e-9:
        if abs(risk_quantile - 0.10) <= 1e-9:
            return q10
        w = (risk_quantile - 0.05) / 0.05
        return q05 + w * (q10 - q05)
    if risk_quantile >= 0.50:
        return q50
    if p25 is not None:
        q25 = min(q50, max(q10, float(p25)))
        if abs(risk_quantile - 0.25) <= 1e-9:
            return q25
        z_r = _STD_NORM.inv_cdf(risk_quantile)
        if risk_quantile < 0.25:
            w = (z_r - _Z_P10) / max(1e-12, _Z_P25 - _Z_P10)
            return q10 + w * (q25 - q10)
        w = 1.0 - (z_r / _Z_P25)
        return q25 + w * (q50 - q25)
    # Normal-quantile-scale interpolation anchored on per-segment calibrated p10 and p50.
    w = 1.0 - (_STD_NORM.inv_cdf(risk_quantile) / _Z_P10)
    return q10 + w * (q50 - q10)


def _row_depth_at_quantile(row: dict[str, Any], risk_quantile: float) -> float:
    """Resolve passage depth at ``risk_quantile`` from a daily forecast row (using calibrated p01..p25, p50)."""
    p05 = float(row["depth_p05_cm"])
    if abs(risk_quantile - 0.05) <= 1e-9:
        return p05
    p10 = float(row.get("depth_p10_cm", p05))
    if abs(risk_quantile - 0.10) <= 1e-9:
        return p10
    p50 = float(row.get("depth_p50_cm", p10))
    p01 = float(row["depth_p01_cm"]) if row.get("depth_p01_cm") is not None else None
    p02 = float(row["depth_p02_cm"]) if row.get("depth_p02_cm") is not None else None
    p25 = (
        float(row["depth_p25_cm"])
        if row.get("depth_p25_cm") is not None and abs(p50 - p05) > 1e-9
        else None
    )
    return _interpolate_quantile_depth(p05, p10, p50, risk_quantile, p01=p01, p02=p02, p25=p25)


def _planning_depth(row: dict[str, Any], risk_quantile: float | None = None) -> float:
    """Глубина, под которую подбирается загрузка за горизонтом (по умолчанию p10, или tau* в ретроспективе)."""
    if risk_quantile is not None:
        return _row_depth_at_quantile(row, risk_quantile)
    return float(row.get("depth_p10_cm", row["depth_p05_cm"]))


def _passage(
    route: list[dict[str, Any]],
    vessel: dict[str, Any],
    departure: date,
    issued: date,
    ukc_cm: int,
    permit_partial: bool,
    minimum_load_fraction: float = F_MIN,
    gate_quantile: str = PASSAGE_GATE_QUANTILE,
    risk_quantile: float | None = None,
) -> tuple[float, tuple[dict[str, Any], ...], float]:
    """Check outbound loaded passage on every route segment at departure + transit_offset_days."""
    fraction, checks, _, risk, _, _, _, _ = _passage_with_return(
        _segment_lookup_maps(route),
        vessel,
        departure,
        issued,
        ukc_cm,
        permit_partial,
        transit_days=None,
        loading_days=int(vessel.get("loading_days") or DEFAULT_LOADING_DAYS),
        minimum_load_fraction=minimum_load_fraction,
        gate_quantile=gate_quantile,
        risk_quantile=risk_quantile,
    )
    return fraction, checks, risk


def _passage_with_return(
    prepared_route: list[tuple[dict[str, Any], dict[str, dict[str, Any]]]],
    vessel: dict[str, Any],
    departure: date,
    issued: date,
    ukc_cm: int,
    permit_partial: bool,
    transit_days: int | None,
    loading_days: int,
    minimum_load_fraction: float = F_MIN,
    gate_quantile: str = PASSAGE_GATE_QUANTILE,
    risk_quantile: float | None = None,
) -> tuple[float, tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], float, str | None, float, float, float]:
    """Check outbound loaded passage (gate/risk quantile + partial load) AND empty return passage (>= empty + UKC).

    The gate quantile (``p10`` by default, or causal Newsvendor ``risk_quantile`` in daily rolling dispatch)
    is checked hard inside the horizon; the probability of missing the draft (inside and beyond the horizon)
    is returned for pricing.

    Return date for segment s: departure + transit_days + loading_days + (transit_days - offset_s).
    Checks inside the 14-day horizon are hard (``binding: True``). Later passages have no forecast of their
    own: the day-14 state is used as a soft estimate (``binding: False``) — the load is trimmed towards its
    planning depth where possible and the probability to miss the draft is returned for pricing.
    """
    margin = float("inf")
    soft_margin = float("inf")
    empty_req = required_empty_depth_cm(vessel, ukc_cm)
    hull = _vessel_hull_cm(vessel, ukc_cm)
    span = hull - float(vessel["draft_empty_cm"])
    if span <= 0:
        raise ValueError(f"Неверная осадка судна {vessel['type']}: draft_hull_cm <= draft_empty_cm")

    if risk_quantile is not None:
        eff_q = float(risk_quantile)
        q_label = f"p{int(round(eff_q * 100)):02d}"
    else:
        eff_q = GATE_QUANTILE_VALUES[gate_quantile]
        q_label = gate_quantile
    checks: list[dict[str, Any]] = []
    advisory_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    min_out_depth = float("inf")
    for seg, days_map in prepared_route:
        passage_date = departure + timedelta(days=int(seg["transit_offset_days"]))
        row, binding = _forecast_row(seg, days_map, passage_date, issued)
        all_rows.append(row)
        depth = _row_depth_at_quantile(row, eff_q)
        if binding:
            min_out_depth = min(min_out_depth, depth)
            margin = min(margin, (math.floor(depth) - empty_req) / span)
        else:
            advisory_rows.append(row)
            soft_margin = min(soft_margin, (math.floor(_planning_depth(row, eff_q)) - empty_req) / span)
        check_entry: dict[str, Any] = {
            "segment_id": seg["segment_id"],
            "date": passage_date.isoformat(),
            "depth_cm": round(depth, 2),
            "gate_quantile": q_label,
            "depth_p05_cm": float(row["depth_p05_cm"]),
            "required_cm": 0.0,
            "binding": binding,
        }
        if risk_quantile is not None:
            check_entry["risk_quantile"] = round(eff_q, 4)
        checks.append(check_entry)
    if min_out_depth == float("inf"):
        min_out_depth = min(float(c["depth_cm"]) for c in checks)

    fraction = min(1.0, max(0.0, margin))
    if not permit_partial and fraction < 1.0 - 1e-8:
        return 0.0, (), (), 0.0, "LOADED_DRAFT_BLOCKED", min_out_depth, 0.0, 0.0
    if fraction < minimum_load_fraction - 1e-8:
        return 0.0, (), (), 0.0, "LOADED_DRAFT_BLOCKED", min_out_depth, 0.0, 0.0
    if permit_partial and advisory_rows:
        fraction = min(fraction, max(minimum_load_fraction, soft_margin))

    required = required_depth_cm(vessel, fraction, ukc_cm)
    for check in checks:
        check["required_cm"] = round(required, 4)
    # Риск непрохода гружёным: внутри горизонта он остаётся ниже квантиля проверки, за горизонтом — по 14-м суткам.
    loaded_risk = max((_below_probability(row, required) for row in all_rows), default=0.0)

    # Empty return passage check at d + transit + loading + (transit - offset)
    return_checks: list[dict[str, Any]] = []
    min_ret_depth = float("inf")
    return_risk = 0.0
    if transit_days is not None:
        for seg, days_map in reversed(prepared_route):
            offset = int(seg["transit_offset_days"])
            return_offset = transit_days + loading_days + max(0, transit_days - offset)
            return_date = departure + timedelta(days=return_offset)
            row, binding = _forecast_row(seg, days_map, return_date, issued)
            ret_depth = _row_depth_at_quantile(row, eff_q)
            if binding:
                min_ret_depth = min(min_ret_depth, ret_depth)
                if math.floor(ret_depth) + 1e-8 < empty_req:
                    return 0.0, (), (), 0.0, "EMPTY_RETURN_DRAFT_BLOCKED", min_out_depth, min_ret_depth, 0.0
            return_risk = max(return_risk, _below_probability(row, empty_req))
            ret_entry: dict[str, Any] = {
                "segment_id": seg["segment_id"],
                "date": return_date.isoformat(),
                "depth_cm": round(ret_depth, 2),
                "gate_quantile": q_label,
                "depth_p05_cm": float(row["depth_p05_cm"]),
                "required_cm": round(empty_req, 4),
                "binding": binding,
            }
            if risk_quantile is not None:
                ret_entry["risk_quantile"] = round(eff_q, 4)
            return_checks.append(ret_entry)
        if min_ret_depth == float("inf"):
            # Whole empty leg beyond the horizon: binding evidence = loaded passage of the same route.
            min_ret_depth = min_out_depth
    else:
        min_ret_depth = min_out_depth

    return (
        fraction,
        tuple(checks),
        tuple(return_checks),
        loaded_risk,
        None,
        min_out_depth,
        min_ret_depth,
        return_risk,
    )


def _later_outlook(
    prepared_route: list[tuple[dict[str, Any], dict[str, dict[str, Any]]]],
    vessel: dict[str, Any],
    ukc_cm: int,
    permit_partial: bool,
    minimum_load_fraction: float,
    risk_quantile: float | None = None,
) -> tuple[float, float, float]:
    """Загрузка, вероятности непрохода гружёным и порожним после горизонта по состоянию на 14-е сутки."""
    empty = float(vessel["draft_empty_cm"])
    hull = _vessel_hull_cm(vessel, ukc_cm)
    span = hull - empty
    if span <= 0:
        raise ValueError(
            f"Осадка судна {vessel.get('type')} некорректна: draft_hull={hull} <= draft_empty={empty}"
        )
    rows = [seg["days"][-1] for seg, _ in prepared_route]
    fraction = 1.0
    if permit_partial:
        margin = min(
            (math.floor(_planning_depth(row, risk_quantile)) - required_empty_depth_cm(vessel, ukc_cm)) / span
            for row in rows
        )
        fraction = min(1.0, max(minimum_load_fraction, margin))
    required = required_depth_cm(vessel, fraction, ukc_cm)
    empty_req = required_empty_depth_cm(vessel, ukc_cm)
    return (
        fraction,
        max(_below_probability(row, required) for row in rows),
        max(_below_probability(row, empty_req) for row in rows),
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
    allow_defer: bool = True,
    risk_quantile: float | None = None,
    water_capacity_factor: float = 1.0,
    fuel_capacity_factor: float = 1.0,
    wind_setdown_by_node: dict[str, int] | None = None,
    allow_aviation: bool = True,
    objective: str | None = None,
    transport_budget_rub: float | None = None,
) -> LPResult:
    """Solve the multi-day LP.

    ``allow_aviation`` — False запрещает авиамост (верхняя граница переменных = 0, мера в rejected).

    ``objective`` — None = прежняя обобщённая стоимость (bit-for-bit legacy). Иначе одна из
    ``OBJECTIVES``; решается лексикографически (см. ``_solve_objective_stages``).

    ``transport_budget_rub`` — верхняя граница транспортных затрат LP-части плана (тот же показатель,
    что ``LPResult.transport_rub``, включая округление авиарейсов до целых бортов).

    ``allow_defer`` — разрешить меру DEFERRED (груз ждёт следующего прогноза). Нужна разовому плану;
    ежедневная симуляция сезона пересчитывает план каждый день, и там мера только задерживает рейсы.

    ``lighterage_cap_override`` — remaining seasonal barge capacity (the daily retrospective passes
    ``max_seasonal_capacity_tons`` minus tonnage already dispatched, so the seasonal limit is not
    renewed every day).

    ``risk_quantile`` — optional causal depth quantile in ``[0.05, 0.50]``. When ``None``, the static
    plan uses ``navigation_constraints.passage_gate_quantile`` (default ``p10``); daily rolling dispatch
    passes the causal Newsvendor critical fractile from ``calibrated_rolling_risk_quantile``.

    ``water_capacity_factor`` and ``fuel_capacity_factor`` — non-hydrological disruption capacity
    multipliers in ``[0.0, 1.0]`` (vessel breakdowns & bunker/diesel fuel rationing). At ``1.0``
    the LP formulation is identical bit-for-bit to the undisrupted baseline.
    """
    if objective is not None and objective not in OBJECTIVES + INTERNAL_OBJECTIVES:
        raise ValueError(f"objective должен быть одним из {OBJECTIVES}, получено {objective!r}")
    if transport_budget_rub is not None and (
        not math.isfinite(float(transport_budget_rub)) or float(transport_budget_rub) < 0.0
    ):
        raise ValueError("transport_budget_rub должен быть конечным числом ≥ 0")
    if risk_quantile is not None:
        if not math.isfinite(float(risk_quantile)) or not (0.05 <= float(risk_quantile) <= 0.50):
            raise ValueError(f"risk_quantile должен быть в [0.05, 0.50], получено {risk_quantile!r}")
        risk_quantile = float(risk_quantile)
    if not math.isfinite(float(water_capacity_factor)) or not (0.0 <= float(water_capacity_factor) <= 1.0):
        raise ValueError(
            f"water_capacity_factor должен быть в [0.0, 1.0], получено {water_capacity_factor!r}"
        )
    if not math.isfinite(float(fuel_capacity_factor)) or not (0.0 <= float(fuel_capacity_factor) <= 1.0):
        raise ValueError(
            f"fuel_capacity_factor должен быть в [0.0, 1.0], получено {fuel_capacity_factor!r}"
        )
    water_factor = float(water_capacity_factor)
    fuel_factor = float(fuel_capacity_factor)
    wind_setdown_map = wind_setdown_by_node or {}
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
    gate_quantile = str(constraints.get("passage_gate_quantile", PASSAGE_GATE_QUANTILE))
    if gate_quantile not in GATE_KEYS:
        raise ValueError(f"navigation_constraints.passage_gate_quantile должен быть одним из {sorted(GATE_KEYS)}")
    failure_cost_basis = str(constraints.get("failed_trip_cost_basis", FAILED_TRIP_COST_BASIS))
    if failure_cost_basis not in ("idle", "fallback"):
        raise ValueError("navigation_constraints.failed_trip_cost_basis должен быть 'idle' или 'fallback'")
    if not 0 < minimum_load_fraction <= 1:
        raise ValueError("navigation_constraints.minimum_load_fraction должен быть в (0, 1]")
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
    defer_rows: dict[str, float] = {}
    last_window_departure = issued + timedelta(days=DAILY_HORIZON_DAYS - 1)
    # Даты закрытия речного окна по узлам (для EDF-приоритета в скользящем горизонте, allow_defer=False).
    node_last_river_dep: dict[str, date] = {}
    for _n in region["nodes"]:
        _nf_e = freeze_by_river.get(str(_n.get("river", "")))
        _nf = (
            date.fromisoformat(str(_nf_e["p10"]))
            if isinstance(_nf_e, dict) and _nf_e.get("p10")
            else freeze
        )
        _river_transit = max(1, int(_n.get("river_transit_days") or 10))
        node_last_river_dep[str(_n["id"])] = _nf - timedelta(days=_river_transit)
    min_node_last_dep = min(node_last_river_dep.values())
    std_river_tariff = float(fleet["RIVER_STANDARD"].get("tariff_rub_per_ton") or 0.0)
    winter_road_tariff = float(fleet["WINTER_ROAD"].get("tariff_rub_per_ton") or 0.0)
    avia_base_tariff = float(fleet["AVIATION_AN26"].get("tariff_rub_per_ton") or 0.0)
    spread_winter_river = max(0.0, winter_road_tariff - std_river_tariff)
    cat1_perishable_value = perishable_share * max(0.0, avia_base_tariff - winter_road_tariff)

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
        later_by_mode: dict[str, dict[str, float]] = {}
        first_offset = min(int(seg["transit_offset_days"]) for seg, _ in prepared_route)
        for mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
            vessel = fleet[mode]
            transit = max(
                1,
                int(
                    node.get("river_transit_days", 10)
                    if mode == "RIVER_STANDARD"
                    else node.get("lighterage_transit_days", 14)
                ),
            )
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
            if water_factor <= 1e-9:
                passages_by_mode[mode] = []
                rejected_modes.append(
                    {
                        "node_id": node_id,
                        "node_name": node["name"],
                        "mode": mode,
                        "reason_code": "CAPACITY_EXHAUSTED",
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
            # Отправления планируются только внутри горизонта: первый перекат обязан иметь свой прогноз.
            window_end = min(
                last_departure,
                last_window_departure,
                issued + timedelta(days=DAILY_HORIZON_DAYS - first_offset),
            )
            later_days = (last_departure - max(ready, window_end + timedelta(days=1))).days + 1
            later_risk = 1.0
            if later_days > 0:
                later_fraction, later_risk, later_return_risk = _later_outlook(
                    prepared_route, vessel, ukc_cm, permit_partial, minimum_load_fraction, risk_quantile=risk_quantile
                )
            if allow_defer and later_days > 0 and later_risk <= DEFER_MAX_RISK:
                later_by_mode[mode] = {
                    "days": later_days,
                    "fraction": later_fraction,
                    "risk": later_risk,
                    "return_risk": later_return_risk,
                }
            current = ready
            while current <= window_end:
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
                    gate_quantile=gate_quantile,
                    risk_quantile=risk_quantile,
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
                            "days_left": max(0, (last_departure - current).days),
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
            if not feasible and ready <= window_end:
                node_ws_cm = int(wind_setdown_map.get(node_id, 0))
                if saw_return_block and not saw_loaded_block:
                    code = "STORM_SURGE_BLOCKED" if node_ws_cm > 0 else "EMPTY_RETURN_DRAFT_BLOCKED"
                    avail_cm = int(math.floor(best_ret_depth))
                    req_cm = int(math.ceil(empty_req))
                elif saw_return_block and best_out_depth >= min_loaded_req:
                    code = "STORM_SURGE_BLOCKED" if node_ws_cm > 0 else "EMPTY_RETURN_DRAFT_BLOCKED"
                    avail_cm = int(math.floor(best_ret_depth))
                    req_cm = int(math.ceil(empty_req))
                else:
                    code = "STORM_SURGE_BLOCKED" if node_ws_cm > 0 else "LOADED_DRAFT_BLOCKED"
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
                        "wind_setdown_cm": node_ws_cm,
                    }
                )

        if not allow_aviation:
            rejected_modes.append(
                {
                    "node_id": node_id,
                    "node_name": node["name"],
                    "mode": "AVIATION_AN26",
                    "reason_code": "DISABLED_BY_REQUEST",
                    "available_depth_cm": 0,
                    "required_depth_cm": 0,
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
                later = later_by_mode.get(mode)
                if not feasible and later is None:
                    continue
                vessel = fleet[mode]
                transit = max(
                    1,
                    int(
                        node.get("river_transit_days", 10)
                        if mode == "RIVER_STANDARD"
                        else node.get("lighterage_transit_days", 14)
                    ),
                )
                capacity = float(vessel["capacity_tons"])
                loading = float(vessel.get("loading_days") or DEFAULT_LOADING_DAYS)
                cycle_days = 2 * transit + loading
                vessels_cnt = _vessels_count_for_mode(region, vessel, mode)
                if water_factor < 1.0:
                    vessels_cnt = vessels_cnt * water_factor
                tariff = float(vessel["tariff_rub_per_ton"])
                avia_tariff = float(fleet["AVIATION_AN26"]["tariff_rub_per_ton"])
                winter_tariff = float(fleet["WINTER_ROAD"]["tariff_rub_per_ton"])
                # ASSUMPTION: сорванный или отложенный груз ещё успевает на зимник; без зимника запасной
                # тариф — авиация для кат. 1, min(авиация, штраф) для кат. 2.
                if allow_winter_road:
                    fallback = winter_tariff
                elif category == 1:
                    fallback = avia_tariff
                else:
                    fallback = min(avia_tariff, cat2_penalty)
                empty_req = required_empty_depth_cm(vessel, ukc_cm)

                def failure_cost(effective_tariff: float, frac: float) -> float:
                    """Цена срыва гружёного рейса на тонну — та же, что считает ретроспектива (solver.rolling):
                    простой судна на цикл рейса, груз возвращается в остаток. 'fallback' — прежняя оценка
                    через запасной вид перевозки."""
                    if failure_cost_basis == "fallback":
                        return max(0.0, fallback - effective_tariff)
                    return cycle_days * demurrage_rate / (capacity * frac)

                # ASSUMPTION: приоритет 411-ФЗ — грузы 1-й категории отгружаются раньше 2-й при равной цене.
                priority_tie = (10.0 if category == 1 else 1.0) * EARLY_DISPATCH_TIE_BREAK_RUB_PER_TON_DAY
                apply_rolling_dp = not allow_defer
                extra_open_days = max(0, (node_last_river_dep[node_id] - min_node_last_dep).days)
                node_rem_dem = sum(
                    max(0.0, float(demand_override.get((node_id, _c), 0.0)))
                    if demand_override is not None
                    else max(0.0, float(node[f"demand_cat{_c}_tons"]))
                    for _c in (1, 2)
                )
                days_needed_full = node_rem_dem / max(1.0, vessels_cnt * capacity / max(1.0, cycle_days))
                max_f_from_idx: list[float] = [0.0] * len(feasible)
                if feasible:
                    running_max_f = 0.0
                    for _idx in range(len(feasible) - 1, -1, -1):
                        max_f_from_idx[_idx] = running_max_f
                        running_max_f = max(running_max_f, feasible[_idx]["fraction"])
                for _p_idx, p in enumerate(feasible):
                    current = p["date"]
                    fraction = p["fraction"]
                    # Флот как поток судо-суток: рейс узла n с загрузкой f занимает судно на цикл
                    # 2*transit_n + loading; в день отправления суммарно ≤ vessels_count судо-циклов.
                    daily_rows[(mode, current)] = vessels_cnt
                    # Advisory empty return beyond the horizon: expected idle time of the vessel
                    # (p_below × wait ≈ one transit × demurrage) per ton carried.
                    return_risk_cost = (
                        p["return_risk"] * EMPTY_RETURN_WAIT_TRANSITS * transit * demurrage_rate
                        / (capacity * fraction)
                    )
                    effective_tariff = tariff / fraction
                    dp_cont = 0.0
                    if apply_rolling_dp:
                        slack_ratio = max(0.0, min(1.0, (p["days_left"] - days_needed_full) / float(DAILY_HORIZON_DAYS)))
                        future_upside = max(0.0, max_f_from_idx[_p_idx] - fraction)
                        if mode == "RIVER_STANDARD":
                            opt_wait = slack_ratio * tariff * (
                                ROLLING_WAIT_BETA * (1.0 - fraction) + ROLLING_TREND_GAMMA * future_upside
                            )
                        else:
                            opt_wait = ROLLING_WAIT_BETA * 0.5 * slack_ratio * max(0.0, tariff - std_river_tariff)
                        edf_cost = (
                            ROLLING_EDF_ALPHA * spread_winter_river * (extra_open_days / float(DAILY_HORIZON_DAYS))
                            if current <= min_node_last_dep
                            else 0.0
                        )
                        c1_protect = ROLLING_CAT1_PROTECT_SHARE * cat1_perishable_value if category == 1 else 0.0
                        dp_cont = opt_wait + edf_cost - c1_protect
                    cost = (
                        effective_tariff
                        + p["risk"] * failure_cost(effective_tariff, fraction)
                        + return_risk_cost
                        + dp_cont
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
                            "risk_cost": p["risk"] * failure_cost(effective_tariff, fraction) + return_risk_cost,
                            "late": 0.0,
                            "daily_coef": cycle_days / (fraction * capacity),
                            "upper": None,
                        }
                    )
                if later is not None:
                    effective_tariff = tariff / later["fraction"]
                    later_risk_part = (
                        later["risk"] * failure_cost(effective_tariff, later["fraction"])
                        + later["return_risk"] * EMPTY_RETURN_WAIT_TRANSITS * transit * demurrage_rate
                        / (capacity * later["fraction"])
                    )
                    expected = effective_tariff + later_risk_part
                    defer_rows[mode] = max(defer_rows.get(mode, 0.0), vessels_cnt * later["days"])
                    variables.append(
                        {
                            "node": node_id,
                            "category": category,
                            "mode": "DEFERRED",
                            "defer_mode": mode,
                            "date": None,
                            "arrival": None,
                            "fraction": later["fraction"],
                            "checks": (),
                            "return_checks": (),
                            "return_depth": 0.0,
                            "empty_req": 0.0,
                            # Отложенное отправляется не раньше конца горизонта — приоритет 411-ФЗ действует и здесь.
                            "cost": expected + DEFER_PREMIUM_SHARE * tariff
                            + ((issued - decision_date).days + DAILY_HORIZON_DAYS) * priority_tie,
                            "transport_cost": expected,
                            # Ожидаемая цена срыва уже входит в expected; в риск-метрике учитываем её и
                            # надбавку за перенос решения (DEFER_PREMIUM_SHARE).
                            "risk_cost": later_risk_part + DEFER_PREMIUM_SHARE * tariff,
                            # Груз не отправлен внутри горизонта — для цели max_delivery это не «доставлено в срок».
                            "late": 1.0,
                            "daily_coef": cycle_days / (later["fraction"] * capacity),
                            "node_vessel_days": vessels_cnt * later["days"],
                            "winter_share": later["risk"] if allow_winter_road else 0.0,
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
                        "risk_cost": 0.0,
                        # Прибытие по зимнику после ледостава узла = несвоевременная доставка (мёртвый сезон).
                        "late": 1.0 if winter_open > node_freeze else 0.0,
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
                    "risk_cost": 0.0,
                    "late": 0.0,
                    "daily_coef": 0.0,
                    "upper": None if allow_aviation else 0.0,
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
                    "risk_cost": 0.0,
                    "late": 0.0,
                    "daily_coef": 0.0,
                    "upper": None,
                }
            )

    # Optional HITL overrides (excluded_actions & node_caps)
    def _var_measure(v: dict[str, Any]) -> str:
        # Отложенный рейс подчиняется тем же запретам и лимитам, что и его вид перевозки.
        m = v.get("defer_mode") or v["mode"]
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
    # Отложенный груз должен помещаться в судо-сутки флота, остающиеся после горизонта.
    defer_node_rows = {
        (v["node"], v["defer_mode"]): v["node_vessel_days"] for v in variables if v["mode"] == "DEFERRED"
    }
    upper_rows.extend(("defer", mode) for mode in defer_rows)
    upper_rows.extend(("defer_node", key) for key in defer_node_rows)
    upper_rows.extend(("season", mode) for mode in ("LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26"))
    # Non-hydrological disruption per-node throughput caps (active strictly when factor < 1.0).
    node_total_rem: dict[str, float] = {}
    for (nid, _cat), dem in demand_rows.items():
        node_total_rem[nid] = node_total_rem.get(nid, 0.0) + dem
    dead_gap_season = int(history.get("dead_gap_days", 90))
    avia_max_daily_fl = int(fleet["AVIATION_AN26"].get("max_daily_flights", 4))
    avia_season_tons = max(0, avia_max_daily_fl * dead_gap_season - len(region["nodes"])) * float(
        fleet["AVIATION_AN26"]["capacity_tons"]
    )
    total_rem_c1 = sum(demand_rows.get((nid, 1), 0.0) for nid in node_total_rem)
    # 411-FZ statutory priority: diesel rationing caps commercial (Cat-2) cargo first while
    # preserving a constant fuel-independent floor so Cat-1 life-support never exceeds airlift capacity.
    cat1_surface_floor_by_node: dict[str, float] = {}
    for nid in node_total_rem:
        rem_c1 = demand_rows.get((nid, 1), 0.0)
        node_avia_budget = (avia_season_tons * (rem_c1 / total_rem_c1)) if total_rem_c1 > 1e-6 else 0.0
        cat1_surface_floor_by_node[nid] = round(
            min(rem_c1 * (1.0 - perishable_share), max(0.0, rem_c1 - node_avia_budget * 0.85)),
            4,
        )
    total_cat1_surface_floor = round(sum(cat1_surface_floor_by_node.values()), 4)
    if water_factor < 1.0:
        for nid in node_total_rem:
            upper_rows.append(("water_node_cap", nid))
    if fuel_factor < 1.0:
        for nid in node_total_rem:
            upper_rows.append(("fuel_motor_cap", nid))
    cap_specs_map: dict[tuple[str, str], float] = {}
    if node_caps:
        for nid, measures in node_caps.items():
            for m_key, cap_val in measures.items():
                ckey = (str(nid), str(m_key).strip().upper())
                cval = max(0.0, float(cap_val))
                cap_specs_map[ckey] = min(cap_specs_map[ckey], cval) if ckey in cap_specs_map else cval
        for ckey in cap_specs_map:
            upper_rows.append(("node_cap", ckey))
    upper_row_idx = {row: idx for idx, row in enumerate(upper_rows)}
    upper = lil_matrix((len(upper_rows), len(variables)), dtype=float)
    bounds = [0.0] * len(upper_rows)
    for row_index, (kind, key) in enumerate(upper_rows):
        if kind == "daily":
            bounds[row_index] = daily_rows[key]
        elif kind == "defer":
            bounds[row_index] = defer_rows[key]
        elif kind == "defer_node":
            bounds[row_index] = defer_node_rows[key]
        elif kind == "water_node_cap":
            bounds[row_index] = round(node_total_rem[key] * water_factor, 4)
        elif kind == "fuel_motor_cap":
            bounds[row_index] = max(cat1_surface_floor_by_node[key], round(node_total_rem[key] * fuel_factor, 4))
        elif kind == "node_cap":
            bounds[row_index] = cap_specs_map[key]
        elif key == "LIGHTERAGE_BARGE":
            lgt_cap = float(fleet[key].get("max_seasonal_capacity_tons") or 0.0)
            if water_factor < 1.0:
                lgt_cap = round(lgt_cap * water_factor, 4)
            if lighterage_cap_override is not None:
                lgt_cap = max(0.0, min(lgt_cap, float(lighterage_cap_override)))
            bounds[row_index] = lgt_cap
        elif key == "WINTER_ROAD":
            # ASSUMPTION: если сезонный лимит зимника не задан (подключаемый регион), он покрывает спрос.
            raw_wcap = fleet[key].get("max_seasonal_capacity_tons")
            base_wcap = float(raw_wcap) if raw_wcap is not None else max(0.0, total_demand_all)
            bounds[row_index] = (
                max(total_cat1_surface_floor, round(base_wcap * fuel_factor, 4))
                if fuel_factor < 1.0
                else base_wcap
            )
        else:
            bounds[row_index] = avia_season_tons

    for column, variable in enumerate(variables):
        if cap_specs_map and variable["mode"] != "UNMET_DEMAND":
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
        if water_factor < 1.0 and mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE", "DEFERRED"):
            w_idx = upper_row_idx.get(("water_node_cap", variable["node"]))
            if w_idx is not None:
                upper[w_idx, column] = 1.0
        if fuel_factor < 1.0 and mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE", "DEFERRED", "WINTER_ROAD"):
            fm_idx = upper_row_idx.get(("fuel_motor_cap", variable["node"]))
            if fm_idx is not None:
                upper[fm_idx, column] = 1.0
        s_idx = upper_row_idx.get(("season", mode))
        if s_idx is not None:
            upper[s_idx, column] = 1.0
        if mode == "DEFERRED":
            deferred_mode = variable["defer_mode"]
            upper[upper_row_idx[("defer", deferred_mode)], column] = variable["daily_coef"]
            upper[upper_row_idx[("defer_node", (variable["node"], deferred_mode))], column] = variable["daily_coef"]
            if deferred_mode == "LIGHTERAGE_BARGE":
                upper[upper_row_idx[("season", "LIGHTERAGE_BARGE")], column] = 1.0
            if variable["winter_share"] > 0.0:
                upper[upper_row_idx[("season", "WINTER_ROAD")], column] = variable["winter_share"]

    aircraft = fleet["AVIATION_AN26"]
    flight_capacity = max(0.1, float(aircraft["capacity_tons"]))
    flight_cost = float(
        aircraft.get("cost_per_flight_rub", float(aircraft["tariff_rub_per_ton"]) * flight_capacity)
    )

    # Steering multipliers (Pareto portfolio strategies) change only what the LP minimises.
    # Reported costs (transport_rub, objective_rub, shipment cost_rub) always use the real tariffs.
    steering = {
        str(mode): float(mult)
        for mode, mult in (region.get("_steering_cost_mults") or {}).items()
        if float(mult) != 1.0
    }
    solve_variables = (
        [
            dict(variable, cost=float(variable["cost"]) * steering[variable["mode"]])
            if variable["mode"] in steering
            else variable
            for variable in variables
        ]
        if steering
        else variables
    )

    def _rounding_cost(x: np.ndarray) -> float:
        extra = 0.0
        for node in region["nodes"]:
            node_tons = sum(
                float(amount)
                for variable, amount in zip(variables, x)
                if amount > 1e-6 and variable["mode"] == "AVIATION_AN26" and variable["node"] == node["id"]
            )
            if node_tons > 1e-8:
                extra += (
                    math.ceil((node_tons - 1e-8) / flight_capacity) * flight_cost
                    - node_tons * flight_cost / flight_capacity
                )
        return extra

    objective_info: dict[str, Any] = {}
    if objective is None and transport_budget_rub is None:
        c_vec = np.array([variable["cost"] for variable in solve_variables], dtype=float)
        a_ub = upper.tocsr()
        b_ub = np.array(bounds, dtype=float)
        a_eq = eq.tocsr()
        b_eq = np.array(list(demand_rows.values()), dtype=float)
        var_bounds = [(0.0, variable["upper"]) for variable in variables]
        result = linprog(
            c_vec,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=var_bounds,
            method="highs",
            options={
                "presolve": True,
                "primal_feasibility_tolerance": 1e-7,
                "dual_feasibility_tolerance": 1e-7,
            },
        )
        if not result.success and "Status 15" in str(result.message):
            # HiGHS presolve can occasionally return Status 15 (Unknown/Feasible) on near-degenerate LPs;
            # retry the identical LP with presolve disabled without altering tolerances or constraints.
            result = linprog(
                c_vec,
                A_ub=a_ub,
                b_ub=b_ub,
                A_eq=a_eq,
                b_eq=b_eq,
                bounds=var_bounds,
                method="highs",
                options={
                    "presolve": False,
                    "primal_feasibility_tolerance": 1e-7,
                    "dual_feasibility_tolerance": 1e-7,
                },
            )
        if not result.success:
            raise RuntimeError(f"LP не нашёл план: {result.message}")
    else:
        budget_eff = float(transport_budget_rub) if transport_budget_rub is not None else None
        iterations = 0
        while True:
            result, objective_info = _solve_objective_stages(
                solve_variables,
                upper.tocsr(),
                np.array(bounds, dtype=float),
                eq.tocsr(),
                np.array(list(demand_rows.values()), dtype=float),
                objective=objective,
                transport_budget_rub=budget_eff,
            )
            if transport_budget_rub is None:
                break
            actual = float(np.dot([v["transport_cost"] for v in variables], result.x)) + _rounding_cost(result.x)
            excess = actual - float(transport_budget_rub)
            iterations += 1
            if excess <= 2 * BUDGET_ABS_TOL_RUB or iterations >= MAX_BUDGET_TIGHTEN_ITERATIONS or budget_eff is None:
                objective_info["budget_tighten_iterations"] = iterations
                objective_info["budget_respected_after_rounding"] = bool(excess <= 2 * BUDGET_ABS_TOL_RUB)
                break
            # Дискретные авиарейсы округляются вверх после LP: ужесточаем лимит LP на перерасход.
            budget_eff = max(0.0, budget_eff - excess - 1.0)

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
    if objective_info:
        x = np.asarray(result.x, dtype=float)
        legacy_cost = float(np.dot([v["cost"] for v in variables], x))
        risk_rub = float(np.dot([v["risk_cost"] for v in variables], x))
        late_tons = {1: 0.0, 2: 0.0}
        deferred_tons = {1: 0.0, 2: 0.0}
        unmet_tons = {1: 0.0, 2: 0.0}
        for v, amount in zip(variables, x):
            if amount <= 1e-6:
                continue
            if v["mode"] == "UNMET_DEMAND":
                unmet_tons[v["category"]] += float(amount)
            elif v["mode"] == "DEFERRED":
                deferred_tons[v["category"]] += float(amount)
            elif v["late"] > 0:
                late_tons[v["category"]] += float(amount)
        objective_info["metrics"] = {
            "transport_rub": round(transport, 2),
            "expected_risk_rub": round(risk_rub, 2),
            "unmet_penalty_rub": round(penalty, 2),
            "generalized_cost_rub": round(legacy_cost + flight_rounding_cost, 2),
            "unmet_tons_by_category": {str(k): round(v, 4) for k, v in unmet_tons.items()},
            "deferred_tons_by_category": {str(k): round(v, 4) for k, v in deferred_tons.items()},
            "late_tons_by_category": {str(k): round(v, 4) for k, v in late_tons.items()},
            "flight_rounding_rub": round(flight_rounding_cost, 2),
        }
        if transport_budget_rub is not None:
            objective_info["budget"] = {
                "limit_rub": round(float(transport_budget_rub), 2),
                "used_rub": round(transport, 2),
                "within_limit": bool(transport <= float(transport_budget_rub) + 2 * BUDGET_ABS_TOL_RUB),
            }
        objective_rub_value = legacy_cost + flight_rounding_cost
    else:
        objective_rub_value = (
            float(np.dot([v["cost"] for v in variables], np.asarray(result.x, dtype=float)))
            if steering
            else float(result.fun)
        ) + flight_rounding_cost
    return LPResult(
        shipments=tuple(shipments),
        objective_rub=objective_rub_value,
        transport_rub=transport,
        penalty_rub=penalty,
        n_vars=len(variables),
        n_constraints=len(row_keys) + len(upper_rows),
        duals=duals,
        rejected_modes=tuple(rejected_modes),
        node_mode_stats=node_mode_stats,
        objective_info=objective_info,
    )


def _lex_tol(value: float) -> float:
    return LEX_REL_TOL * max(1.0, abs(value)) + LEX_ABS_TOL


def _solve_objective_stages(
    variables: list[dict[str, Any]],
    a_ub: csr_matrix,
    b_ub: np.ndarray,
    a_eq: csr_matrix,
    b_eq: np.ndarray,
    *,
    objective: str | None,
    transport_budget_rub: float | None,
) -> tuple[Any, dict[str, Any]]:
    """Лексикографическое решение цели на том же LP (те же переменные и физические ограничения).

    Векторы (на тонну): T — транспортные затраты (как ``LPResult.transport_rub``), R — ожидаемая цена
    срыва/простоя (риск), U — штраф недовоза (только UNMET_DEMAND), W — вес категории (1: 10, 2: 1).
    Уровень 0 (для всех явных целей): минимум недовоза кат. 1 (обязательство 411-ФЗ). Далее:

    - ``min_cost``: T + U → R → legacy;
    - ``min_risk``: R + U → T → legacy;
    - ``max_delivery``: W·unmet → W·(deferred + late) → legacy;
    - ``balanced``: якоря трёх целей дают утопию/надир метрик (T+U), (R+U), D = W·(unmet+deferred+late);
      минимизируется Σ m_k / (nadir_k − utopia_k) с равными весами → legacy.

    Каждый уровень фиксируется ограничением ``c_k·x ≤ opt_k + tol`` перед следующим.
    """
    n = len(variables)
    t_vec = np.array([float(v["transport_cost"]) for v in variables])
    r_vec = np.array([float(v.get("risk_cost", 0.0)) for v in variables])
    u_vec = np.array([float(v["cost"]) if v["mode"] == "UNMET_DEMAND" else 0.0 for v in variables])
    w_vec = np.array([CATEGORY_PRIORITY_WEIGHT.get(int(v["category"]), 1.0) for v in variables])
    unmet_mask = np.array([1.0 if v["mode"] == "UNMET_DEMAND" else 0.0 for v in variables])
    late_mask = np.array([float(v.get("late", 0.0)) if v["mode"] != "UNMET_DEMAND" else 0.0 for v in variables])
    cat1_unmet = np.array(
        [1.0 if v["mode"] == "UNMET_DEMAND" and int(v["category"]) == 1 else 0.0 for v in variables]
    )
    legacy = np.array([float(v["cost"]) for v in variables])
    var_bounds = [(0.0, v["upper"]) for v in variables]

    rows: list[np.ndarray] = []
    rhs: list[float] = []
    if transport_budget_rub is not None:
        rows.append(t_vec)
        # +BUDGET_ABS_TOL_RUB: база хранится с точностью 100 ₽; без допуска лимит «= база» даёт ложный недовоз.
        rhs.append(float(transport_budget_rub) + BUDGET_ABS_TOL_RUB)

    def _solve(c: np.ndarray) -> Any:
        if rows:
            extra = csr_matrix(np.vstack(rows))
            a = vstack([a_ub, extra], format="csr")
            b = np.concatenate([b_ub, np.array(rhs, dtype=float)])
        else:
            a, b = a_ub, b_ub
        res = linprog(
            c,
            A_ub=a,
            b_ub=b,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=var_bounds,
            method="highs",
            options={"presolve": True, "primal_feasibility_tolerance": 1e-7, "dual_feasibility_tolerance": 1e-7},
        )
        if not res.success:
            raise RuntimeError(f"LP не нашёл план (цель {objective}): {res.message}")
        return res

    stages_out: list[dict[str, Any]] = []

    def _stage(name: str, c: np.ndarray, fix: bool = True) -> Any:
        res = _solve(c)
        val = float(np.dot(c, res.x))
        stages_out.append({"name": name, "value": round(val, 6)})
        if fix:
            rows.append(c)
            rhs.append(val + _lex_tol(val))
        return res

    if objective is not None:
        _stage("cat1_unmet_tons", cat1_unmet)

    metric_tu = t_vec + u_vec
    metric_ru = r_vec + u_vec
    metric_d = w_vec * (unmet_mask + late_mask)
    normalization: dict[str, Any] | None = None
    if objective == "min_cost":
        _stage("transport_plus_unmet_penalty_rub", metric_tu)
        _stage("expected_risk_rub", r_vec)
        res = _stage("generalized_cost_tiebreak_rub", legacy, fix=False)
    elif objective == "min_risk":
        _stage("expected_risk_plus_unmet_penalty_rub", metric_ru)
        _stage("transport_rub", t_vec)
        res = _stage("generalized_cost_tiebreak_rub", legacy, fix=False)
    elif objective == "max_cat1_timely":
        cat1_mask = np.array([1.0 if int(v["category"]) == 1 else 0.0 for v in variables])
        _stage("cat1_deferred_or_late_tons", cat1_mask * late_mask)
        res = _stage("generalized_cost_tiebreak_rub", legacy, fix=False)
    elif objective == "max_delivery":
        _stage("weighted_unmet_tons", w_vec * unmet_mask)
        _stage("weighted_deferred_or_late_tons", w_vec * late_mask)
        res = _stage("generalized_cost_tiebreak_rub", legacy, fix=False)
    elif objective == "balanced":
        base_rows, base_rhs = list(rows), list(rhs)
        anchors = []
        for metric in (metric_tu, metric_ru, metric_d):
            anchors.append(_solve(metric).x)
        vals = np.array([[float(np.dot(m, x)) for m in (metric_tu, metric_ru, metric_d)] for x in anchors])
        utopia = vals.min(axis=0)
        nadir = vals.max(axis=0)
        span = np.maximum(nadir - utopia, 1e-9 * np.maximum(1.0, np.abs(utopia)) + 1e-6)
        rows[:], rhs[:] = base_rows, base_rhs
        combined = metric_tu / span[0] + metric_ru / span[1] + metric_d / span[2]
        _stage("normalized_sum", combined)
        res = _stage("generalized_cost_tiebreak_rub", legacy, fix=False)
        normalization = {
            "metrics": ["transport_plus_unmet_penalty_rub", "expected_risk_plus_unmet_penalty_rub",
                        "weighted_undelivered_or_late_tons"],
            "utopia": [round(float(v), 4) for v in utopia],
            "nadir": [round(float(v), 4) for v in nadir],
            "weights": [1.0, 1.0, 1.0],
        }
    else:
        res = _stage("generalized_cost_rub", legacy, fix=False)

    info: dict[str, Any] = {"objective": objective, "stages": stages_out, "n_vars": n}
    if normalization is not None:
        info["normalization"] = normalization
    return res, info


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

    def _finite_nonneg(val: Any) -> float:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, f) if math.isfinite(f) else 0.0

    if ineq_marginals is not None and ineq_residuals is not None:
        lgt_idx = upper_row_idx.get(("season", "LIGHTERAGE_BARGE"))
        if lgt_idx is not None:
            sp = _finite_nonneg(-float(ineq_marginals[lgt_idx]))
            slack = _finite_nonneg(ineq_residuals[lgt_idx])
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
                sp = _finite_nonneg(-float(ineq_marginals[row_idx]))
                slack = _finite_nonneg(ineq_residuals[row_idx])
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
                sp = _finite_nonneg(-float(upper_marginals[col_idx]))
                slack = _finite_nonneg(float(var["upper"]) - float(result.x[col_idx]))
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
                mc = _finite_nonneg(eq_marginals[idx])
                duals["node_cat1_marginals"].append(
                    {
                        "node_id": nid,
                        "node_name": node_names.get(nid, nid),
                        "shadow_price_rub": mc,
                    }
                )

    return duals
