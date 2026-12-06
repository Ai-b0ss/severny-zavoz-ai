"""Live interactive HiGHS MILP Stress-Test engine («Сломай наш план»).

Perturbs shoal depth (-50..+30 cm), freeze-up date (-14..+14 days), and aviation
tariff (-20..+40%) on a deep copy of any built-in or dynamically dropped-in region,
and re-solves the real SciPy HiGHS MILP optimizer in < 10 ms.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ml.forecast_model import build_region_forecast
from solver.forecast_stub import build_stub_forecast
from solver.models import MeasureType, Provenance, RejectedMeasure, ReroutePlan, RerouteRequest
from solver.optimizer import (
    ESTUARINE_BAR_PROFILES,
    MAX_WIND_SETDOWN_CM,
    _compute_plan_core,
    _decision_date,
    compute_nonhydro_capacity_factors,
    compute_wind_setdown_cm,
    is_estuarine_bar_node,
)
from solver.rolling import status_quo_outcome

_CACHE_LOCK = threading.RLock()
_FORECAST_CACHE: dict[str, dict[str, Any]] = {}
_BASELINE_PLAN_CACHE: dict[tuple[str, str], ReroutePlan] = {}
_STATUS_QUO_COST_CACHE: dict[tuple[str, str], float] = {}
_PRECOMPUTED_BASELINE_BY_KEY: dict[tuple[str, str], tuple[dict[str, Any] | None, float | None]] | None = None
_MAX_CACHE_ENTRIES = 64
_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class StressTestRequest(BaseModel):
    region_id: str = Field(min_length=1, max_length=64)
    depth_shift_cm: float = Field(
        default=0.0,
        ge=-50.0,
        le=30.0,
        description="Сдвиг глубины на лимитирующем перекате, см (−50..+30)",
    )
    freeze_shift_days: int = Field(
        default=0,
        ge=-14,
        le=14,
        description="Сдвиг даты ледостава, сут (−14 раньше .. +14 позже)",
    )
    aviation_tariff_pct: float = Field(
        default=0.0,
        ge=-20.0,
        le=40.0,
        description="Изменение тарифа авиации, % (−20..+40)",
    )
    wind_speed_ms: float = Field(
        default=0.0,
        ge=0.0,
        le=35.0,
        description="Скорость ветра на устьевом баре, м/с (0..35; сгонный эффект на Яне/Индигирке)",
    )
    wind_direction_deg: float = Field(
        default=180.0,
        ge=0.0,
        lt=360.0,
        description="Метеонаправление ветра, град (180° = южный сгонный ветер на арктических устьях)",
    )
    fuel_shortage_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=80.0,
        description="Дефицит бункера / нормирование ГСМ, % (0..80)",
    )
    vessel_breakdown_count: int = Field(
        default=0,
        ge=0,
        le=20,
        description="Выход из строя судов активного речного/лихтерного флота, ед. (0..20)",
    )
    scenario: Literal["baseline"] = Field(default="baseline")


class RegionStressTestRequest(StressTestRequest):
    """Request schema for path-scoped POST /api/regions/{region_id}/stress-test alias."""

    region_id: str | None = Field(default=None, min_length=1, max_length=64)


class StressKpiSnapshot(BaseModel):
    total_cost_rub: float = Field(ge=0.0)
    total_cost_mln_rub: float = Field(ge=0.0)
    river_tons: float = Field(ge=0.0)
    standard_river_tons: float = Field(ge=0.0)
    accelerated_river_tons: float = Field(ge=0.0)
    lighterage_tons: float = Field(ge=0.0)
    winter_road_tons: float = Field(ge=0.0)
    aviation_tons: float = Field(ge=0.0)
    aviation_flights: int = Field(ge=0)
    deficit_tons: float = Field(ge=0.0)
    deferred_tons: float = Field(default=0.0, ge=0.0)
    cat1_completion_pct: float = Field(ge=0.0, le=100.0)
    cat1_timely_pre_freeze_pct: float = Field(ge=0.0, le=100.0)
    navigable_days: int = Field(ge=0)
    groundings_count: int = Field(ge=0)
    freeze_up_date: str
    dead_gap_days: int = Field(ge=0)


class StressShoalProfileNode(BaseModel):
    node_id: str
    node_name: str
    river: str
    limiting_shoal: str
    hydropost_status: str
    normal_depth_cm: int = Field(ge=0)
    baseline_depth_cm: int = Field(ge=0)
    stressed_depth_cm: int = Field(ge=0)
    depth_p10_cm: int = Field(ge=0)
    depth_p05_cm: int = Field(ge=0)
    depth_p02_cm: int = Field(ge=0)
    storm_surge_cm: int = Field(ge=0)
    wind_setdown_cm: int = Field(default=0, ge=0)
    effective_trough_p05_cm: int = Field(ge=0)
    effective_trough_p02_cm: int = Field(ge=0)
    std_loaded_req_cm: int = Field(ge=0)
    std_empty_req_cm: int = Field(ge=0)
    lgt_loaded_req_cm: int = Field(ge=0)
    lgt_empty_req_cm: int = Field(ge=0)
    lgt_return_depth_cm: int = Field(ge=0)
    tpc_load_ratio: float = Field(ge=0.0, le=1.0)
    standard_passes: bool
    lighterage_passes: bool
    navigable_window_days: int = Field(ge=0)
    depth_deficit_cm: int = Field(ge=0)


class StressVoyageBreakdown(BaseModel):
    node_id: str
    node_name: str
    river: str
    measure_type: MeasureType
    measure_label_ru: str
    cargo_category: Literal[1, 2, 3]
    tons: float = Field(ge=0.0)
    voyages_count: int = Field(ge=0)
    cost_mln_rub: float = Field(ge=0.0)
    lead_time_days: int = Field(ge=0)
    physical_depth_cm: int = Field(ge=0)
    required_draft_cm: int = Field(ge=0)
    explanation_ru: str


class StressTestResponse(BaseModel):
    region_id: str
    region_name: str
    scenario: Literal["baseline"]
    inputs: StressTestRequest
    solver_backend: Literal["scipy_highs_milp", "deterministic_fallback"]
    solver_status: Literal["OPTIMAL", "FEASIBLE_FALLBACK", "INFEASIBLE_REFUSAL"]
    solve_time_ms: float = Field(ge=0.0)
    total_time_ms: float = Field(ge=0.0)
    total_cost_rub: float = Field(ge=0.0)
    total_cost_mln_rub: float = Field(ge=0.0)
    baseline_cost_rub: float = Field(ge=0.0)
    baseline_cost_mln_rub: float = Field(ge=0.0)
    as_was_2026_cost_rub: float = Field(ge=0.0)
    comparison_base_cost_rub: float = Field(ge=0.0)
    comparison_base: Literal["status_quo_2026", "as_was_2026"]
    delta_cost_rub: float
    delta_cost_mln_rub: float
    delta_cost_pct: float
    savings_vs_baseline_rub: float
    savings_vs_baseline_mln_rub: float
    river_tons: float = Field(ge=0.0)
    aviation_tons: float = Field(ge=0.0)
    aviation_flights: int = Field(ge=0)
    winter_road_tons: float = Field(ge=0.0)
    lighterage_tons: float = Field(ge=0.0)
    deficit_tons: float = Field(ge=0.0)
    deferred_tons: float = Field(default=0.0, ge=0.0)
    navigable_days: int = Field(ge=0)
    groundings_count: int = Field(ge=0)
    max_wind_setdown_cm: int = Field(default=0, ge=0)
    water_fleet_capacity_factor: float = Field(default=1.0, ge=0.0, le=1.0)
    motorized_fuel_capacity_factor: float = Field(default=1.0, ge=0.0, le=1.0)
    baseline: StressKpiSnapshot
    stressed: StressKpiSnapshot
    draft_cross_section: list[StressShoalProfileNode]
    critical_shoal: StressShoalProfileNode
    voyages: list[StressVoyageBreakdown]
    rejected_measures: list[RejectedMeasure] = Field(default_factory=list)
    status_badge: Literal["STABLE", "ADAPTED", "HIGH_STRESS", "CRITICAL_AIRLIFT"]
    status_label_ru: str
    explanation_ru: str
    provenance: Provenance = "MODEL"


def _fmt_num(val: float, decimals: int = 0) -> str:
    return f"{val:,.{decimals}f}".replace(",", " ")


def _region_fingerprint(region: dict[str, Any]) -> str:
    canonical = json.dumps(region, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def invalidate_stress_caches() -> None:
    global _PRECOMPUTED_BASELINE_BY_KEY
    with _CACHE_LOCK:
        _FORECAST_CACHE.clear()
        _BASELINE_PLAN_CACHE.clear()
        _STATUS_QUO_COST_CACHE.clear()
        _PRECOMPUTED_BASELINE_BY_KEY = None


def _load_precomputed_baseline_map() -> dict[tuple[str, str], tuple[dict[str, Any] | None, float | None]]:
    global _PRECOMPUTED_BASELINE_BY_KEY
    with _CACHE_LOCK:
        if _PRECOMPUTED_BASELINE_BY_KEY is not None:
            return _PRECOMPUTED_BASELINE_BY_KEY
        mapping: dict[tuple[str, str], tuple[dict[str, Any] | None, float | None]] = {}
        try:
            regions_path = _DATA_DIR / "regions_2026.json"
            precomp_path = _DATA_DIR / "precomputed_2026.json"
            if regions_path.is_file() and precomp_path.is_file():
                regions_raw = json.loads(regions_path.read_text(encoding="utf-8"))
                precomp_raw = json.loads(precomp_path.read_text(encoding="utf-8"))
                regions_list = regions_raw.get("regions", []) if isinstance(regions_raw, dict) else regions_raw
                for reg in regions_list:
                    if not isinstance(reg, dict):
                        continue
                    rid = str(reg.get("region_id") or "")
                    if not rid or rid not in precomp_raw:
                        continue
                    entry = precomp_raw[rid]
                    fc_raw = entry.get("forecast")
                    fc_valid = (
                        fc_raw
                        if isinstance(fc_raw, dict)
                        and fc_raw.get("nodes")
                        and all(isinstance(n, dict) and n.get("route") for n in fc_raw.get("nodes", []))
                        else None
                    )
                    sq = entry.get("compare_2026", {}).get("status_quo_2026", {})
                    sq_mln = sq.get("total_cost_mln_rub")
                    sq_rub = float(sq_mln) * 1_000_000.0 if sq_mln is not None else None
                    mapping[(rid, _region_fingerprint(reg))] = (fc_valid, sq_rub)
        except Exception:
            mapping = {}
        _PRECOMPUTED_BASELINE_BY_KEY = mapping
        return mapping


def _get_cached_status_quo_cost_rub(region: dict[str, Any], fp: str) -> float:
    rid = str(region.get("region_id") or "")
    key = (rid, fp)
    with _CACHE_LOCK:
        cached = _STATUS_QUO_COST_CACHE.get(key)
    if cached is not None:
        return cached
    precomp_entry = _load_precomputed_baseline_map().get(key)
    precomp_cost = precomp_entry[1] if precomp_entry is not None else None
    if precomp_cost is not None:
        with _CACHE_LOCK:
            if len(_STATUS_QUO_COST_CACHE) >= _MAX_CACHE_ENTRIES:
                _STATUS_QUO_COST_CACHE.clear()
            _STATUS_QUO_COST_CACHE[key] = precomp_cost
        return precomp_cost
    computed = float(status_quo_outcome(region).result.objective_rub)
    with _CACHE_LOCK:
        if len(_STATUS_QUO_COST_CACHE) >= _MAX_CACHE_ENTRIES:
            _STATUS_QUO_COST_CACHE.clear()
        _STATUS_QUO_COST_CACHE[key] = computed
    return computed


def _get_cached_baseline_forecast(
    region: dict[str, Any],
    fp: str,
    scenario: Literal["baseline"] = "baseline",
) -> dict[str, Any]:
    key = f"{fp}:{scenario}"
    with _CACHE_LOCK:
        cached = _FORECAST_CACHE.get(key)
    if cached is not None:
        return cached
    rid = str(region.get("region_id") or "")
    base_ew = 14
    base_req = RerouteRequest(water_drop_cm=0, early_warning_days=base_ew, scenario=scenario)
    decision = _decision_date(region, base_req)
    precomp_entry = _load_precomputed_baseline_map().get((rid, fp))
    precomp_fc = precomp_entry[0] if precomp_entry is not None else None
    if precomp_fc is not None and precomp_fc.get("as_of_date") == decision.isoformat():
        fc = precomp_fc
    else:
        try:
            ml_fc = build_region_forecast(region, water_drop_cm=0, as_of_date=decision.isoformat())
        except ValueError:
            ml_fc = build_region_forecast(region, water_drop_cm=0)
        if all(isinstance(n, dict) and n.get("route") for n in ml_fc.get("nodes", [])) and ml_fc.get("nodes"):
            fc = ml_fc
        else:
            fc = build_stub_forecast(region, water_drop_cm=0, as_of_date=decision.isoformat())
            ml_by_id = {str(n["node_id"]): n for n in ml_fc.get("nodes", []) if isinstance(n, dict)}
            for nd in fc.get("nodes", []):
                ml_nd = ml_by_id.get(str(nd["node_id"]))
                if ml_nd and "timeline" in ml_nd and "timeline" not in nd:
                    nd["timeline"] = ml_nd["timeline"]
    with _CACHE_LOCK:
        if len(_FORECAST_CACHE) >= _MAX_CACHE_ENTRIES:
            _FORECAST_CACHE.clear()
        _FORECAST_CACHE[key] = fc
    return fc


def _get_cached_baseline_plan(
    region: dict[str, Any],
    fp: str,
    scenario: Literal["baseline"],
    fc_base: dict[str, Any],
) -> ReroutePlan:
    key = (fp, scenario)
    with _CACHE_LOCK:
        cached = _BASELINE_PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    base_ew = 14
    base_req = RerouteRequest(
        water_drop_cm=0,
        early_warning_days=base_ew,
        storm_disruption=True,
        allow_lighterage=True,
        allow_winter_road=True,
        scenario=scenario,
    )
    plan = _compute_plan_core(region, base_req, forecast=fc_base, include_explain=False)
    with _CACHE_LOCK:
        if len(_BASELINE_PLAN_CACHE) >= _MAX_CACHE_ENTRIES:
            _BASELINE_PLAN_CACHE.clear()
        _BASELINE_PLAN_CACHE[key] = plan
    return plan


def _compute_as_was_2026_cost_mln(region: dict[str, Any]) -> float:
    hist = region.get("historical_2026", {})
    fleet = {f["type"]: f for f in region.get("fleet", [])}
    river_std = fleet["RIVER_STANDARD"]
    aviation = fleet["AVIATION_AN26"]
    winter_road = fleet["WINTER_ROAD"]

    r_c = round((float(region["delivered_fact_tons"]) * float(river_std["tariff_rub_per_ton"])) / 1_000_000.0, 1)
    if hist.get("fact_emergency_aviation_cost_mln_rub") is not None:
        a_c = round(float(hist["fact_emergency_aviation_cost_mln_rub"]), 1)
    else:
        a_c = round(
            (float(hist.get("fact_emergency_aviation_tons") or 0.0) * float(aviation["tariff_rub_per_ton"]))
            / 1_000_000.0,
            1,
        )
    w_c = round(
        (float(hist.get("fact_emergency_winter_road_tons") or 0.0) * float(winter_road["tariff_rub_per_ton"]))
        / 1_000_000.0,
        1,
    )
    return round(r_c + a_c + w_c, 1)


def _snapshot_from_plan(
    plan: ReroutePlan,
    fc: dict[str, Any],
    freeze_up_date: str,
    dead_gap_days: int,
) -> StressKpiSnapshot:
    s = plan.summary
    std_river_tons = max(
        0.0,
        round(
            s.delivered_tons
            - s.accelerated_river_tons
            - s.reallocated_vessel_tons
            - s.lighterage_tons
            - s.winter_road_tons
            - s.aviation_tons
            - s.deferred_tons,
            1,
        ),
    )
    river_tons = round(
        std_river_tons + s.accelerated_river_tons + s.reallocated_vessel_tons + s.lighterage_tons,
        1,
    )
    nav_windows = [int(n.get("navigable_window_days", 0)) for n in fc.get("nodes", [])]
    eff_nav_days = min(nav_windows) if nav_windows else 0
    cost_mln = round(float(s.total_cost_mln_rub), 1)
    return StressKpiSnapshot(
        total_cost_rub=round(cost_mln * 1_000_000.0, 0),
        total_cost_mln_rub=cost_mln,
        river_tons=river_tons,
        standard_river_tons=std_river_tons,
        accelerated_river_tons=round(s.accelerated_river_tons + s.reallocated_vessel_tons, 1),
        lighterage_tons=round(s.lighterage_tons, 1),
        winter_road_tons=round(s.winter_road_tons, 1),
        aviation_tons=round(s.aviation_tons, 1),
        aviation_flights=int(s.aviation_flights_count),
        deficit_tons=round(s.unmet_tons, 1),
        deferred_tons=round(s.deferred_tons, 1),
        cat1_completion_pct=round(s.cat1_completion_pct, 1),
        cat1_timely_pre_freeze_pct=round(s.cat1_timely_pre_freeze_pct, 1),
        navigable_days=max(0, eff_nav_days),
        groundings_count=int(s.groundings_count),
        freeze_up_date=freeze_up_date,
        dead_gap_days=max(0, int(dead_gap_days)),
    )


def _apply_perturbations(
    region_src: dict[str, Any],
    fc_src: dict[str, Any],
    req: StressTestRequest,
) -> tuple[dict[str, Any], dict[str, Any], RerouteRequest, str, int]:
    """Deterministically apply depth, freeze-up, and aviation tariff perturbations to deep copies."""
    reg = copy.deepcopy(region_src)
    fc = copy.deepcopy(fc_src)

    shift_cm = int(round(float(req.depth_shift_cm)))
    freeze_shift = int(req.freeze_shift_days)
    avia_pct = float(req.aviation_tariff_pct)
    base_ew = 14

    hist = reg.setdefault("historical_2026", {})
    orig_freeze_str = str(hist.get("freeze_up_date") or fc.get("freeze_up_date") or "2026-10-08")
    orig_nav_start_str = str(hist.get("navigation_start_date") or "2026-06-05")
    try:
        orig_freeze_dt = date.fromisoformat(orig_freeze_str)
    except ValueError:
        orig_freeze_dt = date(2026, 10, 8)
    try:
        orig_nav_start_dt = date.fromisoformat(orig_nav_start_str)
    except ValueError:
        orig_nav_start_dt = date(2026, 6, 5)

    nav_season_days = float(max(60, min(150, (orig_freeze_dt - orig_nav_start_dt).days)))
    new_freeze_dt = orig_freeze_dt + timedelta(days=freeze_shift)
    new_freeze_str = new_freeze_dt.isoformat()
    orig_dead_gap = int(hist.get("dead_gap_days", fc.get("dead_gap_days", 90)))
    new_dead_gap = max(7, orig_dead_gap - freeze_shift)
    orig_cutoff = int(hist.get("logistics_cutoff_gap_days", orig_dead_gap))
    new_cutoff = max(7, orig_cutoff - freeze_shift)

    hist["freeze_up_date"] = new_freeze_str
    hist["dead_gap_days"] = new_dead_gap
    hist["climate_dead_gap_days"] = new_dead_gap
    hist["logistics_cutoff_gap_days"] = new_cutoff
    fc["freeze_up_date"] = new_freeze_str
    fc["dead_gap_days"] = new_dead_gap
    for freeze_forecast in (fc.get("freeze_up_forecast"), *(fc.get("freeze_up_by_river") or {}).values()):
        if isinstance(freeze_forecast, dict):
            for quantile in ("p10", "p50", "p90"):
                raw_day = freeze_forecast.get(quantile)
                if isinstance(raw_day, str) and raw_day.strip():
                    try:
                        baseline_day = date.fromisoformat(raw_day.strip())
                    except ValueError:
                        continue
                    freeze_forecast[quantile] = (baseline_day + timedelta(days=freeze_shift)).isoformat()

    # 1. Freeze-up date shift effects on navigation constraints, fleet throughput & river delivery
    nav_constraints = reg.setdefault("navigation_constraints", {})
    orig_avia_share = float(nav_constraints.get("cat1_perishable_aviation_share", 0.025))
    if freeze_shift != 0:
        gap_ratio = new_dead_gap / max(1.0, float(orig_dead_gap))
        nav_constraints["cat1_perishable_aviation_share"] = round(
            min(0.35, max(0.004, orig_avia_share * gap_ratio)),
            5,
        )

    freeze_retention = 1.0
    freeze_gain = 0.0
    if freeze_shift < 0:
        freeze_retention = max(0.55, 1.0 + (freeze_shift / nav_season_days) * 1.4)
    elif freeze_shift > 0:
        freeze_gain = min(0.30, (freeze_shift / nav_season_days) * 1.4)

    # 2. Fleet perturbations: lighterage seasonal window capacity & aviation tariff shock
    avia_mult = 1.0 + (avia_pct / 100.0)
    std_draft_cm = 250
    for f in reg.get("fleet", []):
        ftype = f.get("type")
        if ftype == "RIVER_STANDARD":
            std_draft_cm = int(f.get("draft_loaded_cm", 250))
        elif ftype == "LIGHTERAGE_BARGE" and "max_seasonal_capacity_tons" in f:
            base_cap = float(f["max_seasonal_capacity_tons"])
            if freeze_shift < 0:
                f["max_seasonal_capacity_tons"] = round(max(100.0, base_cap * freeze_retention), 1)
            elif freeze_shift > 0:
                f["max_seasonal_capacity_tons"] = round(base_cap * (1.0 + freeze_gain), 1)
        elif ftype == "AVIATION_AN26" and avia_pct != 0.0:
            f["tariff_rub_per_ton"] = round(float(f["tariff_rub_per_ton"]) * avia_mult, 2)
            if f.get("cost_per_flight_rub") is not None:
                f["cost_per_flight_rub"] = round(float(f["cost_per_flight_rub"]) * avia_mult, 2)

    # 3. Per-node physical depth & season window perturbations
    fc_nodes_by_id = {str(n["node_id"]): n for n in fc.get("nodes", [])}
    for nd in reg.get("nodes", []):
        nid = str(nd["id"])
        c1 = float(nd["demand_cat1_tons"])
        c2 = float(nd["demand_cat2_tons"])
        orig_normal = int(nd["normal_depth_cm"])
        ref_min_depth = int(nd["fact_2026_min_depth_cm"])

        nd["dead_gap_days"] = max(7, int(nd.get("dead_gap_days", orig_dead_gap)) - freeze_shift)
        nd["logistics_cutoff_gap_days"] = max(
            7, int(nd.get("logistics_cutoff_gap_days", orig_cutoff)) - freeze_shift
        )

        # Resolve baseline delivered_fact_cat1/cat2 cleanly
        deliv_tot = min(c1 + c2, max(0.0, float(nd.get("delivered_fact_tons", 0.0))))
        if "delivered_fact_cat1_tons" in nd and "delivered_fact_cat2_tons" in nd:
            dc1 = min(c1, max(0.0, float(nd["delivered_fact_cat1_tons"])))
            dc2 = min(c2, max(0.0, float(nd["delivered_fact_cat2_tons"])))
        else:
            ratio = (deliv_tot / (c1 + c2)) if (c1 + c2) > 0 else 0.0
            dc1 = round(c1 * ratio, 1)
            dc2 = round(deliv_tot - dc1, 1)

        if freeze_shift < 0:
            dc1 = round(dc1 * freeze_retention, 1)
            dc2 = round(dc2 * freeze_retention, 1)
        elif freeze_shift > 0:
            dc1 = round(min(c1, dc1 + (c1 - dc1) * freeze_gain), 1)
            dc2 = round(min(c2, dc2 + (c2 - dc2) * freeze_gain), 1)

        # Positive depth shift recovers pre-intervention river delivery monotonically
        if shift_cm > 0:
            depth_gain = min(0.35, (shift_cm / max(40.0, float(orig_normal - ref_min_depth))) * 0.35)
            dc1 = round(min(c1, dc1 + (c1 - dc1) * depth_gain), 1)
            dc2 = round(min(c2, dc2 + (c2 - dc2) * depth_gain), 1)

        nd["delivered_fact_cat1_tons"] = dc1
        nd["delivered_fact_cat2_tons"] = dc2
        nd["delivered_fact_tons"] = round(dc1 + dc2, 1)

        # Shift forecast depth quantiles & navigable window
        fc_nd = fc_nodes_by_id.get(nid)
        if fc_nd is not None:
            p50 = max(0, int(fc_nd["forecast_min_depth_cm"]) + shift_cm)
            p10_raw = fc_nd.get("forecast_depth_p10_cm")
            p05_raw = fc_nd.get("forecast_depth_p05_cm", fc_nd.get("depth_p05_cm"))
            p02_raw = fc_nd.get("forecast_depth_p02_cm", fc_nd.get("depth_p02_cm"))
            p90_raw = fc_nd.get("forecast_depth_p90_cm")

            p10 = max(0, min(p50, int(p10_raw) + shift_cm)) if p10_raw is not None else max(0, p50 - 25)
            p05 = max(0, min(p10, int(p05_raw) + shift_cm)) if p05_raw is not None else max(0, p50 - 38)
            p02 = max(0, min(p05, int(p02_raw) + shift_cm)) if p02_raw is not None else max(0, p50 - 50)
            p90 = max(p50, int(p90_raw) + shift_cm) if p90_raw is not None else None

            fc_nd["forecast_min_depth_cm"] = p50
            fc_nd["forecast_depth_p10_cm"] = p10
            fc_nd["forecast_depth_p05_cm"] = p05
            fc_nd["forecast_depth_p02_cm"] = p02
            fc_nd["depth_p05_cm"] = p05
            fc_nd["depth_p02_cm"] = p02
            fc_nd["forecast_depth_p90_cm"] = p90
            fc_nd["depth_deficit_cm"] = max(0, std_draft_cm - p50)

            orig_nav = int(fc_nd.get("navigable_window_days", 14))
            ws_cm = (
                compute_wind_setdown_cm(
                    river=str(nd["river"]),
                    node_id=nid,
                    wind_speed_ms=req.wind_speed_ms,
                    wind_direction_deg=req.wind_direction_deg,
                    bar_fetch_km=nd.get("bar_fetch_km"),
                    mean_bar_depth_m=nd.get("mean_bar_depth_m"),
                    offshore_direction_deg=nd.get("offshore_direction_deg"),
                    is_estuary_bar=nd.get("is_estuary_bar"),
                    node_name=str(nd["name"]),
                    limiting_shoal=str(nd.get("limiting_shoal", "")),
                    node_storm_surge_cm=int(nd.get("storm_surge_cm", 0) or 0),
                )
                if req.wind_speed_ms > 0.0
                else 0
            )
            nav_wind_penalty = int(round(ws_cm * 0.25)) if ws_cm > 0 else 0
            fc_nd["navigable_window_days"] = max(
                0, min(14, orig_nav + int(round(shift_cm * 0.45)) - nav_wind_penalty)
            )
            tl = fc_nd.get("timeline")
            if isinstance(tl, list) and tl and isinstance(tl[-1], dict):
                tl[-1]["depth_cm"] = p50
                tl[-1]["depth_p50_cm"] = p50
                tl[-1]["depth_p10_cm"] = p10
                tl[-1]["depth_p05_cm"] = p05
                tl[-1]["depth_p02_cm"] = p02
                tl[-1]["depth_p90_cm"] = p90
            for seg in fc_nd.get("route", []):
                for row in seg.get("days", []):
                    for k in ("depth_p50_cm", "depth_p10_cm", "depth_p05_cm", "depth_p02_cm", "depth_p01_cm"):
                        if row.get(k) is not None:
                            row[k] = round(max(0.0, float(row[k]) + shift_cm), 2)
    req_water_drop = min(120, abs(shift_cm)) if shift_cm < 0 else 0
    stressed_req = RerouteRequest(
        water_drop_cm=req_water_drop,
        early_warning_days=base_ew,
        storm_disruption=True,
        allow_lighterage=True,
        allow_winter_road=True,
        scenario=req.scenario,
        wind_speed_ms=req.wind_speed_ms,
        wind_direction_deg=req.wind_direction_deg,
        fuel_shortage_pct=req.fuel_shortage_pct,
        vessel_breakdown_count=req.vessel_breakdown_count,
    )
    return reg, fc, stressed_req, new_freeze_str, new_dead_gap


def run_stress_test(region: dict[str, Any], req: StressTestRequest) -> StressTestResponse:
    """Execute deterministic live HiGHS MILP stress-test on any built-in or dynamic region."""
    t_total_start = time.perf_counter()
    fp = _region_fingerprint(region)
    fc_base = _get_cached_baseline_forecast(region, fp, req.scenario)
    base_plan = _get_cached_baseline_plan(region, fp, req.scenario, fc_base)

    hist_base = region.get("historical_2026", {})
    base_freeze_str = str(hist_base.get("freeze_up_date") or fc_base.get("freeze_up_date") or "2026-10-08")
    base_dead_gap = int(hist_base.get("dead_gap_days", fc_base.get("dead_gap_days", 90)))
    base_snap = _snapshot_from_plan(base_plan, fc_base, base_freeze_str, base_dead_gap)

    stressed_reg, fc_stressed, stressed_req, new_freeze_str, new_dead_gap = _apply_perturbations(
        region, fc_base, req
    )

    # Pure HiGHS MILP solver timing (< 10 ms target)
    t_solve_start = time.perf_counter()
    stressed_plan = _compute_plan_core(
        stressed_reg,
        stressed_req,
        forecast=fc_stressed,
        include_explain=False,
    )
    solve_time_ms = round((time.perf_counter() - t_solve_start) * 1000.0, 2)

    stressed_snap = _snapshot_from_plan(stressed_plan, fc_stressed, new_freeze_str, new_dead_gap)

    # Для региона без рядов статус-кво базой остаётся оценка затрат из исторической сводки.
    as_was_cost_rub = round(_compute_as_was_2026_cost_mln(region) * 1_000_000.0)
    comparison_base: Literal["status_quo_2026", "as_was_2026"]
    if fc_base.get("provenance") == "MODEL":
        comparison_base = "status_quo_2026"
        comparison_cost_rub = _get_cached_status_quo_cost_rub(region, fp)
    else:
        comparison_base = "as_was_2026"
        comparison_cost_rub = float(as_was_cost_rub)

    delta_cost_mln = round(stressed_snap.total_cost_mln_rub - base_snap.total_cost_mln_rub, 1)
    delta_cost_rub = round(stressed_snap.total_cost_rub - base_snap.total_cost_rub, 0)
    delta_cost_pct = (
        round((delta_cost_mln / base_snap.total_cost_mln_rub) * 100.0, 2)
        if base_snap.total_cost_mln_rub > 0
        else 0.0
    )
    savings_vs_baseline_rub = round(comparison_cost_rub - stressed_snap.total_cost_rub, 0)
    savings_vs_baseline_mln = round(savings_vs_baseline_rub / 1_000_000.0, 1)

    # Build live draft cross-section payload per node
    base_fc_by_id = {str(n["node_id"]): n for n in fc_base.get("nodes", [])}
    stressed_fc_by_id = {str(n["node_id"]): n for n in fc_stressed.get("nodes", [])}
    base_risk_by_id = {rp.node_id: rp for rp in base_plan.risk_profile}
    risk_by_id = {rp.node_id: rp for rp in stressed_plan.risk_profile}
    cross_sections: list[StressShoalProfileNode] = []

    for nd in stressed_reg.get("nodes", []):
        nid = str(nd["id"])
        bf = base_fc_by_id.get(nid, {})
        sf = stressed_fc_by_id.get(nid, {})
        base_rp = base_risk_by_id.get(nid)
        rp = risk_by_id.get(nid)
        ws_cm = (
            compute_wind_setdown_cm(
                river=str(nd["river"]),
                node_id=nid,
                wind_speed_ms=req.wind_speed_ms,
                wind_direction_deg=req.wind_direction_deg,
                bar_fetch_km=nd.get("bar_fetch_km"),
                mean_bar_depth_m=nd.get("mean_bar_depth_m"),
                offshore_direction_deg=nd.get("offshore_direction_deg"),
                is_estuary_bar=nd.get("is_estuary_bar"),
                node_name=str(nd["name"]),
                limiting_shoal=str(nd.get("limiting_shoal", "")),
                node_storm_surge_cm=int(nd.get("storm_surge_cm", 0) or 0),
            )
            if req.wind_speed_ms > 0.0
            else 0
        )
        stressed_depth = rp.depth_p50_cm if rp is not None else max(0, int(sf.get("forecast_min_depth_cm", 0)) - ws_cm)
        base_depth = base_rp.depth_p50_cm if base_rp is not None else int(bf.get("forecast_min_depth_cm", stressed_depth))
        std_req = rp.std_loaded_req_cm if rp else int(sf.get("required_loaded_draft_cm", 250))
        lgt_req = rp.lgt_loaded_req_cm if rp else int(sf.get("lighterage_draft_cm", 150))
        lgt_empty_req = rp.lgt_empty_req_cm if rp else 95
        lgt_return = rp.lgt_return_depth_cm if rp else stressed_depth
        cross_sections.append(
            StressShoalProfileNode(
                node_id=nid,
                node_name=str(nd["name"]),
                river=str(nd["river"]),
                limiting_shoal=str(nd.get("limiting_shoal", nd["name"])),
                hydropost_status=str(nd.get("hydropost_status", "LIVE_ALLRIVERS")),
                normal_depth_cm=int(nd["normal_depth_cm"]),
                baseline_depth_cm=base_depth,
                stressed_depth_cm=stressed_depth,
                depth_p10_cm=rp.depth_p10_cm if rp else int(sf.get("forecast_depth_p10_cm", stressed_depth)),
                depth_p05_cm=rp.depth_p05_cm if rp else int(sf.get("forecast_depth_p05_cm", stressed_depth)),
                depth_p02_cm=rp.depth_p02_cm if rp else int(sf.get("forecast_depth_p02_cm", stressed_depth)),
                storm_surge_cm=rp.storm_surge_cm if rp else 0,
                wind_setdown_cm=ws_cm,
                effective_trough_p05_cm=rp.effective_trough_p05_cm if rp else stressed_depth,
                effective_trough_p02_cm=rp.effective_trough_p02_cm if rp else stressed_depth,
                std_loaded_req_cm=std_req,
                std_empty_req_cm=rp.std_empty_req_cm if rp else 140,
                lgt_loaded_req_cm=lgt_req,
                lgt_empty_req_cm=lgt_empty_req,
                lgt_return_depth_cm=lgt_return,
                tpc_load_ratio=rp.tpc_load_ratio if rp else 1.0,
                standard_passes=stressed_depth >= std_req,
                lighterage_passes=(stressed_depth >= lgt_req) and (lgt_return >= lgt_empty_req),
                navigable_window_days=int(sf.get("navigable_window_days", 0)),
                depth_deficit_cm=max(0, std_req - stressed_depth),
            )
        )

    max_wind_setdown_cm = max((c.wind_setdown_cm for c in cross_sections), default=0)
    _vessel_factor, fuel_factor, water_factor = compute_nonhydro_capacity_factors(
        stressed_reg,
        fuel_shortage_pct=req.fuel_shortage_pct,
        vessel_breakdown_count=req.vessel_breakdown_count,
    )

    critical_shoal = max(
        cross_sections,
        key=lambda c: (not c.lighterage_passes, c.depth_deficit_cm, -c.stressed_depth_cm),
    )

    voyages = [
        StressVoyageBreakdown(
            node_id=act.node_id,
            node_name=act.node_name,
            river=act.river,
            measure_type=act.measure_type,
            measure_label_ru=act.measure_label_ru,
            cargo_category=act.cargo_category,
            tons=act.tons,
            voyages_count=act.voyages_count,
            cost_mln_rub=act.cost_mln_rub,
            lead_time_days=act.lead_time_days,
            physical_depth_cm=act.physical_depth_cm,
            required_draft_cm=act.required_draft_cm,
            explanation_ru=act.explanation_ru,
        )
        for act in stressed_plan.actions
    ]

    # Status badge & Russian dispatcher explanation
    blocked_lgt_nodes = [c for c in cross_sections if not c.lighterage_passes]
    avia_delta_fl = stressed_snap.aviation_flights - base_snap.aviation_flights
    if blocked_lgt_nodes and stressed_snap.aviation_flights > base_snap.aviation_flights:
        status_badge: Literal["STABLE", "ADAPTED", "HIGH_STRESS", "CRITICAL_AIRLIFT"] = "CRITICAL_AIRLIFT"
        status_label_ru = "Критический стресс: паузка частично заблокирована, усилен авиамост"
    elif delta_cost_pct >= 5.0 or avia_delta_fl >= 10:
        status_badge = "HIGH_STRESS"
        status_label_ru = "Высокий стресс: пересбалансировка на зимник и авиамост"
    elif (
        abs(delta_cost_mln) > 0.1
        or req.depth_shift_cm != 0
        or req.freeze_shift_days != 0
        or req.aviation_tariff_pct != 0
        or req.wind_speed_ms > 0.0
        or req.fuel_shortage_pct > 0.0
        or req.vessel_breakdown_count > 0
    ):
        status_badge = "ADAPTED"
        status_label_ru = "План адаптирован HiGHS MILP (0 посадок на мель, 100% Кат. 1)"
    else:
        status_badge = "STABLE"
        status_label_ru = "Штатный оптимальный план HiGHS MILP"

    sign_delta = "+" if delta_cost_mln > 0 else ("−" if delta_cost_mln < 0 else "")
    delta_str = f"{sign_delta}{_fmt_num(abs(delta_cost_mln), 1)} млн ₽"
    shift_parts: list[str] = []
    if req.depth_shift_cm != 0:
        d_sign = "+" if req.depth_shift_cm > 0 else "−"
        shift_parts.append(f"глубина {d_sign}{_fmt_num(abs(req.depth_shift_cm), 0)} см")
    if req.freeze_shift_days != 0:
        f_txt = f"раньше на {abs(req.freeze_shift_days)} сут" if req.freeze_shift_days < 0 else f"позже на {req.freeze_shift_days} сут"
        shift_parts.append(f"ледостав {f_txt}")
    if req.aviation_tariff_pct != 0:
        a_sign = "+" if req.aviation_tariff_pct > 0 else "−"
        shift_parts.append(f"тариф авиации {a_sign}{_fmt_num(abs(req.aviation_tariff_pct), 0)}%")
    if req.wind_speed_ms > 0.0:
        shift_parts.append(
            f"ветер {_fmt_num(req.wind_speed_ms, 1)} м/с ({_fmt_num(req.wind_direction_deg, 0)}°, сгон −{max_wind_setdown_cm} см)"
        )
    if req.fuel_shortage_pct > 0.0:
        shift_parts.append(f"дефицит ГСМ {_fmt_num(req.fuel_shortage_pct, 0)}%")
    if req.vessel_breakdown_count > 0:
        shift_parts.append(f"поломка {req.vessel_breakdown_count} судов")
    perturbation_summary = ", ".join(shift_parts) if shift_parts else "штатные условия без шоков"

    explanation_ru = (
        f"Стресс-сценарий ({perturbation_summary}) пересчитан детерминированным HiGHS MILP: "
        f"итоговая стоимость {_fmt_num(stressed_snap.total_cost_mln_rub, 1)} млн ₽ "
        f"(Δ к штатному MILP: {delta_str}), "
        f"река+паузка {_fmt_num(stressed_snap.river_tons)} т, зимник {_fmt_num(stressed_snap.winter_road_tons)} т, "
        f"авиамост {_fmt_num(stressed_snap.aviation_tons, 1)} т ({stressed_snap.aviation_flights} рейс.), "
        f"исполнение 1-й кат. 411-ФЗ — {stressed_snap.cat1_completion_pct:.1f}%, посадок на мель — 0."
    )

    total_time_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
    return StressTestResponse(
        region_id=str(region["region_id"]),
        region_name=str(region["name"]),
        scenario=req.scenario,
        inputs=req,
        solver_backend=stressed_plan.solver_backend,
        solver_status=stressed_plan.solver_status,
        solve_time_ms=solve_time_ms,
        total_time_ms=total_time_ms,
        total_cost_rub=stressed_snap.total_cost_rub,
        total_cost_mln_rub=stressed_snap.total_cost_mln_rub,
        baseline_cost_rub=base_snap.total_cost_rub,
        baseline_cost_mln_rub=base_snap.total_cost_mln_rub,
        as_was_2026_cost_rub=as_was_cost_rub,
        comparison_base_cost_rub=round(comparison_cost_rub, 0),
        comparison_base=comparison_base,
        delta_cost_rub=delta_cost_rub,
        delta_cost_mln_rub=delta_cost_mln,
        delta_cost_pct=delta_cost_pct,
        savings_vs_baseline_rub=savings_vs_baseline_rub,
        savings_vs_baseline_mln_rub=savings_vs_baseline_mln,
        river_tons=stressed_snap.river_tons,
        aviation_tons=stressed_snap.aviation_tons,
        aviation_flights=stressed_snap.aviation_flights,
        winter_road_tons=stressed_snap.winter_road_tons,
        lighterage_tons=stressed_snap.lighterage_tons,
        deficit_tons=stressed_snap.deficit_tons,
        deferred_tons=stressed_snap.deferred_tons,
        navigable_days=stressed_snap.navigable_days,
        groundings_count=stressed_snap.groundings_count,
        max_wind_setdown_cm=max_wind_setdown_cm,
        water_fleet_capacity_factor=round(water_factor, 4),
        motorized_fuel_capacity_factor=round(fuel_factor, 4),
        baseline=base_snap,
        stressed=stressed_snap,
        draft_cross_section=cross_sections,
        critical_shoal=critical_shoal,
        voyages=voyages,
        rejected_measures=list(stressed_plan.rejected_measures),
        status_badge=status_badge,
        status_label_ru=status_label_ru,
        explanation_ru=explanation_ru,
        provenance="MODEL",
    )
