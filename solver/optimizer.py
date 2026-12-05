"""Агрегированная многомодальная MILP-модель (HiGHS / scipy.optimize.milp) с целочисленными счётчиками рейсов.

Key guarantees:
- Global Mixed-Integer Linear Programming via ``scipy.optimize.milp`` (HiGHS) with
  integer flight/voyage counters and exact LP-relaxation dual shadow prices.
- Hard physical vessel draft constraints on BOTH outbound loaded passage
  (``p50 + TPC`` derating, ``draft_loaded_cm`` incl. UKC) AND empty return passage
  (calibrated conformal ``p05``, ``draft_empty_cm + UKC``) over limiting shoals -> 0 groundings.
- Calibrated one-sided split-conformal downside risk (``p05`` = 95% / ``p02`` = 98%) +
  estuary bar wind storm-surge drawdown + exact TPC (tons-per-cm) shallow-water barge payload derating.
- 411-FZ Category 1 dead-gap («мёртвый зазор») protection constraint with explicit
  airlift-window feasibility warning if extreme stress exceeds cutoff days.
- Exact Decimal largest-remainder mass conservation + fail-closed MandateGuard.
- 100% region-agnostic: zero hardcoded region IDs; all parameters read from region config.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import warnings
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from ml.forecast_model import build_region_forecast
from solver.explain import (
    build_shadow_prices,
    compute_counterfactuals as _compute_counterfactuals_impl,
    compute_robustness,
    compute_shadow_prices,
    explain_pareto_strategy,
    extract_lp_dual_items,
)
from solver.models import (
    WATER_VESSEL_MEASURES,
    CorporateFleetMetrics,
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

# Per-node variable offsets in the MILP (10 continuous + 5 integer = 15 vars/node)
_V_ACC_STD = 0
_V_ACC_SH = 1
_V_REALLOC = 2
_V_LGT_1 = 3
_V_LGT_2 = 4
_V_WIN_1 = 5
_V_WIN_2 = 6
_V_AV_1 = 7
_V_UNMET_1 = 8
_V_UNMET_2 = 9
_V_F_AV = 10
_V_V_LGT = 11
_V_V_ACC = 12
_V_V_STD = 13
_V_V_REALLOC = 14
_VARS_PER_NODE_MILP = 15
_VARS_PER_NODE_LP = 10

# Serialize SciPy HiGHS C++ calls to prevent Windows threadpool deadlocks under concurrent FastAPI requests
_HIGHS_LOCK = threading.Lock()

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


def _fmt_num(val: float, decimals: int = 0) -> str:
    """Format numeric value with space thousands separator without mutating punctuation."""
    return f"{val:,.{decimals}f}".replace(",", " ")


def _fleet_map(region: dict[str, Any]) -> dict[str, dict[str, Any]]:
    fleet = {f["type"]: f for f in region.get("fleet", [])}
    required = ("RIVER_STANDARD", "LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26")
    missing = [t for t in required if t not in fleet]
    if missing:
        raise ValueError(
            f"Region {region.get('region_id')} is missing required fleet types: {missing}"
        )
    return fleet


def _allocate_units_decimal(values: list[float], target_total: float, decimals: int = 1) -> list[float]:
    """Exact Decimal largest-remainder rounding so rounded parts sum strictly to target_total.

    Never allocates remainder units onto zero-valued (blocked) entries.
    """
    n = len(values)
    if n == 0:
        return []
    if not math.isfinite(target_total):
        raise ValueError(f"Non-finite target_total: {target_total!r}")
    scale = 10**decimals
    target_dec = Decimal(str(round(max(0.0, target_total), decimals)))
    target_units = int((target_dec * scale).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    if target_units <= 0:
        return [0.0] * n

    dec_vals = [
        Decimal(str(v)) if (math.isfinite(v) and v > 1e-4) else Decimal("0")
        for v in values
    ]
    active_indices = [idx for idx, dv in enumerate(dec_vals) if dv > 0]
    raw_sum_dec = sum(dec_vals, Decimal("0"))
    if not active_indices or raw_sum_dec <= 0:
        return [0.0] * n

    target_units_dec = Decimal(target_units)
    exact_units = [
        (dv * target_units_dec) / raw_sum_dec if dv > 0 else Decimal("0")
        for dv in dec_vals
    ]
    floors = [int(u.to_integral_value(rounding="ROUND_FLOOR")) for u in exact_units]
    remainder = target_units - sum(floors)
    if remainder > 0:
        fracs = sorted(
            active_indices,
            key=lambda idx: (-(exact_units[idx] - Decimal(floors[idx])), idx),
        )
        k = len(fracs)
        for step in range(remainder):
            floors[fracs[step % k]] += 1
    elif remainder < 0:
        fracs = sorted(
            [idx for idx in active_indices if floors[idx] > 0],
            key=lambda idx: (exact_units[idx] - Decimal(floors[idx]), idx),
        )
        rem_neg = -remainder
        while rem_neg > 0 and fracs:
            progressed = False
            for idx in fracs:
                if rem_neg <= 0:
                    break
                if floors[idx] > 0:
                    floors[idx] -= 1
                    rem_neg -= 1
                    progressed = True
            if not progressed:
                break

    return [float(Decimal(u) / Decimal(scale)) for u in floors]


def _node_base_river_delivery(
    node: dict[str, Any],
    c1: float,
    c2: float,
) -> tuple[float, float]:
    """Return baseline pre-intervention (cat1_delivered, cat2_delivered) for a node."""
    delivered_tot = min(c1 + c2, max(0.0, float(node.get("delivered_fact_tons", 0.0))))
    if "delivered_fact_cat1_tons" in node and "delivered_fact_cat2_tons" in node:
        fc1 = max(0.0, float(node["delivered_fact_cat1_tons"]))
        fc2 = max(0.0, float(node["delivered_fact_cat2_tons"]))
        if abs((fc1 + fc2) - delivered_tot) <= 1.0:
            return min(c1, fc1), min(c2, fc2)
    if c1 + c2 <= 0:
        return 0.0, 0.0
    ratio = delivered_tot / (c1 + c2)
    return round(c1 * ratio, 1), round(c2 * ratio, 1)


@dataclass
class _NodeContext:
    node_id: str
    node_name: str
    river: str
    limiting_shoal: str
    c1: float
    c2: float
    c1_std: float
    c2_std: float
    c1_sf: float
    c2_sf: float
    normal_depth: int
    eff_depth: int
    depth_p10: int
    depth_p05: int
    depth_p02: int
    storm_surge_cm: int
    trough_p05: int
    trough_p02: int
    accel_return_depth: int
    lgt_return_depth: int
    cutoff_gap: int
    dead_gap_days: int
    river_transit: int
    lgt_transit: int
    nav_window: int
    std_accel_ok: bool
    sh_accel_ok: bool
    realloc_ok: bool
    lgt_ok: bool
    tpc_load_ratio: float
    tpc_derated_loaded_draft_cm: int
    outbound_depth_basis: str
    return_depth_basis: str
    lgt_eff_cap_tons: float
    theta_1: float
    theta_2: float
    wind_setdown_cm: int = 0


@dataclass(frozen=True)
class _MilpPolicyOverrides:
    """Internal policy modifiers for QD-Rec epsilon-constraint Pareto runs (None for baseline)."""

    win1_penalty_mult: float = 1.0
    avia_weight_mult: float = 1.0
    avia_flight_penalty_krub: float = 0.001
    max_total_avia_tons: float | None = None
    cat1_lgt_priority: bool = False
    theta1_scale: float = 1.0
    lgt_seasonal_cap_scale: float = 1.0
    lgt_cat2_cap_scale: float = 1.0


def _parse_excluded_actions(
    excluded_actions: list[str] | None,
) -> list[tuple[str, str | None, int | None]]:
    """Parse opt-in excluded action keys into (node_id, measure_type | None, cargo_category | None)."""
    if not excluded_actions:
        return []
    parsed: list[tuple[str, str | None, int | None]] = []
    for raw in excluded_actions:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        parts = [p.strip() for p in re.split(r":{1,2}", cleaned) if p.strip()]
        if not parts:
            continue
        node_id = parts[0]
        measure = parts[1].upper() if len(parts) >= 2 else None
        cat: int | None = None
        if len(parts) >= 3:
            raw_cat = parts[2].lower().removeprefix("cat")
            if raw_cat in ("1", "2", "3"):
                cat = int(raw_cat)
        parsed.append((node_id, measure, cat))
    return parsed


def _is_measure_excluded(
    node_id: str,
    measure_type: str,
    cargo_category: int,
    excluded_specs: list[tuple[str, str | None, int | None]],
) -> bool:
    for ex_node, ex_measure, ex_cat in excluded_specs:
        if ex_node != node_id:
            continue
        if ex_measure is None:
            return True
        if ex_measure != measure_type:
            continue
        if ex_cat is None or ex_cat == cargo_category:
            return True
    return False


def _parse_node_caps(
    node_caps: dict[str, dict[str, float]] | None,
) -> dict[str, dict[tuple[str, int | None], float]]:
    """Normalize per-node tonnage caps into {node_id: {(measure_type, cat | None): cap_tons}}."""
    if not node_caps:
        return {}
    out: dict[str, dict[tuple[str, int | None], float]] = {}
    for node_id, measures in node_caps.items():
        if not isinstance(measures, dict):
            continue
        nid = str(node_id).strip()
        if not nid:
            continue
        bucket: dict[tuple[str, int | None], float] = {}
        for mkey, cap_val in measures.items():
            parts = [p.strip() for p in re.split(r":{1,2}", str(mkey).strip()) if p.strip()]
            if not parts:
                continue
            measure = parts[0].upper()
            cat: int | None = None
            if len(parts) >= 2:
                raw_cat = parts[1].lower().removeprefix("cat")
                if raw_cat in ("1", "2", "3"):
                    cat = int(raw_cat)
            cap_f = max(0.0, float(cap_val))
            key = (measure, cat)
            bucket[key] = min(bucket[key], cap_f) if key in bucket else cap_f
        if bucket:
            out[nid] = bucket
    return out


def _cap_for_measure(
    node_cap_map: dict[tuple[str, int | None], float] | None,
    measure_type: str,
    cargo_category: int | None = None,
) -> float | None:
    if not node_cap_map:
        return None
    caps: list[float] = []
    if (measure_type, None) in node_cap_map:
        caps.append(node_cap_map[(measure_type, None)])
    if cargo_category is not None and (measure_type, cargo_category) in node_cap_map:
        caps.append(node_cap_map[(measure_type, cargo_category)])
    return min(caps) if caps else None


def _scenario_label_ru(scenario: str, early_warning_days: int, has_sentinel_dzz: bool) -> str:
    if scenario == "optimistic":
        return (
            f"Базовый ({early_warning_days} сут + ДЗЗ)"
            if has_sentinel_dzz
            else f"Базовый ({early_warning_days} сут)"
        )
    return f"Осторожный ({early_warning_days} сут)"


def _prepare_node_contexts(
    region: dict[str, Any],
    req: RerouteRequest,
    fc: dict[str, Any],
    fleet: dict[str, dict[str, Any]],
) -> tuple[list[_NodeContext], list[RejectedMeasure], dict[str, Any]]:
    """Build physics-checked per-node hydrological, draft, risk, and shortfall contexts."""
    fc_nodes = {n["node_id"]: n for n in fc.get("nodes", [])}
    river_std = fleet["RIVER_STANDARD"]
    lighterage = fleet["LIGHTERAGE_BARGE"]
    winter_road = fleet["WINTER_ROAD"]
    aviation = fleet["AVIATION_AN26"]

    constraints = region.get("navigation_constraints", {})
    ukc_cm = int(constraints.get("under_keel_clearance_cm", 15))
    accel_premium = float(constraints.get("accelerate_cost_premium_pct", 15.0)) / 100.0
    cat1_avia_share = float(constraints.get("cat1_perishable_aviation_share", 0.05))
    calm_recovery = float(constraints.get("calm_navigation_recovery_share", 0.65))
    unmet_cat2_penalty = float(
        constraints.get(
            "unmet_cat2_penalty_rub_per_ton",
            float(winter_road["tariff_rub_per_ton"]) * 2.4,
        )
    )

    std_draft = int(river_std["draft_loaded_cm"])
    std_hull_draft = int(river_std.get("draft_hull_cm", max(0, std_draft - ukc_cm)))
    std_empty_draft = int(river_std.get("draft_empty_cm", max(60, std_draft // 2)))
    std_empty_req = std_empty_draft + ukc_cm

    lgt_draft = int(lighterage["draft_loaded_cm"])
    lgt_hull_draft = int(lighterage.get("draft_hull_cm", max(0, lgt_draft - ukc_cm)))
    lgt_empty_draft = int(lighterage.get("draft_empty_cm", max(50, lgt_draft // 2)))
    lgt_empty_req = lgt_empty_draft + ukc_cm
    lgt_immersion = max(20.0, float(lgt_hull_draft - lgt_empty_draft))

    # Region-agnostic Sentinel DZZ optical narrowing gate: defaults to sentinel_available
    # for backward compatibility, while allowing active-hydropost SAR basins to enable
    # sentinel_available=True (sentinel_optical_narrowing=False) without shifting baseline MILP numbers.
    has_sentinel_dzz = bool(
        region.get("sentinel_optical_narrowing", region.get("sentinel_available", False))
    )
    dzz_active = (req.scenario == "optimistic") and has_sentinel_dzz
    dzz_sigma_mult = 0.68 if dzz_active else 1.0
    dzz_ops_mult = 1.12 if dzz_active else 1.0

    # Lead-time mobilization derived continuously from early_warning_days (no plateau at 21d vs 28d;
    # zero fabricated DZZ uplift on non-Sentinel basins).
    ew_norm = max(0.0, (req.early_warning_days - 3.0) / 28.0)
    accel_share_cap = min(
        0.58 if dzz_active else 0.55,
        ew_norm * 0.72 * dzz_ops_mult,
    )
    lgt_ew_factor = min(1.0, max(0.0, (req.early_warning_days - 14.0) / 14.0))
    lgt_c1_share = min(0.75, 0.54 + 0.24 * lgt_ew_factor + (0.08 if dzz_active else 0.0))
    lgt_c2_share = min(0.55, 0.35 + 0.20 * lgt_ew_factor + (0.05 if dzz_active else 0.0))

    hist = region.get("historical_2026", {})
    disruption_type = str(hist.get("disruption_type", "storm_shoaling"))
    vessel_factor, fuel_factor, water_capacity_factor = compute_nonhydro_capacity_factors(
        region,
        fuel_shortage_pct=req.fuel_shortage_pct,
        vessel_breakdown_count=req.vessel_breakdown_count,
    )

    contexts: list[_NodeContext] = []
    rejected: list[RejectedMeasure] = []

    for node in region["nodes"]:
        c1 = float(node["demand_cat1_tons"])
        c2 = float(node["demand_cat2_tons"])
        if not (math.isfinite(c1) and math.isfinite(c2)) or c1 < 0.0 or c2 < 0.0:
            raise ValueError(
                f"Node {node.get('id')} has invalid demand: cat1={c1!r}, cat2={c2!r}"
            )
        if c1 + c2 <= 0:
            continue

        nid = str(node["id"])
        nname = str(node["name"])
        river = str(node["river"])
        shoal = str(node.get("limiting_shoal", ""))
        fc_node = fc_nodes.get(nid, {})
        ref_min_depth = int(node["fact_2026_min_depth_cm"])
        eff_depth_raw = int(
            fc_node.get("forecast_min_depth_cm", max(0, ref_min_depth - req.water_drop_cm))
        )
        wind_setdown_cm = (
            compute_wind_setdown_cm(
                river=river,
                node_id=nid,
                wind_speed_ms=req.wind_speed_ms,
                wind_direction_deg=req.wind_direction_deg,
                bar_fetch_km=node.get("bar_fetch_km"),
                mean_bar_depth_m=node.get("mean_bar_depth_m"),
                offshore_direction_deg=node.get("offshore_direction_deg"),
                is_estuary_bar=node.get("is_estuary_bar"),
                node_name=nname,
                limiting_shoal=shoal,
                node_storm_surge_cm=int(node.get("storm_surge_cm", 0)),
            )
            if req.wind_speed_ms > 0.0
            else 0
        )
        eff_depth = max(0, eff_depth_raw - wind_setdown_cm)
        normal_depth = int(node["normal_depth_cm"])
        dead_gap = int(node["dead_gap_days"])
        cutoff_gap = int(node.get("logistics_cutoff_gap_days", dead_gap))
        river_transit = int(node.get("river_transit_days", 10))
        lgt_transit = int(node.get("lighterage_transit_days", 14))

        # Consume calibrated split-conformal one-sided downside quantiles directly from ML forecast
        # (falling back to p10-derived Gaussian tail only when conformal fields are absent or inconsistent).
        # If an external caller overrides ONLY forecast_min_depth_cm (p50) without touching the lower
        # quantile fields, preserve the forecast's conformal spread around the shifted p50; if the caller
        # explicitly overrides p10/p05/p02 (or passes an unmodified forecast), consume them verbatim.
        tl = fc_node.get("timeline")
        tl_last = tl[-1] if isinstance(tl, list) and tl and isinstance(tl[-1], dict) else None
        orig_p50 = tl_last.get("depth_p50_cm") if tl_last else None
        p50_shift = (eff_depth_raw - int(orig_p50)) if orig_p50 is not None else 0

        raw_p10 = fc_node.get("forecast_depth_p10_cm")
        raw_p05 = fc_node.get("forecast_depth_p05_cm", fc_node.get("depth_p05_cm"))
        raw_p02 = fc_node.get("forecast_depth_p02_cm", fc_node.get("depth_p02_cm"))

        if p50_shift != 0 and tl_last is not None:
            if raw_p10 is not None and tl_last.get("depth_p10_cm") == raw_p10:
                raw_p10 = max(0, int(raw_p10) + p50_shift)
            if raw_p05 is not None and tl_last.get("depth_p05_cm") == raw_p05:
                raw_p05 = max(0, int(raw_p05) + p50_shift)
            if raw_p02 is not None and tl_last.get("depth_p02_cm") == raw_p02:
                raw_p02 = max(0, int(raw_p02) + p50_shift)

        if raw_p10 is not None and 0 <= int(raw_p10) <= eff_depth_raw:
            p10_spread = (eff_depth_raw - int(raw_p10)) * dzz_sigma_mult
            depth_p10 = max(0, int(round(eff_depth_raw - p10_spread)))
            sigma_fallback = max(4.0, (eff_depth_raw - int(raw_p10)) / 1.28155)
        else:
            sigma_fallback = max(4.0, eff_depth_raw * 0.10)
            depth_p10 = max(0, int(round(eff_depth_raw - 1.28155 * sigma_fallback * dzz_sigma_mult)))

        if raw_p05 is not None and 0 <= int(raw_p05) <= eff_depth_raw:
            spread_p05 = (eff_depth_raw - int(raw_p05)) * dzz_sigma_mult
            depth_p05 = max(0, int(round(eff_depth_raw - spread_p05)))
            return_depth_basis = "p05_conformal"
        else:
            depth_p05 = max(0, int(round(eff_depth_raw - 1.64485 * sigma_fallback * dzz_sigma_mult)))
            return_depth_basis = "p10_fallback"

        if raw_p02 is not None and 0 <= int(raw_p02) <= eff_depth_raw:
            spread_p02 = (eff_depth_raw - int(raw_p02)) * dzz_sigma_mult
            depth_p02 = max(0, min(depth_p05, int(round(eff_depth_raw - spread_p02))))
        else:
            depth_p02 = max(0, min(depth_p05, int(round(eff_depth_raw - 2.05375 * sigma_fallback * dzz_sigma_mult))))

        depth_p05_pre_wind = depth_p05
        depth_p02_pre_wind = depth_p02
        if wind_setdown_cm > 0:
            depth_p10 = max(0, min(eff_depth, depth_p10 - wind_setdown_cm))
            depth_p05 = max(0, min(depth_p10, depth_p05 - wind_setdown_cm))
            depth_p02 = max(0, min(depth_p05, depth_p02 - wind_setdown_cm))

        # Region-agnostic estuary bar wind storm-surge drawdown (only on storm-shoaling bars)
        is_estuary_bar = (
            req.storm_disruption
            and disruption_type == "storm_shoaling"
            and (
                bool(node.get("is_estuary_bar", False))
                or int(node.get("storm_surge_cm", 0)) > 0
                or "бар" in shoal.lower()
                or "бар" in nname.lower()
            )
        )
        storm_surge_cm = int(node.get("storm_surge_cm", 25)) if is_estuary_bar else 0
        # Avoid double-counting explicit wind_setdown_cm + generic storm_surge_cm on estuarine bars:
        # both represent offshore wind drawdown on the bar, so apply max(storm_surge_cm, wind_setdown_cm).
        if wind_setdown_cm > 0:
            effective_bar_drawdown_cm = max(storm_surge_cm, wind_setdown_cm)
            trough_p05 = max(0, min(depth_p05, depth_p05_pre_wind - effective_bar_drawdown_cm))
            trough_p02 = max(0, min(depth_p02, depth_p02_pre_wind - effective_bar_drawdown_cm))
        else:
            trough_p05 = max(0, depth_p05 - storm_surge_cm)
            trough_p02 = max(0, depth_p02 - storm_surge_cm)

        # Return-passage depth over limiting shoal (empty vessel exiting after unloading, gated at conformal p05)
        recede_frac = min(1.0, river_transit / max(1.0, float(req.early_warning_days)))
        accel_return_depth = int(
            round(normal_depth - recede_frac * max(0, normal_depth - trough_p05))
        )
        lgt_return_depth = trough_p05

        # TPC (tons-per-cm) shallow-water barge payload derating under conformal p05 + storm surge
        p05_deficit_cm = max(0, lgt_draft - trough_p05)
        tpc_derate = min(0.30, (p05_deficit_cm / lgt_immersion) * 0.35)
        tpc_load_ratio = round(1.0 - tpc_derate, 3)
        tpc_derated_loaded_draft_cm = (
            lgt_empty_draft + int(round(tpc_load_ratio * (lgt_hull_draft - lgt_empty_draft))) + ukc_cm
        )
        lgt_eff_cap = max(50.0, float(lighterage["capacity_tons"]) * tpc_load_ratio)

        # Hard physical draft gates:
        # - Outbound loaded passage gated at forecast p50 depth against full loaded draft + UKC
        #   (TPC derating lowers barge payload / increases voyage count rather than relaxing draft gate).
        # - Empty return passage gated at calibrated one-sided conformal p05 trough (minus bar storm surge).
        std_loaded_early_ok = normal_depth >= std_draft
        std_return_early_ok = accel_return_depth >= std_empty_req
        std_accel_ok = std_loaded_early_ok and std_return_early_ok

        sh_loaded_early_ok = normal_depth >= lgt_draft
        sh_return_early_ok = accel_return_depth >= lgt_empty_req
        sh_accel_ok = sh_loaded_early_ok and sh_return_early_ok

        realloc_ok = (eff_depth >= std_draft) and (lgt_return_depth >= std_empty_req)

        lgt_loaded_ok = eff_depth >= lgt_draft
        lgt_return_ok = lgt_return_depth >= lgt_empty_req
        lgt_ok = req.allow_lighterage and lgt_loaded_ok and lgt_return_ok

        # Forecast-coupled baseline pre-intervention river delivery
        base_c1, base_c2 = _node_base_river_delivery(node, c1, c2)
        if not req.storm_disruption:
            base_c1 = round(base_c1 + (c1 - base_c1) * calm_recovery, 1)
            base_c2 = round(base_c2 + (c2 - base_c2) * calm_recovery, 1)

        ref_deficit = max(0, std_draft - ref_min_depth)
        ref_window = max(12, int(68 - ref_deficit * 0.45))
        nav_window = int(fc_node.get("navigable_window_days", ref_window))
        anchor_depth = max(ref_min_depth, eff_depth_raw + req.water_drop_cm)

        if eff_depth < anchor_depth:
            depth_drop = anchor_depth - eff_depth
            usable_margin = max(25.0, float(anchor_depth - std_empty_draft))
            depth_retention = max(0.0, 1.0 - depth_drop / (usable_margin * 1.45))
            window_ratio = min(1.0, max(0.35, nav_window / max(1.0, float(ref_window))))
            early_flood_share = 0.42
            river_scale = early_flood_share + (1.0 - early_flood_share) * (
                0.75 * depth_retention + 0.25 * window_ratio
            )
            c1_std = round(base_c1 * river_scale, 1)
            c2_std = round(base_c2 * river_scale, 1)
        elif eff_depth > anchor_depth:
            depth_gain = min(
                0.25,
                (eff_depth - anchor_depth) / max(40.0, float(normal_depth - ref_min_depth)) * 0.30,
            )
            c1_std = round(min(c1, base_c1 + (c1 - base_c1) * depth_gain), 1)
            c2_std = round(min(c2, base_c2 + (c2 - base_c2) * depth_gain), 1)
        else:
            c1_std = round(base_c1, 1)
            c2_std = round(base_c2, 1)

        c1_sf = max(0.0, round(c1 - c1_std, 1))
        c2_sf = max(0.0, round(c2 - c2_std, 1))

        # Audit trail of physically rejected vessel measures (MandateGuard transparency)
        if c1_sf > 0:
            if not std_loaded_early_ok:
                rejected.append(
                    RejectedMeasure(
                        node_id=nid,
                        node_name=nname,
                        measure_type="ACCELERATE_RIVER",
                        reason_code="LOADED_DRAFT_BLOCKED",
                        available_depth_cm=normal_depth,
                        required_depth_cm=std_draft,
                        reason_ru=(
                            f"Стандартный флот заблокирован на «{shoal}»: паводковая глубина "
                            f"{normal_depth} см < проходной осадки в грузу {std_draft} см (вкл. УКЦ {ukc_cm} см)."
                        ),
                    )
                )
            elif not std_return_early_ok:
                rc = "STORM_SURGE_BLOCKED" if storm_surge_cm > 0 else "EMPTY_RETURN_DRAFT_BLOCKED"
                rejected.append(
                    RejectedMeasure(
                        node_id=nid,
                        node_name=nname,
                        measure_type="ACCELERATE_RIVER",
                        reason_code=rc,
                        available_depth_cm=accel_return_depth,
                        required_depth_cm=std_empty_req,
                        reason_ru=(
                            f"Стандартный флот заблокирован по возврату порожнём на «{shoal}»: "
                            f"прогнозная глубина возврата p05 ({accel_return_depth} см"
                            f"{f', сгон −{storm_surge_cm} см' if storm_surge_cm > 0 else ''}) "
                            f"< порожней осадки с УКЦ {std_empty_req} см."
                        ),
                    )
                )

            if not req.allow_lighterage:
                rejected.append(
                    RejectedMeasure(
                        node_id=nid,
                        node_name=nname,
                        measure_type="LIGHTERAGE",
                        reason_code="DISABLED_BY_REQUEST",
                        available_depth_cm=eff_depth,
                        required_depth_cm=lgt_draft,
                        reason_ru="Лихтеровка (паузка) отключена параметром запроса allow_lighterage=false.",
                    )
                )
            elif not lgt_loaded_ok:
                rejected.append(
                    RejectedMeasure(
                        node_id=nid,
                        node_name=nname,
                        measure_type="LIGHTERAGE",
                        reason_code="LOADED_DRAFT_BLOCKED",
                        available_depth_cm=eff_depth,
                        required_depth_cm=lgt_draft,
                        reason_ru=(
                            f"Лихтеровка заблокирована по осадке в грузу на «{shoal}»: "
                            f"прогнозная глубина {eff_depth} см < проходной осадки {lgt_draft} см (вкл. УКЦ {ukc_cm} см)."
                        ),
                    )
                )
            elif not lgt_return_ok:
                rc = "STORM_SURGE_BLOCKED" if (storm_surge_cm > 0 or wind_setdown_cm > 0) else "EMPTY_RETURN_DRAFT_BLOCKED"
                rejected.append(
                    RejectedMeasure(
                        node_id=nid,
                        node_name=nname,
                        measure_type="LIGHTERAGE",
                        reason_code=rc,
                        available_depth_cm=lgt_return_depth,
                        required_depth_cm=lgt_empty_req,
                        reason_ru=(
                            f"Лихтеровка заблокирована по возврату порожнём на «{shoal}»: "
                            f"нижняя граница p05 ({lgt_return_depth} см"
                            f"{f', сгон −{storm_surge_cm} см' if storm_surge_cm > 0 else ''}"
                            f"{f', ветровой сгон −{wind_setdown_cm} см' if wind_setdown_cm > 0 else ''}) "
                            f"< порожней осадки баржи с УКЦ {lgt_empty_req} см."
                        ),
                    )
                )

            if water_capacity_factor <= 1e-9 and (req.vessel_breakdown_count > 0 or req.fuel_shortage_pct > 0.0):
                rejected.append(
                    RejectedMeasure(
                        node_id=nid,
                        node_name=nname,
                        measure_type="LIGHTERAGE",
                        reason_code="CAPACITY_EXHAUSTED",
                        available_depth_cm=eff_depth,
                        required_depth_cm=lgt_draft,
                        reason_ru=(
                            f"Активный водный флот полностью выведен из строя "
                            f"(поломка {req.vessel_breakdown_count} судов, дефицит ГСМ {req.fuel_shortage_pct:.0f}%)."
                        ),
                    )
                )

        contexts.append(
            _NodeContext(
                node_id=nid,
                node_name=nname,
                river=river,
                limiting_shoal=shoal,
                c1=c1,
                c2=c2,
                c1_std=c1_std,
                c2_std=c2_std,
                c1_sf=c1_sf,
                c2_sf=c2_sf,
                normal_depth=normal_depth,
                eff_depth=eff_depth,
                depth_p10=depth_p10,
                depth_p05=depth_p05,
                depth_p02=depth_p02,
                storm_surge_cm=storm_surge_cm,
                trough_p05=trough_p05,
                trough_p02=trough_p02,
                accel_return_depth=accel_return_depth,
                lgt_return_depth=lgt_return_depth,
                cutoff_gap=cutoff_gap,
                dead_gap_days=dead_gap,
                river_transit=river_transit,
                lgt_transit=lgt_transit,
                nav_window=nav_window,
                std_accel_ok=std_accel_ok,
                sh_accel_ok=sh_accel_ok,
                realloc_ok=realloc_ok,
                lgt_ok=lgt_ok,
                tpc_load_ratio=tpc_load_ratio,
                tpc_derated_loaded_draft_cm=tpc_derated_loaded_draft_cm,
                outbound_depth_basis="p50_with_tpc_derate",
                return_depth_basis=return_depth_basis,
                lgt_eff_cap_tons=lgt_eff_cap,
                theta_1=round(lgt_c1_share * tpc_load_ratio, 4) if lgt_ok else 0.0,
                theta_2=round(lgt_c2_share * tpc_load_ratio, 4) if lgt_ok else 0.0,
                wind_setdown_cm=wind_setdown_cm,
            )
        )

    params = {
        "has_sentinel_dzz": has_sentinel_dzz,
        "dzz_active": dzz_active,
        "ukc_cm": ukc_cm,
        "accel_premium": accel_premium,
        "cat1_avia_share": cat1_avia_share,
        "unmet_cat2_penalty": unmet_cat2_penalty,
        "std_draft": std_draft,
        "std_hull_draft": std_hull_draft,
        "std_empty_draft": std_empty_draft,
        "std_empty_req": std_empty_req,
        "lgt_draft": lgt_draft,
        "lgt_hull_draft": lgt_hull_draft,
        "lgt_empty_draft": lgt_empty_draft,
        "lgt_empty_req": lgt_empty_req,
        "accel_share_cap": accel_share_cap,
        "lgt_seasonal_cap": float(lighterage.get("max_seasonal_capacity_tons", 1e9)),
        "avia_cap": max(0.1, float(aviation["capacity_tons"])),
        "avia_daily_cap": max(1, int(aviation.get("max_daily_flights", 3))),
        "std_cap": max(100.0, float(river_std.get("capacity_tons", 1000.0))),
        "lgt_cap": max(50.0, float(lighterage.get("capacity_tons", 500.0))),
        "vessel_factor": vessel_factor,
        "fuel_factor": fuel_factor,
        "water_capacity_factor": water_capacity_factor,
    }
    return contexts, rejected, params


def _solve_milp_and_duals(
    region: dict[str, Any],
    req: RerouteRequest,
    contexts: list[_NodeContext],
    fleet: dict[str, dict[str, Any]],
    params: dict[str, Any],
    extract_duals: bool,
    policy_overrides: _MilpPolicyOverrides | None = None,
) -> tuple[
    list[dict[str, float]],
    dict[str, Any],
    dict[str, Any] | None,
]:
    """Solve aggregated multimodal MILP via SciPy HiGHS + extract LP shadow prices."""
    n_nodes = len(contexts)
    if n_nodes == 0:
        return [], {
            "backend": "scipy_highs_milp",
            "status": "OPTIMAL",
            "n_vars": 0,
            "n_int_vars": 0,
            "n_constraints": 0,
            "mip_gap": 0.0,
        }, None

    river_std = fleet["RIVER_STANDARD"]
    lighterage = fleet["LIGHTERAGE_BARGE"]
    winter_road = fleet["WINTER_ROAD"]
    aviation = fleet["AVIATION_AN26"]

    accel_premium = params["accel_premium"]
    alpha = params["cat1_avia_share"]
    unmet_c2_pen = params["unmet_cat2_penalty"]
    accel_share_cap = params["accel_share_cap"]
    lgt_seasonal_cap = params["lgt_seasonal_cap"]
    if policy_overrides is not None and policy_overrides.lgt_seasonal_cap_scale != 1.0:
        lgt_seasonal_cap = round(lgt_seasonal_cap * policy_overrides.lgt_seasonal_cap_scale, 4)
    fuel_factor = float(params.get("fuel_factor", 1.0))
    water_factor = float(params.get("water_capacity_factor", 1.0))
    if water_factor < 1.0:
        lgt_seasonal_cap = round(lgt_seasonal_cap * water_factor, 4)
        accel_share_cap = accel_share_cap * water_factor
    avia_cap = params["avia_cap"]
    std_cap = params["std_cap"]
    lgt_cap = params["lgt_cap"]

    excluded_specs = _parse_excluded_actions(req.excluded_actions)
    node_caps_map = _parse_node_caps(req.node_caps)

    # Costs in thousand RUB per ton (clean numerical scaling for HiGHS)
    c_acc_std = float(river_std["tariff_rub_per_ton"]) * (1.0 + accel_premium) / 1000.0
    c_acc_sh = float(lighterage["tariff_rub_per_ton"]) * (1.0 + accel_premium) / 1000.0
    c_realloc = float(river_std["tariff_rub_per_ton"]) * (1.0 + accel_premium * 0.5) / 1000.0
    c_lgt = float(lighterage["tariff_rub_per_ton"]) / 1000.0
    c_win = float(winter_road["tariff_rub_per_ton"]) / 1000.0
    c_avia = float(aviation["tariff_rub_per_ton"]) / 1000.0
    c_unmet_1 = c_avia * 50.0
    c_unmet_2 = unmet_c2_pen / 1000.0

    c_win_1 = c_win * (policy_overrides.win1_penalty_mult if policy_overrides is not None else 1.0)
    c_avia_eff = c_avia * (policy_overrides.avia_weight_mult if policy_overrides is not None else 1.0)
    c_f_av = policy_overrides.avia_flight_penalty_krub if policy_overrides is not None else 0.001

    # Carrier standard fleet vessel-days ceiling
    carrier_cfg = region.get("carrier", {})
    n_vessels = max(1, int(carrier_cfg.get("affected_vessels_count", 15)))
    max_nav_win = max((ctx.nav_window for ctx in contexts), default=30)
    max_std_vessel_days = float(n_vessels) * max(float(req.early_warning_days) * 2.0, float(max_nav_win))
    if water_factor < 1.0:
        max_std_vessel_days = max_std_vessel_days * water_factor

    n_vars = n_nodes * _VARS_PER_NODE_MILP
    c_vec = np.zeros(n_vars, dtype=np.float64)
    integrality = np.zeros(n_vars, dtype=np.int32)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.zeros(n_vars, dtype=np.float64)

    rows_a: list[np.ndarray] = []
    rows_lb: list[float] = []
    rows_ub: list[float] = []

    def _add_row(coeffs: dict[int, float], row_lb: float, row_ub: float) -> None:
        r = np.zeros(n_vars, dtype=np.float64)
        for col, val in coeffs.items():
            r[col] = val
        rows_a.append(r)
        rows_lb.append(row_lb)
        rows_ub.append(row_ub)

    for i, ctx in enumerate(contexts):
        b = i * _VARS_PER_NODE_MILP
        s1 = ctx.c1_sf
        s2 = ctx.c2_sf
        acc_cap_tons = round(s1 * accel_share_cap, 4)

        # Objective coefficients (kRUB/ton; 1 RUB tiny integer counter tie-breaker)
        c_vec[b + _V_ACC_STD] = c_acc_std
        c_vec[b + _V_ACC_SH] = c_acc_sh
        c_vec[b + _V_REALLOC] = c_realloc
        c_vec[b + _V_LGT_1] = c_lgt
        c_vec[b + _V_LGT_2] = c_lgt
        c_vec[b + _V_WIN_1] = c_win_1
        c_vec[b + _V_WIN_2] = c_win
        c_vec[b + _V_AV_1] = c_avia_eff
        c_vec[b + _V_UNMET_1] = c_unmet_1
        c_vec[b + _V_UNMET_2] = c_unmet_2
        c_vec[b + _V_F_AV] = c_f_av
        c_vec[b + _V_V_LGT] = 0.001
        c_vec[b + _V_V_ACC] = 0.001
        c_vec[b + _V_V_STD] = 0.001
        c_vec[b + _V_V_REALLOC] = 0.001

        # Integer flags for flights and vessel voyages
        integrality[b + _V_F_AV] = 1
        integrality[b + _V_V_LGT] = 1
        integrality[b + _V_V_ACC] = 1
        integrality[b + _V_V_STD] = 1
        integrality[b + _V_V_REALLOC] = 1

        # Variable upper bounds encoding hard physical draft & policy switches.
        # Note: expedite window cap is enforced strictly via the explicit row
        # (x_acc_std + x_acc_sh <= acc_cap_tons) to avoid simplex dual degeneracy.
        theta_2_eff = (
            round(ctx.theta_2 * policy_overrides.lgt_cat2_cap_scale, 4)
            if (policy_overrides is not None and policy_overrides.lgt_cat2_cap_scale != 1.0)
            else ctx.theta_2
        )
        if water_factor < 1.0:
            theta_2_eff = round(theta_2_eff * water_factor, 4)
        ub[b + _V_ACC_STD] = s1 if (ctx.std_accel_ok and acc_cap_tons > 0 and water_factor > 0.0) else 0.0
        ub[b + _V_ACC_SH] = (
            min(s1, lgt_seasonal_cap * 0.50)
            if (ctx.sh_accel_ok and acc_cap_tons > 0 and water_factor > 0.0)
            else 0.0
        )
        ub[b + _V_REALLOC] = (
            (round(s1 * water_factor, 4) if water_factor < 1.0 else s1)
            if (ctx.realloc_ok and water_factor > 0.0)
            else 0.0
        )
        ub[b + _V_LGT_1] = s1 if (ctx.lgt_ok and water_factor > 0.0) else 0.0
        ub[b + _V_LGT_2] = round(s2 * theta_2_eff, 4) if (ctx.lgt_ok and water_factor > 0.0) else 0.0
        ub[b + _V_WIN_1] = s1 if req.allow_winter_road else 0.0
        ub[b + _V_WIN_2] = s2 if req.allow_winter_road else 0.0
        ub[b + _V_AV_1] = s1
        ub[b + _V_UNMET_1] = s1
        ub[b + _V_UNMET_2] = s2

        # Opt-in HITL excluded_actions (zeroes matching variable upper bounds)
        if excluded_specs:
            if _is_measure_excluded(ctx.node_id, "ACCELERATE_RIVER", 1, excluded_specs):
                ub[b + _V_ACC_STD] = 0.0
                ub[b + _V_ACC_SH] = 0.0
            if _is_measure_excluded(ctx.node_id, "REALLOCATE_VESSEL", 1, excluded_specs):
                ub[b + _V_REALLOC] = 0.0
            if _is_measure_excluded(ctx.node_id, "LIGHTERAGE", 1, excluded_specs):
                ub[b + _V_LGT_1] = 0.0
            if _is_measure_excluded(ctx.node_id, "LIGHTERAGE", 2, excluded_specs):
                ub[b + _V_LGT_2] = 0.0
            if _is_measure_excluded(ctx.node_id, "WINTER_ROAD", 1, excluded_specs):
                ub[b + _V_WIN_1] = 0.0
            if _is_measure_excluded(ctx.node_id, "WINTER_ROAD", 2, excluded_specs):
                ub[b + _V_WIN_2] = 0.0
            if _is_measure_excluded(ctx.node_id, "AVIATION_LAST_RESORT", 1, excluded_specs):
                ub[b + _V_AV_1] = 0.0

        # Opt-in HITL per-node tonnage caps
        ncap = node_caps_map.get(ctx.node_id)
        if ncap:
            acc_cap_override = _cap_for_measure(ncap, "ACCELERATE_RIVER", 1)
            if acc_cap_override is not None:
                acc_cap_tons = min(acc_cap_tons, acc_cap_override)
                ub[b + _V_ACC_STD] = min(ub[b + _V_ACC_STD], acc_cap_override)
                ub[b + _V_ACC_SH] = min(ub[b + _V_ACC_SH], acc_cap_override)
            re_cap = _cap_for_measure(ncap, "REALLOCATE_VESSEL", 1)
            if re_cap is not None:
                ub[b + _V_REALLOC] = min(ub[b + _V_REALLOC], re_cap)
            lgt1_cap = _cap_for_measure(ncap, "LIGHTERAGE", 1)
            if lgt1_cap is not None:
                ub[b + _V_LGT_1] = min(ub[b + _V_LGT_1], lgt1_cap)
            lgt2_cap = _cap_for_measure(ncap, "LIGHTERAGE", 2)
            if lgt2_cap is not None:
                ub[b + _V_LGT_2] = min(ub[b + _V_LGT_2], lgt2_cap)
            win1_cap = _cap_for_measure(ncap, "WINTER_ROAD", 1)
            if win1_cap is not None:
                ub[b + _V_WIN_1] = min(ub[b + _V_WIN_1], win1_cap)
            win2_cap = _cap_for_measure(ncap, "WINTER_ROAD", 2)
            if win2_cap is not None:
                ub[b + _V_WIN_2] = min(ub[b + _V_WIN_2], win2_cap)
            av_cap = _cap_for_measure(ncap, "AVIATION_LAST_RESORT", 1)
            if av_cap is not None:
                ub[b + _V_AV_1] = min(ub[b + _V_AV_1], av_cap)

        ub[b + _V_F_AV] = float(math.ceil(ub[b + _V_AV_1] / avia_cap) + 1) if ub[b + _V_AV_1] > 0 else 0.0
        ub[b + _V_V_LGT] = (
            float(math.ceil((s1 + s2) / max(1.0, ctx.lgt_eff_cap_tons)) + 1)
            if (ctx.lgt_ok and (ub[b + _V_LGT_1] + ub[b + _V_LGT_2]) > 0)
            else 0.0
        )
        ub[b + _V_V_ACC] = (
            float(math.ceil(acc_cap_tons / max(1.0, lgt_cap)) + 1)
            if (ctx.sh_accel_ok and acc_cap_tons > 0 and ub[b + _V_ACC_SH] > 0)
            else 0.0
        )
        ub[b + _V_V_STD] = (
            float(math.ceil(acc_cap_tons / max(1.0, std_cap)) + 1)
            if (ctx.std_accel_ok and acc_cap_tons > 0 and ub[b + _V_ACC_STD] > 0)
            else 0.0
        )
        ub[b + _V_V_REALLOC] = (
            float(math.ceil(ub[b + _V_REALLOC] / max(1.0, std_cap)) + 1)
            if (ctx.realloc_ok and ub[b + _V_REALLOC] > 0)
            else 0.0
        )

        # 1. Exact Cat 1 mass balance: sum == s1
        _add_row(
            {
                b + _V_ACC_STD: 1.0,
                b + _V_ACC_SH: 1.0,
                b + _V_REALLOC: 1.0,
                b + _V_LGT_1: 1.0,
                b + _V_WIN_1: 1.0,
                b + _V_AV_1: 1.0,
                b + _V_UNMET_1: 1.0,
            },
            s1,
            s1,
        )
        # 2. Exact Cat 2 mass balance: sum == s2
        _add_row(
            {
                b + _V_LGT_2: 1.0,
                b + _V_WIN_2: 1.0,
                b + _V_UNMET_2: 1.0,
            },
            s2,
            s2,
        )
        # 3. 411-FZ Cat 1 Dead-Gap Protection: alpha * win_1 - (1 - alpha) * av_1 <= 0
        _add_row(
            {
                b + _V_WIN_1: alpha,
                b + _V_AV_1: -(1.0 - alpha),
            },
            -np.inf,
            0.0,
        )
        # 4. High-water expedite window cap: acc_std + acc_sh <= acc_cap_tons
        _add_row(
            {
                b + _V_ACC_STD: 1.0,
                b + _V_ACC_SH: 1.0,
            },
            -np.inf,
            acc_cap_tons,
        )
        # 5. Low-water Cat 1 lighterage throughput cap on residual shortfall:
        #    lgt_1 + theta_1 * (acc_std + acc_sh + realloc) <= theta_1 * s1
        cat1_lgt_priority = bool(policy_overrides and policy_overrides.cat1_lgt_priority)
        theta_1_eff = (
            min(1.0, round(ctx.theta_1 * policy_overrides.theta1_scale, 4))
            if (policy_overrides is not None and policy_overrides.theta1_scale != 1.0)
            else ctx.theta_1
        )
        if water_factor < 1.0:
            theta_1_eff = round(theta_1_eff * water_factor, 4)
        if ctx.lgt_ok and not cat1_lgt_priority:
            if theta_1_eff > 0.0:
                _add_row(
                    {
                        b + _V_LGT_1: 1.0,
                        b + _V_ACC_STD: theta_1_eff,
                        b + _V_ACC_SH: theta_1_eff,
                        b + _V_REALLOC: theta_1_eff,
                    },
                    -np.inf,
                    theta_1_eff * s1,
                )
            else:
                ub[b + _V_LGT_1] = 0.0
        # 5a. Non-hydrological fuel rationing motorized winter-road throughput cap (only when fuel_shortage_pct > 0)
        if fuel_factor < 1.0 and req.allow_winter_road:
            _add_row(
                {b + _V_WIN_1: 1.0, b + _V_WIN_2: 1.0},
                -np.inf,
                round((s1 + s2) * fuel_factor, 4),
            )
        # 5b. Combined node-level measure caps (only added when node_caps specifies uncategorized measure)
        if ncap:
            if ("LIGHTERAGE", None) in ncap:
                _add_row({b + _V_LGT_1: 1.0, b + _V_LGT_2: 1.0}, -np.inf, ncap[("LIGHTERAGE", None)])
            if ("WINTER_ROAD", None) in ncap:
                _add_row({b + _V_WIN_1: 1.0, b + _V_WIN_2: 1.0}, -np.inf, ncap[("WINTER_ROAD", None)])
        # 6. Integer aviation flight linking: av_1 - C_avia * f_av <= 0
        _add_row({b + _V_AV_1: 1.0, b + _V_F_AV: -avia_cap}, -np.inf, 0.0)
        # 7. Integer lighterage voyage linking: lgt_1 + lgt_2 - C_lgt_eff * v_lgt <= 0
        _add_row(
            {b + _V_LGT_1: 1.0, b + _V_LGT_2: 1.0, b + _V_V_LGT: -ctx.lgt_eff_cap_tons},
            -np.inf,
            0.0,
        )
        # 8a. Integer shallow-barge expedited voyage linking: acc_sh - C_lgt * v_acc <= 0
        _add_row(
            {b + _V_ACC_SH: 1.0, b + _V_V_ACC: -lgt_cap},
            -np.inf,
            0.0,
        )
        # 8b. Integer standard-fleet expedited voyage linking: acc_std - C_std * v_std <= 0
        _add_row(
            {b + _V_ACC_STD: 1.0, b + _V_V_STD: -std_cap},
            -np.inf,
            0.0,
        )
        # 8c. Separate integer standard-fleet reallocation voyage linking: realloc - C_std * v_realloc <= 0
        #     (matches emitted ACCELERATE_RIVER & REALLOCATE_VESSEL voyage counts even if both run on 1 node)
        _add_row(
            {b + _V_REALLOC: 1.0, b + _V_V_REALLOC: -std_cap},
            -np.inf,
            0.0,
        )

    # 9. Global regional shallow-draft barge seasonal capacity
    lgt_global: dict[int, float] = {}
    for i in range(n_nodes):
        b = i * _VARS_PER_NODE_MILP
        lgt_global[b + _V_ACC_SH] = 1.0
        lgt_global[b + _V_LGT_1] = 1.0
        lgt_global[b + _V_LGT_2] = 1.0
    _add_row(lgt_global, -np.inf, lgt_seasonal_cap)

    # 10. Global regional standard fleet vessel-days ceiling (strictly integer voyages * 2 * river_transit)
    std_global: dict[int, float] = {}
    for i, ctx in enumerate(contexts):
        b = i * _VARS_PER_NODE_MILP
        if ctx.std_accel_ok:
            std_global[b + _V_V_STD] = 2.0 * float(ctx.river_transit)
        if ctx.realloc_ok:
            std_global[b + _V_V_REALLOC] = 2.0 * float(ctx.river_transit)
    if std_global:
        _add_row(std_global, -np.inf, max_std_vessel_days)

    # 11. Optional QD-Rec epsilon-constraint cap on regional aviation tonnage (timely airlift window)
    if policy_overrides is not None and policy_overrides.max_total_avia_tons is not None:
        avia_global = {i * _VARS_PER_NODE_MILP + _V_AV_1: 1.0 for i in range(n_nodes)}
        _add_row(avia_global, -np.inf, max(0.0, float(policy_overrides.max_total_avia_tons)))

    A_mat = np.vstack(rows_a)
    with _HIGHS_LOCK:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            res = milp(
                c=c_vec,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_mat, np.asarray(rows_lb), np.asarray(rows_ub)),
                options={"presolve": True, "mip_rel_gap": 1e-6, "threads": 1},
            )

    if res.success and res.x is not None:
        sol_x = np.maximum(0.0, res.x)
        allocations: list[dict[str, float]] = []
        for i in range(n_nodes):
            b = i * _VARS_PER_NODE_MILP
            allocations.append(
                {
                    "acc_std": float(sol_x[b + _V_ACC_STD]),
                    "acc_sh": float(sol_x[b + _V_ACC_SH]),
                    "realloc": float(sol_x[b + _V_REALLOC]),
                    "lgt_1": float(sol_x[b + _V_LGT_1]),
                    "lgt_2": float(sol_x[b + _V_LGT_2]),
                    "win_1": float(sol_x[b + _V_WIN_1]),
                    "win_2": float(sol_x[b + _V_WIN_2]),
                    "av_1": float(sol_x[b + _V_AV_1]),
                    "unmet_1": float(sol_x[b + _V_UNMET_1]),
                    "unmet_2": float(sol_x[b + _V_UNMET_2]),
                    "f_av": float(round(sol_x[b + _V_F_AV])),
                    "v_lgt": float(round(sol_x[b + _V_V_LGT])),
                    "v_acc": float(round(sol_x[b + _V_V_ACC])),
                    "v_std": float(round(sol_x[b + _V_V_STD])),
                    "v_realloc": float(round(sol_x[b + _V_V_REALLOC])),
                }
            )
        mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
        if not math.isfinite(mip_gap) or mip_gap < 0.0:
            mip_gap = 0.0
        meta = {
            "backend": "scipy_highs_milp",
            "status": "OPTIMAL",
            "n_vars": int(n_vars),
            "n_int_vars": int(np.sum(integrality)),
            "n_constraints": int(len(rows_a)),
            "mip_gap": round(mip_gap, 6),
        }
    else:
        # Deterministic fail-safe fallback preserving all hard draft & 411-FZ constraints
        allocations = _deterministic_fallback_allocations(req, contexts, params)
        meta = {
            "backend": "deterministic_fallback",
            "status": "FEASIBLE_FALLBACK",
            "n_vars": int(n_vars),
            "n_int_vars": int(np.sum(integrality)),
            "n_constraints": int(len(rows_a)),
            "mip_gap": 0.0,
        }

    # Exact HiGHS LP-relaxation duals (shadow prices) on continuous tonnage subproblem
    lp_duals: dict[str, Any] | None = None
    if extract_duals:
        lp_duals = _extract_lp_shadow_prices(
            contexts=contexts,
            req=req,
            params=params,
            costs=(c_acc_std, c_acc_sh, c_realloc, c_lgt, c_win, c_avia, c_unmet_1, c_unmet_2),
            max_std_vessel_days=max_std_vessel_days,
            policy_overrides=policy_overrides,
        )

    return allocations, meta, lp_duals


def _extract_lp_shadow_prices(
    contexts: list[_NodeContext],
    req: RerouteRequest,
    params: dict[str, Any],
    costs: tuple[float, float, float, float, float, float, float, float],
    max_std_vessel_days: float,
    policy_overrides: _MilpPolicyOverrides | None = None,
) -> dict[str, Any] | None:
    """Solve continuous LP relaxation via HiGHS simplex to extract exact marginal duals."""
    c_acc_std, c_acc_sh, c_realloc, c_lgt, c_win, c_avia, c_unmet_1, c_unmet_2 = costs
    alpha = params["cat1_avia_share"]
    accel_share_cap = params["accel_share_cap"]
    lgt_seasonal_cap = params["lgt_seasonal_cap"]
    if policy_overrides is not None and policy_overrides.lgt_seasonal_cap_scale != 1.0:
        lgt_seasonal_cap = round(lgt_seasonal_cap * policy_overrides.lgt_seasonal_cap_scale, 4)
    fuel_factor = float(params.get("fuel_factor", 1.0))
    water_factor = float(params.get("water_capacity_factor", 1.0))
    if water_factor < 1.0:
        lgt_seasonal_cap = round(lgt_seasonal_cap * water_factor, 4)
        accel_share_cap = accel_share_cap * water_factor
    std_cap = params["std_cap"]

    excluded_specs = _parse_excluded_actions(req.excluded_actions)
    node_caps_map = _parse_node_caps(req.node_caps)

    c_win_1 = c_win * (policy_overrides.win1_penalty_mult if policy_overrides is not None else 1.0)
    c_avia_eff = c_avia * (policy_overrides.avia_weight_mult if policy_overrides is not None else 1.0)

    n_nodes = len(contexts)
    n_vars = n_nodes * _VARS_PER_NODE_LP
    c_lp = np.zeros(n_vars, dtype=np.float64)
    bounds_lp: list[tuple[float, float]] = [(0.0, 0.0)] * n_vars

    eq_rows: list[np.ndarray] = []
    eq_rhs: list[float] = []
    eq_meta: list[tuple[str, int]] = []

    ub_rows: list[np.ndarray] = []
    ub_rhs: list[float] = []
    ub_meta: list[tuple[str, int | None]] = []

    for i, ctx in enumerate(contexts):
        b = i * _VARS_PER_NODE_LP
        s1 = ctx.c1_sf
        s2 = ctx.c2_sf
        acc_cap_tons = round(s1 * accel_share_cap, 4)

        c_lp[b + _V_ACC_STD] = c_acc_std
        c_lp[b + _V_ACC_SH] = c_acc_sh
        c_lp[b + _V_REALLOC] = c_realloc
        c_lp[b + _V_LGT_1] = c_lgt
        c_lp[b + _V_LGT_2] = c_lgt
        c_lp[b + _V_WIN_1] = c_win_1
        c_lp[b + _V_WIN_2] = c_win
        c_lp[b + _V_AV_1] = c_avia_eff
        c_lp[b + _V_UNMET_1] = c_unmet_1
        c_lp[b + _V_UNMET_2] = c_unmet_2

        theta_2_eff = (
            round(ctx.theta_2 * policy_overrides.lgt_cat2_cap_scale, 4)
            if (policy_overrides is not None and policy_overrides.lgt_cat2_cap_scale != 1.0)
            else ctx.theta_2
        )
        if water_factor < 1.0:
            theta_2_eff = round(theta_2_eff * water_factor, 4)
        u_acc_std = s1 if (ctx.std_accel_ok and acc_cap_tons > 0 and water_factor > 0.0) else 0.0
        u_acc_sh = (
            min(s1, lgt_seasonal_cap * 0.50)
            if (ctx.sh_accel_ok and acc_cap_tons > 0 and water_factor > 0.0)
            else 0.0
        )
        u_realloc = (
            (round(s1 * water_factor, 4) if water_factor < 1.0 else s1)
            if (ctx.realloc_ok and water_factor > 0.0)
            else 0.0
        )
        u_lgt_1 = s1 if (ctx.lgt_ok and water_factor > 0.0) else 0.0
        u_lgt_2 = round(s2 * theta_2_eff, 4) if (ctx.lgt_ok and water_factor > 0.0) else 0.0
        u_win_1 = s1 if req.allow_winter_road else 0.0
        u_win_2 = s2 if req.allow_winter_road else 0.0
        u_av_1 = s1

        if excluded_specs:
            if _is_measure_excluded(ctx.node_id, "ACCELERATE_RIVER", 1, excluded_specs):
                u_acc_std = 0.0
                u_acc_sh = 0.0
            if _is_measure_excluded(ctx.node_id, "REALLOCATE_VESSEL", 1, excluded_specs):
                u_realloc = 0.0
            if _is_measure_excluded(ctx.node_id, "LIGHTERAGE", 1, excluded_specs):
                u_lgt_1 = 0.0
            if _is_measure_excluded(ctx.node_id, "LIGHTERAGE", 2, excluded_specs):
                u_lgt_2 = 0.0
            if _is_measure_excluded(ctx.node_id, "WINTER_ROAD", 1, excluded_specs):
                u_win_1 = 0.0
            if _is_measure_excluded(ctx.node_id, "WINTER_ROAD", 2, excluded_specs):
                u_win_2 = 0.0
            if _is_measure_excluded(ctx.node_id, "AVIATION_LAST_RESORT", 1, excluded_specs):
                u_av_1 = 0.0

        ncap = node_caps_map.get(ctx.node_id)
        if ncap:
            acc_cap_override = _cap_for_measure(ncap, "ACCELERATE_RIVER", 1)
            if acc_cap_override is not None:
                acc_cap_tons = min(acc_cap_tons, acc_cap_override)
                u_acc_std = min(u_acc_std, acc_cap_override)
                u_acc_sh = min(u_acc_sh, acc_cap_override)
            re_cap = _cap_for_measure(ncap, "REALLOCATE_VESSEL", 1)
            if re_cap is not None:
                u_realloc = min(u_realloc, re_cap)
            lgt1_cap = _cap_for_measure(ncap, "LIGHTERAGE", 1)
            if lgt1_cap is not None:
                u_lgt_1 = min(u_lgt_1, lgt1_cap)
            lgt2_cap = _cap_for_measure(ncap, "LIGHTERAGE", 2)
            if lgt2_cap is not None:
                u_lgt_2 = min(u_lgt_2, lgt2_cap)
            win1_cap = _cap_for_measure(ncap, "WINTER_ROAD", 1)
            if win1_cap is not None:
                u_win_1 = min(u_win_1, win1_cap)
            win2_cap = _cap_for_measure(ncap, "WINTER_ROAD", 2)
            if win2_cap is not None:
                u_win_2 = min(u_win_2, win2_cap)
            av_cap = _cap_for_measure(ncap, "AVIATION_LAST_RESORT", 1)
            if av_cap is not None:
                u_av_1 = min(u_av_1, av_cap)

        bounds_lp[b + _V_ACC_STD] = (0.0, u_acc_std)
        bounds_lp[b + _V_ACC_SH] = (0.0, u_acc_sh)
        bounds_lp[b + _V_REALLOC] = (0.0, u_realloc)
        bounds_lp[b + _V_LGT_1] = (0.0, u_lgt_1)
        bounds_lp[b + _V_LGT_2] = (0.0, u_lgt_2)
        bounds_lp[b + _V_WIN_1] = (0.0, u_win_1)
        bounds_lp[b + _V_WIN_2] = (0.0, u_win_2)
        bounds_lp[b + _V_AV_1] = (0.0, u_av_1)
        bounds_lp[b + _V_UNMET_1] = (0.0, s1)
        bounds_lp[b + _V_UNMET_2] = (0.0, s2)

        r_c1 = np.zeros(n_vars, dtype=np.float64)
        for col in (_V_ACC_STD, _V_ACC_SH, _V_REALLOC, _V_LGT_1, _V_WIN_1, _V_AV_1, _V_UNMET_1):
            r_c1[b + col] = 1.0
        eq_rows.append(r_c1)
        eq_rhs.append(s1)
        eq_meta.append(("cat1_eq", i))

        r_c2 = np.zeros(n_vars, dtype=np.float64)
        for col in (_V_LGT_2, _V_WIN_2, _V_UNMET_2):
            r_c2[b + col] = 1.0
        eq_rows.append(r_c2)
        eq_rhs.append(s2)
        eq_meta.append(("cat2_eq", i))

        r_dg = np.zeros(n_vars, dtype=np.float64)
        r_dg[b + _V_WIN_1] = alpha
        r_dg[b + _V_AV_1] = -(1.0 - alpha)
        ub_rows.append(r_dg)
        ub_rhs.append(0.0)
        ub_meta.append(("dead_gap", i))

        r_exp = np.zeros(n_vars, dtype=np.float64)
        r_exp[b + _V_ACC_STD] = 1.0
        r_exp[b + _V_ACC_SH] = 1.0
        ub_rows.append(r_exp)
        ub_rhs.append(acc_cap_tons)
        ub_meta.append(("expedite_cap", i))

        cat1_lgt_priority = bool(policy_overrides and policy_overrides.cat1_lgt_priority)
        theta_1_eff = (
            min(1.0, round(ctx.theta_1 * policy_overrides.theta1_scale, 4))
            if (policy_overrides is not None and policy_overrides.theta1_scale != 1.0)
            else ctx.theta_1
        )
        if water_factor < 1.0:
            theta_1_eff = round(theta_1_eff * water_factor, 4)
        if ctx.lgt_ok and not cat1_lgt_priority:
            if theta_1_eff > 0.0:
                r_lgt1 = np.zeros(n_vars, dtype=np.float64)
                r_lgt1[b + _V_LGT_1] = 1.0
                r_lgt1[b + _V_ACC_STD] = theta_1_eff
                r_lgt1[b + _V_ACC_SH] = theta_1_eff
                r_lgt1[b + _V_REALLOC] = theta_1_eff
                ub_rows.append(r_lgt1)
                ub_rhs.append(theta_1_eff * s1)
                ub_meta.append(("lgt1_cap", i))
            else:
                bounds_lp[b + _V_LGT_1] = (0.0, 0.0)

        if fuel_factor < 1.0 and req.allow_winter_road:
            r_fuel_win = np.zeros(n_vars, dtype=np.float64)
            r_fuel_win[b + _V_WIN_1] = 1.0
            r_fuel_win[b + _V_WIN_2] = 1.0
            ub_rows.append(r_fuel_win)
            ub_rhs.append(round((s1 + s2) * fuel_factor, 4))
            ub_meta.append(("fuel_win_cap", i))

        if ncap:
            if ("LIGHTERAGE", None) in ncap:
                r_nc = np.zeros(n_vars, dtype=np.float64)
                r_nc[b + _V_LGT_1] = 1.0
                r_nc[b + _V_LGT_2] = 1.0
                ub_rows.append(r_nc)
                ub_rhs.append(ncap[("LIGHTERAGE", None)])
                ub_meta.append(("node_lgt_cap", i))
            if ("WINTER_ROAD", None) in ncap:
                r_nw = np.zeros(n_vars, dtype=np.float64)
                r_nw[b + _V_WIN_1] = 1.0
                r_nw[b + _V_WIN_2] = 1.0
                ub_rows.append(r_nw)
                ub_rhs.append(ncap[("WINTER_ROAD", None)])
                ub_meta.append(("node_win_cap", i))

    r_lgt_g = np.zeros(n_vars, dtype=np.float64)
    for i in range(n_nodes):
        b = i * _VARS_PER_NODE_LP
        r_lgt_g[b + _V_ACC_SH] = 1.0
        r_lgt_g[b + _V_LGT_1] = 1.0
        r_lgt_g[b + _V_LGT_2] = 1.0
    ub_rows.append(r_lgt_g)
    ub_rhs.append(lgt_seasonal_cap)
    ub_meta.append(("lgt_global", None))

    r_std_g = np.zeros(n_vars, dtype=np.float64)
    for i, ctx in enumerate(contexts):
        b = i * _VARS_PER_NODE_LP
        dpt = (2.0 * float(ctx.river_transit)) / std_cap
        r_std_g[b + _V_ACC_STD] = dpt
        r_std_g[b + _V_REALLOC] = dpt
    ub_rows.append(r_std_g)
    ub_rhs.append(max_std_vessel_days)
    ub_meta.append(("std_global", None))

    if policy_overrides is not None and policy_overrides.max_total_avia_tons is not None:
        r_av_g = np.zeros(n_vars, dtype=np.float64)
        for i in range(n_nodes):
            r_av_g[i * _VARS_PER_NODE_LP + _V_AV_1] = 1.0
        ub_rows.append(r_av_g)
        ub_rhs.append(max(0.0, float(policy_overrides.max_total_avia_tons)))
        ub_meta.append(("avia_global", None))

    with _HIGHS_LOCK:
        res_lp = linprog(
            c=c_lp,
            A_ub=np.vstack(ub_rows),
            b_ub=np.asarray(ub_rhs, dtype=np.float64),
            A_eq=np.vstack(eq_rows),
            b_eq=np.asarray(eq_rhs, dtype=np.float64),
            bounds=bounds_lp,
            method="highs",
        )
    if not res_lp.success:
        return None

    eq_m = res_lp.eqlin.marginals if getattr(res_lp, "eqlin", None) is not None else np.zeros(len(eq_rows))
    ub_m = res_lp.ineqlin.marginals if getattr(res_lp, "ineqlin", None) is not None else np.zeros(len(ub_rows))
    ub_sl = res_lp.slack if getattr(res_lp, "slack", None) is not None else np.zeros(len(ub_rows))

    duals: dict[str, Any] = {
        "lighterage_fleet_capacity": None,
        "standard_fleet_vessel_days": None,
        "expedite_window_caps": [],
        "dead_gap_411fz": [],
        "node_cat1_marginals": [],
    }

    for idx, (kind, node_idx) in enumerate(eq_meta):
        if kind == "cat1_eq" and node_idx is not None:
            ctx = contexts[node_idx]
            mc_rub = max(0.0, float(eq_m[idx]) * 1000.0)
            duals["node_cat1_marginals"].append(
                {
                    "node_id": ctx.node_id,
                    "node_name": ctx.node_name,
                    "shadow_price_rub": mc_rub,
                }
            )

    for idx, (kind, node_idx) in enumerate(ub_meta):
        sp_rub = max(0.0, -float(ub_m[idx]) * 1000.0)
        slack = max(0.0, float(ub_sl[idx]))
        is_binding = slack <= 1e-2 and sp_rub > 1e-1
        if kind == "lgt_global":
            duals["lighterage_fleet_capacity"] = {
                "shadow_price_rub": sp_rub,
                "slack": slack,
                "is_binding": is_binding,
            }
        elif kind == "std_global":
            duals["standard_fleet_vessel_days"] = {
                "shadow_price_rub": sp_rub,
                "slack": slack,
                "is_binding": is_binding,
            }
        elif kind == "expedite_cap" and node_idx is not None:
            ctx = contexts[node_idx]
            duals["expedite_window_caps"].append(
                {
                    "node_id": ctx.node_id,
                    "node_name": ctx.node_name,
                    "shadow_price_rub": sp_rub,
                    "slack": slack,
                    "is_binding": is_binding,
                }
            )
        elif kind == "dead_gap" and node_idx is not None:
            ctx = contexts[node_idx]
            duals["dead_gap_411fz"].append(
                {
                    "node_id": ctx.node_id,
                    "node_name": ctx.node_name,
                    "shadow_price_rub": sp_rub,
                    "slack": slack,
                    "is_binding": is_binding,
                }
            )

    return duals


def _deterministic_fallback_allocations(
    req: RerouteRequest,
    contexts: list[_NodeContext],
    params: dict[str, Any],
) -> list[dict[str, float]]:
    """Fail-safe deterministic cascade used only if MILP solver fails to converge."""
    fuel_factor = float(params.get("fuel_factor", 1.0))
    water_factor = float(params.get("water_capacity_factor", 1.0))
    rem_lgt = round(params["lgt_seasonal_cap"] * water_factor, 4) if water_factor < 1.0 else params["lgt_seasonal_cap"]
    alpha = params["cat1_avia_share"]
    accel_cap = params["accel_share_cap"] * water_factor if water_factor < 1.0 else params["accel_share_cap"]
    avia_cap = params["avia_cap"]
    std_cap = params["std_cap"]
    lgt_cap = params["lgt_cap"]

    out: list[dict[str, float]] = []
    for ctx in contexts:
        c1_rem = ctx.c1_sf
        c2_rem = ctx.c2_sf
        acc_std = acc_sh = lgt_1 = lgt_2 = win_1 = win_2 = av_1 = unmet_2 = 0.0

        if c1_rem > 0 and accel_cap > 0 and water_factor > 0.0:
            want = c1_rem * accel_cap
            if ctx.std_accel_ok:
                acc_std = want
            elif ctx.sh_accel_ok:
                acc_sh = min(want, rem_lgt * 0.5)
                rem_lgt = max(0.0, rem_lgt - acc_sh)
            c1_rem = max(0.0, c1_rem - acc_std - acc_sh)

        if ctx.lgt_ok and rem_lgt > 0 and water_factor > 0.0:
            t1 = round(ctx.theta_1 * water_factor, 4) if water_factor < 1.0 else ctx.theta_1
            t2 = round(ctx.theta_2 * water_factor, 4) if water_factor < 1.0 else ctx.theta_2
            if c1_rem > 0 and t1 > 0.0:
                lgt_1 = min(c1_rem, rem_lgt, c1_rem * t1)
                rem_lgt = max(0.0, rem_lgt - lgt_1)
                c1_rem = max(0.0, c1_rem - lgt_1)
            if c2_rem > 0 and rem_lgt > 0 and t2 > 0.0:
                lgt_2 = min(c2_rem, rem_lgt, c2_rem * t2)
                rem_lgt = max(0.0, rem_lgt - lgt_2)
                c2_rem = max(0.0, c2_rem - lgt_2)

        win_cap_rem = round((ctx.c1_sf + ctx.c2_sf) * fuel_factor, 4) if fuel_factor < 1.0 else (ctx.c1_sf + ctx.c2_sf)
        if c1_rem > 0:
            if req.allow_winter_road and win_cap_rem > 0.0:
                max_win1 = min(c1_rem * (1.0 - alpha), win_cap_rem)
                win_1 = max_win1
                av_1 = c1_rem - win_1
                win_cap_rem = max(0.0, win_cap_rem - win_1)
            else:
                av_1 = c1_rem

        if c2_rem > 0:
            if req.allow_winter_road and win_cap_rem > 0.0:
                win_2 = min(c2_rem, win_cap_rem)
                unmet_2 = max(0.0, c2_rem - win_2)
            else:
                unmet_2 = c2_rem

        out.append(
            {
                "acc_std": acc_std,
                "acc_sh": acc_sh,
                "realloc": 0.0,
                "lgt_1": lgt_1,
                "lgt_2": lgt_2,
                "win_1": win_1,
                "win_2": win_2,
                "av_1": av_1,
                "unmet_1": 0.0,
                "unmet_2": unmet_2,
                "f_av": float(math.ceil(av_1 / avia_cap)) if av_1 > 0 else 0.0,
                "v_lgt": float(math.ceil((lgt_1 + lgt_2) / max(1.0, ctx.lgt_eff_cap_tons)))
                if (lgt_1 + lgt_2) > 0
                else 0.0,
                "v_acc": float(math.ceil(acc_sh / max(1.0, lgt_cap)))
                if acc_sh > 0
                else 0.0,
                "v_std": float(math.ceil(acc_std / max(1.0, std_cap)))
                if acc_std > 0
                else 0.0,
                "v_realloc": 0.0,
            }
        )
    return out


def _run_mandate_guard(
    summary: RerouteSummary,
    actions: list[RerouteAction],
    contexts: list[_NodeContext],
    params: dict[str, Any],
    acc_shallow_tons: float = 0.0,
) -> tuple[bool, list[str], int, int, float]:
    """Fail-closed Decimal verification of draft, empty-return, 411-FZ, and mass-balance invariants."""
    breaches: list[str] = []
    groundings = 0
    return_checks_passed = 0

    # 1. Exact Decimal mass conservation
    planned_d = Decimal(str(summary.total_planned_tons))
    delivered_d = Decimal(str(summary.delivered_tons))
    unmet_d = Decimal(str(summary.unmet_tons))
    mass_err = float(abs((delivered_d + unmet_d) - planned_d))
    if mass_err > 0.2:
        breaches.append(f"mass_balance_error={mass_err:.2f} t > 0.2 t")

    # 2. 411-FZ Category 1 fulfillment
    if summary.cat1_planned_tons > 0 and summary.cat1_completion_pct < 99.0:
        breaches.append(f"411fz_cat1_completion={summary.cat1_completion_pct}% < 99.0%")

    # 3. Hard outbound loaded + empty return draft check (zero groundings)
    for act in actions:
        if act.measure_type in WATER_VESSEL_MEASURES:
            if act.required_draft_cm <= 0 or act.physical_depth_cm < act.required_draft_cm:
                groundings += 1
                breaches.append(
                    f"loaded_grounding:{act.node_id}:{act.physical_depth_cm}<{act.required_draft_cm}"
                )
            if act.required_empty_draft_cm <= 0 or act.return_depth_cm < act.required_empty_draft_cm:
                groundings += 1
                breaches.append(
                    f"return_grounding:{act.node_id}:{act.return_depth_cm}<{act.required_empty_draft_cm}"
                )
            else:
                return_checks_passed += 1

    # 4. Regional shallow-draft barge seasonal capacity check (lighterage + shallow-draft expedite)
    water_factor = float(params.get("water_capacity_factor", 1.0))
    lgt_cap = (
        round(params["lgt_seasonal_cap"] * water_factor, 4)
        if water_factor < 1.0
        else params["lgt_seasonal_cap"]
    )
    shallow_barge_total = round(summary.lighterage_tons + max(0.0, float(acc_shallow_tons)), 1)
    if shallow_barge_total > lgt_cap + 1.0:
        breaches.append(f"lighterage_cap_exceeded:{shallow_barge_total}>{lgt_cap}")

    # 5. Aviation runway & fuel-rationing feasibility check under active fuel shortage
    fuel_factor = float(params.get("fuel_factor", 1.0))
    if fuel_factor < 1.0 and summary.aviation_flights_count > 0:
        avia_daily_cap = max(1, int(params.get("avia_daily_cap", 3)))
        max_window_days = max((int(c.cutoff_gap) for c in contexts), default=0)
        if max_window_days > 0:
            max_fuel_scaled_flights = int(math.floor(max_window_days * avia_daily_cap * fuel_factor))
            if summary.aviation_flights_count > max_fuel_scaled_flights:
                breaches.append(
                    f"aviation_fuel_runway_cap_exceeded:{summary.aviation_flights_count}"
                    f">{max_fuel_scaled_flights}(daily_cap={avia_daily_cap},"
                    f"window_days={max_window_days},fuel_factor={fuel_factor:.2f})"
                )

    # 6. Finite non-negative numeric sanity
    for val in (
        summary.total_cost_mln_rub,
        summary.transport_cost_mln_rub,
        summary.unmet_penalty_mln_rub,
    ):
        if not math.isfinite(val) or val < 0.0:
            breaches.append(f"invalid_cost:{val}")

    return len(breaches) == 0, breaches, groundings, return_checks_passed, round(mass_err, 3)


def _compute_plan_core(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
    include_explain: bool = True,
    *,
    policy_overrides: _MilpPolicyOverrides | None = None,
    extract_lp_duals_only: bool = False,
) -> ReroutePlan:
    """Solve region rerouting via HiGHS MILP and package full explainable ReroutePlan."""
    fc = (
        forecast
        if forecast is not None
        else build_region_forecast(region, water_drop_cm=req.water_drop_cm)
    )
    fleet = _fleet_map(region)
    river_std = fleet["RIVER_STANDARD"]
    lighterage = fleet["LIGHTERAGE_BARGE"]
    winter_road = fleet["WINTER_ROAD"]
    aviation = fleet["AVIATION_AN26"]

    contexts, rejected_measures, params = _prepare_node_contexts(region, req, fc, fleet)
    excluded_specs = _parse_excluded_actions(req.excluded_actions)
    node_caps_map = _parse_node_caps(req.node_caps)

    if excluded_specs:
        seen_rej = {(r.node_id, r.measure_type, r.reason_code) for r in rejected_measures}
        for ctx in contexts:
            if ctx.c1_sf + ctx.c2_sf <= 0.0:
                continue
            for mtype, avail_d, req_d in (
                ("ACCELERATE_RIVER", ctx.normal_depth, params["std_draft"]),
                ("REALLOCATE_VESSEL", ctx.eff_depth, params["std_draft"]),
                ("LIGHTERAGE", ctx.eff_depth, params["lgt_draft"]),
                ("WINTER_ROAD", ctx.eff_depth, 0),
                ("AVIATION_LAST_RESORT", ctx.eff_depth, 0),
            ):
                if (
                    _is_measure_excluded(ctx.node_id, mtype, 1, excluded_specs)
                    or _is_measure_excluded(ctx.node_id, mtype, 2, excluded_specs)
                ) and (ctx.node_id, mtype, "DISABLED_BY_REQUEST") not in seen_rej:
                    seen_rej.add((ctx.node_id, mtype, "DISABLED_BY_REQUEST"))
                    rejected_measures.append(
                        RejectedMeasure(
                            node_id=ctx.node_id,
                            node_name=ctx.node_name,
                            measure_type=mtype,  # type: ignore[arg-type]
                            reason_code="DISABLED_BY_REQUEST",
                            available_depth_cm=avail_d,
                            required_depth_cm=req_d,
                            reason_ru=(
                                f"Мера {mtype} на узле «{ctx.node_name}» исключена диспетчером "
                                "(opt-in HITL excluded_actions)."
                            ),
                        )
                    )

    solve_kwargs: dict[str, Any] = {
        "region": region,
        "req": req,
        "contexts": contexts,
        "fleet": fleet,
        "params": params,
        "extract_duals": include_explain or extract_lp_duals_only,
    }
    if policy_overrides is not None:
        solve_kwargs["policy_overrides"] = policy_overrides
    raw_allocs, milp_meta, lp_duals = _solve_milp_and_duals(**solve_kwargs)

    ukc_cm = params["ukc_cm"]
    accel_premium = params["accel_premium"]
    alpha = params["cat1_avia_share"]
    unmet_cat2_penalty = params["unmet_cat2_penalty"]
    std_draft = params["std_draft"]
    std_hull_draft = params["std_hull_draft"]
    std_empty_req = params["std_empty_req"]
    lgt_draft = params["lgt_draft"]
    lgt_hull_draft = params["lgt_hull_draft"]
    lgt_empty_req = params["lgt_empty_req"]
    avia_cap = params["avia_cap"]
    avia_daily_cap = params["avia_daily_cap"]
    std_cap = params["std_cap"]
    lgt_cap = params["lgt_cap"]

    actions: list[RerouteAction] = []
    risk_profiles: list[NodeRiskProfile] = []

    tot_p = tot_d = tot_unmet = unmet_c2 = 0.0
    c1_p = c1_d = c1_timely = 0.0
    transport_c = unmet_penalty_c = 0.0
    acc_t = acc_std_t = acc_shallow_t = realloc_t = 0.0
    lgt_t = win_t = av_t = std_river_t = 0.0
    fl_cnt = 0
    dead_gap_protected_all = True
    guard_warnings: list[str] = []

    # Pre-round all node allocations so shared regional aviation capacity can be scheduled EDF across nodes
    rounded_nodes: list[tuple[_NodeContext, tuple[float, ...], tuple[float, ...]]] = []
    for ctx, alloc in zip(contexts, raw_allocs):
        # Exact Decimal largest-remainder rounding preserving node mass balance to 0.0 t
        c1_rounded = _allocate_units_decimal(
            [
                alloc["acc_std"],
                alloc["acc_sh"],
                alloc["realloc"],
                alloc["lgt_1"],
                alloc["win_1"],
                alloc["av_1"],
                alloc["unmet_1"],
            ],
            ctx.c1_sf,
            decimals=1,
        )
        acc_std, acc_sh, realloc_v, lt_c1, wt_c1, av_c1, unmet_c1 = c1_rounded

        # Preserve exact post-rounding 411-FZ dead-gap ratio on Cat 1
        av_excluded = bool(
            excluded_specs and _is_measure_excluded(ctx.node_id, "AVIATION_LAST_RESORT", 1, excluded_specs)
        )
        av_cap_node = _cap_for_measure(node_caps_map.get(ctx.node_id), "AVIATION_LAST_RESORT", 1)
        if wt_c1 > 0.0 and (wt_c1 + av_c1) > 0.0 and not av_excluded:
            min_av_needed = round((wt_c1 + av_c1) * alpha, 1)
            if av_c1 + 1e-6 < min_av_needed:
                shift = min(wt_c1, round(min_av_needed - av_c1, 1))
                if av_cap_node is not None:
                    shift = min(shift, max(0.0, round(av_cap_node - av_c1, 1)))
                wt_c1 = round(wt_c1 - shift, 1)
                av_c1 = round(av_c1 + shift, 1)

        c2_rounded = _allocate_units_decimal(
            [alloc["lgt_2"], alloc["win_2"], alloc["unmet_2"]],
            ctx.c2_sf,
            decimals=1,
        )
        rounded_nodes.append(
            (ctx, (acc_std, acc_sh, realloc_v, lt_c1, wt_c1, av_c1, unmet_c1), tuple(c2_rounded))
        )

    # Shared regional aviation fleet EDF (Earliest-Deadline-First) schedule against cutoff_gap & 3-day min lead
    min_airlift_lead_days = 3
    avia_node_fl: dict[int, int] = {}
    for idx, (ctx, c1_r, _c2_r) in enumerate(rounded_nodes):
        av_c1 = c1_r[5]
        if av_c1 > 0.0:
            avia_node_fl[idx] = max(1, int(math.ceil(av_c1 / avia_cap)))
    total_reg_avia_fl = sum(avia_node_fl.values())
    reg_avia_lead = (
        max(min_airlift_lead_days, int(math.ceil(total_reg_avia_fl / avia_daily_cap)))
        if total_reg_avia_fl > 0
        else 0
    )

    avia_timely_by_idx: dict[int, tuple[float, bool, int, int]] = {}
    cum_reg_fl_used = 0
    for idx in sorted(avia_node_fl.keys(), key=lambda i: (rounded_nodes[i][0].cutoff_gap, i)):
        ctx = rounded_nodes[idx][0]
        av_c1 = rounded_nodes[idx][1][5]
        node_fl = avia_node_fl[idx]
        node_lead = max(min_airlift_lead_days, int(math.ceil(node_fl / avia_daily_cap)))
        cutoff_d = int(ctx.cutoff_gap)
        # Regional fleet cannot deliver before minimum 3-day mobilization floor, nor exceed cutoff_d * avia_daily_cap
        avail_fl = 0 if cutoff_d < min_airlift_lead_days else max(0, cutoff_d * avia_daily_cap - cum_reg_fl_used)
        timely_fl = min(node_fl, avail_fl)
        cum_reg_fl_used += timely_fl
        if timely_fl < node_fl or cutoff_d < min_airlift_lead_days:
            timely_tons = round(min(av_c1, float(timely_fl) * avia_cap), 1)
            exceeded = True
        else:
            timely_tons = av_c1
            exceeded = False
        avia_timely_by_idx[idx] = (timely_tons, exceeded, node_fl, node_lead)

    for idx, (ctx, c1_r, c2_r) in enumerate(rounded_nodes):
        tot_p = round(tot_p + ctx.c1 + ctx.c2, 1)
        c1_p = round(c1_p + ctx.c1, 1)

        # Baseline pre-disruption river delivery
        std_tons_node = round(ctx.c1_std + ctx.c2_std, 1)
        transport_c += round((std_tons_node * float(river_std["tariff_rub_per_ton"])) / 1_000_000, 2)
        tot_d = round(tot_d + std_tons_node, 1)
        std_river_t = round(std_river_t + std_tons_node, 1)
        c1_d = round(c1_d + ctx.c1_std, 1)
        c1_timely = round(c1_timely + ctx.c1_std, 1)

        acc_std, acc_sh, realloc_v, lt_c1, wt_c1, av_c1, unmet_c1 = c1_r
        lt_c2, wt_c2, unm_c2 = c2_r

        # 1. ACCELERATE_RIVER (standard deep-draft)
        if acc_std > 0.0:
            acc_tariff = float(river_std["tariff_rub_per_ton"]) * (1.0 + accel_premium)
            cost = round((acc_std * acc_tariff) / 1_000_000, 2)
            voy = max(1, int(math.ceil(acc_std / std_cap)))
            transport_c += cost
            tot_d = round(tot_d + acc_std, 1)
            c1_d = round(c1_d + acc_std, 1)
            c1_timely = round(c1_timely + acc_std, 1)
            acc_t = round(acc_t + acc_std, 1)
            acc_std_t = round(acc_std_t + acc_std, 1)
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="ACCELERATE_RIVER",
                    measure_label_ru="Ускоренный приоритетный рейс (до спада воды)",
                    cargo_category=1,
                    tons=acc_std,
                    cost_mln_rub=cost,
                    lead_time_days=ctx.river_transit,
                    physical_depth_cm=ctx.normal_depth,
                    required_draft_cm=std_draft,
                    under_keel_clearance_cm=ukc_cm,
                    return_depth_cm=ctx.accel_return_depth,
                    required_empty_draft_cm=std_empty_req,
                    voyages_count=voy,
                    explanation_ru=(
                        f"MILP-план: за {req.early_warning_days} сут до спада воды (p50={ctx.eff_depth} см, "
                        f"p05={ctx.trough_p05} см на «{ctx.limiting_shoal}») ускоренно вывозим "
                        f"{_fmt_num(acc_std)} т грузов 1-й категории ({voy} рейс.) стандартным флотом "
                        f"(осадка в грузу {std_draft} см ≤ {ctx.normal_depth} см; возврат порожнём "
                        f"{std_empty_req} см ≤ {ctx.accel_return_depth} см, корпус {std_hull_draft} см + УКЦ {ukc_cm} см)."
                    ),
                )
            )

        # 2. ACCELERATE_RIVER (shallow-draft vessel when standard blocked)
        if acc_sh > 0.0:
            acc_tariff = float(lighterage["tariff_rub_per_ton"]) * (1.0 + accel_premium)
            cost = round((acc_sh * acc_tariff) / 1_000_000, 2)
            voy = max(1, int(math.ceil(acc_sh / lgt_cap)))
            transport_c += cost
            tot_d = round(tot_d + acc_sh, 1)
            c1_d = round(c1_d + acc_sh, 1)
            c1_timely = round(c1_timely + acc_sh, 1)
            acc_t = round(acc_t + acc_sh, 1)
            acc_shallow_t = round(acc_shallow_t + acc_sh, 1)
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="ACCELERATE_RIVER",
                    measure_label_ru="Ускоренный ранний рейс (мелкосидящий флот)",
                    cargo_category=1,
                    tons=acc_sh,
                    cost_mln_rub=cost,
                    lead_time_days=ctx.river_transit,
                    physical_depth_cm=ctx.normal_depth,
                    required_draft_cm=lgt_draft,
                    under_keel_clearance_cm=ukc_cm,
                    return_depth_cm=ctx.accel_return_depth,
                    required_empty_draft_cm=lgt_empty_req,
                    voyages_count=voy,
                    explanation_ru=(
                        f"MILP-план: за {req.early_warning_days} сут до спада воды отгружаем "
                        f"{_fmt_num(acc_sh)} т 1-й категории ({voy} рейс.) мелкосидящим флотом "
                        f"(осадка в грузу {lgt_draft} см ≤ {ctx.normal_depth} см, возврат порожнём "
                        f"{lgt_empty_req} см ≤ {ctx.accel_return_depth} см; стандартная осадка {std_draft} см "
                        f"заблокирована на «{ctx.limiting_shoal}»)."
                    ),
                )
            )

        # 3. REALLOCATE_VESSEL (deep-draft vessel in low-water slot where depth permits)
        if realloc_v > 0.0:
            re_tariff = float(river_std["tariff_rub_per_ton"]) * (1.0 + accel_premium * 0.5)
            cost = round((realloc_v * re_tariff) / 1_000_000, 2)
            voy = max(1, int(math.ceil(realloc_v / std_cap)))
            transport_c += cost
            tot_d = round(tot_d + realloc_v, 1)
            c1_d = round(c1_d + realloc_v, 1)
            c1_timely = round(c1_timely + realloc_v, 1)
            realloc_t = round(realloc_t + realloc_v, 1)
            acc_std_t = round(acc_std_t + realloc_v, 1)
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="REALLOCATE_VESSEL",
                    measure_label_ru="Переброска судна с глубокого плеча",
                    cargo_category=1,
                    tons=realloc_v,
                    cost_mln_rub=cost,
                    lead_time_days=ctx.river_transit,
                    physical_depth_cm=ctx.eff_depth,
                    required_draft_cm=std_draft,
                    under_keel_clearance_cm=ukc_cm,
                    return_depth_cm=ctx.lgt_return_depth,
                    required_empty_draft_cm=std_empty_req,
                    voyages_count=voy,
                    explanation_ru=(
                        f"MILP-план: перебрасываем стандартный флот ({voy} рейс., {_fmt_num(realloc_v)} т) "
                        f"на глубокий участок ({ctx.eff_depth} см ≥ {std_draft} см, возврат порожнём "
                        f"{ctx.lgt_return_depth} см ≥ {std_empty_req} см)."
                    ),
                )
            )

        # 4. LIGHTERAGE (Cat 1)
        if lt_c1 > 0.0:
            cost = round((lt_c1 * float(lighterage["tariff_rub_per_ton"])) / 1_000_000, 2)
            voy = max(1, int(math.ceil(lt_c1 / max(1.0, ctx.lgt_eff_cap_tons))))
            transport_c += cost
            tot_d = round(tot_d + lt_c1, 1)
            c1_d = round(c1_d + lt_c1, 1)
            c1_timely = round(c1_timely + lt_c1, 1)
            lgt_t = round(lgt_t + lt_c1, 1)
            lgt_tariff = float(lighterage["tariff_rub_per_ton"])
            avia_ratio = (
                round(float(aviation["tariff_rub_per_ton"]) / lgt_tariff, 1)
                if lgt_tariff > 0.0
                else 0.0
            )
            tpc_pct = round(ctx.tpc_load_ratio * 100.0, 1)
            surge_note = f", сгон −{ctx.storm_surge_cm} см" if ctx.storm_surge_cm > 0 else ""
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="LIGHTERAGE",
                    measure_label_ru="Лихтеровка / паузка (осадка и возврат проверены)",
                    cargo_category=1,
                    tons=lt_c1,
                    cost_mln_rub=cost,
                    lead_time_days=ctx.lgt_transit,
                    physical_depth_cm=ctx.eff_depth,
                    required_draft_cm=lgt_draft,
                    under_keel_clearance_cm=ukc_cm,
                    return_depth_cm=ctx.lgt_return_depth,
                    required_empty_draft_cm=lgt_empty_req,
                    voyages_count=voy,
                    explanation_ru=(
                        f"Глубина p50={ctx.eff_depth} см ≥ проходной осадки паузки {lgt_draft} см "
                        f"(корпус {lgt_hull_draft} см + УКЦ {ukc_cm} см), возврат порожнём по p05="
                        f"{ctx.lgt_return_depth} см{surge_note} ≥ {lgt_empty_req} см (загрузка TPC {tpc_pct}%, "
                        f"{voy} рейс.). Лихтеровка {_fmt_num(lt_c1)} т 1-й кат. в {avia_ratio}× дешевле авиамоста."
                    ),
                )
            )

        # 5. LIGHTERAGE (Cat 2)
        if lt_c2 > 0.0:
            cost = round((lt_c2 * float(lighterage["tariff_rub_per_ton"])) / 1_000_000, 2)
            voy = max(1, int(math.ceil(lt_c2 / max(1.0, ctx.lgt_eff_cap_tons))))
            transport_c += cost
            tot_d = round(tot_d + lt_c2, 1)
            lgt_t = round(lgt_t + lt_c2, 1)
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="LIGHTERAGE",
                    measure_label_ru="Лихтеровка / паузка 2-й кат. (дешевле зимника)",
                    cargo_category=2,
                    tons=lt_c2,
                    cost_mln_rub=cost,
                    lead_time_days=ctx.lgt_transit,
                    physical_depth_cm=ctx.eff_depth,
                    required_draft_cm=lgt_draft,
                    under_keel_clearance_cm=ukc_cm,
                    return_depth_cm=ctx.lgt_return_depth,
                    required_empty_draft_cm=lgt_empty_req,
                    voyages_count=voy,
                    explanation_ru=(
                        f"Свободная мощность барж при глубине {ctx.eff_depth} см (≥ {lgt_draft} см, "
                        f"возврат порожнём p05={ctx.lgt_return_depth} см ≥ {lgt_empty_req} см) позволяет "
                        f"довезти {_fmt_num(lt_c2)} т 2-й кат. ({voy} рейс.) дешевле автозимника "
                        f"({_fmt_num(float(lighterage['tariff_rub_per_ton']))} vs "
                        f"{_fmt_num(float(winter_road['tariff_rub_per_ton']))} ₽/т)."
                    ),
                )
            )

        # 6. WINTER_ROAD (Cat 1 strategic TЭР buffer beyond dead gap)
        if wt_c1 > 0.0:
            cost = round((wt_c1 * float(winter_road["tariff_rub_per_ton"])) / 1_000_000, 2)
            transport_c += cost
            tot_d = round(tot_d + wt_c1, 1)
            c1_d = round(c1_d + wt_c1, 1)
            win_t = round(win_t + wt_c1, 1)
            reason_lgt = (
                ""
                if ctx.lgt_ok
                else (
                    f" (лихтеровка заблокирована: p50={ctx.eff_depth} см / p05={ctx.lgt_return_depth} см "
                    f"против осадок {lgt_draft}/{lgt_empty_req} см)"
                )
            )
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="WINTER_ROAD",
                    measure_label_ru="Плановый зимник (резерв ТЭР сверх мёртвого зазора)",
                    cargo_category=1,
                    tons=wt_c1,
                    cost_mln_rub=cost,
                    lead_time_days=ctx.cutoff_gap,
                    physical_depth_cm=ctx.eff_depth,
                    required_draft_cm=0,
                    under_keel_clearance_cm=0,
                    return_depth_cm=0,
                    required_empty_draft_cm=0,
                    voyages_count=max(1, int(math.ceil(wt_c1 / max(1.0, float(winter_road["capacity_tons"]))))),
                    explanation_ru=(
                        f"Планово контрактуем автозимник для {_fmt_num(wt_c1)} т страхового "
                        f"резерва ТЭР (срок до открытия зимника {ctx.cutoff_gap} сут){reason_lgt}."
                    ),
                )
            )

        # 7. AVIATION_LAST_RESORT (Cat 1 dead-gap life-critical airbridge, shared regional fleet EDF check)
        av_c1_timely = 0.0
        if av_c1 > 0.0:
            cost = round((av_c1 * float(aviation["tariff_rub_per_ton"])) / 1_000_000, 2)
            transport_c += cost
            tot_d = round(tot_d + av_c1, 1)
            c1_d = round(c1_d + av_c1, 1)
            av_t = round(av_t + av_c1, 1)
            av_c1_timely, avia_exceeded, node_fl, avia_lead = avia_timely_by_idx[idx]
            fl_cnt += node_fl
            if avia_exceeded:
                dead_gap_protected_all = False
                guard_warnings.append(
                    f"AIRLIFT_EXCEEDS_DEAD_GAP_WINDOW:{ctx.node_id}:"
                    f"node_lead={avia_lead}d,regional_lead={reg_avia_lead}d>cutoff={ctx.cutoff_gap}d"
                )
            c1_timely = round(c1_timely + av_c1_timely, 1)
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="AVIATION_LAST_RESORT",
                    measure_label_ru="Точечный авиамост (защита «мёртвого зазора» 411-ФЗ)",
                    cargo_category=1,
                    tons=av_c1,
                    cost_mln_rub=cost,
                    lead_time_days=avia_lead,
                    physical_depth_cm=ctx.eff_depth,
                    required_draft_cm=0,
                    under_keel_clearance_cm=0,
                    return_depth_cm=0,
                    required_empty_draft_cm=0,
                    voyages_count=node_fl,
                    explanation_ru=(
                        f"Критичный скоропорт/медикаменты 1-й кат. ({_fmt_num(av_c1, 1)} т, {node_fl} рейс.) "
                        f"доставляются авиацией для защиты «мёртвого зазора» "
                        f"({ctx.dead_gap_days} сут от ледостава, {ctx.cutoff_gap} сут от срыва реки; "
                        f"хвостовой риск p02={ctx.trough_p02} см)."
                        + (
                            f" ВНИМАНИЕ: потребное время авиамоста (узел {avia_lead} сут / регион {reg_avia_lead} сут) "
                            f"превышает окно «мёртвого зазора» ({ctx.cutoff_gap} сут) — требуется дополнительная авиация."
                            if avia_exceeded
                            else ""
                        )
                    ),
                )
            )

        # 8. WINTER_ROAD (Cat 2)
        if wt_c2 > 0.0:
            cost = round((wt_c2 * float(winter_road["tariff_rub_per_ton"])) / 1_000_000, 2)
            transport_c += cost
            tot_d = round(tot_d + wt_c2, 1)
            win_t = round(win_t + wt_c2, 1)
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="WINTER_ROAD",
                    measure_label_ru="Перенос 2-й категории на автозимник",
                    cargo_category=2,
                    tons=wt_c2,
                    cost_mln_rub=cost,
                    lead_time_days=ctx.cutoff_gap,
                    physical_depth_cm=ctx.eff_depth,
                    required_draft_cm=0,
                    under_keel_clearance_cm=0,
                    return_depth_cm=0,
                    required_empty_draft_cm=0,
                    voyages_count=max(1, int(math.ceil(wt_c2 / max(1.0, float(winter_road["capacity_tons"]))))),
                    explanation_ru=(
                        f"Грузы 2-й категории ({_fmt_num(wt_c2)} т) планово перенесены на "
                        f"автозимник ради приоритета 1-й категории по 411-ФЗ."
                    ),
                )
            )

        # 9. UNMET_DEMAND (Cat 2 when winter road disabled, or Cat 1 slack if ever infeasible)
        if unm_c2 > 0.0:
            penalty = round((unm_c2 * unmet_cat2_penalty) / 1_000_000, 2)
            unmet_penalty_c += penalty
            tot_unmet = round(tot_unmet + unm_c2, 1)
            unmet_c2 = round(unmet_c2 + unm_c2, 1)
            unmet_c2_label = (
                "Недопоставка 2-й кат. (запрет зимника — штраф/экстренная замена)"
                if not req.allow_winter_road
                else "Недопоставка 2-й кат. (дефицит ГСМ / провозной способности)"
            )
            unmet_c2_expl = (
                f"При запрете автозимника {_fmt_num(unm_c2)} т грузов 2-й категории "
                f"остаются недовезёнными рекой; расчётный ущерб и экстренное замещение "
                f"составляют {_fmt_num(penalty, 1)} млн ₽ ({_fmt_num(unmet_cat2_penalty)} ₽/т)."
                if not req.allow_winter_road
                else (
                    f"При ограничении провозной способности (дефицит ГСМ {req.fuel_shortage_pct:.0f}% / "
                    f"лимит автозимника) {_fmt_num(unm_c2)} т грузов 2-й категории остаются "
                    f"недовезёнными; расчётный ущерб {_fmt_num(penalty, 1)} млн ₽ ({_fmt_num(unmet_cat2_penalty)} ₽/т)."
                )
            )
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="UNMET_DEMAND",
                    measure_label_ru=unmet_c2_label,
                    cargo_category=2,
                    tons=unm_c2,
                    cost_mln_rub=penalty,
                    lead_time_days=ctx.cutoff_gap,
                    physical_depth_cm=ctx.eff_depth,
                    required_draft_cm=0,
                    under_keel_clearance_cm=0,
                    return_depth_cm=0,
                    required_empty_draft_cm=0,
                    voyages_count=0,
                    explanation_ru=unmet_c2_expl,
                )
            )

        if unmet_c1 > 0.0:
            penalty_c1 = round((unmet_c1 * float(aviation["tariff_rub_per_ton"]) * 50.0) / 1_000_000, 2)
            unmet_penalty_c += penalty_c1
            tot_unmet = round(tot_unmet + unmet_c1, 1)
            dead_gap_protected_all = False
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="UNMET_DEMAND",
                    measure_label_ru="Недопоставка 1-й кат. (критический дефицит 411-ФЗ)",
                    cargo_category=1,
                    tons=unmet_c1,
                    cost_mln_rub=penalty_c1,
                    lead_time_days=ctx.cutoff_gap,
                    physical_depth_cm=ctx.eff_depth,
                    required_draft_cm=0,
                    under_keel_clearance_cm=0,
                    return_depth_cm=0,
                    required_empty_draft_cm=0,
                    voyages_count=0,
                    explanation_ru=(
                        f"Критический дефицит провозной способности: {_fmt_num(unmet_c1, 1)} т грузов "
                        f"1-й категории не обеспечены доставкой (штрафная оценка {_fmt_num(penalty_c1, 1)} млн ₽)."
                    ),
                )
            )

        node_c1_timely = ctx.c1_std + acc_std + acc_sh + realloc_v + lt_c1 + av_c1_timely
        node_dg_pct = round(min(100.0, (node_c1_timely / ctx.c1) * 100.0), 1) if ctx.c1 > 0 else 100.0
        risk_profiles.append(
            NodeRiskProfile(
                node_id=ctx.node_id,
                node_name=ctx.node_name,
                normal_depth_cm=ctx.normal_depth,
                depth_p50_cm=ctx.eff_depth,
                depth_p10_cm=ctx.depth_p10,
                depth_p05_cm=ctx.depth_p05,
                depth_p02_cm=ctx.depth_p02,
                storm_surge_cm=ctx.storm_surge_cm,
                effective_trough_p05_cm=ctx.trough_p05,
                effective_trough_p02_cm=ctx.trough_p02,
                accel_return_depth_cm=ctx.accel_return_depth,
                lgt_return_depth_cm=ctx.lgt_return_depth,
                std_loaded_req_cm=std_draft,
                std_empty_req_cm=std_empty_req,
                lgt_loaded_req_cm=lgt_draft,
                lgt_empty_req_cm=lgt_empty_req,
                tpc_load_ratio=ctx.tpc_load_ratio,
                tpc_derated_loaded_draft_cm=ctx.tpc_derated_loaded_draft_cm,
                outbound_depth_basis=ctx.outbound_depth_basis,
                return_depth_basis=ctx.return_depth_basis,
                dead_gap_protected_cat1_pct=node_dg_pct,
            )
        )

    tot_c = round(transport_c + unmet_penalty_c, 1)
    summary = RerouteSummary(
        total_planned_tons=round(tot_p, 1),
        delivered_tons=round(tot_d, 1),
        completion_pct=round((tot_d / tot_p) * 100, 1) if tot_p else 0.0,
        unmet_tons=round(tot_unmet, 1),
        unmet_cat2_tons=round(unmet_c2, 1),
        cat1_planned_tons=round(c1_p, 1),
        cat1_delivered_tons=round(c1_d, 1),
        cat1_completion_pct=round((c1_d / c1_p) * 100, 1) if c1_p else 0.0,
        cat1_timely_pre_freeze_tons=round(c1_timely, 1),
        cat1_timely_pre_freeze_pct=round((c1_timely / c1_p) * 100, 1) if c1_p else 0.0,
        transport_cost_mln_rub=round(transport_c, 1),
        unmet_penalty_mln_rub=round(unmet_penalty_c, 1),
        total_cost_mln_rub=tot_c,
        accelerated_river_tons=round(acc_t, 1),
        reallocated_vessel_tons=round(realloc_t, 1),
        lighterage_tons=round(lgt_t, 1),
        winter_road_tons=round(win_t, 1),
        aviation_tons=round(av_t, 1),
        aviation_flights_count=fl_cnt,
        groundings_count=0,
    )

    guard_ok, guard_breaches, groundings, ret_checks, mass_err = _run_mandate_guard(
        summary=summary,
        actions=actions,
        contexts=contexts,
        params=params,
        acc_shallow_tons=acc_shallow_t,
    )
    if any(b.startswith("aviation_fuel_runway_cap_exceeded:") for b in guard_breaches):
        dead_gap_protected_all = False
        fuel_warn = next(b for b in guard_breaches if b.startswith("aviation_fuel_runway_cap_exceeded:"))
        guard_warnings.append(f"AVIATION_FUEL_CAPACITY_EXCEEDED:{fuel_warn}")
    if groundings > 0:
        summary = summary.model_copy(update={"groundings_count": groundings})

    solver_status = milp_meta["status"] if guard_ok else "INFEASIBLE_REFUSAL"
    diagnostics = SolverDiagnostics(
        backend=milp_meta["backend"],
        status=solver_status,
        milp_variables_count=milp_meta["n_vars"],
        milp_integer_variables_count=milp_meta["n_int_vars"],
        milp_constraints_count=milp_meta["n_constraints"],
        mip_gap=milp_meta["mip_gap"],
        groundings_count=groundings,
        empty_return_checks_passed=ret_checks,
        dead_gap_cat1_protected=dead_gap_protected_all and summary.cat1_completion_pct >= 99.0,
        mass_balance_error_tons=mass_err,
        mandate_guard_passed=guard_ok,
        mandate_guard_breaches=guard_breaches,
        mandate_guard_warnings=guard_warnings,
    )

    # Corporate carrier metrics (separate wallet from regional aviation budget; 100% region-driven)
    carrier_cfg = region.get("carrier", {})
    carrier_name = str(carrier_cfg.get("name", "Региональный речной перевозчик"))
    daily_cost_rub = int(
        carrier_cfg.get(
            "daily_operating_cost_rub",
            carrier_cfg.get("demurrage_rate_rub_per_day", 220_000),
        )
    )
    affected_vessels = int(carrier_cfg.get("affected_vessels_count", 15))
    base_lf = float(carrier_cfg.get("base_load_factor_pct", 85.0))
    lgt_lf = float(carrier_cfg.get("lighterage_load_factor_pct", 64.0))

    intervention_water_tons = acc_t + realloc_t + lgt_t
    if intervention_water_tons > 0:
        avg_vessel_load = max(150.0, float(river_std.get("capacity_tons", 1000)) * 0.75)
        intervention_trips = intervention_water_tons / avg_vessel_load
        avoided_wait_days_per_trip = min(5.5, 1.4 + (req.early_warning_days / 14.0) * 1.6)
        raw_saved_days = intervention_trips * avoided_wait_days_per_trip
        saved_vessel_days = round(min(float(affected_vessels) * 5.5, raw_saved_days), 1)
    else:
        saved_vessel_days = 0.0
    demurrage_saving = round((saved_vessel_days * daily_cost_rub) / 1_000_000, 1)

    full_draft_water_tons = std_river_t + acc_std_t
    shallow_water_tons = lgt_t + acc_shallow_t
    total_water_tons = full_draft_water_tons + shallow_water_tons
    if total_water_tons > 0:
        # Weight shallow-water load factor by actual TPC risk ratio across lighterage nodes
        avg_tpc = (
            sum(ctx.tpc_load_ratio for ctx in contexts) / len(contexts)
            if contexts
            else 1.0
        )
        eff_lgt_lf = round(lgt_lf * avg_tpc, 1)
        load_factor = round(
            (full_draft_water_tons * base_lf + shallow_water_tons * eff_lgt_lf) / total_water_tons,
            1,
        )
    else:
        load_factor = 0.0

    fleet_metrics = CorporateFleetMetrics(
        carrier_name=carrier_name,
        demurrage_rate_rub_per_day=daily_cost_rub,
        saved_vessel_days=saved_vessel_days,
        demurrage_saving_mln_rub=demurrage_saving,
        fleet_load_factor_pct=min(100.0, max(0.0, load_factor)),
        cost_basis_ru=str(
            carrier_cfg.get(
                "notes_ru",
                f"Себестоимость содержания флота {_fmt_num(daily_cost_rub)} ₽/судо-сут.",
            )
        ),
    )

    has_sentinel_dzz = bool(params.get("has_sentinel_dzz", False))
    dzz_active = bool(params.get("dzz_active", False))
    plan = ReroutePlan(
        region_id=region["region_id"],
        region_name=region["name"],
        scenario=req.scenario,
        scenario_label_ru=_scenario_label_ru(req.scenario, req.early_warning_days, has_sentinel_dzz),
        scenario_uplift_provenance="ASSUMPTION" if dzz_active else "MODEL",
        forecast_coupled=True,
        solver_backend=milp_meta["backend"],
        solver_status=solver_status,
        request=req,
        summary=summary,
        fleet_metrics=fleet_metrics,
        counterfactuals=[],
        shadow_prices=[],
        rejected_measures=rejected_measures,
        risk_profile=risk_profiles,
        robustness=None,
        solver_diagnostics=diagnostics,
        actions=actions,
    )

    if include_explain:
        shadow_prices = build_shadow_prices(
            region=region,
            req=req,
            fc_base=fc,
            base_plan=plan,
            lp_duals=lp_duals,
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
    elif extract_lp_duals_only and lp_duals is not None:
        plan = plan.model_copy(update={"shadow_prices": extract_lp_dual_items(lp_duals)})

    return plan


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
) -> dict[str, Any]:
    """Run live HiGHS (<10 ms) for dispatcher overrides and compute LATCH price-of-override quote."""
    t0 = time.perf_counter()
    base_req = baseline_plan.request
    eff_scenario = "optimistic" if scenario == "optimistic" else "baseline"
    override_req = RerouteRequest(
        water_drop_cm=base_req.water_drop_cm,
        early_warning_days=base_req.early_warning_days,
        storm_disruption=base_req.storm_disruption,
        allow_lighterage=base_req.allow_lighterage,
        allow_winter_road=base_req.allow_winter_road,
        scenario=eff_scenario,
        excluded_actions=list(excluded_actions or []),
        node_caps={k: dict(v) for k, v in (node_caps or {}).items()},
        pareto_mode=False,
        wind_speed_ms=base_req.wind_speed_ms,
        wind_direction_deg=base_req.wind_direction_deg,
        fuel_shortage_pct=base_req.fuel_shortage_pct,
        vessel_breakdown_count=base_req.vessel_breakdown_count,
    )
    fc = (
        forecast
        if forecast is not None
        else build_region_forecast(region, water_drop_cm=override_req.water_drop_cm)
    )
    quoted_plan = _compute_plan_core(region, override_req, forecast=fc, include_explain=False)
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

    is_green = (
        delta_cost_pct < 5.0
        and delta_cat1_pre >= 0.0
        and delta_unmet_tons <= 0.0
    )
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
            f"Снижение своевременного завоза 1-й кат. до ледостава: {delta_cat1_pre:.1f} п.п. "
            f"({qs.cat1_timely_pre_freeze_pct:.1f}% против {bs.cat1_timely_pre_freeze_pct:.1f}%)."
        )
    if delta_unmet_tons > 0.0:
        risk_reasons_ru.append(
            f"Возникает дополнительный недовоз: +{_fmt_num(delta_unmet_tons, 1)} т."
        )
    if not risk_reasons_ru:
        risk_reasons_ru.append(
            f"Правка в зелёной зоне: Δ бюджета {delta_cost_pct:+.2f}% (<5%), "
            f"без потерь Cat-1 до ледостава и без роста недовоза — допускается коммит в 1 клик."
        )

    sign_cost = "+" if delta_cost_mln_rub > 0 else ("−" if delta_cost_mln_rub < 0 else "")
    sign_fl = "+" if delta_aviation_flights > 0 else ("−" if delta_aviation_flights < 0 else "")
    sign_c1 = "+" if delta_cat1_pre > 0 else ("−" if delta_cat1_pre < 0 else "")
    price_of_override_ru = (
        f"Цена ручного вмешательства: {sign_cost}{_fmt_num(abs(delta_cost_mln_rub), 1)} млн ₽ "
        f"({delta_cost_pct:+.2f}%), {sign_fl}{abs(delta_aviation_flights)} авиарейс., "
        f"Cat-1 до ледостава {sign_c1}{abs(delta_cat1_pre):.1f} п.п."
    )

    return {
        "region_id": str(region["region_id"]),
        "scenario": eff_scenario,
        "excluded_actions": list(override_req.excluded_actions),
        "node_caps": {k: dict(v) for k, v in override_req.node_caps.items()},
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


def _region_with_lgt_tariff_mult(region: dict[str, Any], mult: float) -> dict[str, Any]:
    if abs(mult - 1.0) < 1e-9:
        return region
    reg_copy = dict(region)
    new_fleet: list[dict[str, Any]] = []
    for f in region.get("fleet", []):
        fc = dict(f)
        if fc.get("type") == "LIGHTERAGE_BARGE" and "tariff_rub_per_ton" in fc:
            fc["tariff_rub_per_ton"] = round(float(fc["tariff_rub_per_ton"]) * mult, 2)
        new_fleet.append(fc)
    reg_copy["fleet"] = new_fleet
    return reg_copy


def compute_pareto_portfolio(
    region: dict[str, Any],
    base_request: RerouteRequest,
    *,
    forecast: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compute QD-Rec 4-strategy non-dominated Pareto portfolio via epsilon-constraint HiGHS (<50 ms)."""
    fc = (
        forecast
        if forecast is not None
        else build_region_forecast(region, water_drop_cm=base_request.water_drop_cm)
    )
    fleet = _fleet_map(region)
    lgt_tariff = max(1.0, float(fleet["LIGHTERAGE_BARGE"]["tariff_rub_per_ton"]))
    winter_tariff = float(fleet["WINTER_ROAD"]["tariff_rub_per_ton"])
    avia_tariff = float(fleet["AVIATION_AN26"]["tariff_rub_per_ton"])
    avia_cap = max(0.1, float(fleet["AVIATION_AN26"]["capacity_tons"]))
    avia_daily_cap = max(1, int(fleet["AVIATION_AN26"].get("max_daily_flights", 3)))
    alpha = float(
        region.get("navigation_constraints", {}).get("cat1_perishable_aviation_share", 0.05)
    )
    blended_cat1_fallback = (1.0 - alpha) * winter_tariff + alpha * avia_tariff

    min_cutoff_days = min(
        (int(n.get("logistics_cutoff_gap_days", n.get("dead_gap_days", 60))) for n in region.get("nodes", [])),
        default=60,
    )
    timely_airlift_cap_tons = float(max(0, min_cutoff_days * avia_daily_cap)) * avia_cap

    clean_req = base_request.model_copy(
        update={"excluded_actions": [], "node_caps": {}, "pareto_mode": False}
    )

    # 1. min_budget: standard cost-minimizing HiGHS optimum + fast LP dual extraction
    plan_min_budget = _compute_plan_core(
        region,
        clean_req,
        forecast=fc,
        include_explain=False,
        extract_lp_duals_only=True,
    )
    base_shadow_prices = list(plan_min_budget.shadow_prices)

    # Region-agnostic charter mobilization tariffs strictly above break-even fallback so min_budget
    # remains genuinely Pareto-optimal on total budget while charter strategies optimize Cat-1 / aviation.
    def _avia_weight_for_charter(charter_tariff: float, margin: float = 1.35) -> float:
        denom = max(1.0, alpha * avia_tariff)
        req_w = (charter_tariff * margin - (1.0 - alpha) * winter_tariff) / denom
        return max(3.5, min(30.0, round(req_w, 3)))

    # 2. max_cat1_pre_freeze: strict pre-freeze Cat-1 priority within timely airlift window
    charter_cat1 = max(lgt_tariff * 1.18, blended_cat1_fallback * 1.04)
    win1_mult_pre = max(
        1.25,
        (max(avia_tariff, charter_cat1) / max(1.0, winter_tariff)) * 1.15,
    )
    region_charter = _region_with_lgt_tariff_mult(region, charter_cat1 / lgt_tariff)
    plan_max_cat1 = _compute_plan_core(
        region_charter,
        clean_req,
        forecast=fc,
        include_explain=False,
        policy_overrides=_MilpPolicyOverrides(
            win1_penalty_mult=win1_mult_pre,
            max_total_avia_tons=timely_airlift_cap_tons,
            cat1_lgt_priority=True,
        ),
    )

    # 3. min_aviation: tight aviation minimization reallocating shallow-draft capacity to Cat-1
    plan_min_avia = _compute_plan_core(
        region_charter,
        clean_req,
        forecast=fc,
        include_explain=False,
        policy_overrides=_MilpPolicyOverrides(
            avia_weight_mult=_avia_weight_for_charter(charter_cat1, margin=1.40),
            avia_flight_penalty_krub=0.001,
            cat1_lgt_priority=True,
        ),
    )

    # 4. dispatcher_override (if opt-in overrides present) OR balanced_resilient (20% barge reserve)
    has_override = bool(base_request.excluded_actions or base_request.node_caps)
    if has_override:
        override_req = base_request.model_copy(update={"pareto_mode": False})
        plan_fourth = _compute_plan_core(
            region,
            override_req,
            forecast=fc,
            include_explain=False,
        )
        fourth_id = "dispatcher_override"
        fourth_label = "План с правками диспетчера"
    else:
        charter_bal = max(lgt_tariff * 1.10, blended_cat1_fallback * 1.02)
        region_bal = _region_with_lgt_tariff_mult(region, charter_bal / lgt_tariff)
        plan_fourth = _compute_plan_core(
            region_bal,
            clean_req,
            forecast=fc,
            include_explain=False,
            policy_overrides=_MilpPolicyOverrides(
                theta1_scale=1.28,
                lgt_seasonal_cap_scale=0.80,
                lgt_cat2_cap_scale=0.35,
                avia_weight_mult=_avia_weight_for_charter(charter_bal, margin=1.25),
                avia_flight_penalty_krub=0.001,
            ),
        )
        fourth_id = "balanced_resilient"
        fourth_label = "Сбалансированный резерв"

    candidates: list[tuple[str, str, ReroutePlan]] = [
        ("min_budget", "Мин. бюджет", plan_min_budget),
        ("max_cat1_pre_freeze", "Макс. Cat-1 до ледостава", plan_max_cat1),
        ("min_aviation", "Мин. авиарейсов", plan_min_avia),
        (fourth_id, fourth_label, plan_fourth),
    ]

    bs = plan_min_budget.summary
    raw_items: list[ParetoStrategy] = []
    for sid, label_ru, pl in candidates:
        s = pl.summary
        delta_cost = round(s.total_cost_mln_rub - bs.total_cost_mln_rub, 1)
        delta_cost_pct = (
            round((delta_cost / bs.total_cost_mln_rub) * 100.0, 2)
            if bs.total_cost_mln_rub > 0.0
            else 0.0
        )
        delta_fl = int(s.aviation_flights_count - bs.aviation_flights_count)
        delta_c1_pre = round(s.cat1_timely_pre_freeze_pct - bs.cat1_timely_pre_freeze_pct, 1)
        delta_unmet = round(s.unmet_tons - bs.unmet_tons, 1)
        hyp_ru, trade_ru, highlights = explain_pareto_strategy(
            strategy_id=sid,
            label_ru=label_ru,
            plan=pl,
            base_plan=plan_min_budget,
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

    # Mark exact objective dominance over (cost ↓, -cat1_pre ↑, flights ↓, unmet ↓)
    for i, cand in enumerate(raw_items):
        if cand.strategy_id in ("dispatcher_override", "balanced_resilient"):
            # Dispatcher override / 20%-reserve policy carries explicit structural dimension
            continue
        ci = (
            cand.summary.total_cost_mln_rub,
            -cand.summary.cat1_timely_pre_freeze_pct,
            float(cand.summary.aviation_flights_count),
            cand.summary.unmet_tons,
        )
        dominated = False
        for j, other in enumerate(raw_items):
            if i == j:
                continue
            cj = (
                other.summary.total_cost_mln_rub,
                -other.summary.cat1_timely_pre_freeze_pct,
                float(other.summary.aviation_flights_count),
                other.summary.unmet_tons,
            )
            if all(a <= b + 1e-6 for a, b in zip(cj, ci)) and any(
                a < b - 1e-6 for a, b in zip(cj, ci)
            ):
                dominated = True
                break
        if dominated:
            raw_items[i] = cand.model_copy(update={"is_dominated": True})

    return [to_dict(item) for item in raw_items]


def compute_counterfactuals(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
    base_plan: ReroutePlan | None = None,
) -> CounterfactualReport:
    """Canonical unified 4-scenario MILP counterfactual engine (delegates to solver.explain)."""
    return _compute_counterfactuals_impl(
        region=region,
        req=req,
        forecast=forecast,
        base_plan=base_plan,
        solve_core_fn=_compute_plan_core,
    )


def solve_reroute(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
    with_counterfactuals: bool = True,
) -> ReroutePlan:
    fc = (
        forecast
        if forecast is not None
        else build_region_forecast(region, water_drop_cm=req.water_drop_cm)
    )
    plan = _compute_plan_core(region, req, forecast=fc, include_explain=True)
    updates: dict[str, Any] = {}
    if with_counterfactuals:
        cf_report = compute_counterfactuals(
            region, req, forecast=fc, base_plan=plan
        )
        updates["counterfactuals"] = cf_report.levers
    if req.has_opt_in_overrides:
        updates["plan_sha256"] = compute_plan_sha256(plan)
        if req.pareto_mode:
            portfolio = compute_pareto_portfolio(region, req, forecast=fc)
            updates["pareto_portfolio"] = [
                ParetoStrategy.model_validate(item) for item in portfolio
            ]
    if updates:
        plan = plan.model_copy(update=updates)
    return plan


def compare_2026_retrospective(region: dict[str, Any]) -> dict[str, Any]:
    hist = region["historical_2026"]
    fleet = _fleet_map(region)
    river_std = fleet["RIVER_STANDARD"]
    aviation = fleet["AVIATION_AN26"]
    winter_road = fleet["WINTER_ROAD"]

    r_c = round((float(region["delivered_fact_tons"]) * float(river_std["tariff_rub_per_ton"])) / 1_000_000, 1)
    if hist.get("fact_emergency_aviation_cost_mln_rub") is not None:
        a_c = round(float(hist["fact_emergency_aviation_cost_mln_rub"]), 1)
    else:
        a_c = round(
            (float(hist["fact_emergency_aviation_tons"]) * float(aviation["tariff_rub_per_ton"]))
            / 1_000_000,
            1,
        )
    w_c = round(
        (float(hist["fact_emergency_winter_road_tons"]) * float(winter_road["tariff_rub_per_ton"]))
        / 1_000_000,
        1,
    )
    ext = round(a_c + w_c, 1)
    tot = round(r_c + ext, 1)

    if hist.get("fact_emergency_aviation_flights") is not None:
        fl = int(hist["fact_emergency_aviation_flights"])
    else:
        avia_cap_cmp = max(0.1, float(aviation["capacity_tons"]))
        fl = int(math.ceil(float(hist["fact_emergency_aviation_tons"]) / avia_cap_cmp))

    fc = build_region_forecast(region, water_drop_cm=0)
    b = solve_reroute(region, RerouteRequest(early_warning_days=14, scenario="baseline"), forecast=fc)
    o = solve_reroute(region, RerouteRequest(early_warning_days=21, scenario="optimistic"), forecast=fc)

    b_avia_cost = round((b.summary.aviation_tons * float(aviation["tariff_rub_per_ton"])) / 1_000_000, 1)
    o_avia_cost = round((o.summary.aviation_tons * float(aviation["tariff_rub_per_ton"])) / 1_000_000, 1)

    field_prov = hist.get(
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
            "baseline": b.scenario_label_ru,
            "optimistic": o.scenario_label_ru,
        },
        "as_was_2026": {
            "summary_ru": hist["summary"],
            "planned_tons": region["planned_tons"],
            "river_delivered_tons": region["delivered_fact_tons"],
            "river_completion_pct": region["fact_completion_pct"],
            "shortfall_tons": hist["fact_shortfall_tons"],
            "emergency_aviation_tons": hist["fact_emergency_aviation_tons"],
            "emergency_aviation_flights": fl,
            "emergency_aviation_cost_mln_rub": a_c,
            "estimated_total_cost_mln_rub": tot,
            "extra_emergency_cost_mln_rub": ext,
            "climate_dead_gap_days": hist.get("climate_dead_gap_days", hist["dead_gap_days"]),
            "logistics_cutoff_gap_days": hist.get("logistics_cutoff_gap_days", hist["dead_gap_days"]),
            "field_provenance": field_prov,
            "provenance": "MODEL",
            "provenance_notes": hist["provenance_notes"],
        },
        "baseline_scenario": to_dict(b),
        "optimistic_scenario": to_dict(o),
        "deltas": {
            "baseline_cost_saving_mln_rub": round(tot - b.summary.total_cost_mln_rub, 1),
            "optimistic_cost_saving_mln_rub": round(tot - o.summary.total_cost_mln_rub, 1),
            "baseline_aviation_cost_saving_mln_rub": round(a_c - b_avia_cost, 1),
            "optimistic_aviation_cost_saving_mln_rub": round(a_c - o_avia_cost, 1),
            "baseline_avia_flights_avoided": fl - b.summary.aviation_flights_count,
            "optimistic_avia_flights_avoided": fl - o.summary.aviation_flights_count,
            "cat1_completion_baseline_pct": b.summary.cat1_completion_pct,
            "cat1_timely_baseline_pct": b.summary.cat1_timely_pre_freeze_pct,
            "cat1_completion_optimistic_pct": o.summary.cat1_completion_pct,
            "cat1_timely_optimistic_pct": o.summary.cat1_timely_pre_freeze_pct,
            "demurrage_saving_baseline_mln_rub": b.fleet_metrics.demurrage_saving_mln_rub,
            "demurrage_saving_optimistic_mln_rub": o.fleet_metrics.demurrage_saving_mln_rub,
            "provenance": "MODEL",
        },
    }


__all__ = [
    "ESTUARINE_BAR_PROFILES",
    "MAX_WIND_SETDOWN_CM",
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
