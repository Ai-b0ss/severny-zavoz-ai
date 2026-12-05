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

import math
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
)
from solver.models import (
    WATER_VESSEL_MEASURES,
    CorporateFleetMetrics,
    CounterfactualReport,
    NodeRiskProfile,
    RejectedMeasure,
    RerouteAction,
    ReroutePlan,
    RerouteRequest,
    RerouteSummary,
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
        eff_depth = int(
            fc_node.get("forecast_min_depth_cm", max(0, ref_min_depth - req.water_drop_cm))
        )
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
        p50_shift = (eff_depth - int(orig_p50)) if orig_p50 is not None else 0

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

        if raw_p10 is not None and 0 <= int(raw_p10) <= eff_depth:
            p10_spread = (eff_depth - int(raw_p10)) * dzz_sigma_mult
            depth_p10 = max(0, int(round(eff_depth - p10_spread)))
            sigma_fallback = max(4.0, (eff_depth - int(raw_p10)) / 1.28155)
        else:
            sigma_fallback = max(4.0, eff_depth * 0.10)
            depth_p10 = max(0, int(round(eff_depth - 1.28155 * sigma_fallback * dzz_sigma_mult)))

        if raw_p05 is not None and 0 <= int(raw_p05) <= eff_depth:
            spread_p05 = (eff_depth - int(raw_p05)) * dzz_sigma_mult
            depth_p05 = max(0, int(round(eff_depth - spread_p05)))
            return_depth_basis = "p05_conformal"
        else:
            depth_p05 = max(0, int(round(eff_depth - 1.64485 * sigma_fallback * dzz_sigma_mult)))
            return_depth_basis = "p10_fallback"

        if raw_p02 is not None and 0 <= int(raw_p02) <= eff_depth:
            spread_p02 = (eff_depth - int(raw_p02)) * dzz_sigma_mult
            depth_p02 = max(0, min(depth_p05, int(round(eff_depth - spread_p02))))
        else:
            depth_p02 = max(0, min(depth_p05, int(round(eff_depth - 2.05375 * sigma_fallback * dzz_sigma_mult))))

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
        anchor_depth = max(ref_min_depth, eff_depth + req.water_drop_cm)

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
                rc = "STORM_SURGE_BLOCKED" if storm_surge_cm > 0 else "EMPTY_RETURN_DRAFT_BLOCKED"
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
                            f"{f', сгон −{storm_surge_cm} см' if storm_surge_cm > 0 else ''}) "
                            f"< порожней осадки баржи с УКЦ {lgt_empty_req} см."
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
    }
    return contexts, rejected, params


def _solve_milp_and_duals(
    region: dict[str, Any],
    req: RerouteRequest,
    contexts: list[_NodeContext],
    fleet: dict[str, dict[str, Any]],
    params: dict[str, Any],
    extract_duals: bool,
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
    avia_cap = params["avia_cap"]
    std_cap = params["std_cap"]
    lgt_cap = params["lgt_cap"]

    # Costs in thousand RUB per ton (clean numerical scaling for HiGHS)
    c_acc_std = float(river_std["tariff_rub_per_ton"]) * (1.0 + accel_premium) / 1000.0
    c_acc_sh = float(lighterage["tariff_rub_per_ton"]) * (1.0 + accel_premium) / 1000.0
    c_realloc = float(river_std["tariff_rub_per_ton"]) * (1.0 + accel_premium * 0.5) / 1000.0
    c_lgt = float(lighterage["tariff_rub_per_ton"]) / 1000.0
    c_win = float(winter_road["tariff_rub_per_ton"]) / 1000.0
    c_avia = float(aviation["tariff_rub_per_ton"]) / 1000.0
    c_unmet_1 = c_avia * 50.0
    c_unmet_2 = unmet_c2_pen / 1000.0

    # Carrier standard fleet vessel-days ceiling
    carrier_cfg = region.get("carrier", {})
    n_vessels = max(1, int(carrier_cfg.get("affected_vessels_count", 15)))
    max_nav_win = max((ctx.nav_window for ctx in contexts), default=30)
    max_std_vessel_days = float(n_vessels) * max(float(req.early_warning_days) * 2.0, float(max_nav_win))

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
        c_vec[b + _V_WIN_1] = c_win
        c_vec[b + _V_WIN_2] = c_win
        c_vec[b + _V_AV_1] = c_avia
        c_vec[b + _V_UNMET_1] = c_unmet_1
        c_vec[b + _V_UNMET_2] = c_unmet_2
        c_vec[b + _V_F_AV] = 0.001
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
        ub[b + _V_ACC_STD] = s1 if (ctx.std_accel_ok and acc_cap_tons > 0) else 0.0
        ub[b + _V_ACC_SH] = (
            min(s1, lgt_seasonal_cap * 0.50)
            if (ctx.sh_accel_ok and acc_cap_tons > 0)
            else 0.0
        )
        ub[b + _V_REALLOC] = s1 if ctx.realloc_ok else 0.0
        ub[b + _V_LGT_1] = s1 if ctx.lgt_ok else 0.0
        ub[b + _V_LGT_2] = round(s2 * ctx.theta_2, 4) if ctx.lgt_ok else 0.0
        ub[b + _V_WIN_1] = s1 if req.allow_winter_road else 0.0
        ub[b + _V_WIN_2] = s2 if req.allow_winter_road else 0.0
        ub[b + _V_AV_1] = s1
        ub[b + _V_UNMET_1] = s1
        ub[b + _V_UNMET_2] = s2
        ub[b + _V_F_AV] = float(math.ceil(s1 / avia_cap) + 1) if s1 > 0 else 0.0
        ub[b + _V_V_LGT] = (
            float(math.ceil((s1 + s2) / max(1.0, ctx.lgt_eff_cap_tons)) + 1)
            if (ctx.lgt_ok and (s1 + s2) > 0)
            else 0.0
        )
        ub[b + _V_V_ACC] = (
            float(math.ceil(acc_cap_tons / max(1.0, lgt_cap)) + 1)
            if (ctx.sh_accel_ok and acc_cap_tons > 0)
            else 0.0
        )
        ub[b + _V_V_STD] = (
            float(math.ceil(acc_cap_tons / max(1.0, std_cap)) + 1)
            if (ctx.std_accel_ok and acc_cap_tons > 0)
            else 0.0
        )
        ub[b + _V_V_REALLOC] = (
            float(math.ceil(s1 / max(1.0, std_cap)) + 1)
            if (ctx.realloc_ok and s1 > 0)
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
        if ctx.lgt_ok and ctx.theta_1 > 0.0:
            _add_row(
                {
                    b + _V_LGT_1: 1.0,
                    b + _V_ACC_STD: ctx.theta_1,
                    b + _V_ACC_SH: ctx.theta_1,
                    b + _V_REALLOC: ctx.theta_1,
                },
                -np.inf,
                ctx.theta_1 * s1,
            )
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

    A_mat = np.vstack(rows_a)
    res = milp(
        c=c_vec,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A_mat, np.asarray(rows_lb), np.asarray(rows_ub)),
        options={"presolve": True, "mip_rel_gap": 1e-6},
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
        )

    return allocations, meta, lp_duals


def _extract_lp_shadow_prices(
    contexts: list[_NodeContext],
    req: RerouteRequest,
    params: dict[str, Any],
    costs: tuple[float, float, float, float, float, float, float, float],
    max_std_vessel_days: float,
) -> dict[str, Any] | None:
    """Solve continuous LP relaxation via HiGHS simplex to extract exact marginal duals."""
    c_acc_std, c_acc_sh, c_realloc, c_lgt, c_win, c_avia, c_unmet_1, c_unmet_2 = costs
    alpha = params["cat1_avia_share"]
    accel_share_cap = params["accel_share_cap"]
    lgt_seasonal_cap = params["lgt_seasonal_cap"]
    std_cap = params["std_cap"]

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
        c_lp[b + _V_WIN_1] = c_win
        c_lp[b + _V_WIN_2] = c_win
        c_lp[b + _V_AV_1] = c_avia
        c_lp[b + _V_UNMET_1] = c_unmet_1
        c_lp[b + _V_UNMET_2] = c_unmet_2

        bounds_lp[b + _V_ACC_STD] = (0.0, s1 if (ctx.std_accel_ok and acc_cap_tons > 0) else 0.0)
        bounds_lp[b + _V_ACC_SH] = (
            0.0,
            min(s1, lgt_seasonal_cap * 0.50) if (ctx.sh_accel_ok and acc_cap_tons > 0) else 0.0,
        )
        bounds_lp[b + _V_REALLOC] = (0.0, s1 if ctx.realloc_ok else 0.0)
        bounds_lp[b + _V_LGT_1] = (0.0, s1 if ctx.lgt_ok else 0.0)
        bounds_lp[b + _V_LGT_2] = (0.0, round(s2 * ctx.theta_2, 4) if ctx.lgt_ok else 0.0)
        bounds_lp[b + _V_WIN_1] = (0.0, s1 if req.allow_winter_road else 0.0)
        bounds_lp[b + _V_WIN_2] = (0.0, s2 if req.allow_winter_road else 0.0)
        bounds_lp[b + _V_AV_1] = (0.0, s1)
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

        if ctx.lgt_ok and ctx.theta_1 > 0.0:
            r_lgt1 = np.zeros(n_vars, dtype=np.float64)
            r_lgt1[b + _V_LGT_1] = 1.0
            r_lgt1[b + _V_ACC_STD] = ctx.theta_1
            r_lgt1[b + _V_ACC_SH] = ctx.theta_1
            r_lgt1[b + _V_REALLOC] = ctx.theta_1
            ub_rows.append(r_lgt1)
            ub_rhs.append(ctx.theta_1 * s1)
            ub_meta.append(("lgt1_cap", i))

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
    rem_lgt = params["lgt_seasonal_cap"]
    alpha = params["cat1_avia_share"]
    accel_cap = params["accel_share_cap"]
    avia_cap = params["avia_cap"]
    std_cap = params["std_cap"]
    lgt_cap = params["lgt_cap"]

    out: list[dict[str, float]] = []
    for ctx in contexts:
        c1_rem = ctx.c1_sf
        c2_rem = ctx.c2_sf
        acc_std = acc_sh = lgt_1 = lgt_2 = win_1 = win_2 = av_1 = unmet_2 = 0.0

        if c1_rem > 0 and accel_cap > 0:
            want = c1_rem * accel_cap
            if ctx.std_accel_ok:
                acc_std = want
            elif ctx.sh_accel_ok:
                acc_sh = min(want, rem_lgt * 0.5)
                rem_lgt = max(0.0, rem_lgt - acc_sh)
            c1_rem = max(0.0, c1_rem - acc_std - acc_sh)

        if ctx.lgt_ok and rem_lgt > 0:
            if c1_rem > 0:
                lgt_1 = min(c1_rem, rem_lgt, c1_rem * ctx.theta_1)
                rem_lgt = max(0.0, rem_lgt - lgt_1)
                c1_rem = max(0.0, c1_rem - lgt_1)
            if c2_rem > 0 and rem_lgt > 0:
                lgt_2 = min(c2_rem, rem_lgt, c2_rem * ctx.theta_2)
                rem_lgt = max(0.0, rem_lgt - lgt_2)
                c2_rem = max(0.0, c2_rem - lgt_2)

        if c1_rem > 0:
            if req.allow_winter_road:
                av_1 = c1_rem * alpha
                win_1 = c1_rem - av_1
            else:
                av_1 = c1_rem

        if c2_rem > 0:
            if req.allow_winter_road:
                win_2 = c2_rem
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
    lgt_cap = params["lgt_seasonal_cap"]
    shallow_barge_total = round(summary.lighterage_tons + max(0.0, float(acc_shallow_tons)), 1)
    if shallow_barge_total > lgt_cap + 1.0:
        breaches.append(f"lighterage_cap_exceeded:{shallow_barge_total}>{lgt_cap}")

    # 5. Finite non-negative numeric sanity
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
    raw_allocs, milp_meta, lp_duals = _solve_milp_and_duals(
        region=region,
        req=req,
        contexts=contexts,
        fleet=fleet,
        params=params,
        extract_duals=include_explain,
    )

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
        if wt_c1 > 0.0 and (wt_c1 + av_c1) > 0.0:
            min_av_needed = round((wt_c1 + av_c1) * alpha, 1)
            if av_c1 + 1e-6 < min_av_needed:
                shift = min(wt_c1, round(min_av_needed - av_c1, 1))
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
            actions.append(
                RerouteAction(
                    node_id=ctx.node_id,
                    node_name=ctx.node_name,
                    river=ctx.river,
                    measure_type="UNMET_DEMAND",
                    measure_label_ru="Недопоставка 2-й кат. (запрет зимника — штраф/экстренная замена)",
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
                    explanation_ru=(
                        f"При запрете автозимника {_fmt_num(unm_c2)} т грузов 2-й категории "
                        f"остаются недовезёнными рекой; расчётный ущерб и экстренное замещение "
                        f"составляют {_fmt_num(penalty, 1)} млн ₽ ({_fmt_num(unmet_cat2_penalty)} ₽/т)."
                    ),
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

    return plan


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
    if with_counterfactuals:
        cf_report = compute_counterfactuals(
            region, req, forecast=fc, base_plan=plan
        )
        plan = plan.model_copy(update={"counterfactuals": cf_report.levers})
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
    "compare_2026_retrospective",
    "compute_counterfactuals",
    "compute_shadow_prices",
    "solve_reroute",
]
