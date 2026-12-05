"""Deterministic seeded property-based stress, perturbation & invariant mutation tests.

Verifies HARD physical, mathematical, and legal invariants across 48+ randomized
parameter combinations spanning Yakutia, Evenkia, and unseen synthetic Arctic river
topologies, plus 100% mutant-kill invariant mutation tests:
  a) Draft / UKC safety (outbound loaded + conformal empty return + zero blocked dispatch)
  b) Zero unmet Cat-1 demand (411-FZ priority whenever feasible under mode capacity)
  c) Conservation of mass (global, per-node, per-cargo-class, mode totals, seasonal cap)
  d) Non-negative finite costs & tonnages (zero NaN/Inf anywhere in serialized plan)
  e) Deterministic reproducibility (identical inputs -> bit-identical JSON & SHA-256 digest)
  f) Legal / KII compliance (fgis_write_back == False, pdn_152fz_processed == False)
  g) Invariant mutation tests (corrupt valid plans/payloads -> verifier & guards catch 100%)
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.dropin_region import clear_dynamic_regions
from backend.main import app
from backend.stress_test import StressTestRequest, run_stress_test
from ml.forecast_model import build_region_forecast
from solver.models import (
    WATER_VESSEL_MEASURES,
    RerouteAction,
    ReroutePlan,
    RerouteRequest,
    RerouteSummary,
    SolverDiagnostics,
    to_dict,
)
from solver.optimizer import _build_diagnostics, _decision_date, solve_reroute
from solver.rolling import get_already_delivered


def _fleet_map(region: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {f["type"]: f for f in region["fleet"]}


def _unmet_cat1_without_cat2(
    region: dict[str, Any], request: RerouteRequest, forecast: dict[str, Any]
) -> float:
    """Проверяет доступную мощность с тем же прогнозом и остатком спроса кат. 1."""
    from solver.lp_engine import optimize
    from solver.optimizer import _ensure_route_forecast
    from solver.rolling import get_already_used_lighterage_tons

    decision = _decision_date(region, request)
    dated_forecast = _ensure_route_forecast(region, request, forecast, decision)
    delivered, _ = get_already_delivered(region, decision)
    residual = {
        (node["id"], 1): max(0.0, float(node["demand_cat1_tons"]) - delivered.get((node["id"], 1), 0.0))
        for node in region["nodes"]
    }
    residual.update({(node["id"], 2): 0.0 for node in region["nodes"]})
    lighterage = _fleet_map(region)["LIGHTERAGE_BARGE"].get("max_seasonal_capacity_tons")
    lighterage_remaining = (
        max(0.0, float(lighterage) - get_already_used_lighterage_tons(region, decision))
        if lighterage is not None else None
    )
    result = optimize(
        region, dated_forecast, decision, allow_lighterage=request.allow_lighterage,
        allow_winter_road=request.allow_winter_road, demand_override=residual,
        lighterage_cap_override=lighterage_remaining,
        excluded_actions=request.excluded_actions, node_caps=request.node_caps,
    )
    return sum(shipment.tons for shipment in result.shipments if shipment.mode == "UNMET_DEMAND")


ROOT = Path(__file__).resolve().parent.parent
REGIONS_PATH = ROOT / "data" / "regions_2026.json"
PROPERTY_SEED = 20260411


def _load_builtin_regions() -> dict[str, dict[str, Any]]:
    raw = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    return {r["region_id"]: r for r in raw["regions"]}


def _plan_digest(plan: ReroutePlan) -> str:
    canonical = json.dumps(to_dict(plan), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _find_non_finite_values(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, bool):
        return bad
    if isinstance(obj, float) and not math.isfinite(obj):
        bad.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_non_finite_values(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            bad.extend(_find_non_finite_values(v, f"{path}[{idx}]"))
    return bad


def verify_plan_invariants(
    plan: ReroutePlan,
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any],
) -> list[str]:
    """Fail-closed invariant verifier returning list of violation strings ([] == PASS)."""
    violations: list[str] = []
    s = plan.summary
    diag = plan.solver_diagnostics

    # 1. Strict finiteness across the entire serialized payload
    non_finite = _find_non_finite_values(to_dict(plan))
    if non_finite:
        violations.append(f"non_finite_values:{non_finite[:5]}")

    # 2. Non-negative costs & tonnages on summary and fleet metrics
    for fname in (
        "total_planned_tons",
        "delivered_tons",
        "unmet_tons",
        "unmet_cat2_tons",
        "cat1_planned_tons",
        "cat1_delivered_tons",
        "cat1_timely_pre_freeze_tons",
        "transport_cost_mln_rub",
        "unmet_penalty_mln_rub",
        "total_cost_mln_rub",
        "accelerated_river_tons",
        "reallocated_vessel_tons",
        "lighterage_tons",
        "winter_road_tons",
        "aviation_tons",
    ):
        val = float(getattr(s, fname))
        if not math.isfinite(val) or val < 0.0:
            violations.append(f"negative_or_nonfinite_summary.{fname}:{val}")

    if s.aviation_flights_count < 0:
        violations.append(f"negative_aviation_flights:{s.aviation_flights_count}")
    if abs((s.transport_cost_mln_rub + s.unmet_penalty_mln_rub + s.risk_penalty_mln_rub) - s.total_cost_mln_rub) > 0.25:
        violations.append(
            f"cost_sum_mismatch:{s.transport_cost_mln_rub}+{s.unmet_penalty_mln_rub}+{s.risk_penalty_mln_rub}!={s.total_cost_mln_rub}"
        )
    if plan.fleet_metrics.saved_vessel_days < 0.0 or plan.fleet_metrics.demurrage_saving_mln_rub < 0.0:
        violations.append("negative_fleet_metrics")
    if not (0.0 <= plan.fleet_metrics.fleet_load_factor_pct <= 100.0):
        violations.append(f"invalid_load_factor:{plan.fleet_metrics.fleet_load_factor_pct}")

    # 3. Draft / UKC safety + zero groundings + zero unsafe blocked river dispatch
    fleet = _fleet_map(region)
    ukc_cm = int(region.get("navigation_constraints", {}).get("under_keel_clearance_cm", 15))
    std_fleet = fleet["RIVER_STANDARD"]
    lgt_fleet = fleet["LIGHTERAGE_BARGE"]
    std_draft = int(std_fleet["draft_loaded_cm"])
    std_hull = int(std_fleet.get("draft_hull_cm", max(0, std_draft - ukc_cm)))
    std_empty = int(std_fleet.get("draft_empty_cm", max(60, std_draft // 2)))
    lgt_draft = int(lgt_fleet["draft_loaded_cm"])
    lgt_hull = int(lgt_fleet.get("draft_hull_cm", max(0, lgt_draft - ukc_cm)))
    lgt_empty = int(lgt_fleet.get("draft_empty_cm", max(50, lgt_draft // 2)))
    lgt_seasonal_cap = float(lgt_fleet.get("max_seasonal_capacity_tons", 1e9))

    if s.groundings_count != 0:
        violations.append(f"summary_groundings_nonzero:{s.groundings_count}")
    if diag is None:
        violations.append("missing_solver_diagnostics")
    else:
        if diag.groundings_count != 0:
            violations.append(f"diagnostics_groundings_nonzero:{diag.groundings_count}")
        if diag.mandate_guard_passed is not True:
            violations.append(f"mandate_guard_failed:{diag.mandate_guard_breaches}")
        if diag.mass_balance_error_tons > 0.25:
            violations.append(f"diagnostics_mass_balance_error:{diag.mass_balance_error_tons}")

    risk_by_node = {rp.node_id: rp for rp in plan.risk_profile}
    known_nodes = {str(n["id"]) for n in region.get("nodes", [])}

    acc_shallow_tons = 0.0
    for idx, act in enumerate(plan.actions):
        if act.node_id not in known_nodes:
            violations.append(f"phantom_node_action[{idx}]:{act.node_id}")
        if not math.isfinite(act.tons) or act.tons <= 0.0:
            violations.append(f"nonpositive_action_tons[{idx}]:{act.tons}")
        if not math.isfinite(act.cost_mln_rub) or act.cost_mln_rub < 0.0:
            violations.append(f"negative_action_cost[{idx}]:{act.cost_mln_rub}")
        if act.lead_time_days < 0 or act.voyages_count < 0:
            violations.append(f"negative_action_counters[{idx}]")

        if act.measure_type in WATER_VESSEL_MEASURES or act.required_draft_cm > 0:
            if act.required_draft_cm <= 0:
                violations.append(f"missing_required_draft[{idx}]:{act.measure_type}")
            if act.physical_depth_cm < act.required_draft_cm:
                violations.append(
                    f"outbound_draft_violation[{idx}]:{act.node_id}:{act.physical_depth_cm}<{act.required_draft_cm}"
                )
            if act.required_empty_draft_cm <= 0:
                violations.append(f"missing_required_empty_draft[{idx}]:{act.measure_type}")
            if act.return_depth_cm < act.required_empty_draft_cm:
                violations.append(
                    f"empty_return_draft_violation[{idx}]:{act.node_id}:{act.return_depth_cm}<{act.required_empty_draft_cm}"
                )
            if act.under_keel_clearance_cm != ukc_cm:
                violations.append(f"ukc_mismatch[{idx}]:{act.under_keel_clearance_cm}!={ukc_cm}")

            rp = risk_by_node.get(act.node_id)
            if act.measure_type == "LIGHTERAGE":
                if act.required_draft_cm < lgt_empty + ukc_cm:
                    violations.append(f"lgt_ukc_margin_breach[{idx}]:{act.required_draft_cm}<{lgt_empty + ukc_cm}")
                if act.required_empty_draft_cm < lgt_empty + ukc_cm:
                    violations.append(f"lgt_empty_ukc_breach[{idx}]")
                if rp is not None and (
                    rp.depth_p50_cm < rp.lgt_empty_req_cm or rp.lgt_return_depth_cm < rp.lgt_empty_req_cm
                ):
                    violations.append(f"blocked_river_lighterage_dispatched[{idx}]:{act.node_id}")
            elif act.measure_type == "REALLOCATE_VESSEL":
                if act.required_draft_cm < std_empty + ukc_cm:
                    violations.append(f"realloc_ukc_margin_breach[{idx}]")
            elif act.measure_type == "ACCELERATE_RIVER":
                if act.required_draft_cm == lgt_draft and lgt_draft < std_draft:
                    acc_shallow_tons += act.tons
                if rp is not None:
                    min_loaded = min(rp.std_loaded_req_cm, rp.lgt_loaded_req_cm)
                    min_empty = min(rp.std_empty_req_cm, rp.lgt_empty_req_cm)
                    if rp.normal_depth_cm < min_loaded or rp.accel_return_depth_cm < min_empty:
                        violations.append(f"blocked_river_accelerate_dispatched[{idx}]:{act.node_id}")

    # 4. Excluded action / disabled mode compliance
    if not req.allow_lighterage:
        if s.lighterage_tons > 0.0 or any(a.measure_type == "LIGHTERAGE" for a in plan.actions):
            violations.append(f"disabled_lighterage_used:{s.lighterage_tons}")
    if not req.allow_winter_road:
        if s.winter_road_tons > 0.0 or any(a.measure_type == "WINTER_ROAD" for a in plan.actions):
            violations.append(f"disabled_winter_road_used:{s.winter_road_tons}")

    # Свободная ёмкость зимника не заменяет авиацию для скоропортящейся части кат. 1.
    unmet_cat1 = sum(a.tons for a in plan.actions if a.measure_type == "UNMET_DEMAND" and a.cargo_category == 1)
    if s.cat1_planned_tons > 0.0:
        expected_pct = 100.0 * s.cat1_delivered_tons / s.cat1_planned_tons
        if abs(s.cat1_completion_pct - expected_pct) > 0.01 or s.cat1_completion_pct > 100.0:
            violations.append(f"cat1_completion_mismatch:{s.cat1_completion_pct}!={expected_pct}")
        if abs(s.cat1_delivered_tons + unmet_cat1 - s.cat1_planned_tons) > 0.5:
            violations.append(f"cat1_tons_short:{s.cat1_delivered_tons}+{unmet_cat1}!={s.cat1_planned_tons}")
        if unmet_cat1 > 0.5:
            if plan.solver_diagnostics.dead_gap_cat1_protected:
                violations.append(f"cat1_shortage_marked_protected:{unmet_cat1}")
            without_cat2 = _unmet_cat1_without_cat2(region, req, forecast)
            if unmet_cat1 > without_cat2 + 0.5:
                violations.append(f"cat1_priority_breach:{unmet_cat1}>{without_cat2}")

    # 6. Conservation of mass (global, mode sums, seasonal cap, and per-node per-category)
    expected_planned = round(
        sum(float(n["demand_cat1_tons"]) + float(n["demand_cat2_tons"]) for n in region["nodes"]),
        1,
    )
    if abs(s.total_planned_tons - expected_planned) > 0.5:
        violations.append(f"planned_tons_mismatch:{s.total_planned_tons}!={expected_planned}")
    if abs((s.delivered_tons + s.unmet_tons) - s.total_planned_tons) > 0.5:
        violations.append(
            f"global_mass_conservation:{s.delivered_tons}+{s.unmet_tons}!={s.total_planned_tons}"
        )

    mode_pairs = (
        (("ACCELERATE_RIVER", "PARTIAL_LOAD"), s.accelerated_river_tons),
        (("REALLOCATE_VESSEL",), s.reallocated_vessel_tons),
        (("LIGHTERAGE",), s.lighterage_tons),
        (("WINTER_ROAD",), s.winter_road_tons),
        (("AVIATION_LAST_RESORT",), s.aviation_tons),
        (("UNMET_DEMAND",), s.unmet_tons),
    )
    for mtypes, summary_val in mode_pairs:
        act_sum = round(sum(a.tons for a in plan.actions if a.measure_type in mtypes), 1)
        if abs(act_sum - summary_val) > 0.5:
            violations.append(f"mode_sum_mismatch:{mtypes[0]}:actions={act_sum}!=summary={summary_val}")

    if round(s.lighterage_tons + acc_shallow_tons, 1) > lgt_seasonal_cap + 1.0:
        violations.append(
            f"lighterage_seasonal_cap_exceeded:{s.lighterage_tons + acc_shallow_tons:.1f}>{lgt_seasonal_cap}"
        )

    # Exact per-node, per-cargo-class mass conservation: pre-decision delivered + actions == demand
    decision = _decision_date(region, req)
    already_delivered, _ = get_already_delivered(region, decision)
    actions_by_node_cat: dict[tuple[str, int], float] = {}
    for act in plan.actions:
        key = (act.node_id, int(act.cargo_category))
        actions_by_node_cat[key] = actions_by_node_cat.get(key, 0.0) + act.tons

    for nd in region["nodes"]:
        nid = str(nd["id"])
        for cat in (1, 2):
            orig = float(nd[f"demand_cat{cat}_tons"])
            pre = min(orig, max(0.0, float(already_delivered.get((nid, cat), 0.0))))
            act_t = actions_by_node_cat.get((nid, cat), 0.0)
            if abs((pre + act_t) - orig) > 0.5:
                violations.append(
                    f"node_cat{cat}_mass_balance:{nid}:{pre:.1f}+{act_t:.1f}!={orig:.1f}"
                )

    return violations


def verify_legal_payload_invariants(payload: dict[str, Any]) -> list[str]:
    """Fail-closed legal & KII boundary verifier for export-contract payloads."""
    violations: list[str] = []
    if payload.get("deployment_mode") != "STANDALONE_SHADOW_MODE":
        violations.append(f"invalid_deployment_mode:{payload.get('deployment_mode')!r}")
    if payload.get("fgis_modification_required") is not False:
        violations.append(f"fgis_modification_required:{payload.get('fgis_modification_required')!r}")

    sb = payload.get("security_boundaries")
    if not isinstance(sb, dict):
        violations.append("missing_security_boundaries")
    else:
        if sb.get("fgis_write_back") is not False:
            violations.append(f"fgis_write_back_violation:{sb.get('fgis_write_back')!r}")
        if sb.get("pdn_152fz_processed") is not False:
            violations.append(f"pdn_152fz_violation:{sb.get('pdn_152fz_processed')!r}")
        if sb.get("offline_capable") is not True:
            violations.append(f"offline_capable_violation:{sb.get('offline_capable')!r}")

    ic = payload.get("input_contract")
    if not isinstance(ic, dict) or ic.get("closed_government_data_required") is not False:
        violations.append("closed_gov_data_violation")

    roadmap = payload.get("shadow_mode_roadmap")
    if not isinstance(roadmap, list) or not roadmap:
        violations.append("missing_shadow_mode_roadmap")
    else:
        for idx, stage in enumerate(roadmap):
            if not isinstance(stage, dict):
                violations.append(f"invalid_roadmap_stage[{idx}]")
                continue
            if stage.get("fgis_write") is not False:
                violations.append(f"roadmap_fgis_write_violation[{idx}]")
            if stage.get("pdn_152fz") is not False:
                violations.append(f"roadmap_pdn_violation[{idx}]")

    return violations


def _generate_perturbed_builtin_case(
    rng: random.Random,
    base_region: dict[str, Any],
    case_idx: int,
) -> tuple[dict[str, Any], RerouteRequest]:
    """Create a deterministic randomized perturbation of a built-in region and request."""
    reg = copy.deepcopy(base_region)
    reg["region_id"] = f"{base_region['region_id']}_rand_{case_idx}"

    # Perturb carrier vessel budget
    reg["carrier"]["affected_vessels_count"] = rng.randint(2, 40)
    reg["carrier"]["daily_operating_cost_rub"] = rng.randint(150_000, 350_000)

    # Perturb navigation constraints
    nav = reg["navigation_constraints"]
    ukc = rng.choice([10, 15, 20])
    nav["under_keel_clearance_cm"] = ukc
    nav["accelerate_cost_premium_pct"] = round(rng.uniform(5.0, 28.0), 1)
    nav["cat1_perishable_aviation_share"] = round(rng.uniform(0.01, 0.15), 3)
    nav["unmet_cat2_penalty_rub_per_ton"] = float(rng.randint(80_000, 200_000))

    # Perturb fleet capacities, drafts & unit tariffs
    for f in reg["fleet"]:
        ftype = f["type"]
        mult_tariff = rng.uniform(0.7, 1.5)
        f["tariff_rub_per_ton"] = round(float(f["tariff_rub_per_ton"]) * mult_tariff, 1)
        if ftype == "RIVER_STANDARD":
            hull = int(f.get("draft_hull_cm", int(f["draft_loaded_cm"]) - 15))
            f["draft_hull_cm"] = hull
            f["draft_loaded_cm"] = hull + ukc
            f["capacity_tons"] = round(float(f["capacity_tons"]) * rng.uniform(0.6, 1.4), 1)
        elif ftype == "LIGHTERAGE_BARGE":
            hull = int(f.get("draft_hull_cm", int(f["draft_loaded_cm"]) - 15))
            f["draft_hull_cm"] = hull
            f["draft_loaded_cm"] = hull + ukc
            f["capacity_tons"] = round(float(f["capacity_tons"]) * rng.uniform(0.5, 1.5), 1)
            # Include tight and zero seasonal budget caps to stress fleet capacity constraint
            cap_mode = rng.choice(["zero", "tight", "normal", "abundant"])
            base_cap = float(f.get("max_seasonal_capacity_tons", 5000.0))
            if cap_mode == "zero":
                f["max_seasonal_capacity_tons"] = 0.0
            elif cap_mode == "tight":
                f["max_seasonal_capacity_tons"] = round(base_cap * rng.uniform(0.05, 0.25), 1)
            elif cap_mode == "normal":
                f["max_seasonal_capacity_tons"] = round(base_cap * rng.uniform(0.5, 1.2), 1)
            else:
                f["max_seasonal_capacity_tons"] = round(base_cap * rng.uniform(2.0, 4.0), 1)
        elif ftype == "AVIATION_AN26":
            f["cost_per_flight_rub"] = round(float(f["tariff_rub_per_ton"]) * float(f["capacity_tons"]), 0)
            f["max_daily_flights"] = rng.randint(1, 8)

    # Perturb node demands, baseline deliveries, and depths
    tot_planned = 0.0
    tot_deliv = 0.0
    for nd in reg["nodes"]:
        c1 = round(float(nd["demand_cat1_tons"]) * rng.uniform(0.25, 1.6), 1)
        c2 = round(float(nd["demand_cat2_tons"]) * rng.uniform(0.0, 1.6), 1)
        deliv_ratio = rng.uniform(0.35, 0.95)
        dc1 = round(c1 * deliv_ratio, 1)
        dc2 = round(c2 * deliv_ratio, 1)
        nd["demand_cat1_tons"] = c1
        nd["demand_cat2_tons"] = c2
        nd["delivered_fact_cat1_tons"] = dc1
        nd["delivered_fact_cat2_tons"] = dc2
        nd["delivered_fact_tons"] = round(dc1 + dc2, 1)
        depth_delta = rng.randint(-40, 40)
        nd["normal_depth_cm"] = max(120, int(nd["normal_depth_cm"]) + depth_delta)
        nd["fact_2026_min_depth_cm"] = max(
            60,
            min(nd["normal_depth_cm"], int(nd["fact_2026_min_depth_cm"]) + depth_delta),
        )
        tot_planned += c1 + c2
        tot_deliv += dc1 + dc2

    reg["planned_tons"] = round(tot_planned, 1)
    reg["delivered_fact_tons"] = round(tot_deliv, 1)
    reg["fact_completion_pct"] = round((tot_deliv / tot_planned) * 100.0, 1) if tot_planned else 0.0

    req = RerouteRequest(
        water_drop_cm=rng.choice([0, 5, 10, 15, 25, 40, 65, 95, 120]),
        early_warning_days=rng.randint(3, 14),
        storm_disruption=rng.choice([True, False]),
        allow_lighterage=rng.choice([True, True, False]),
        allow_winter_road=rng.choice([True, True, False]),
        scenario=rng.choice(["baseline"]),
    )
    return reg, req


def _generate_synthetic_network_case(
    rng: random.Random,
    case_idx: int,
) -> tuple[dict[str, Any], RerouteRequest]:
    """Generate a brand-new unseen Arctic river network topology (1..5 nodes, 1..3 rivers)."""
    n_nodes = rng.randint(1, 5)
    n_rivers = rng.randint(1, min(3, n_nodes))
    rivers = [f"Арктическая-{case_idx}-{r + 1}" for r in range(n_rivers)]
    ukc = rng.choice([10, 15, 20, 25])

    std_empty = rng.randint(85, 130)
    std_hull = std_empty + rng.randint(80, 150)
    std_loaded = std_hull + ukc

    lgt_empty = rng.randint(55, min(95, std_empty - 10))
    lgt_hull = lgt_empty + rng.randint(45, 85)
    lgt_loaded = min(std_loaded - 20, lgt_hull + ukc)
    lgt_hull = lgt_loaded - ukc

    base_lat = round(rng.uniform(62.0, 72.0), 2)
    base_lon = round(rng.uniform(85.0, 174.0), 2)
    dead_gap = rng.randint(45, 130)
    cutoff_gap = dead_gap + rng.randint(15, 65)

    nodes: list[dict[str, Any]] = []
    tot_planned = 0.0
    tot_deliv = 0.0
    for j in range(n_nodes):
        river = rivers[j % n_rivers]
        # Guarantee positive Cat-1 demand on node 0; allow zero Cat-2 or high-delivery edge cases elsewhere
        c1 = round(rng.uniform(400.0, 35_000.0), 1)
        c2 = 0.0 if (j > 0 and rng.random() < 0.25) else round(rng.uniform(100.0, 18_000.0), 1)
        deliv_share = rng.uniform(0.25, 1.0 if j > 0 else 0.85)
        dc1 = round(c1 * deliv_share, 1)
        dc2 = round(c2 * deliv_share, 1)
        norm_depth = rng.randint(lgt_loaded - 15, std_loaded + 80)
        min_depth = rng.randint(max(40, lgt_empty - 20), norm_depth)
        is_bar = (j == 0 and rng.random() < 0.5)
        nodes.append(
            {
                "id": f"synth_{case_idx}_node_{j}",
                "name": f"Узел {case_idx}-{j} ({river})",
                "river": river,
                "lat": round(max(-89.0, min(89.0, base_lat + rng.uniform(-1.5, 1.5))), 2),
                "lon": round(max(-179.0, min(179.0, base_lon + rng.uniform(-3.0, 3.0))), 2),
                "hydropost_status": rng.choice(["LIVE_ALLRIVERS", "ARCHIVED_USE_SENTINEL_AND_OPENMETEO"]),
                "normal_depth_cm": norm_depth,
                "fact_2026_min_depth_cm": min_depth,
                "limiting_shoal": f"Бар {river}" if is_bar else f"Перекат {case_idx}-{j}",
                "population": rng.randint(300, 15_000),
                "demand_cat1_tons": c1,
                "demand_cat2_tons": c2,
                "delivered_fact_tons": round(dc1 + dc2, 1),
                "delivered_fact_cat1_tons": dc1,
                "delivered_fact_cat2_tons": dc2,
                "dead_gap_days": dead_gap,
                "logistics_cutoff_gap_days": cutoff_gap,
                "river_transit_days": rng.randint(4, 18),
                "lighterage_transit_days": rng.randint(6, 22),
                "is_estuary_bar": is_bar,
                "storm_surge_cm": rng.randint(10, 35) if is_bar else 0,
                "provenance": "ASSUMPTION",
            }
        )
        tot_planned += c1 + c2
        tot_deliv += dc1 + dc2

    shortfall = max(100.0, round(tot_planned - tot_deliv, 1))
    river_tariff = float(rng.randint(14_000, 28_000))
    lgt_tariff = round(river_tariff * rng.uniform(1.4, 2.3), 1)
    win_tariff = round(lgt_tariff * rng.uniform(1.05, 1.7), 1)
    avia_tariff = round(win_tariff * rng.uniform(4.0, 12.0), 1)
    avia_cap = rng.choice([2.5, 3.95, 4.0, 6.0])
    lgt_cap_season = round(shortfall * rng.choice([0.0, 0.15, 0.45, 0.9, 2.0]), 1)

    region = {
        "region_id": f"synth_basin_{case_idx}",
        "name": f"Синтетический арктический бассейн #{case_idx}",
        "short_name": f"Синт-{case_idx}",
        "year": 2026,
        "rivers": rivers,
        "center": {"lat": base_lat, "lon": base_lon, "zoom": 5.0},
        "planned_tons": round(tot_planned, 1),
        "delivered_fact_tons": round(tot_deliv, 1),
        "fact_completion_pct": round((tot_deliv / tot_planned) * 100.0, 1) if tot_planned else 0.0,
        "sentinel_available": rng.choice([True, False]),
        "provenance": "ASSUMPTION",
        "carrier": {
            "name": f"Синтетическое пароходство #{case_idx}",
            "daily_operating_cost_rub": rng.randint(170_000, 320_000),
            "demurrage_rate_rub_per_day": rng.randint(170_000, 320_000),
            "affected_vessels_count": rng.randint(1, 30),
            "base_load_factor_pct": round(rng.uniform(75.0, 92.0), 1),
            "lighterage_load_factor_pct": round(rng.uniform(52.0, 72.0), 1),
            "notes_ru": "Синтетический профиль для property-based тестирования.",
            "provenance": "ASSUMPTION",
        },
        "navigation_constraints": {
            "under_keel_clearance_cm": ukc,
            "accelerate_cost_premium_pct": round(rng.uniform(8.0, 25.0), 1),
            "cat1_perishable_aviation_share": round(rng.uniform(0.01, 0.14), 3),
            "calm_navigation_recovery_share": round(rng.uniform(0.4, 0.85), 2),
            "unmet_cat2_penalty_rub_per_ton": round(win_tariff * rng.uniform(1.8, 3.0), 1),
            "provenance": "ASSUMPTION",
        },
        "historical_2026": {
            "summary": f"Синтетический сценарий #{case_idx}.",
            "navigation_start_date": "2026-06-05",
            "disruption_type": rng.choice(["storm_shoaling", "summer_low_water"]),
            "disruption_date": "2026-08-15",
            "disruption_label_ru": "Синтетическое обмеление",
            "storm_date": "2026-08-25" if rng.random() < 0.5 else None,
            "freeze_up_date": "2026-10-10",
            "winter_road_open_date": "2027-01-10",
            "dead_gap_days": dead_gap,
            "climate_dead_gap_days": dead_gap,
            "logistics_cutoff_gap_days": cutoff_gap,
            "fact_shortfall_tons": shortfall,
            "fact_emergency_aviation_tons": round(max(20.0, shortfall * 0.02), 1),
            "fact_emergency_aviation_flights": max(1, int(math.ceil(max(20.0, shortfall * 0.02) / avia_cap))),
            "fact_emergency_winter_road_tons": round(max(0.0, shortfall * 0.98), 1),
            "provenance_notes": "Синтетический тест.",
        },
        "nodes": nodes,
        "fleet": [
            {
                "type": "RIVER_STANDARD",
                "name": "Синтетический речной сухогруз",
                "capacity_tons": float(rng.randint(600, 2500)),
                "draft_empty_cm": std_empty,
                "draft_hull_cm": std_hull,
                "draft_loaded_cm": std_loaded,
                "tariff_rub_per_ton": river_tariff,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "LIGHTERAGE_BARGE",
                "name": "Синтетическая мелкосидящая баржа",
                "capacity_tons": float(rng.randint(200, 1000)),
                "draft_empty_cm": lgt_empty,
                "draft_hull_cm": lgt_hull,
                "draft_loaded_cm": lgt_loaded,
                "tariff_rub_per_ton": lgt_tariff,
                "max_seasonal_capacity_tons": lgt_cap_season,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "WINTER_ROAD",
                "name": "Синтетический автозимник",
                "capacity_tons": float(rng.randint(15, 35)),
                "draft_empty_cm": 0,
                "draft_loaded_cm": 0,
                "tariff_rub_per_ton": win_tariff,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "AVIATION_AN26",
                "name": "Синтетический авиамост",
                "capacity_tons": avia_cap,
                "cost_per_flight_rub": round(avia_tariff * avia_cap, 0),
                "max_daily_flights": rng.randint(2, 6),
                "draft_empty_cm": 0,
                "draft_loaded_cm": 0,
                "tariff_rub_per_ton": avia_tariff,
                "provenance": "ASSUMPTION",
            },
        ],
    }

    req = RerouteRequest(
        water_drop_cm=rng.choice([0, 10, 20, 35, 50, 80, 120]),
        early_warning_days=rng.randint(3, 14),
        storm_disruption=rng.choice([True, False]),
        allow_lighterage=rng.choice([True, True, False]),
        allow_winter_road=rng.choice([True, True, False]),
        scenario=rng.choice(["baseline"]),
    )
    return region, req


# ---------------------------------------------------------------------------
# 1. Seeded Randomized Property Tests: Built-in Perturbations (24 scenarios)
# ---------------------------------------------------------------------------


def test_property_randomized_builtin_perturbations_24_scenarios():
    """24 deterministic seeded perturbations across Yakutia & Evenkia satisfy all hard invariants."""
    rng = random.Random(PROPERTY_SEED)
    builtins = _load_builtin_regions()
    river_actions_verified = 0
    blocked_cases_seen = 0

    for idx in range(24):
        base = builtins["yakutia_2026"] if idx % 2 == 0 else builtins["evenkia_2026"]
        region, req = _generate_perturbed_builtin_case(rng, base, idx)
        fc = build_region_forecast(region, water_drop_cm=req.water_drop_cm)
        plan = solve_reroute(region, req, forecast=fc, with_counterfactuals=False)

        violations = verify_plan_invariants(plan, region, req, fc)
        assert violations == [], f"Builtin perturbation #{idx} ({region['region_id']}, {req}) failed: {violations}"

        river_actions_verified += sum(1 for a in plan.actions if a.measure_type in WATER_VESSEL_MEASURES)
        if not req.allow_lighterage or not req.allow_winter_road or req.water_drop_cm >= 65:
            blocked_cases_seen += 1

    assert river_actions_verified > 0, "Property test was vacuous: zero river actions exercised"
    assert blocked_cases_seen >= 6, "Property test under-exercised blocked/extreme stress regimes"


# ---------------------------------------------------------------------------
# 2. Seeded Randomized Property Tests: Unseen Synthetic Topologies (24 scenarios)
# ---------------------------------------------------------------------------


def test_property_randomized_synthetic_topologies_24_scenarios():
    """24 deterministic seeded unseen Arctic river topologies satisfy all hard invariants."""
    rng = random.Random(PROPERTY_SEED + 101)
    river_actions_verified = 0
    total_nodes_tested = 0

    for idx in range(24):
        region, req = _generate_synthetic_network_case(rng, idx)
        fc = build_region_forecast(region, water_drop_cm=req.water_drop_cm)
        plan = solve_reroute(region, req, forecast=fc, with_counterfactuals=False)

        violations = verify_plan_invariants(plan, region, req, fc)
        assert violations == [], f"Synthetic topology #{idx} ({region['region_id']}, {req}) failed: {violations}"

        river_actions_verified += sum(1 for a in plan.actions if a.measure_type in WATER_VESSEL_MEASURES)
        total_nodes_tested += len(region["nodes"])

    assert river_actions_verified > 0, "Synthetic topology property test exercised zero river actions"
    assert total_nodes_tested >= 50, f"Expected >= 50 synthetic nodes tested, got {total_nodes_tested}"


# ---------------------------------------------------------------------------
# 3. Seeded Randomized Live Stress-Test Perturbations (16 scenarios)
# ---------------------------------------------------------------------------


def test_property_randomized_stress_test_engine_16_scenarios():
    """16 seeded StressTestRequest combinations across Yakutia, Evenkia & synthetic basins preserve invariants."""
    rng = random.Random(PROPERTY_SEED + 202)
    builtins = _load_builtin_regions()
    synth_region, _ = _generate_synthetic_network_case(random.Random(PROPERTY_SEED + 303), 99)
    pool = [builtins["yakutia_2026"], builtins["evenkia_2026"], synth_region]

    for idx in range(16):
        region = copy.deepcopy(pool[idx % len(pool)])
        sreq = StressTestRequest(
            region_id=region["region_id"],
            depth_shift_cm=round(rng.uniform(-50.0, 30.0), 1),
            freeze_shift_days=rng.randint(-14, 14),
            aviation_tariff_pct=round(rng.uniform(-20.0, 40.0), 1),
            scenario=rng.choice(["baseline"]),
        )
        res = run_stress_test(region, sreq)

        # Zero NaN/Inf, zero groundings, non-negative costs, Cat-1 >= 99.9%, mass conservation
        assert _find_non_finite_values(res.model_dump()) == []
        assert res.groundings_count == 0
        assert res.stressed.groundings_count == 0
        assert res.total_cost_mln_rub >= 0.0
        assert res.stressed.cat1_completion_pct >= 99.9

        planned = (
            res.baseline.river_tons
            + res.baseline.winter_road_tons
            + res.baseline.aviation_tons
            + res.baseline.deficit_tons
            + res.baseline.deferred_tons
        )
        stressed_sum = (
            res.river_tons + res.winter_road_tons + res.aviation_tons + res.deficit_tons + res.deferred_tons
        )
        assert abs(stressed_sum - planned) <= 0.6, f"Stress-test #{idx} mass mismatch: {stressed_sum} vs {planned}"

        for v in res.voyages:
            assert v.tons > 0.0 and v.cost_mln_rub >= 0.0
            if v.measure_type in WATER_VESSEL_MEASURES:
                assert v.required_draft_cm > 0
                assert v.physical_depth_cm >= v.required_draft_cm


# ---------------------------------------------------------------------------
# 4. Deterministic Reproducibility (SHA-256 Digest Parity)
# ---------------------------------------------------------------------------


def test_property_deterministic_reproducibility_digests():
    """Repeated solver invocations with identical inputs produce bit-identical JSON & SHA-256 digests."""
    rng = random.Random(PROPERTY_SEED + 404)
    builtins = _load_builtin_regions()

    cases: list[tuple[dict[str, Any], RerouteRequest]] = [
        (builtins["yakutia_2026"], RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline")),
        (builtins["yakutia_2026"], RerouteRequest(water_drop_cm=25, early_warning_days=10, scenario="baseline")),
        (builtins["evenkia_2026"], RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline")),
        (builtins["evenkia_2026"], RerouteRequest(water_drop_cm=30, allow_lighterage=False, allow_winter_road=True)),
    ]
    for idx in range(8):
        cases.append(_generate_synthetic_network_case(rng, 500 + idx))

    for region, req in cases:
        fc1 = build_region_forecast(copy.deepcopy(region), water_drop_cm=req.water_drop_cm)
        fc2 = build_region_forecast(copy.deepcopy(region), water_drop_cm=req.water_drop_cm)
        p1 = solve_reroute(copy.deepcopy(region), req, forecast=fc1, with_counterfactuals=True)
        p2 = solve_reroute(copy.deepcopy(region), req, forecast=fc2, with_counterfactuals=True)

        assert _plan_digest(p1) == _plan_digest(p2), f"Non-deterministic digest for {region['region_id']}"
        assert p1.summary.total_cost_mln_rub == p2.summary.total_cost_mln_rub
        assert [to_dict(a) for a in p1.actions] == [to_dict(a) for a in p2.actions]


# ---------------------------------------------------------------------------
# 5. Legal / KII Compliance Across Built-in & Dynamic Drop-In API Payloads
# ---------------------------------------------------------------------------


def test_property_legal_kii_compliance_across_api_and_dropin():
    """fgis_write_back == False and pdn_152fz_processed == False across built-in & dropped-in basins."""
    clear_dynamic_regions()
    try:
        with TestClient(app) as client:
            # Built-in regions across multiple query perturbations
            query_variants = [
                "scenario=baseline&water_drop_cm=0&early_warning_days=14",
                "scenario=baseline&water_drop_cm=20&early_warning_days=14",
                "scenario=baseline&water_drop_cm=45&allow_lighterage=false",
                "scenario=baseline&water_drop_cm=30&allow_winter_road=false",
            ]
            for rid in ("yakutia_2026", "evenkia_2026"):
                for qs in query_variants:
                    r_exp = client.get(f"/api/regions/{rid}/export-contract?{qs}")
                    assert r_exp.status_code == 200
                    payload = r_exp.json()
                    assert verify_legal_payload_invariants(payload) == []
                    r_val = client.post("/api/validate-contract", json=payload)
                    assert r_val.status_code == 200
                    if "allow_winter_road=false" not in qs:
                        assert r_val.json()["valid"] is True

            # Dynamically dropped-in Kolyma template + synthetic 4th basin
            tpl = client.get("/api/regions/template/kolyma_2026").json()
            assert client.post("/api/regions/drop-in", json=tpl).status_code == 200
            r_k_exp = client.get("/api/regions/kolyma_2026/export-contract")
            assert r_k_exp.status_code == 200
            k_payload = r_k_exp.json()
            assert verify_legal_payload_invariants(k_payload) == []
            assert client.post("/api/validate-contract", json=k_payload).json()["valid"] is True

            # Also test /api/simulate-region + drop-in on a generated synthetic topology
            synth, _ = _generate_synthetic_network_case(random.Random(PROPERTY_SEED + 777), 88)
            synth["region_id"] = "prop_dropin_basin_88"
            for f in synth["fleet"]:
                if f["type"] == "LIGHTERAGE_BARGE" and float(f.get("max_seasonal_capacity_tons", 0.0)) <= 0.0:
                    f["max_seasonal_capacity_tons"] = 5000.0
            r_drop = client.post("/api/regions/drop-in", json=synth)
            assert r_drop.status_code == 200, r_drop.text
            r_s_exp = client.get("/api/regions/prop_dropin_basin_88/export-contract")
            assert r_s_exp.status_code == 200
            s_payload = r_s_exp.json()
            assert verify_legal_payload_invariants(s_payload) == []
            assert client.post("/api/validate-contract", json=s_payload).json()["valid"] is True
    finally:
        clear_dynamic_regions()


# ---------------------------------------------------------------------------
# 6. Invariant Mutation Tests (100% Mutant Kill Rate Across Every Guard)
# ---------------------------------------------------------------------------


def _build_valid_baseline_bundle() -> tuple[dict[str, Any], RerouteRequest, dict[str, Any], ReroutePlan]:
    region = _load_builtin_regions()["yakutia_2026"]
    req = RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline")
    fc = build_region_forecast(region, water_drop_cm=0)
    plan = solve_reroute(region, req, forecast=fc, with_counterfactuals=False)
    assert verify_plan_invariants(plan, region, req, fc) == []
    return region, req, fc, plan


def test_mutation_suite_plan_invariants_100pct_kill_rate():
    """Every single physical/mathematical plan mutation MUST be caught by verify_plan_invariants."""
    region, req, fc, base_plan = _build_valid_baseline_bundle()
    fleet = _fleet_map(region)
    lgt_cap = float(fleet["LIGHTERAGE_BARGE"]["max_seasonal_capacity_tons"])

    def _clone_plan() -> ReroutePlan:
        return base_plan.model_copy(deep=True)

    def _find_action_idx(measure_types: tuple[str, ...]) -> int:
        return next(i for i, a in enumerate(base_plan.actions) if a.measure_type in measure_types)

    lgt_idx = _find_action_idx(("LIGHTERAGE",))
    river_idx = _find_action_idx(WATER_VESSEL_MEASURES)

    # Construct 15 distinct corrupted plan mutants (using model_construct where Pydantic would already block)
    mutants: list[tuple[str, ReroutePlan, RerouteRequest, str]] = []

    # M1: Break global mass balance (delivered + unmet != total_planned)
    p = _clone_plan()
    p.summary = p.summary.model_copy(update={"delivered_tons": p.summary.delivered_tons - 500.0})
    mutants.append(("break_global_mass_balance", p, req, "global_mass_conservation"))

    # M2: Break per-node mass balance (inflate one action's tons while keeping global summary)
    p = _clone_plan()
    p.actions[lgt_idx] = p.actions[lgt_idx].model_copy(update={"tons": p.actions[lgt_idx].tons + 250.0})
    mutants.append(("break_per_node_mass_balance", p, req, "node_cat"))

    # M3: Inject phantom cargo on unknown node
    p = _clone_plan()
    phantom = p.actions[lgt_idx].model_copy(update={"node_id": "phantom_port_999"})
    p.actions.append(phantom)
    mutants.append(("inject_phantom_node_action", p, req, "phantom_node_action"))

    # M4: Inject negative action tonnage (bypass Pydantic via model_construct)
    p = _clone_plan()
    bad_act = RerouteAction.model_construct(**{**to_dict(p.actions[0]), "tons": -42.0})
    p.actions[0] = bad_act
    mutants.append(("inject_negative_action_tonnage", p, req, "nonpositive_action_tons"))

    # M5: Inject negative total cost (bypass Pydantic via model_construct)
    p = _clone_plan()
    p.summary = RerouteSummary.model_construct(**{**to_dict(p.summary), "total_cost_mln_rub": -10.5})
    mutants.append(("inject_negative_total_cost", p, req, "negative_or_nonfinite_summary.total_cost_mln_rub"))

    # M6: Inject negative action cost
    p = _clone_plan()
    p.actions[0] = RerouteAction.model_construct(**{**to_dict(p.actions[0]), "cost_mln_rub": -3.14})
    mutants.append(("inject_negative_action_cost", p, req, "negative_action_cost"))

    # M7: Inject NaN cost
    p = _clone_plan()
    p.summary = RerouteSummary.model_construct(**{**to_dict(p.summary), "total_cost_mln_rub": float("nan")})
    mutants.append(("inject_nan_cost", p, req, "non_finite_values"))

    # M8: Inject +Inf tonnage
    p = _clone_plan()
    p.actions[0] = RerouteAction.model_construct(**{**to_dict(p.actions[0]), "tons": float("inf")})
    mutants.append(("inject_inf_tonnage", p, req, "non_finite_values"))

    # M9: Violate Cat-1 completion percentage
    p = _clone_plan()
    p.summary = p.summary.model_copy(update={"cat1_completion_pct": 87.5, "cat1_delivered_tons": p.summary.cat1_planned_tons - 5000.0})
    mutants.append(("violate_cat1_completion", p, req, "cat1_completion_mismatch"))

    # M10: Inject UNMET_DEMAND action for Cat-1
    p = _clone_plan()
    unmet_c1 = RerouteAction(
        node_id=p.actions[0].node_id,
        node_name=p.actions[0].node_name,
        river=p.actions[0].river,
        measure_type="UNMET_DEMAND",
        measure_label_ru="Мутация недопоставки Кат. 1",
        cargo_category=1,
        tons=100.0,
        cost_mln_rub=50.0,
        lead_time_days=30,
        explanation_ru="Синтетическая мутация нарушения 411-ФЗ.",
    )
    p.actions.append(unmet_c1)
    mutants.append(("inject_unmet_cat1_action", p, req, "cat1_priority_breach"))

    # M11: Violate outbound loaded draft safety on river action
    p = _clone_plan()
    r_dict = to_dict(p.actions[river_idx])
    r_dict["physical_depth_cm"] = int(r_dict["required_draft_cm"]) - 5
    p.actions[river_idx] = RerouteAction.model_construct(**r_dict)
    mutants.append(("violate_outbound_loaded_draft", p, req, "outbound_draft_violation"))

    # M12: Violate empty return draft safety on river action
    p = _clone_plan()
    r_dict = to_dict(p.actions[river_idx])
    r_dict["return_depth_cm"] = int(r_dict["required_empty_draft_cm"]) - 5
    p.actions[river_idx] = RerouteAction.model_construct(**r_dict)
    mutants.append(("violate_empty_return_draft", p, req, "empty_return_draft_violation"))

    # M13: Dispatch lighterage when river risk_profile says river is blocked
    p = _clone_plan()
    lgt_node = p.actions[lgt_idx].node_id
    for i, rp in enumerate(p.risk_profile):
        if rp.node_id == lgt_node:
            p.risk_profile[i] = rp.model_copy(update={"depth_p50_cm": max(0, rp.lgt_empty_req_cm - 25)})
    mutants.append(("dispatch_lighterage_when_river_blocked", p, req, "blocked_river_lighterage_dispatched"))

    # M14: Exceed lighterage seasonal capacity cap
    p = _clone_plan()
    p.summary = p.summary.model_copy(update={"lighterage_tons": lgt_cap + 500.0})
    mutants.append(("exceed_lighterage_seasonal_cap", p, req, "lighterage_seasonal_cap_exceeded"))

    # M15: Violate disabled mode (allow_lighterage=False while plan contains LIGHTERAGE)
    p = _clone_plan()
    req_no_lgt = req.model_copy(update={"allow_lighterage": False})
    mutants.append(("violate_disabled_lighterage", p, req_no_lgt, "disabled_lighterage_used"))

    # M16: Corrupt groundings_count / mandate_guard_passed
    p = _clone_plan()
    p.summary = p.summary.model_copy(update={"groundings_count": 1})
    p.solver_diagnostics = SolverDiagnostics.model_construct(
        **{**to_dict(p.solver_diagnostics), "groundings_count": 1, "mandate_guard_passed": False}
    )
    mutants.append(("corrupt_groundings_and_guard", p, req, "summary_groundings_nonzero"))

    killed = 0
    for label, mutated_plan, check_req, expected_tag in mutants:
        errs = verify_plan_invariants(mutated_plan, region, check_req, fc)
        assert errs != [], f"SURVIVING MUTANT: {label} was NOT caught by verify_plan_invariants!"
        assert any(expected_tag in e for e in errs), (
            f"Mutant {label} caught by wrong reason: expected {expected_tag!r} in {errs}"
        )
        killed += 1

    assert killed == len(mutants) == 16

    # Defense-in-depth check: Pydantic RerouteAction & solver _run_mandate_guard ALSO kill core mutations!
    r_act_dict = to_dict(base_plan.actions[river_idx])
    with pytest.raises(ValidationError):
        RerouteAction(**{**r_act_dict, "physical_depth_cm": int(r_act_dict["required_draft_cm"]) - 1})
    with pytest.raises(ValidationError):
        RerouteAction(**{**r_act_dict, "return_depth_cm": int(r_act_dict["required_empty_draft_cm"]) - 1})
    with pytest.raises(ValidationError):
        RerouteAction(**{**r_act_dict, "tons": -1.0})

    # _build_diagnostics catches draft violation, Cat-1 breach, and mass balance breach directly
    from solver.lp_engine import LPResult

    dummy_lp = LPResult(shipments=(), objective_rub=0.0, transport_rub=0.0, penalty_rub=0.0, n_vars=1, n_constraints=1)
    m_draft = RerouteAction.model_construct(
        **{**r_act_dict, "physical_depth_cm": int(r_act_dict["required_draft_cm"]) - 10}
    )
    diag_d = _build_diagnostics(region, dummy_lp, base_plan.summary, [m_draft])
    assert diag_d.mandate_guard_passed is False
    assert diag_d.groundings_count == m_draft.voyages_count > 0

    bad_mass_sum = base_plan.summary.model_copy(update={"delivered_tons": base_plan.summary.delivered_tons - 10.0})
    diag_m = _build_diagnostics(region, dummy_lp, bad_mass_sum, [])
    assert diag_m.mandate_guard_passed is False and diag_m.mass_balance_error_tons >= 10.0

    bad_cat1_sum = base_plan.summary.model_copy(update={"cat1_completion_pct": 92.0})
    diag_c = _build_diagnostics(region, dummy_lp, bad_cat1_sum, [])
    # Дефицит кат. 1 выделяется отдельно, а отказ относится к нарушениям физики и баланса.
    assert diag_c.dead_gap_cat1_protected is False

    # Non-determinism digest mutation detection
    digest_base = _plan_digest(base_plan)
    p_mod = _clone_plan()
    p_mod.summary = p_mod.summary.model_copy(update={"total_cost_mln_rub": round(p_mod.summary.total_cost_mln_rub + 0.1, 1)})
    assert _plan_digest(p_mod) != digest_base


def test_mutation_suite_legal_kii_payloads_100pct_kill_rate():
    """Flipping fgis_write_back=True, pdn_152fz_processed=True, or shadow-mode flags MUST be caught."""
    with TestClient(app) as client:
        valid_payload = client.get("/api/regions/yakutia_2026/export-contract").json()
        assert verify_legal_payload_invariants(valid_payload) == []
        assert client.post("/api/validate-contract", json=valid_payload).json()["valid"] is True

        legal_mutants: list[tuple[str, Any, str, bool]] = [
            (
                "flip_fgis_write_back_true",
                lambda d: d["security_boundaries"].__setitem__("fgis_write_back", True),
                "fgis_write_back_violation",
                True,
            ),
            (
                "flip_pdn_152fz_processed_true",
                lambda d: d["security_boundaries"].__setitem__("pdn_152fz_processed", True),
                "pdn_152fz_violation",
                True,
            ),
            (
                "flip_fgis_modification_required_true",
                lambda d: d.__setitem__("fgis_modification_required", True),
                "fgis_modification_required",
                True,
            ),
            (
                "corrupt_deployment_mode",
                lambda d: d.__setitem__("deployment_mode", "DIRECT_FGIS_WRITE"),
                "invalid_deployment_mode",
                True,
            ),
            (
                "flip_offline_capable_false",
                lambda d: d["security_boundaries"].__setitem__("offline_capable", False),
                "offline_capable_violation",
                True,
            ),
            (
                "flip_roadmap_fgis_write_true",
                lambda d: d["shadow_mode_roadmap"][0].__setitem__("fgis_write", True),
                "roadmap_fgis_write_violation",
                False,
            ),
            (
                "flip_roadmap_pdn_true",
                lambda d: d["shadow_mode_roadmap"][0].__setitem__("pdn_152fz", True),
                "roadmap_pdn_violation",
                False,
            ),
        ]

        killed = 0
        for label, mutator, expected_tag, api_also_rejects in legal_mutants:
            corrupted = copy.deepcopy(valid_payload)
            mutator(corrupted)
            errs = verify_legal_payload_invariants(corrupted)
            assert errs != [], f"SURVIVING LEGAL MUTANT: {label}"
            assert any(expected_tag in e for e in errs), f"Legal mutant {label} mismatch: {errs}"
            if api_also_rejects:
                api_res = client.post("/api/validate-contract", json=corrupted).json()
                assert api_res["valid"] is False, f"/api/validate-contract failed to reject {label}!"
            killed += 1

        assert killed == len(legal_mutants) == 7


@pytest.mark.skipif(
    not (ROOT / "ml" / "artifacts" / "metrics_walkforward.json").exists(),
    reason="Legacy ML v2 walkforward parity check; ML v3 uses ml/artifacts/metrics_report.json",
)
def test_pitch_number_parity_guard_and_drift_mutation(tmp_path: Path):
    """DELEGATE-52 guard passes 100% on live docs and catches injected numeric drift."""
    from scripts.verify_pitch_numbers import verify_all

    live_std = verify_all(ROOT, strict=False)
    live_strict = verify_all(ROOT, strict=True)
    assert live_std["exit_code"] == 0, f"Standard parity failed: {live_std['documents']}"
    assert live_strict["exit_code"] == 0, f"Strict parity failed: {live_strict['documents']}"
    assert live_std["summary"]["total_checks"] >= 200
    assert live_std["summary"]["failed"] == 0

    # Copy minimal repo slice to tmp_path and mutate README.md to verify drift detection (non-vacuity)
    for rel in (
        "README.md",
        "docs/README.md",
        "docs/ECONOMICS_2_SCENARIOS.md",
        "docs/DZZ_EVIDENCE_2026.md",
        "data/precomputed_2026.json",
        "data/sentinel_evenkia_2026.json",
        "data/sensitivity_grid_2026.json",
        "data/regions_2026.json",
        "ml/artifacts/metrics_walkforward.json",
        "docs/assets/dzz/dzz_measurements_2026.csv",
        "docs/assets/dzz/dzz_summary_2026.json",
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    for entry in (ROOT / "docs").iterdir():
        dst = tmp_path / "docs" / entry.name
        if entry.is_file() and not dst.exists():
            shutil.copy2(entry, dst)
        elif entry.is_dir() and not dst.exists():
            dst.mkdir(parents=True, exist_ok=True)
    for sub in ("api", "contracts", "adr"):
        src_sub = ROOT / "docs" / sub
        if src_sub.is_dir():
            (tmp_path / "docs" / sub).mkdir(parents=True, exist_ok=True)
            for f in src_sub.iterdir():
                if f.is_file():
                    shutil.copy2(f, tmp_path / "docs" / sub / f.name)

    readme_copy = tmp_path / "README.md"
    orig_txt = readme_copy.read_text(encoding="utf-8")
    drifted_txt = orig_txt.replace("333,3", "999,9", 1)
    assert drifted_txt != orig_txt
    readme_copy.write_text(drifted_txt, encoding="utf-8")

    drifted_report = verify_all(tmp_path, strict=False)
    assert drifted_report["exit_code"] == 1
    assert drifted_report["documents"]["README.md"]["failed"] >= 1

