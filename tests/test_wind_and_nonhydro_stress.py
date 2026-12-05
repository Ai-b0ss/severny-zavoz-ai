"""Unit, physics, and deterministic seeded property tests for:
1. Stage 2 Physical Estuarine Wind Setdown on Yana & Indigirka Estuarine Bars
2. Non-Hydrological Disruption Stress (fuel_shortage_pct, vessel_breakdown_count)
3. Strict Zero-Stress Backward Compatibility & API Contract Integrity
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.stress_test import (
    StressTestRequest,
    compute_wind_setdown_cm as stress_compute_wind_setdown_cm,
    run_stress_test,
)
from ml.forecast_model import build_region_forecast
from solver.models import WATER_VESSEL_MEASURES, ReroutePlan, RerouteRequest, to_dict
from solver.optimizer import (
    MAX_WIND_SETDOWN_CM,
    compute_nonhydro_capacity_factors,
    compute_wind_setdown_cm,
    is_estuarine_bar_node,
    solve_reroute,
)

ROOT = Path(__file__).resolve().parent.parent
REGIONS_DATA = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
REGIONS = {r["region_id"]: r for r in REGIONS_DATA["regions"]}

SWEEP_SEED = 20261205


def _find_non_finite(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, bool):
        return bad
    if isinstance(obj, float) and not math.isfinite(obj):
        bad.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_non_finite(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            bad.extend(_find_non_finite(v, f"{path}[{idx}]"))
    return bad


def _plan_digest(plan: ReroutePlan) -> str:
    canonical = json.dumps(to_dict(plan), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _assert_plan_physics_and_mass_invariants(
    plan: ReroutePlan,
    region: dict[str, Any],
    req: RerouteRequest,
    fc: dict[str, Any],
) -> None:
    s = plan.summary
    assert _find_non_finite(to_dict(plan)) == []
    assert s.groundings_count == 0
    assert plan.solver_diagnostics is not None
    assert plan.solver_diagnostics.groundings_count == 0
    if plan.solver_diagnostics.mandate_guard_passed:
        assert plan.solver_diagnostics.mandate_guard_breaches == []
    else:
        # Extreme fuel_shortage_pct can honestly exceed runway/fuel-rationed airlift capacity
        assert req.fuel_shortage_pct > 0.0
        assert plan.solver_status == "INFEASIBLE_REFUSAL"
        assert len(plan.solver_diagnostics.mandate_guard_breaches) > 0
        assert all(
            b.startswith("aviation_fuel_runway_cap_exceeded:")
            for b in plan.solver_diagnostics.mandate_guard_breaches
        )
    assert s.total_cost_mln_rub >= 0.0
    assert s.transport_cost_mln_rub >= 0.0
    assert s.unmet_penalty_mln_rub >= 0.0
    assert (
        abs((s.transport_cost_mln_rub + s.unmet_penalty_mln_rub + s.risk_penalty_mln_rub) - s.total_cost_mln_rub)
        <= 0.25
    )

    # Global mass conservation
    expected_planned = round(
        sum(float(n["demand_cat1_tons"]) + float(n["demand_cat2_tons"]) for n in region["nodes"]),
        1,
    )
    assert abs(s.total_planned_tons - expected_planned) <= 0.5
    assert abs((s.delivered_tons + s.unmet_tons) - s.total_planned_tons) <= 0.5
    assert s.cat1_completion_pct >= 99.9

    # Per-node mass conservation (already delivered before decision date + plan actions == node demand)
    by_node: dict[str, float] = {}
    for act in plan.actions:
        assert act.tons > 0.0
        assert act.cost_mln_rub >= 0.0
        if act.measure_type in WATER_VESSEL_MEASURES:
            assert act.required_draft_cm > 0
            assert act.physical_depth_cm >= act.required_draft_cm
            assert act.required_empty_draft_cm > 0
            assert act.return_depth_cm >= act.required_empty_draft_cm
        by_node[act.node_id] = by_node.get(act.node_id, 0.0) + act.tons

    for node in region["nodes"]:
        nid = str(node["id"])
        expected_node = float(node["demand_cat1_tons"]) + float(node["demand_cat2_tons"])
        pre = float(plan.already_delivered_tons.get(nid, 0.0))
        assert abs((pre + by_node.get(nid, 0.0)) - expected_node) <= 0.5


# ---------------------------------------------------------------------------
# 1. Zero-Stress Exact Identity & API Contract Backward Compatibility
# ---------------------------------------------------------------------------


def test_default_reroute_request_model_dump_has_no_unexpected_keys():
    """Default RerouteRequest().model_dump() must omit all opt-in / zero-stress parameters."""
    dumped = RerouteRequest().model_dump()
    assert set(dumped.keys()) == {
        "as_of_date",
        "water_drop_cm",
        "early_warning_days",
        "storm_disruption",
        "allow_lighterage",
        "allow_winter_road",
        "scenario",
    }
    assert "wind_speed_ms" not in dumped
    assert "wind_direction_deg" not in dumped
    assert "fuel_shortage_pct" not in dumped
    assert "vessel_breakdown_count" not in dumped

    # Non-zero parameters are serialized cleanly
    dumped_wind = RerouteRequest(wind_speed_ms=14.0, wind_direction_deg=180.0).model_dump()
    assert dumped_wind["wind_speed_ms"] == 14.0
    assert dumped_wind["wind_direction_deg"] == 180.0
    assert "fuel_shortage_pct" not in dumped_wind
    assert "vessel_breakdown_count" not in dumped_wind

    dumped_nonhydro = RerouteRequest(fuel_shortage_pct=25.0, vessel_breakdown_count=3).model_dump()
    assert dumped_nonhydro["fuel_shortage_pct"] == 25.0
    assert dumped_nonhydro["vessel_breakdown_count"] == 3
    assert "wind_speed_ms" not in dumped_nonhydro


def test_zero_stress_exact_identity_vs_baseline_yakutia_and_evenkia():
    """With wind_speed_ms=0, fuel_shortage_pct=0, vessel_breakdown_count=0:
    1) solve_reroute matches default baseline RerouteRequest() bit-for-bit;
    2) run_stress_test stressed KPIs == baseline KPIs with 0 delta and 0 wind setdown.
    """
    for rid in ("yakutia_2026", "evenkia_2026"):
        region = copy.deepcopy(REGIONS[rid])

        default_plan = solve_reroute(
            region,
            RerouteRequest(early_warning_days=14, scenario="baseline"),
            with_counterfactuals=True,
        )
        zero_stress_req = RerouteRequest(
            early_warning_days=14,
            scenario="baseline",
            wind_speed_ms=0.0,
            wind_direction_deg=180.0,
            fuel_shortage_pct=0.0,
            vessel_breakdown_count=0,
        )
        zero_stress_plan = solve_reroute(region, zero_stress_req, with_counterfactuals=True)
        assert to_dict(zero_stress_plan) == to_dict(default_plan)

        # Stress test zero-perturbation identity
        sreq = StressTestRequest(
            region_id=rid,
            depth_shift_cm=0.0,
            freeze_shift_days=0,
            aviation_tariff_pct=0.0,
            wind_speed_ms=0.0,
            wind_direction_deg=180.0,
            fuel_shortage_pct=0.0,
            vessel_breakdown_count=0,
            scenario="baseline",
        )
        res = run_stress_test(region, sreq)
        assert res.status_badge == "STABLE"
        assert res.delta_cost_mln_rub == 0.0
        assert res.delta_cost_pct == 0.0
        assert res.max_wind_setdown_cm == 0
        assert res.water_fleet_capacity_factor == 1.0
        assert res.motorized_fuel_capacity_factor == 1.0
        assert res.stressed == res.baseline
        assert all(node.wind_setdown_cm == 0 for node in res.draft_cross_section)
        assert all(
            node.stressed_depth_cm == node.baseline_depth_cm for node in res.draft_cross_section
        )


# ---------------------------------------------------------------------------
# 2. Physical Estuarine Wind Setdown Properties (Stage 2)
# ---------------------------------------------------------------------------


def test_wind_setdown_calm_and_inland_rivers_always_zero():
    """Zero/negative wind and non-estuarine inland rivers must strictly return 0 cm."""
    assert stress_compute_wind_setdown_cm is compute_wind_setdown_cm

    # Calm or negative wind on estuarine bars -> 0 cm
    for u in (0.0, -0.1, -15.0):
        assert compute_wind_setdown_cm("Яна", "yana_bar", u, 180.0) == 0
        assert compute_wind_setdown_cm("Индигирка", "indigirka_bar", u, 180.0) == 0

    # Non-estuarine inland rivers -> 0 cm even under gale offshore winds
    inland_cases = [
        ("Нижняя Тунгуска", "evenkia_tura"),
        ("Нижняя Тунгуска", "evenkia_ilimpiya_north"),
        ("Подкаменная Тунгуска", "podkamennaya_shoal"),
        ("Подкаменная Тунгуска", "podkamennaya_bar"),  # inland river token overrides 'bar'
        ("Яна", "yana_ust_kuyga"),
        ("Индигирка", "indigirka_sypnoy"),
    ]
    for river, node_id in inland_cases:
        assert compute_wind_setdown_cm(river, node_id, 22.0, 180.0) == 0
        assert compute_wind_setdown_cm(river, node_id, 30.0, 150.0) == 0

    # Explicit metadata flag enables estuarine physics on arbitrary synthetic bar
    assert is_estuarine_bar_node("Колыма", "kolyma_mouth_1", explicit_flag=True) is True
    assert (
        compute_wind_setdown_cm("Колыма", "kolyma_mouth_1", 15.0, 180.0, is_estuary_bar=True) > 0
    )


def test_wind_setdown_offshore_vs_onshore_directionality():
    """Offshore southerly/SSE winds cause positive setdown on Yana & Indigirka bars;
    onshore northerly winds return strictly 0 cm (never inflating navigable depth)."""
    for river, node_id in (("Яна", "yana_bar"), ("Индигирка", "indigirka_bar")):
        # Offshore southerly (180 deg) and southeasterly (135 deg) -> positive setdown
        sd_south = compute_wind_setdown_cm(river, node_id, 15.0, 180.0)
        sd_se = compute_wind_setdown_cm(river, node_id, 15.0, 135.0)
        assert sd_south > 0, f"Expected positive offshore setdown on {node_id}"
        assert sd_se > 0, f"Expected positive SE offshore setdown on {node_id}"

        # Onshore northerly (0 deg), NNW (330 deg), NNE (30 deg) -> strictly 0 cm
        for onshore_deg in (0.0, 15.0, 30.0, 315.0, 345.0):
            assert compute_wind_setdown_cm(river, node_id, 20.0, onshore_deg) == 0, (
                f"Onshore wind {onshore_deg} deg must return 0 cm on {node_id}"
            )


def test_wind_setdown_monotonicity_quadratic_scaling_and_clamp():
    """Verify monotonicity in U, exact quadratic scaling below clamp, and <= 120 cm ceiling."""
    for river, node_id in (("Яна", "yana_bar"), ("Индигирка", "indigirka_bar")):
        speeds = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 22.0, 28.0, 35.0]
        vals = [compute_wind_setdown_cm(river, node_id, u, 180.0) for u in speeds]
        for v1, v2 in zip(vals, vals[1:]):
            assert v2 >= v1, f"Non-monotone wind setdown on {node_id}: {vals}"
        assert max(vals) == MAX_WIND_SETDOWN_CM
        assert all(0 <= v <= MAX_WIND_SETDOWN_CM for v in vals)

    # Exact quadratic scaling below clamp: Delta_h(2*U) / Delta_h(U) == 4 (within integer rounding)
    u1 = 8.0
    u2 = 16.0
    sd1 = compute_wind_setdown_cm("Яна", "yana_bar", u1, 180.0)
    sd2 = compute_wind_setdown_cm("Яна", "yana_bar", u2, 180.0)
    assert 0 < sd1 < sd2 < MAX_WIND_SETDOWN_CM
    ratio = sd2 / sd1
    assert 3.8 <= ratio <= 4.2, f"Expected ~4x quadratic scaling, got {sd2}/{sd1}={ratio:.3f}"

    # Shallow bar depth H increases setdown; longer fetch L increases setdown
    sd_shallow = compute_wind_setdown_cm(
        "Яна", "yana_bar", 12.0, 180.0, bar_fetch_km=25.0, mean_bar_depth_m=2.0
    )
    sd_deep = compute_wind_setdown_cm(
        "Яна", "yana_bar", 12.0, 180.0, bar_fetch_km=25.0, mean_bar_depth_m=4.0
    )
    assert sd_shallow > sd_deep > 0
    assert 1.85 <= (sd_shallow / sd_deep) <= 2.15


def test_stress_test_wind_setdown_drops_bar_depth_with_zero_groundings():
    """Offshore wind on Yakutia lowers yana_bar depth & trough cleanly with 0 groundings;
    Evenkia inland river nodes are completely unaffected by wind."""
    yakutia = copy.deepcopy(REGIONS["yakutia_2026"])
    evenkia = copy.deepcopy(REGIONS["evenkia_2026"])

    res_calm = run_stress_test(yakutia, StressTestRequest(region_id="yakutia_2026"))
    res_onshore = run_stress_test(
        yakutia,
        StressTestRequest(region_id="yakutia_2026", wind_speed_ms=18.0, wind_direction_deg=0.0),
    )
    res_offshore = run_stress_test(
        yakutia,
        StressTestRequest(region_id="yakutia_2026", wind_speed_ms=15.0, wind_direction_deg=180.0),
    )

    by_id_calm = {c.node_id: c for c in res_calm.draft_cross_section}
    by_id_onshore = {c.node_id: c for c in res_onshore.draft_cross_section}
    by_id_offshore = {c.node_id: c for c in res_offshore.draft_cross_section}

    # Onshore wind -> 0 setdown, identical depths & cost to calm
    assert res_onshore.max_wind_setdown_cm == 0
    assert by_id_onshore["yana_bar"].stressed_depth_cm == by_id_calm["yana_bar"].stressed_depth_cm
    assert res_onshore.total_cost_mln_rub == res_calm.total_cost_mln_rub

    # Offshore 15 m/s southerly wind -> yana_bar setdown == 59 cm, depth drops by 59 cm, inland nodes 0 cm
    expected_ws = compute_wind_setdown_cm("Яна", "yana_bar", 15.0, 180.0)
    assert expected_ws > 0
    assert res_offshore.max_wind_setdown_cm == expected_ws
    assert by_id_offshore["yana_bar"].wind_setdown_cm == expected_ws
    assert by_id_offshore["yana_bar"].stressed_depth_cm == max(
        0, by_id_calm["yana_bar"].stressed_depth_cm - expected_ws
    )
    assert by_id_offshore["yana_ust_kuyga"].wind_setdown_cm == 0
    assert by_id_offshore["indigirka_sypnoy"].wind_setdown_cm == 0
    assert res_offshore.groundings_count == 0

    # At 20 m/s offshore gale, yana_bar setdown drops depth strictly below 190 cm lighterage draft -> lighterage blocked, 0 groundings!
    res_gale = run_stress_test(
        yakutia,
        StressTestRequest(region_id="yakutia_2026", wind_speed_ms=20.0, wind_direction_deg=180.0),
    )
    expected_ws_gale = compute_wind_setdown_cm("Яна", "yana_bar", 20.0, 180.0)
    by_id_gale = {c.node_id: c for c in res_gale.draft_cross_section}
    assert res_gale.max_wind_setdown_cm == expected_ws_gale > expected_ws
    assert by_id_gale["yana_bar"].stressed_depth_cm == max(
        0, by_id_calm["yana_bar"].stressed_depth_cm - expected_ws_gale
    )
    assert by_id_gale["yana_bar"].lighterage_passes is False
    assert res_gale.groundings_count == 0
    assert res_gale.total_cost_mln_rub >= res_calm.total_cost_mln_rub
    for v in res_gale.voyages:
        if v.measure_type in WATER_VESSEL_MEASURES:
            assert v.physical_depth_cm >= v.required_draft_cm > 0
            assert not (v.node_id == "yana_bar" and v.measure_type == "LIGHTERAGE")

    # Evenkia inland river: 0 wind setdown even at 25 m/s southerly wind
    res_evk_calm = run_stress_test(evenkia, StressTestRequest(region_id="evenkia_2026"))
    res_evk_wind = run_stress_test(
        evenkia,
        StressTestRequest(region_id="evenkia_2026", wind_speed_ms=25.0, wind_direction_deg=180.0),
    )
    assert res_evk_wind.max_wind_setdown_cm == 0
    assert all(c.wind_setdown_cm == 0 for c in res_evk_wind.draft_cross_section)
    assert res_evk_wind.total_cost_mln_rub == res_evk_calm.total_cost_mln_rub


# ---------------------------------------------------------------------------
# 3. Non-Hydrological Disruption Monotonicity & Seeded Property Sweep
# ---------------------------------------------------------------------------


def test_vessel_breakdown_monotonicity_capacity_and_cost():
    """Increasing vessel_breakdown_count monotonically reduces river/lighterage tonnage
    and never lowers total cost below zero-disruption optimum."""
    for rid in ("yakutia_2026", "evenkia_2026"):
        region = copy.deepcopy(REGIONS[rid])
        fc = build_region_forecast(region, water_drop_cm=0)
        counts = [0, 2, 5, 8, 12, 20]
        prev_water_tons = float("inf")
        prev_cost = 0.0
        base_cost = None
        base_water_tons = None

        for bd in counts:
            req = RerouteRequest(
                early_warning_days=14,
                scenario="baseline",
                vessel_breakdown_count=bd,
            )
            plan = solve_reroute(region, req, forecast=fc, with_counterfactuals=False)
            _assert_plan_physics_and_mass_invariants(plan, region, req, fc)

            water_reroute_tons = round(
                plan.summary.accelerated_river_tons
                + plan.summary.reallocated_vessel_tons
                + plan.summary.lighterage_tons
                + plan.summary.deferred_tons,
                1,
            )
            cost = plan.summary.total_cost_mln_rub
            if base_cost is None:
                base_cost = cost
                base_water_tons = water_reroute_tons

            assert water_reroute_tons <= prev_water_tons + 0.5, (
                f"{rid} bd={bd}: water tonnage increased {water_reroute_tons} > {prev_water_tons}"
            )
            assert cost >= prev_cost - 0.15, (
                f"{rid} bd={bd}: cost dropped {cost} < {prev_cost}"
            )
            assert cost >= base_cost - 0.15
            prev_water_tons = water_reroute_tons
            prev_cost = cost

        # Non-vacuity: vessel breakdowns actually bite and shift cargo off water
        assert prev_water_tons < base_water_tons
        assert prev_cost > base_cost


def test_fuel_shortage_monotonicity_motorized_tonnage_and_cost():
    """Increasing fuel_shortage_pct monotonically reduces motorized tonnage (river+lighterage+winter)
    and never lowers total cost below zero-disruption optimum, while keeping 100% Cat-1."""
    for rid in ("yakutia_2026", "evenkia_2026"):
        region = copy.deepcopy(REGIONS[rid])
        fc = build_region_forecast(region, water_drop_cm=0)
        shortages = [0.0, 15.0, 30.0, 50.0, 70.0, 80.0]
        prev_motorized = float("inf")
        prev_cost = 0.0
        base_cost = None
        base_motorized = None

        for fs in shortages:
            req = RerouteRequest(
                early_warning_days=14,
                scenario="baseline",
                fuel_shortage_pct=fs,
            )
            plan = solve_reroute(region, req, forecast=fc, with_counterfactuals=False)
            _assert_plan_physics_and_mass_invariants(plan, region, req, fc)

            motorized_reroute_tons = round(
                plan.summary.accelerated_river_tons
                + plan.summary.reallocated_vessel_tons
                + plan.summary.lighterage_tons
                + plan.summary.deferred_tons
                + plan.summary.winter_road_tons,
                1,
            )
            cost = plan.summary.total_cost_mln_rub
            if base_cost is None:
                base_cost = cost
                base_motorized = motorized_reroute_tons

            assert motorized_reroute_tons <= prev_motorized + 0.5, (
                f"{rid} fuel={fs}%: motorized tonnage increased {motorized_reroute_tons} > {prev_motorized}"
            )
            assert cost >= prev_cost - 0.15, (
                f"{rid} fuel={fs}%: cost dropped {cost} < {prev_cost}"
            )
            assert cost >= base_cost - 0.15
            prev_motorized = motorized_reroute_tons
            prev_cost = cost

        # Non-vacuity: high fuel shortage forces reallocation and raises cost
        assert prev_motorized < base_motorized
        assert prev_cost > base_cost


def test_property_seeded_combined_wind_depth_and_nonhydro_sweep_36_cases():
    """Deterministic seeded 36-case sweep across fuel_shortage_pct in [0, 80],
    vessel_breakdown_count in [0, 12], wind_speed_ms in [0, 28], wind_direction_deg in [0, 359],
    and depth_shift_cm in [-45, +20] on Yakutia & Evenkia."""
    rng = random.Random(SWEEP_SEED)
    baselines_reroute: dict[tuple[str, int], float] = {}
    for rid in ("yakutia_2026", "evenkia_2026"):
        reg = copy.deepcopy(REGIONS[rid])
        for ew in (7, 10, 14):
            p0 = solve_reroute(reg, RerouteRequest(early_warning_days=ew, scenario="baseline"), with_counterfactuals=False)
            baselines_reroute[(rid, ew)] = p0.summary.total_cost_mln_rub

    for idx in range(36):
        rid = "yakutia_2026" if idx % 2 == 0 else "evenkia_2026"
        region = copy.deepcopy(REGIONS[rid])
        scenario = "baseline"
        ew = rng.choice([7, 10, 14])
        wind_u = round(rng.uniform(0.0, 28.0), 1)
        wind_dir = round(rng.uniform(0.0, 359.5), 1)
        fuel_pct = round(rng.uniform(0.0, 80.0), 1)
        breakdowns = rng.randint(0, 12)
        wd = rng.choice([0, 0, 10, 25, 45])

        # A. Direct solve_reroute invariants + cost >= zero-disruption optimum (at wd=0)
        req = RerouteRequest(
            water_drop_cm=wd,
            early_warning_days=ew,
            scenario=scenario,
            wind_speed_ms=wind_u,
            wind_direction_deg=wind_dir,
            fuel_shortage_pct=fuel_pct,
            vessel_breakdown_count=breakdowns,
        )
        plan = solve_reroute(region, req, forecast=None, with_counterfactuals=False)
        _assert_plan_physics_and_mass_invariants(plan, region, req, {})
        if wd == 0:
            assert plan.summary.total_cost_mln_rub >= baselines_reroute[(rid, ew)] - 0.15

        # B. Live Stress-Test engine combined with depth_shift_cm
        depth_shift = round(rng.uniform(-45.0, 20.0), 1)
        sreq = StressTestRequest(
            region_id=rid,
            depth_shift_cm=depth_shift,
            freeze_shift_days=rng.randint(-10, 10),
            aviation_tariff_pct=round(rng.uniform(-10.0, 30.0), 1),
            wind_speed_ms=wind_u,
            wind_direction_deg=wind_dir,
            fuel_shortage_pct=fuel_pct,
            vessel_breakdown_count=breakdowns,
            scenario=scenario,
        )
        res = run_stress_test(region, sreq)
        assert _find_non_finite(res.model_dump()) == []
        assert res.groundings_count == 0
        assert res.stressed.groundings_count == 0
        assert res.total_cost_mln_rub >= 0.0
        assert res.stressed.cat1_completion_pct >= 99.9

        planned_base = (
            res.baseline.river_tons
            + res.baseline.winter_road_tons
            + res.baseline.aviation_tons
            + res.baseline.deficit_tons
            + res.baseline.deferred_tons
        )
        stressed_total = (
            res.river_tons
            + res.winter_road_tons
            + res.aviation_tons
            + res.deficit_tons
            + res.deferred_tons
        )
        assert abs(stressed_total - planned_base) <= 0.6, (
            f"Sweep #{idx} ({rid}) mass mismatch: {stressed_total} vs {planned_base}"
        )
        for v in res.voyages:
            assert v.tons > 0.0 and v.cost_mln_rub >= 0.0
            if v.measure_type in WATER_VESSEL_MEASURES:
                assert v.physical_depth_cm >= v.required_draft_cm > 0


def test_determinism_identical_inputs_identical_milp_outputs():
    """Repeated solves with identical wind + non-hydro disruption inputs yield bit-identical plans."""
    cases = [
        (
            "yakutia_2026",
            RerouteRequest(
                water_drop_cm=15,
                wind_speed_ms=14.5,
                wind_direction_deg=175.0,
                fuel_shortage_pct=35.0,
                vessel_breakdown_count=6,
            ),
        ),
        (
            "evenkia_2026",
            RerouteRequest(
                water_drop_cm=10,
                wind_speed_ms=20.0,
                wind_direction_deg=180.0,
                fuel_shortage_pct=55.0,
                vessel_breakdown_count=5,
            ),
        ),
    ]
    for rid, req in cases:
        reg = copy.deepcopy(REGIONS[rid])
        p1 = solve_reroute(copy.deepcopy(reg), req, with_counterfactuals=False)
        p2 = solve_reroute(copy.deepcopy(reg), req, with_counterfactuals=False)
        assert _plan_digest(p1) == _plan_digest(p2)
        assert to_dict(p1) == to_dict(p2)

    sreq = StressTestRequest(
        region_id="yakutia_2026",
        depth_shift_cm=-15.0,
        wind_speed_ms=14.0,
        wind_direction_deg=180.0,
        fuel_shortage_pct=30.0,
        vessel_breakdown_count=4,
    )
    r1 = run_stress_test(copy.deepcopy(REGIONS["yakutia_2026"]), sreq)
    r2 = run_stress_test(copy.deepcopy(REGIONS["yakutia_2026"]), sreq)
    assert r1.stressed == r2.stressed
    assert r1.draft_cross_section == r2.draft_cross_section
    assert r1.voyages == r2.voyages


def test_api_endpoints_accept_new_stress_parameters_and_reject_invalid_bounds():
    """FastAPI /api/stress-test and /api/regions/{rid}/reroute accept new parameters and enforce bounds."""
    with TestClient(app) as client:
        r_ok = client.post(
            "/api/stress-test",
            json={
                "region_id": "yakutia_2026",
                "wind_speed_ms": 15.0,
                "wind_direction_deg": 180.0,
                "fuel_shortage_pct": 25.0,
                "vessel_breakdown_count": 4,
            },
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["groundings_count"] == 0
        assert body["max_wind_setdown_cm"] > 0
        assert body["water_fleet_capacity_factor"] < 1.0
        assert body["motorized_fuel_capacity_factor"] == pytest.approx(0.75, abs=1e-4)

        r_reroute = client.post(
            "/api/regions/yakutia_2026/reroute",
            json={
                "wind_speed_ms": 12.0,
                "wind_direction_deg": 180.0,
                "fuel_shortage_pct": 20.0,
                "vessel_breakdown_count": 3,
            },
        )
        assert r_reroute.status_code == 200
        rbody = r_reroute.json()
        assert rbody["summary"]["groundings_count"] == 0
        assert rbody["summary"]["cat1_completion_pct"] >= 99.9

        # Out-of-bounds validation -> HTTP 422
        for bad_payload in (
            {"region_id": "yakutia_2026", "wind_speed_ms": -1.0},
            {"region_id": "yakutia_2026", "wind_speed_ms": 36.0},
            {"region_id": "yakutia_2026", "wind_direction_deg": 360.0},
            {"region_id": "yakutia_2026", "fuel_shortage_pct": 85.0},
            {"region_id": "yakutia_2026", "vessel_breakdown_count": 21},
            {"region_id": "yakutia_2026", "vessel_breakdown_count": -1},
        ):
            assert client.post("/api/stress-test", json=bad_payload).status_code == 422

        vf, ff, wf = compute_nonhydro_capacity_factors(REGIONS["evenkia_2026"], 50.0, 6)
        assert vf == pytest.approx(0.5, abs=1e-6)
        assert ff == pytest.approx(0.5, abs=1e-6)
        assert wf == pytest.approx(0.25, abs=1e-6)
