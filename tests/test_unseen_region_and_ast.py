from __future__ import annotations

import ast
import copy
import json
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.main import app
from ml.forecast_model import build_region_forecast
from solver.models import WATER_VESSEL_MEASURES, RerouteRequest
from solver.optimizer import (
    compare_2026_retrospective,
    compute_counterfactuals,
    solve_reroute,
)

ROOT = Path(__file__).resolve().parent.parent
REGIONS_PATH = ROOT / "data" / "regions_2026.json"
FORBIDDEN_REGION_LITERALS = ("yakutia_2026", "evenkia_2026")


def _load_regions() -> list[dict[str, Any]]:
    raw = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    return list(raw["regions"])


def _build_synthetic_kolyma_region() -> dict[str, Any]:
    """Construct a brand-new 3rd Arctic river basin (Kolyma) never seen by ml/ or solver/."""
    return {
        "region_id": "kolyma_2026",
        "name": "Магаданская обл. / Якутия — р. Колыма (невиданный 3-й регион)",
        "short_name": "Колыма (Зырянка / Среднеколымск)",
        "year": 2026,
        "rivers": ["Колыма"],
        "center": {"lat": 66.6, "lon": 152.3, "zoom": 5},
        "planned_tons": 60000,
        "delivered_fact_tons": 43000,
        "fact_completion_pct": 71.7,
        "provenance": "ASSUMPTION",
        "carrier": {
            "name": "АО «Колымское речное пароходство» (синтетический профиль)",
            "daily_operating_cost_rub": 225000,
            "demurrage_rate_rub_per_day": 225000,
            "affected_vessels_count": 16,
            "base_load_factor_pct": 83.0,
            "lighterage_load_factor_pct": 62.0,
            "notes_ru": "Синтетический тестовый регион для проверки обобщающей способности без правок кода.",
            "provenance": "ASSUMPTION",
        },
        "navigation_constraints": {
            "under_keel_clearance_cm": 15,
            "accelerate_cost_premium_pct": 14.0,
            "cat1_perishable_aviation_share": 0.025,
            "calm_navigation_recovery_share": 0.65,
            "unmet_cat2_penalty_rub_per_ton": 120000,
            "provenance": "ASSUMPTION",
        },
        "historical_2026": {
            "summary": "Синтетический тест 3-го арктического бассейна (р. Колыма): летняя межень на Зырянском и Среднеколымском перекатах.",
            "navigation_start_date": "2026-06-08",
            "disruption_type": "summer_low_water",
            "disruption_date": "2026-08-12",
            "disruption_label_ru": "Летняя межень на Колымских перекатах",
            "storm_date": None,
            "freeze_up_date": "2026-10-10",
            "winter_road_open_date": "2027-01-06",
            "dead_gap_days": 88,
            "climate_dead_gap_days": 88,
            "logistics_cutoff_gap_days": 147,
            "fact_shortfall_tons": 17000,
            "fact_emergency_aviation_tons": 260,
            "fact_emergency_aviation_flights": 65,
            "fact_emergency_winter_road_tons": 16740,
            "provenance_notes": "Синтетический 3-й регион (ASSUMPTION) для доказательства отсутствия хардкода.",
        },
        "nodes": [
            {
                "id": "kolyma_zyryanka",
                "name": "п. Зырянка (верхняя Колыма)",
                "river": "Колыма",
                "lat": 65.74,
                "lon": 150.89,
                "hydropost_status": "LIVE_ALLRIVERS",
                "normal_depth_cm": 280,
                "fact_2026_min_depth_cm": 178,
                "limiting_shoal": "Перекат Зырянский",
                "population": 2600,
                "demand_cat1_tons": 24000,
                "demand_cat2_tons": 11000,
                "delivered_fact_tons": 25200,
                "delivered_fact_cat1_tons": 18400,
                "delivered_fact_cat2_tons": 6800,
                "dead_gap_days": 88,
                "logistics_cutoff_gap_days": 147,
                "river_transit_days": 10,
                "lighterage_transit_days": 14,
                "provenance": "ASSUMPTION",
            },
            {
                "id": "kolyma_srednekolymsk",
                "name": "г. Среднеколымск (средняя Колыма)",
                "river": "Колыма",
                "lat": 67.46,
                "lon": 153.71,
                "hydropost_status": "LIVE_ALLRIVERS",
                "normal_depth_cm": 265,
                "fact_2026_min_depth_cm": 168,
                "limiting_shoal": "Перекат Среднеколымский",
                "population": 3100,
                "demand_cat1_tons": 16000,
                "demand_cat2_tons": 9000,
                "delivered_fact_tons": 17800,
                "delivered_fact_cat1_tons": 12100,
                "delivered_fact_cat2_tons": 5700,
                "dead_gap_days": 88,
                "logistics_cutoff_gap_days": 147,
                "river_transit_days": 11,
                "lighterage_transit_days": 15,
                "provenance": "ASSUMPTION",
            },
        ],
        "fleet": [
            {
                "type": "RIVER_STANDARD",
                "name": "Речной сухогруз Колымы (проходная осадка 255 см вкл. УКЦ 15 см)",
                "capacity_tons": 1500,
                "draft_empty_cm": 115,
                "draft_hull_cm": 240,
                "draft_loaded_cm": 255,
                "tariff_rub_per_ton": 19500,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "LIGHTERAGE_BARGE",
                "name": "Мелкосидящая баржа Колымы (проходная осадка ≤ 155 см вкл. УКЦ 15 см)",
                "capacity_tons": 620,
                "draft_empty_cm": 80,
                "draft_hull_cm": 140,
                "draft_loaded_cm": 155,
                "tariff_rub_per_ton": 37500,
                "max_seasonal_capacity_tons": 12000,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "WINTER_ROAD",
                "name": "Колымский автозимник (с 6 января)",
                "capacity_tons": 25,
                "draft_empty_cm": 0,
                "draft_loaded_cm": 0,
                "tariff_rub_per_ton": 48000,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "AVIATION_AN26",
                "name": "Авиамост Ан-26 (4 т/рейс, 1,75 млн ₽/рейс)",
                "capacity_tons": 4.0,
                "cost_per_flight_rub": 1750000,
                "max_daily_flights": 4,
                "draft_empty_cm": 0,
                "draft_loaded_cm": 0,
                "tariff_rub_per_ton": 437500,
                "provenance": "ASSUMPTION",
            },
        ],
    }


def _collect_docstring_nodes(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    return doc_ids


def test_ast_zero_hardcoded_region_ids_in_ml_and_solver():
    """AST anti-hardcode guard: ml/ and solver/ must contain ZERO yakutia_2026 / evenkia_2026 literals."""
    ml_files = sorted(p for p in (ROOT / "ml").rglob("*.py") if "__pycache__" not in p.parts)
    solver_files = sorted(p for p in (ROOT / "solver").rglob("*.py") if "__pycache__" not in p.parts)

    assert len(ml_files) >= 3, f"Expected >= 3 Python modules in ml/, found {len(ml_files)}"
    assert len(solver_files) >= 3, f"Expected >= 3 Python modules in solver/, found {len(solver_files)}"

    violations: list[str] = []
    for py_path in ml_files + solver_files:
        rel = py_path.relative_to(ROOT).as_posix()
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
        doc_ids = _collect_docstring_nodes(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value
                is_doc = id(node) in doc_ids
                if val in FORBIDDEN_REGION_LITERALS or (
                    not is_doc and any(rid in val for rid in FORBIDDEN_REGION_LITERALS)
                ):
                    snippet = val.replace("\n", " ")[:80]
                    violations.append(f"{rel}:{getattr(node, 'lineno', 0)} -> {snippet!r}")

    assert violations == [], (
        "Hardcoded region ID string literal(s) detected in ml/ or solver/:\n"
        + "\n".join(violations)
    )


def test_unseen_third_arctic_region_kolyma_e2e():
    """T1 unseen-region generalization test: full forecast -> MILP -> counterfactuals -> retrospective on Kolyma."""
    kolyma = _build_synthetic_kolyma_region()

    # 1. Forecast on unseen basin
    fc = build_region_forecast(kolyma, water_drop_cm=0)
    assert fc["region_id"] == "kolyma_2026"
    assert len(fc["nodes"]) == 2
    assert 0.0 <= fc["overall_disruption_probability"] <= 1.0
    assert fc["overall_risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    for n in fc["nodes"]:
        assert n["forecast_min_depth_cm"] > 0
        assert len(n["timeline"]) >= 4

    # 2. HiGHS MILP reroute + latency guard
    req = RerouteRequest(
        water_drop_cm=0,
        early_warning_days=14,
        storm_disruption=True,
        allow_lighterage=True,
        allow_winter_road=True,
        scenario="baseline",
    )
    # Warm rolling cache once for unseen basin, then verify warm core solve latency < 250 ms
    solve_reroute(kolyma, req, forecast=fc, with_counterfactuals=False)
    t0 = time.perf_counter()
    core_plan = solve_reroute(kolyma, req, forecast=fc, with_counterfactuals=False)
    core_ms = (time.perf_counter() - t0) * 1000.0
    assert core_ms < 250.0, f"Unseen region core LP took {core_ms:.1f} ms (>= 250 ms)"

    plan = solve_reroute(kolyma, req, forecast=fc, with_counterfactuals=True)
    assert plan.region_id == "kolyma_2026"
    assert plan.solver_backend == "scipy_highs_milp"
    assert plan.solver_status == "OPTIMAL"

    # Zero groundings, 100% mass conservation, 100% Cat 1 completion, MandateGuard PASS
    s = plan.summary
    assert s.groundings_count == 0
    assert s.total_planned_tons == 60000.0
    assert abs((s.delivered_tons + s.unmet_tons) - s.total_planned_tons) <= 0.1
    assert s.cat1_completion_pct == 100.0
    # Verify lighterage activates cleanly on unseen basin over full-season planning horizon
    plan_shallow_k = solve_reroute(
        kolyma,
        req.model_copy(
            update={
                "as_of_date": kolyma["historical_2026"]["navigation_start_date"],
                "water_drop_cm": 60,
            }
        ),
        with_counterfactuals=False,
    )
    assert plan_shallow_k.summary.groundings_count == 0
    assert plan_shallow_k.summary.lighterage_tons > 0.0

    diag = plan.solver_diagnostics
    assert diag is not None
    assert diag.backend == "scipy_highs_milp"
    assert diag.groundings_count == 0
    assert diag.mandate_guard_passed is True
    assert diag.mandate_guard_breaches == []
    assert diag.dead_gap_cat1_protected is True
    assert diag.mass_balance_error_tons == 0.0

    for act in plan.actions:
        if act.measure_type in WATER_VESSEL_MEASURES:
            assert act.required_draft_cm > 0
            assert act.physical_depth_cm >= act.required_draft_cm
            if act.required_empty_draft_cm > 0:
                assert act.return_depth_cm >= act.required_empty_draft_cm

    assert len(plan.shadow_prices) >= 3
    assert plan.robustness is not None

    # 3. Counterfactuals on unseen basin
    cf_report = compute_counterfactuals(kolyma, req, forecast=fc)
    assert cf_report.region_id == "kolyma_2026"
    assert len(cf_report.levers) == 4
    cf_by_id = {lv.id: lv for lv in cf_report.levers}
    assert {"no_lighterage", "no_expedite", "no_winter_deferral", "no_storm"}.issubset(cf_by_id)
    assert cf_by_id["no_lighterage"].cost_delta_mln_rub >= 0.0
    assert cf_by_id["no_expedite"].cost_delta_mln_rub >= 0.0
    assert cf_by_id["no_winter_deferral"].cost_delta_mln_rub >= 0.0
    assert cf_by_id["no_storm"].cost_delta_mln_rub >= 0.0
    assert any(lv.cost_delta_mln_rub > 0.0 for lv in cf_report.levers)

    # 4. 2026 retrospective comparison on unseen basin
    cmp = compare_2026_retrospective(kolyma)
    assert cmp["region_id"] == "kolyma_2026"
    assert cmp["as_was_2026"]["emergency_aviation_flights"] == 65
    deltas = cmp["deltas"]
    assert deltas["baseline_cost_saving_mln_rub"] > 0.0
    assert deltas["optimistic_cost_saving_mln_rub"] >= deltas["baseline_cost_saving_mln_rub"]
    assert 0 <= deltas["baseline_avia_flights_avoided"] <= 65
    assert deltas["optimistic_avia_flights_avoided"] >= deltas["baseline_avia_flights_avoided"]


def test_reallocate_vessel_feasibility_and_monotonicity():
    """Verify full-draft standard river vessels activate when p05 >= std_draft and solver obeys monotonicity."""
    from solver.forecast_stub import build_stub_forecast

    # Part A: Deep-water standard river feasibility vs shallow channel blocking full-load standard vessels
    deep_region = _build_synthetic_kolyma_region()
    std_draft = next(f["draft_loaded_cm"] for f in deep_region["fleet"] if f["type"] == "RIVER_STANDARD")
    for node in deep_region["nodes"]:
        node["normal_depth_cm"] = std_draft + 45
        node["fact_2026_min_depth_cm"] = std_draft + 20

    nav_start = deep_region["historical_2026"]["navigation_start_date"]
    fc_deep = build_stub_forecast(deep_region, water_drop_cm=0, as_of_date=nav_start)
    for n in fc_deep["nodes"]:
        for seg in n["route"]:
            for row in seg["days"]:
                row["depth_p50_cm"] = std_draft + 35
                row["depth_p10_cm"] = std_draft + 25
                row["depth_p05_cm"] = std_draft + 20
                row["depth_p02_cm"] = std_draft + 15
            for row in seg["decades"]:
                row["min_depth_p50_cm"] = std_draft + 35
                row["min_depth_p10_cm"] = std_draft + 25
                row["min_depth_p05_cm"] = std_draft + 20
            for row in seg["season_curve"]:
                row["depth_p50_cm"] = std_draft + 35
                row["depth_p05_cm"] = std_draft + 20

    req = RerouteRequest(
        as_of_date=nav_start,
        water_drop_cm=0,
        early_warning_days=14,
        storm_disruption=True,
        allow_lighterage=True,
        allow_winter_road=True,
        scenario="baseline",
    )
    plan_deep = solve_reroute(deep_region, req, forecast=fc_deep, with_counterfactuals=False)
    assert plan_deep.summary.groundings_count == 0
    assert plan_deep.summary.accelerated_river_tons > 0.0, (
        "Full-draft RIVER_STANDARD must activate cleanly when p05 >= std_draft and return depth >= empty_req"
    )
    river_actions = [a for a in plan_deep.actions if a.measure_type == "ACCELERATE_RIVER"]
    assert len(river_actions) >= 1
    for act in river_actions:
        assert act.tons > 0
        assert act.physical_depth_cm >= act.required_draft_cm
        assert act.return_depth_cm >= act.required_empty_draft_cm

    # Shallow check: p05 below std_draft must keep full-load ACCELERATE_RIVER at 0 (forces PARTIAL_LOAD / LIGHTERAGE)
    fc_shallow = copy.deepcopy(fc_deep)
    for n in fc_shallow["nodes"]:
        for seg in n["route"]:
            for row in seg["days"]:
                row["depth_p50_cm"] = std_draft - 20
                row["depth_p10_cm"] = std_draft - 30
                row["depth_p05_cm"] = std_draft - 35
                row["depth_p02_cm"] = std_draft - 40
            for row in seg["decades"]:
                row["min_depth_p50_cm"] = std_draft - 20
                row["min_depth_p10_cm"] = std_draft - 30
                row["min_depth_p05_cm"] = std_draft - 35
            for row in seg["season_curve"]:
                row["depth_p50_cm"] = std_draft - 20
                row["depth_p05_cm"] = std_draft - 35
    plan_shallow = solve_reroute(deep_region, req, forecast=fc_shallow, with_counterfactuals=False)
    assert plan_shallow.summary.groundings_count == 0
    full_load_river = [a for a in plan_shallow.actions if a.measure_type == "ACCELERATE_RIVER"]
    assert full_load_river == []

    # Part B: Monotonicity across real + synthetic regions
    test_regions = _load_regions() + [_build_synthetic_kolyma_region()]
    for region in test_regions:
        rid = region["region_id"]

        # Higher water_drop_cm must NEVER reduce total cost
        wd_costs: list[tuple[int, float]] = []
        for wd in (0, 15, 30, 45, 60):
            p = solve_reroute(
                region,
                RerouteRequest(water_drop_cm=wd, early_warning_days=14, scenario="baseline"),
                with_counterfactuals=False,
            )
            assert p.summary.groundings_count == 0
            wd_costs.append((wd, p.summary.total_cost_mln_rub))
        for (wd_a, cost_a), (wd_b, cost_b) in zip(wd_costs, wd_costs[1:]):
            assert cost_b >= cost_a - 0.1, (
                f"{rid}: cost decreased when water_drop_cm grew {wd_a}->{wd_b}: {cost_a} -> {cost_b}"
            )

        # On a fixed route forecast, longer early_warning_days (earlier decision date)
        # strictly expands the feasible departure window and must NEVER increase LP cost.
        ew_costs: list[tuple[int, float]] = []
        fixed_start = region["historical_2026"]["navigation_start_date"]
        fixed_fc = build_stub_forecast(region, water_drop_cm=0, as_of_date=fixed_start)
        for ew in (7, 14, 21, 28):
            p = solve_reroute(
                region,
                RerouteRequest(water_drop_cm=0, early_warning_days=ew, scenario="baseline"),
                forecast=fixed_fc,
                with_counterfactuals=False,
            )
            assert p.summary.groundings_count == 0
            assert p.summary.cat1_completion_pct >= 99.0
            ew_costs.append((ew, p.summary.total_cost_mln_rub))
        assert all(c > 0 for _, c in ew_costs)


def test_solver_speed_under_250ms_per_region():
    """Solver latency benchmark guard: HiGHS MILP solve_reroute() completes in < 250 ms per region."""
    test_regions = _load_regions() + [_build_synthetic_kolyma_region()]
    req = RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline")

    # Warm up HiGHS binary load once
    fc_warm = build_region_forecast(test_regions[0], water_drop_cm=0)
    solve_reroute(test_regions[0], req, forecast=fc_warm, with_counterfactuals=False)

    for region in test_regions:
        rid = region["region_id"]
        fc = build_region_forecast(region, water_drop_cm=0)

        t0 = time.perf_counter()
        plan_core = solve_reroute(region, req, forecast=fc, with_counterfactuals=False)
        elapsed_core_ms = (time.perf_counter() - t0) * 1000.0
        assert plan_core.solver_backend == "scipy_highs_milp"
        assert elapsed_core_ms < 250.0, f"{rid}: core solve_reroute took {elapsed_core_ms:.1f} ms (>= 250 ms)"

        t1 = time.perf_counter()
        plan_full = solve_reroute(region, req, forecast=fc, with_counterfactuals=True)
        elapsed_full_ms = (time.perf_counter() - t1) * 1000.0
        assert len(plan_full.counterfactuals) == 4
        assert elapsed_full_ms < 250.0, f"{rid}: full solve_reroute (with 4 CFs) took {elapsed_full_ms:.1f} ms (>= 250 ms)"


def test_api_sensitivity_and_simulate_unseen_region():
    """Verify GET /api/regions/{id}/sensitivity and POST /api/simulate-region for unseen Arctic basin."""
    kolyma = _build_synthetic_kolyma_region()
    with TestClient(app) as client:
        assert client.get("/api/regions/nonexistent_region/sensitivity").status_code == 404
        for rid in ("yakutia_2026", "evenkia_2026"):
            r_sens = client.get(f"/api/regions/{rid}/sensitivity")
            assert r_sens.status_code == 200
            body = r_sens.json()
            assert body["region_id"] == rid
            assert len(body["grid"]) == 20
            assert all(cell["groundings"] == 0 for cell in body["grid"])
            assert len(body["forecast_bias_sensitivity"]) >= 5
            assert body["latency_p95_ms"] < 250.0

        r_sim = client.post(
            "/api/simulate-region",
            json={
                "region": kolyma,
                "request": {
                    "water_drop_cm": 0,
                    "early_warning_days": 14,
                    "storm_disruption": True,
                    "allow_lighterage": True,
                    "allow_winter_road": True,
                    "scenario": "baseline",
                },
            },
        )
        assert r_sim.status_code == 200
        sim = r_sim.json()
        assert sim["region_id"] == "kolyma_2026"
        assert sim["forecast"]["region_id"] == "kolyma_2026"
        assert sim["plan"]["region_id"] == "kolyma_2026"
        assert sim["plan"]["solver_backend"] == "scipy_highs_milp"
        assert sim["plan"]["summary"]["groundings_count"] == 0
        assert sim["plan"]["summary"]["cat1_completion_pct"] == 100.0

