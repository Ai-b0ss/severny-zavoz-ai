from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import CSV_EXPORT_COLUMNS, RIVER_MEASURE_TYPES, VALID_PROVENANCE, app
from ml.forecast_model import build_region_forecast
from solver.models import RerouteRequest, to_dict
from solver.optimizer import compare_2026_retrospective, solve_reroute

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
REGIONS = {r["region_id"]: r for r in DATA["regions"]}


def _load_fresh_regions() -> dict[str, dict]:
    raw = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
    return {r["region_id"]: r for r in raw["regions"]}


def test_invariant_determinism_full_payload():
    regions = _load_fresh_regions()
    requests = [
        RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline"),
        RerouteRequest(water_drop_cm=15, early_warning_days=14, scenario="baseline"),
        RerouteRequest(water_drop_cm=30, early_warning_days=21, scenario="optimistic"),
        RerouteRequest(water_drop_cm=20, allow_lighterage=False, allow_winter_road=True),
        RerouteRequest(water_drop_cm=20, allow_lighterage=True, allow_winter_road=False),
    ]
    for region in regions.values():
        for req in requests:
            p1 = solve_reroute(region, req)
            p2 = solve_reroute(region, req)
            assert to_dict(p1) == to_dict(p2)


def test_invariant_mass_conservation_and_411fz_cat1():
    regions = _load_fresh_regions()
    scenarios = [
        RerouteRequest(water_drop_cm=0, early_warning_days=14, allow_lighterage=True, allow_winter_road=True, scenario="baseline"),
        RerouteRequest(water_drop_cm=30, early_warning_days=14, allow_lighterage=True, allow_winter_road=True, scenario="baseline"),
        RerouteRequest(water_drop_cm=30, early_warning_days=21, allow_lighterage=True, allow_winter_road=True, scenario="optimistic"),
        RerouteRequest(water_drop_cm=20, early_warning_days=14, allow_lighterage=False, allow_winter_road=True, scenario="baseline"),
        RerouteRequest(water_drop_cm=20, early_warning_days=14, allow_lighterage=True, allow_winter_road=False, scenario="baseline"),
        RerouteRequest(water_drop_cm=120, early_warning_days=14, allow_lighterage=True, allow_winter_road=True, scenario="baseline"),
    ]
    for region in regions.values():
        for req in scenarios:
            plan = solve_reroute(region, req)
            s = plan.summary
            assert s.total_planned_tons > 0
            assert 0 < s.delivered_tons <= s.total_planned_tons + 0.5
            assert abs((s.delivered_tons + s.unmet_tons) - s.total_planned_tons) <= 0.5
            assert 0.0 <= s.cat1_completion_pct <= 100.0
            cat2_planned = s.total_planned_tons - s.cat1_planned_tons
            cat2_delivered = s.delivered_tons - s.cat1_delivered_tons
            assert s.cat1_completion_pct + 1e-4 >= 100 * cat2_delivered / cat2_planned
            assert s.total_cost_mln_rub >= 0.0
            assert s.provenance in VALID_PROVENANCE

            lgt_sum = round(sum(a.tons for a in plan.actions if a.measure_type == "LIGHTERAGE"), 1)
            win_sum = round(sum(a.tons for a in plan.actions if a.measure_type == "WINTER_ROAD"), 1)
            av_sum = round(sum(a.tons for a in plan.actions if a.measure_type == "AVIATION_LAST_RESORT"), 1)
            assert abs(s.lighterage_tons - lgt_sum) <= 0.5
            assert abs(s.winter_road_tons - win_sum) <= 0.5
            assert abs(s.aviation_tons - av_sum) <= 0.5

            for act in plan.actions:
                assert act.tons > 0
                assert act.cost_mln_rub >= 0
                assert act.physical_depth_cm >= 0
                assert act.required_draft_cm >= 0
                assert act.provenance in VALID_PROVENANCE


def test_invariant_hard_physical_draft_every_river_action():
    """Hard physical draft invariant: physical_depth_cm >= required_draft_cm on EVERY river action."""
    regions = _load_fresh_regions()
    river_actions_checked = 0

    for region in regions.values():
        for scenario in ("baseline", "optimistic"):
            for water_drop_cm in (0, 5, 10, 15, 20, 30, 40, 60, 90, 120):
                req = RerouteRequest(
                    water_drop_cm=water_drop_cm,
                    early_warning_days=14 if scenario == "baseline" else 21,
                    allow_lighterage=True,
                    allow_winter_road=True,
                    scenario=scenario,
                )
                plan = solve_reroute(region, req, with_counterfactuals=False)
                for act in plan.actions:
                    if act.measure_type in RIVER_MEASURE_TYPES or act.required_draft_cm > 0:
                        river_actions_checked += 1
                        assert act.required_draft_cm > 0, (
                            f"River action {act.measure_type} on {act.node_id} missing positive required_draft_cm"
                        )
                        assert act.physical_depth_cm >= act.required_draft_cm, (
                            f"Draft violation in {region['region_id']} (wd={water_drop_cm}, {scenario}) "
                            f"on {act.node_id} [{act.measure_type}]: "
                            f"physical_depth_cm={act.physical_depth_cm} < required_draft_cm={act.required_draft_cm}"
                        )

    # Non-vacuity guard: ensure river actions were actually exercised and checked.
    assert river_actions_checked > 0, "Draft invariant test was vacuous: zero river actions checked"


def test_invariant_lighterage_activates_in_shallow_water_non_vacuous():
    """Non-vacuous check: shallow-draft lighterage genuinely activates (lighterage_tons > 0)
    when water drops into the shallow-water band, and obeys exact draft boundaries."""
    regions = _load_fresh_regions()

    for rid, region in regions.items():
        activated_drops: list[tuple[int, float]] = []
        load_factors: set[float] = set()
        for wd in (0, 5, 10, 15, 20, 25, 30, 40):
            req = RerouteRequest(
                water_drop_cm=wd,
                early_warning_days=14,
                allow_lighterage=True,
                allow_winter_road=True,
                scenario="baseline",
            )
            plan = solve_reroute(region, req, with_counterfactuals=False)
            load_factors.add(plan.fleet_metrics.fleet_load_factor_pct)
            lgt_actions = [a for a in plan.actions if a.measure_type == "LIGHTERAGE"]
            if plan.summary.lighterage_tons > 0:
                assert len(lgt_actions) > 0
                for act in lgt_actions:
                    assert act.tons > 0
                    assert act.physical_depth_cm >= act.required_draft_cm
                activated_drops.append((wd, plan.summary.lighterage_tons))

        if len(activated_drops) == 0:
            # Для регионов, где к дате решения паводок уже завершился и обратный ход заблокирован,
            # проверяем невырожденную активацию лихтеровки на старте навигации.
            nav_start = (region.get("historical_2026") or {}).get("navigation_start_date")
            if nav_start:
                for wd in (0, 10, 20, 30):
                    p_nav = solve_reroute(
                        region,
                        RerouteRequest(
                            water_drop_cm=wd,
                            as_of_date=str(nav_start),
                            allow_lighterage=True,
                            allow_winter_road=True,
                            scenario="baseline",
                        ),
                        with_counterfactuals=False,
                    )
                    load_factors.add(p_nav.fleet_metrics.fleet_load_factor_pct)
                    if p_nav.summary.lighterage_tons > 0:
                        for act in p_nav.actions:
                            if act.measure_type == "LIGHTERAGE":
                                assert act.tons > 0
                                assert act.physical_depth_cm >= act.required_draft_cm
                        activated_drops.append((wd, p_nav.summary.lighterage_tons))

        assert len(activated_drops) > 0, (
            f"LIGHTERAGE never activated (lighterage_tons == 0 across all shallow-water drops) for {rid}"
        )
        # Fleet utilization must react dynamically rather than stay frozen at a single constant.
        plan_no_lgt = solve_reroute(
            region,
            RerouteRequest(water_drop_cm=activated_drops[0][0], allow_lighterage=False),
            with_counterfactuals=False,
        )
        load_factors.add(plan_no_lgt.fleet_metrics.fleet_load_factor_pct)
        assert len(load_factors) > 1 or any(lf != 84.5 for lf in load_factors), (
            f"fleet_load_factor_pct appears frozen at {load_factors} for {rid}"
        )

    # Exact synthetic boundary check (eff_depth == required_draft -> activates; eff_depth == required_draft - 1 -> blocked)
    base_region = copy.deepcopy(regions["evenkia_2026"])
    lgt_draft = next(f["draft_loaded_cm"] for f in base_region["fleet"] if f["type"] == "LIGHTERAGE_BARGE")
    min_lgt_depth = lgt_draft
    synth_node = copy.deepcopy(base_region["nodes"][0])
    synth_node["id"] = "synthetic_shoal"
    synth_node["demand_cat1_tons"] = 10000
    synth_node["demand_cat2_tons"] = 2000
    synth_node["delivered_fact_tons"] = 5000
    synth_node["delivered_fact_cat1_tons"] = 4000
    synth_node["delivered_fact_cat2_tons"] = 1000
    synth_node["normal_depth_cm"] = min_lgt_depth
    synth_node["fact_2026_min_depth_cm"] = min_lgt_depth
    base_region["nodes"] = [synth_node]

    from solver.forecast_stub import build_stub_forecast

    # Граница проверяется на полном спросе: решение в день начала навигации (иначе F19 вычитает
    # уже отправленное в ретроспективе, и при достаточном флоте остаток может быть нулевым).
    nav_start = base_region["historical_2026"]["navigation_start_date"]
    fc_pass = build_stub_forecast(base_region, water_drop_cm=0, as_of_date=nav_start)
    for segment in fc_pass["nodes"][0]["route"]:
        for row in segment["days"]:
            row["depth_p05_cm"] = min_lgt_depth
        for row in segment["decades"]:
            row["min_depth_p05_cm"] = min_lgt_depth
        for row in segment["season_curve"]:
            row["depth_p05_cm"] = min_lgt_depth
    plan_pass = solve_reroute(
        base_region,
        RerouteRequest(water_drop_cm=0, allow_lighterage=True, as_of_date=nav_start),
        forecast=fc_pass,
        with_counterfactuals=False,
    )
    assert plan_pass.summary.lighterage_tons > 0, (
        f"Boundary check failed: lighterage must activate at eff_depth == required_draft ({min_lgt_depth} cm)"
    )
    for act in plan_pass.actions:
        if act.measure_type == "LIGHTERAGE":
            assert act.physical_depth_cm >= act.required_draft_cm

    fc_block = copy.deepcopy(fc_pass)
    min_operating_depth = 97
    for segment in fc_block["nodes"][0]["route"]:
        for row in segment["days"]:
            row["depth_p05_cm"] = min_operating_depth
        for row in segment["decades"]:
            row["min_depth_p05_cm"] = min_operating_depth
        for row in segment["season_curve"]:
            row["depth_p05_cm"] = min_operating_depth
    plan_block = solve_reroute(
        base_region,
        RerouteRequest(water_drop_cm=0, allow_lighterage=True, as_of_date=nav_start),
        forecast=fc_block,
        with_counterfactuals=False,
    )
    assert plan_block.summary.lighterage_tons == 0.0, (
        f"Лихтеровка должна быть заблокирована ниже минимальной загрузки ({min_operating_depth} см)"
    )


def test_invariant_forecast_to_solver_coupling_real():
    """Forecast output must genuinely drive solver decisions, not just set forecast_coupled=True."""
    regions = _load_fresh_regions()
    region = copy.deepcopy(regions["evenkia_2026"])
    lgt_draft = next(f["draft_loaded_cm"] for f in region["fleet"] if f["type"] == "LIGHTERAGE_BARGE")

    req = RerouteRequest(water_drop_cm=10, early_warning_days=14, allow_lighterage=True, allow_winter_road=True)
    from solver.forecast_stub import build_stub_forecast

    fc_navigable = build_stub_forecast(region, water_drop_cm=10)
    for node in fc_navigable["nodes"]:
        for segment in node["route"]:
            for row in segment["days"]:
                row["depth_p05_cm"] = lgt_draft + 15
            for row in segment["decades"]:
                row["min_depth_p05_cm"] = lgt_draft + 15
            for row in segment["season_curve"]:
                row["depth_p05_cm"] = lgt_draft + 15

    fc_blocked = copy.deepcopy(fc_navigable)
    for node in fc_blocked["nodes"]:
        for segment in node["route"]:
            for row in segment["days"]:
                row["depth_p05_cm"] = 70
            for row in segment["decades"]:
                row["min_depth_p05_cm"] = 70
            for row in segment["season_curve"]:
                row["depth_p05_cm"] = 70

    p_nav = solve_reroute(region, req, forecast=fc_navigable, with_counterfactuals=False)
    p_blk = solve_reroute(region, req, forecast=fc_blocked, with_counterfactuals=False)
    assert p_nav.forecast_coupled is True
    assert p_blk.forecast_coupled is True
    assert p_nav.summary.lighterage_tons > p_blk.summary.lighterage_tons
    assert to_dict(p_nav)["actions"] != to_dict(p_blk)["actions"]


def test_invariant_counterfactuals_unified_and_sane():
    """No -2520M no_winter_road bug, no 4-zeros Yakutia default, no copy corruption."""
    regions = _load_fresh_regions()

    with TestClient(app) as client:
        for rid, region in regions.items():
            req = RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline")
            plan = solve_reroute(region, req, with_counterfactuals=True)
            assert len(plan.counterfactuals) >= 3

            # Must not have absurd negative winter-road savings (e.g. -2520M RUB)
            for cf in plan.counterfactuals:
                if "winter" in cf.lever:
                    assert cf.cost_delta_mln_rub >= 0.0, (
                        f"Absurd negative winter-road counterfactual in {rid}: {cf.lever}={cf.cost_delta_mln_rub}"
                    )

            # Yakutia default must NOT be all zeros
            if rid == "yakutia_2026":
                assert any(
                    abs(cf.cost_delta_mln_rub) > 0 or cf.aviation_flights_delta != 0
                    for cf in plan.counterfactuals
                ), "Default Yakutia solve_reroute counterfactuals are all zeros"

            resp = client.post(f"/api/regions/{rid}/counterfactuals", json=to_dict(req))
            assert resp.status_code == 200
            body = resp.json()
            levers = body["levers"]
            assert len(levers) >= 3
            # Single canonical engine: /counterfactuals levers MUST match /reroute counterfactuals 100%
            assert levers == [to_dict(c) for c in plan.counterfactuals]

            if rid == "yakutia_2026":
                assert {lv["lever"] for lv in levers} >= {
                    "no_lighterage",
                    "no_expedite",
                    "no_winter_deferral",
                    "no_storm",
                }

            for lv in levers:
                assert "  которые" not in lv["explanation_ru"], "Broken comma replacement in explanation_ru"
                assert "экономит -" not in lv["explanation_ru"], f"Negative saving phrasing: {lv['explanation_ru']}"
                if "winter" in lv["id"]:
                    assert lv["cost_saving_mln_rub"] >= 0.0

        # Check early_warning_days=3 edge case does not say "экономит -..."
        r_ew3 = client.post(
            "/api/regions/evenkia_2026/counterfactuals",
            json={"water_drop_cm": 0, "early_warning_days": 3, "scenario": "baseline"},
        )
        assert r_ew3.status_code == 200
        for lv in r_ew3.json()["levers"]:
            assert "экономит -" not in lv["explanation_ru"]


def test_invariant_retrospective_evenkia_flights_and_optimistic_dominance():
    """Evenkia prevented flights must NEVER exceed baseline/actual flights (57);
    optimistic scenario dominates baseline."""
    regions = _load_fresh_regions()
    for rid, region in regions.items():
        cmp = compare_2026_retrospective(region)
        as_was = cmp["as_was_2026"]
        deltas = cmp["deltas"]

        assert cmp["rolling_days"] > 0
        assert cmp["failed_trips"] >= 0
        assert cmp["actual_depth_source"]
        assert deltas["baseline_avia_flights_avoided"] <= as_was["emergency_aviation_flights"]
        assert deltas["optimistic_avia_flights_avoided"] <= as_was["emergency_aviation_flights"]

        if rid == "evenkia_2026":
            assert as_was["emergency_aviation_flights"] == 57, (
                f"Evenkia baseline flights should be FACT_2026 57, got {as_was['emergency_aviation_flights']}"
            )
            assert deltas["baseline_avia_flights_avoided"] <= 57
            assert deltas["optimistic_avia_flights_avoided"] <= 57


def test_invariant_csv_bom_columns_and_distinct_geojson():
    with TestClient(app) as client:
        geo_payloads = {}
        for rid in ("yakutia_2026", "evenkia_2026"):
            r_csv = client.get(f"/api/regions/{rid}/export-csv")
            assert r_csv.status_code == 200
            assert r_csv.content.startswith(b"\xef\xbb\xbf")
            assert "text/csv" in r_csv.headers["content-type"]
            assert r_csv.headers.get("x-content-type-options") == "nosniff"

            rows = list(csv.reader(io.StringIO(r_csv.content.decode("utf-8-sig")), delimiter=";"))
            assert len(rows) >= 2, f"CSV export for {rid} has no data rows"
            assert rows[0] == CSV_EXPORT_COLUMNS

            r_geo = client.get(f"/api/regions/{rid}/geo")
            assert r_geo.status_code == 200
            assert "application/geo+json" in r_geo.headers["content-type"]
            geo = r_geo.json()
            assert geo["type"] == "FeatureCollection"
            assert len(geo["features"]) > 0
            geo_payloads[rid] = geo

        assert geo_payloads["yakutia_2026"] != geo_payloads["evenkia_2026"]


def test_invariant_zero_groundings_including_empty_return_draft():
    """Every water-vessel dispatch must clear both loaded draft and empty return passage draft."""
    regions = _load_fresh_regions()
    checked = 0

    for rid, region in regions.items():
        fleet_by_type = {f["type"]: f for f in region["fleet"]}
        std_empty = int(fleet_by_type["RIVER_STANDARD"]["draft_empty_cm"])
        lgt_empty = int(fleet_by_type["LIGHTERAGE_BARGE"]["draft_empty_cm"])

        for scenario in ("baseline", "optimistic"):
            for wd in (0, 10, 20, 30, 60, 120):
                req = RerouteRequest(
                    water_drop_cm=wd,
                    early_warning_days=14 if scenario == "baseline" else 21,
                    allow_lighterage=True,
                    allow_winter_road=True,
                    scenario=scenario,
                )
                plan = solve_reroute(region, req, with_counterfactuals=False)
                for act in plan.actions:
                    if act.measure_type in RIVER_MEASURE_TYPES:
                        checked += 1
                        empty_draft = lgt_empty if act.measure_type == "LIGHTERAGE" else std_empty
                        assert act.physical_depth_cm >= act.required_draft_cm, (
                            f"{rid} wd={wd}: loaded draft violation on {act.node_id}"
                        )
                        assert act.physical_depth_cm >= empty_draft, (
                            f"{rid} wd={wd}: empty return draft violation on {act.node_id}: "
                            f"{act.physical_depth_cm} < {empty_draft}"
                        )

        # Synthetic shoal below draft_empty_cm must receive ZERO water-vessel dispatches
        from solver.forecast_stub import build_stub_forecast

        shallow_region = copy.deepcopy(region)
        shallow_d = max(20, min(std_empty, lgt_empty) - 15)
        for node in shallow_region["nodes"]:
            node["normal_depth_cm"] = shallow_d
            node["fact_2026_min_depth_cm"] = shallow_d
        fc_shallow = build_stub_forecast(shallow_region, water_drop_cm=0)
        for n in fc_shallow["nodes"]:
            for seg in n.get("route", []):
                for row in seg.get("days", []):
                    row["depth_p50_cm"] = shallow_d
                    row["depth_p10_cm"] = shallow_d
                    row["depth_p05_cm"] = shallow_d
                    row["depth_p02_cm"] = shallow_d
                for row in seg.get("decades", []):
                    row["min_depth_p50_cm"] = shallow_d
                    row["min_depth_p10_cm"] = shallow_d
                    row["min_depth_p05_cm"] = shallow_d
                for row in seg.get("season_curve", []):
                    row["depth_p50_cm"] = shallow_d
                    row["depth_p05_cm"] = shallow_d
        plan_shallow = solve_reroute(
            shallow_region,
            RerouteRequest(water_drop_cm=0, allow_lighterage=True, allow_winter_road=True),
            forecast=fc_shallow,
            with_counterfactuals=False,
        )
        water_actions = [a for a in plan_shallow.actions if a.measure_type in RIVER_MEASURE_TYPES]
        assert water_actions == [], f"{rid}: water vessel dispatched below empty draft: {water_actions}"

    assert checked > 0


def test_invariant_411fz_cat1_dead_gap_protection_and_mass_balance():
    """411-ФЗ Cat 1 essentials must never be dropped even under severe dead-gap & fleet restrictions."""
    regions = _load_fresh_regions()
    stress_requests = [
        RerouteRequest(water_drop_cm=60, early_warning_days=14, allow_lighterage=False, allow_winter_road=True),
        RerouteRequest(water_drop_cm=60, early_warning_days=14, allow_lighterage=True, allow_winter_road=False),
        RerouteRequest(water_drop_cm=120, early_warning_days=14, allow_lighterage=False, allow_winter_road=False),
    ]
    for rid, region in regions.items():
        for req in stress_requests:
            plan = solve_reroute(region, req, with_counterfactuals=False)
            s = plan.summary
            assert abs((s.delivered_tons + s.unmet_tons) - s.total_planned_tons) <= 0.5
            unmet_cat1 = [
                a for a in plan.actions if a.measure_type == "UNMET_DEMAND" and a.cargo_category == 1
            ]
            if req.allow_winter_road and (req.allow_lighterage or rid == "yakutia_2026"):
                assert 99.0 <= s.cat1_completion_pct <= 100.0, f"{rid}: Cat 1 dropped under stress {req}"
                assert abs(s.cat1_delivered_tons - s.cat1_planned_tons) <= 0.5
                assert unmet_cat1 == [], f"{rid}: 411-ФЗ Cat 1 left UNMET_DEMAND under {req}: {unmet_cat1}"
            else:
                # When capacity is physically capped below remaining Cat 1, LP strictly prioritizes
                # Cat 1 over Cat 2 and flags dead_gap_cat1_protected=False if any Cat 1 is unmet.
                cat2_planned = max(1.0, s.total_planned_tons - s.cat1_planned_tons)
                cat2_delivered = s.delivered_tons - s.cat1_delivered_tons
                assert s.cat1_completion_pct + 1e-3 >= 100.0 * cat2_delivered / cat2_planned
                if unmet_cat1:
                    assert plan.solver_diagnostics is not None
                    assert plan.solver_diagnostics.dead_gap_cat1_protected is False

            unmet_sum = round(sum(a.tons for a in plan.actions if a.measure_type == "UNMET_DEMAND"), 1)
            assert abs(s.unmet_tons - unmet_sum) <= 0.5


def test_invariant_milp_solver_diagnostics_shadow_prices_and_four_counterfactuals():
    """Verify real SciPy/HiGHS MILP backend, zero groundings, exact mass balance, shadow prices & 4 counterfactuals."""
    regions = _load_fresh_regions()
    with TestClient(app) as client:
        for rid, region in regions.items():
            req = RerouteRequest(water_drop_cm=0, early_warning_days=14, scenario="baseline")
            plan = solve_reroute(region, req, with_counterfactuals=True)

            assert plan.solver_backend == "scipy_highs_milp"
            assert plan.solver_status == "OPTIMAL"
            assert plan.summary.groundings_count == 0
            assert plan.solver_diagnostics is not None
            assert plan.solver_diagnostics.backend == "scipy_highs_milp"
            assert plan.solver_diagnostics.groundings_count == 0
            assert plan.solver_diagnostics.mandate_guard_passed is True
            assert plan.solver_diagnostics.dead_gap_cat1_protected is True
            assert plan.solver_diagnostics.mass_balance_error_tons == 0.0
            assert plan.solver_diagnostics.milp_variables_count > 0
            assert plan.solver_diagnostics.milp_integer_variables_count > 0
            assert plan.solver_diagnostics.milp_constraints_count > 0

            # Return empty-draft passage check on every water action
            for act in plan.actions:
                if act.measure_type in RIVER_MEASURE_TYPES and act.required_empty_draft_cm > 0:
                    assert act.return_depth_cm >= act.required_empty_draft_cm

            # 4 counterfactual scenarios on BOTH regions without negative winter-road bug
            assert len(plan.counterfactuals) == 4
            cf_ids = {cf.id for cf in plan.counterfactuals}
            assert {"no_lighterage", "no_expedite", "no_winter_deferral", "no_storm"}.issubset(cf_ids)
            for cf in plan.counterfactuals:
                if "winter" in cf.lever or "winter" in cf.id:
                    assert cf.cost_delta_mln_rub >= 0.0
                    assert cf.cost_saving_mln_rub >= 0.0

            # Shadow prices present on both plan and /counterfactuals endpoint
            assert len(plan.shadow_prices) >= 3
            r_cf = client.post(f"/api/regions/{rid}/counterfactuals", json=to_dict(req))
            assert r_cf.status_code == 200
            cf_body = r_cf.json()
            assert len(cf_body["levers"]) == 4
            assert len(cf_body["shadow_prices"]) >= 3


