"""Explainability engine: deterministic 4-scenario counterfactual ablation,
HiGHS LP shadow prices / bottleneck marginal costs (+1 cm finite difference),
and +/-20% relative modal tariff robustness.

100% region-agnostic: reads all parameters from the region dictionary and forecast.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

from solver.models import (
    CounterfactualImpact,
    CounterfactualReport,
    ReroutePlan,
    RerouteRequest,
    RobustnessSummary,
    ShadowPriceItem,
)

PlanSolverFn = Callable[[dict[str, Any], RerouteRequest, dict[str, Any] | None, bool], ReroutePlan]


def _fmt_num(val: float, decimals: int = 0) -> str:
    """Format numeric value with space thousands separator without mutating punctuation."""
    return f"{val:,.{decimals}f}".replace(",", " ")


def _resolve_plan_solver(solve_core_fn: PlanSolverFn | None) -> PlanSolverFn:
    if solve_core_fn is not None:
        return solve_core_fn
    from solver.optimizer import _compute_plan_core

    return _compute_plan_core


def _fleet_map_minimal(region: dict[str, Any]) -> dict[str, dict[str, Any]]:
    fleet = {f["type"]: f for f in region.get("fleet", [])}
    required = ("RIVER_STANDARD", "LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26")
    missing = [t for t in required if t not in fleet]
    if missing:
        raise ValueError(
            f"Region {region.get('region_id')} is missing required fleet types: {missing}"
        )
    return fleet


def _shift_forecast_depths(
    fc_src: dict[str, Any],
    delta_cm: float,
    target_node_id: str | None = None,
    target_segment_id: str | None = None,
) -> dict[str, Any]:
    """Shift forecast depths by ``delta_cm`` (positive = deeper, negative = shallower).

    Updates both route-level daily curves and legacy top-level node fields.
    """
    fc_copy = copy.deepcopy(fc_src)
    for nd in fc_copy.get("nodes", []):
        # Участок — физический объект: при target_segment_id сдвигаем его во всех узлах, где он на маршруте.
        if target_segment_id is None and target_node_id is not None and str(nd.get("node_id")) != target_node_id:
            continue
        if target_segment_id is not None and not any(
            str(seg.get("segment_id")) == target_segment_id for seg in nd.get("route", [])
        ):
            continue
        for key in () if target_segment_id is not None else (
            "forecast_min_depth_cm",
            "forecast_depth_p10_cm",
            "forecast_depth_p05_cm",
            "forecast_depth_p02_cm",
            "depth_p05_cm",
            "depth_p02_cm",
            "forecast_depth_p90_cm",
        ):
            if nd.get(key) is not None:
                nd[key] = max(0, int(round(float(nd[key]) + delta_cm)))
        if target_segment_id is None and nd.get("navigable_window_days") is not None:
            nd["navigable_window_days"] = max(
                0, int(nd["navigable_window_days"]) + int(round(delta_cm * 0.45))
            )
        for seg in nd.get("route", []):
            if target_segment_id is not None and str(seg.get("segment_id")) != target_segment_id:
                continue
            for row in seg.get("days", []):
                for k in ("depth_p75_cm", "depth_p50_cm", "depth_p25_cm", "depth_p10_cm", "depth_p05_cm", "depth_p02_cm", "depth_p01_cm"):
                    if row.get(k) is not None:
                        row[k] = round(max(0.0, float(row[k]) + delta_cm), 2)
    return fc_copy


def _find_bottleneck_segment(fc_base: dict[str, Any]) -> tuple[str | None, str | None, str]:
    """Identify the shallowest limiting node & segment from route p05 curves."""
    best_node_id: str | None = None
    best_seg_id: str | None = None
    best_label = "лимитирующий перекат"
    best_depth = float("inf")

    for nd in fc_base.get("nodes", []):
        nid = str(nd.get("node_id", ""))
        route = nd.get("route") or []
        if route:
            for seg in route:
                depths = [float(r.get("depth_p10_cm", r["depth_p05_cm"])) for r in seg.get("days", [])]
                seg_min = min(depths) if depths else float("inf")
                if seg_min < best_depth:
                    best_depth = seg_min
                    best_node_id = nid
                    best_seg_id = str(seg.get("segment_id"))
                    best_label = str(seg.get("name_ru") or nd.get("limiting_shoal") or best_label)
        else:
            d = float(nd.get("forecast_depth_p05_cm", nd.get("forecast_min_depth_cm", 999)))
            if d < best_depth:
                best_depth = d
                best_node_id = nid
                best_seg_id = None
                best_label = str(nd.get("limiting_shoal") or best_label)
    return best_node_id, best_seg_id, best_label


def extract_lp_dual_items(lp_duals: dict[str, Any] | None) -> list[ShadowPriceItem]:
    """Convert raw HiGHS LP relaxation duals into structured Russian ShadowPriceItem entries."""
    items: list[ShadowPriceItem] = []
    if not lp_duals:
        return items

    # 1. Regional shallow-draft lighterage seasonal capacity dual
    lgt_cap = lp_duals.get("lighterage_fleet_capacity")
    if lgt_cap is not None:
        sp = round(max(0.0, float(lgt_cap["shadow_price_rub"])), 1)
        slack = round(max(0.0, float(lgt_cap["slack"])), 1)
        binding = bool(lgt_cap["is_binding"])
        if binding and sp > 0.0:
            expl = (
                f"Региональная мощность мелкосидящих барж полностью загружена (остаток 0 т): "
                f"каждая дополнительная тонна лихтеровки снижает стоимость плана на {_fmt_num(sp)} ₽/т."
            )
        else:
            expl = (
                f"Региональный лимит мелкосидящих барж не исчерпан (резерв {_fmt_num(slack)} т); "
                f"предельная теневая цена мощности равна 0 ₽/т."
            )
        items.append(
            ShadowPriceItem(
                constraint_id="lighterage_fleet_capacity",
                category="fleet_capacity",
                node_id=None,
                label_ru="Мощность флота лихтеровки (паузки)",
                shadow_price_rub_per_unit=sp,
                unit="₽/т",
                is_binding=binding,
                slack_value=slack,
                explanation_ru=expl,
            )
        )

    # 2. Regional standard vessel-days dual (report if active/binding, R4 #6)
    std_cap = lp_duals.get("standard_fleet_vessel_days")
    if std_cap is not None and bool(std_cap.get("is_binding")):
        sp = round(max(0.0, float(std_cap["shadow_price_rub"])), 1)
        slack = round(max(0.0, float(std_cap["slack"])), 1)
        items.append(
            ShadowPriceItem(
                constraint_id="standard_fleet_vessel_days",
                category="fleet_capacity",
                node_id=None,
                label_ru="Ценность +1 судна стандартного флота на горизонт решения",
                shadow_price_rub_per_unit=sp,
                unit="₽/судно за горизонт",
                is_binding=True,
                slack_value=slack,
                explanation_ru=(
                    f"Стандартный речной флот загружен полностью в {int(std_cap.get('active_days', 0))} "
                    f"сут горизонта: ещё одно судно на весь горизонт экономит {_fmt_num(sp)} ₽ "
                    f"(в самый напряжённый день — {_fmt_num(round(float(std_cap.get('max_day_shadow_price_rub', 0.0)), 1))} ₽ "
                    f"за +1 судно на сутки)."
                ),
            )
        )

    # 3. Early-warning expedite window caps (if provided)
    exp_duals = sorted(
        lp_duals.get("expedite_window_caps", []),
        key=lambda d: (-float(d["shadow_price_rub"]), str(d["node_id"])),
    )
    for entry in exp_duals:
        sp = round(max(0.0, float(entry["shadow_price_rub"])), 1)
        slack = round(max(0.0, float(entry["slack"])), 1)
        binding = bool(entry["is_binding"])
        if not binding and sp <= 0.0:
            continue
        items.append(
            ShadowPriceItem(
                constraint_id=f"expedite_window_{entry['node_id']}",
                category="expedite_window",
                node_id=str(entry["node_id"]),
                label_ru=f"Окно ускоренного вывоза: {entry['node_name']}",
                shadow_price_rub_per_unit=sp,
                unit="₽/т",
                is_binding=binding,
                slack_value=slack,
                explanation_ru=(
                    f"Ограничение окна ранней отгрузки активно на узле «{entry['node_name']}»: "
                    f"+1 т ускоренного вывоза снижает затраты на {_fmt_num(sp)} ₽/т."
                ),
            )
        )

    # 4. Dead-gap 411-FZ Cat 1 protection constraint duals
    dg_duals = sorted(
        lp_duals.get("dead_gap_411fz", []),
        key=lambda d: (-float(d["shadow_price_rub"]), str(d["node_id"])),
    )
    if dg_duals:
        top_dg = dg_duals[0]
        sp = round(max(0.0, float(top_dg["shadow_price_rub"])), 1)
        binding = bool(top_dg["is_binding"])
        items.append(
            ShadowPriceItem(
                constraint_id=f"dead_gap_411fz_{top_dg['node_id']}",
                category="dead_gap_411fz",
                node_id=str(top_dg["node_id"]),
                label_ru=f"Защита «мёртвого зазора» 411-ФЗ (Кат. 1): {top_dg['node_name']}",
                shadow_price_rub_per_unit=sp,
                unit="₽/т",
                is_binding=binding,
                slack_value=round(max(0.0, float(top_dg["slack"])), 1),
                explanation_ru=(
                    f"Обязательная защита скоропорта/медикаментов 1-й категории в «мёртвый зазор» "
                    f"имеет предельную цену {_fmt_num(sp)} ₽/т (разница между предельным водным/авиа-маршрутом и зимником)."
                    if binding
                    else "Ограничение «мёртвого зазора» не активно: вся скоропортящаяся доля 1-й категории закрыта речным/лихтерным флотом."
                ),
            )
        )

    # 5. Per-node marginal fulfillment cost of +1 ton of Cat 1 demand (R4 #7)
    for entry in lp_duals.get("node_cat1_marginals", []):
        mc = round(max(0.0, float(entry["shadow_price_rub"])), 1)
        if mc <= 0.0:
            continue
        items.append(
            ShadowPriceItem(
                constraint_id=f"node_cat1_marginal_{entry['node_id']}",
                category="node_cat1_marginal",
                node_id=str(entry["node_id"]),
                label_ru=f"Предельная стоимость +1 т Кат. 1: {entry['node_name']}",
                shadow_price_rub_per_unit=mc,
                unit="₽/т",
                is_binding=True,
                slack_value=0.0,
                explanation_ru=(
                    f"Доставка дополнительной тонны груза 1-й категории в узел «{entry['node_name']}» "
                    f"обходится системе в {_fmt_num(mc)} ₽/т по предельному маршруту HiGHS LP."
                ),
            )
        )

    return items


def build_shadow_prices(
    region: dict[str, Any],
    req: RerouteRequest,
    fc_base: dict[str, Any],
    base_plan: ReroutePlan,
    lp_duals: dict[str, Any] | None = None,
    solve_core_fn: PlanSolverFn | None = None,
) -> list[ShadowPriceItem]:
    """Assemble exact HiGHS LP dual shadow prices + deterministic shoal-depth +1 cm sensitivity."""
    solver_fn = _resolve_plan_solver(solve_core_fn)
    items: list[ShadowPriceItem] = extract_lp_dual_items(lp_duals)

    # 6. Limiting shoal depth bottleneck marginal sensitivity (R4 #3):
    # конечная разность +1 см на узком участке (во всех узлах, где он на маршруте). Если +1 см попадает
    # на плато, тот же участок проверяется шагом ±10 см; метрика остаётся «на участке», знак не обрезается.
    tight_node_id, tight_seg_id, tight_shoal = _find_bottleneck_segment(fc_base)
    base_cost = base_plan.summary.total_cost_mln_rub
    fc_plus1 = _shift_forecast_depths(fc_base, +1.0, target_node_id=tight_node_id, target_segment_id=tight_seg_id)
    plan_plus1 = solver_fn(region, req, fc_plus1, False)
    diff_plus1_mln = base_cost - plan_plus1.summary.total_cost_mln_rub
    flights_diff = base_plan.summary.aviation_flights_count - plan_plus1.summary.aviation_flights_count

    if abs(diff_plus1_mln) > 1e-6:
        rub_per_cm = round(diff_plus1_mln * 1_000_000.0, 0)
        expl_shoal = (
            f"Конечная разность +1 см на узком участке «{tight_shoal}» меняет стоимость плана на "
            f"{_fmt_num(-diff_plus1_mln, 2)} млн ₽ ({_fmt_num(rub_per_cm)} ₽/см экономии, Δ авиарейсов: {-flights_diff})."
        )
    else:
        step_cm = 10
        fc_up = _shift_forecast_depths(fc_base, +float(step_cm), target_node_id=tight_node_id, target_segment_id=tight_seg_id)
        fc_dn = _shift_forecast_depths(fc_base, -float(step_cm), target_node_id=tight_node_id, target_segment_id=tight_seg_id)
        plan_up = solver_fn(region, req, fc_up, False).summary
        plan_dn = solver_fn(region, req, fc_dn, False).summary
        gain_up = base_cost - plan_up.total_cost_mln_rub
        loss_dn = plan_dn.total_cost_mln_rub - base_cost
        # Центральная разность по ±10 см на том же участке: ₽ экономии на +1 см.
        rub_per_cm = round(((gain_up + loss_dn) / 2.0) * 1_000_000.0 / float(step_cm), 0)
        expl_shoal = (
            f"При шаге +1 см на «{tight_shoal}» план на локальном плато. На том же участке: "
            f"+{step_cm} см меняет стоимость на {_fmt_num(-gain_up, 1)} млн ₽ "
            f"(Δ авиарейсов {plan_up.aviation_flights_count - base_plan.summary.aviation_flights_count}), "
            f"−{step_cm} см — на {_fmt_num(loss_dn, 1)} млн ₽ "
            f"(Δ авиарейсов {plan_dn.aviation_flights_count - base_plan.summary.aviation_flights_count}); "
            f"в среднем {_fmt_num(rub_per_cm)} ₽ на 1 см."
        )

    items.append(
        ShadowPriceItem(
            constraint_id="shoal_draft_bottleneck",
            category="shoal_draft_bottleneck",
            node_id=tight_node_id,
            label_ru=f"Цена 1 см глубины на «{tight_shoal}»",
            shadow_price_rub_per_unit=rub_per_cm,
            unit="₽/см",
            is_binding=abs(rub_per_cm) > 0.0,
            slack_value=0.0,
            explanation_ru=expl_shoal,
        )
    )

    return items


def compute_robustness(
    region: dict[str, Any],
    req: RerouteRequest,
    fc_base: dict[str, Any],
    base_plan: ReroutePlan,
    solve_core_fn: PlanSolverFn | None = None,
    shift_pct: float = 20.0,
) -> RobustnessSummary:
    """Stress-test LP optimal allocation under relative +/-shift_pct modal tariff shocks.

    Perturbs competing transport modes in opposite directions and re-solves HiGHS LP:
      1. lighterage +shift / winter_road -shift
      2. lighterage -shift / winter_road +shift
      3. aviation -shift / river +shift
      4. aviation +shift / river -shift
    """
    solver_fn = _resolve_plan_solver(solve_core_fn)
    s = shift_pct / 100.0
    factor_lo = max(0.1, 1.0 - s)
    factor_hi = 1.0 + s

    def _perturbed_region(mode_multipliers: dict[str, float]) -> dict[str, Any]:
        reg_copy = dict(region)
        new_fleet = []
        for f in region.get("fleet", []):
            fc = dict(f)
            ftype = str(fc.get("type", ""))
            mult = mode_multipliers.get(ftype, 1.0)
            if fc.get("tariff_rub_per_ton") is not None and mult != 1.0:
                fc["tariff_rub_per_ton"] = round(float(fc["tariff_rub_per_ton"]) * mult, 2)
            if fc.get("cost_per_flight_rub") is not None and mult != 1.0:
                fc["cost_per_flight_rub"] = round(float(fc["cost_per_flight_rub"]) * mult, 2)
            new_fleet.append(fc)
        reg_copy["fleet"] = new_fleet
        # Шок тарифов действует только на решения после даты решения (R4 #2).
        reg_copy["_already_cost_fleet"] = region.get("_already_cost_fleet") or region.get("fleet", [])
        return reg_copy

    shock_specs: list[tuple[str, str, dict[str, float]]] = [
        (
            "lighterage_plus20_winter_minus20",
            f"лихтеровка +{int(shift_pct)}% / зимник −{int(shift_pct)}%",
            {"LIGHTERAGE_BARGE": factor_hi, "WINTER_ROAD": factor_lo},
        ),
        (
            "lighterage_minus20_winter_plus20",
            f"лихтеровка −{int(shift_pct)}% / зимник +{int(shift_pct)}%",
            {"LIGHTERAGE_BARGE": factor_lo, "WINTER_ROAD": factor_hi},
        ),
        (
            "aviation_minus20_river_plus20",
            f"авиа −{int(shift_pct)}% / река +{int(shift_pct)}%",
            {"AVIATION_AN26": factor_lo, "RIVER_STANDARD": factor_hi},
        ),
        (
            "aviation_plus20_river_minus20",
            f"авиа +{int(shift_pct)}% / река −{int(shift_pct)}%",
            {"AVIATION_AN26": factor_hi, "RIVER_STANDARD": factor_lo},
        ),
    ]

    def _sig_changed(p1: ReroutePlan, p2: ReroutePlan) -> bool:
        s1, s2 = p1.summary, p2.summary
        if s1.aviation_flights_count != s2.aviation_flights_count:
            return True
        for a, b in (
            (s1.accelerated_river_tons, s2.accelerated_river_tons),
            (s1.lighterage_tons, s2.lighterage_tons),
            (s1.winter_road_tons, s2.winter_road_tons),
            (s1.deferred_tons, s2.deferred_tons),
            (s1.aviation_tons, s2.aviation_tons),
            (s1.unmet_tons, s2.unmet_tons),
        ):
            if abs(a - b) > 0.5:
                return True
        return False

    base_cost = float(base_plan.summary.total_cost_mln_rub)
    shock_costs: list[float] = [base_cost]
    changed_scenarios: list[str] = []
    changed_labels_ru: list[str] = []

    for shock_id, label_ru, mults in shock_specs:
        shock_plan = solver_fn(_perturbed_region(mults), req, fc_base, False)
        shock_costs.append(float(shock_plan.summary.total_cost_mln_rub))
        if _sig_changed(base_plan, shock_plan):
            changed_scenarios.append(shock_id)
            changed_labels_ru.append(label_ru)

    cost_min = round(min(shock_costs), 1)
    cost_max = round(max(shock_costs), 1)
    invariant = len(changed_scenarios) == 0
    status = "ROBUST" if invariant else "SENSITIVE"
    summary_ru = (
        f"План HiGHS LP структурно устойчив ко всем {len(shock_specs)} относительным ±{int(shift_pct)}% "
        f"шокам тарифов (лихтеровка↔зимник, авиа↔река): распределение тоннажа инвариантно, "
        f"коридор стоимости {_fmt_num(cost_min, 1)}–{_fmt_num(cost_max, 1)} млн ₽."
        if invariant
        else (
            f"При относительных ±{int(shift_pct)}% шоках тарифов между видами транспорта "
            f"аллокация перестраивается в {len(changed_scenarios)} из {len(shock_specs)} сценариев "
            f"({', '.join(changed_labels_ru)}); коридор стоимости "
            f"{_fmt_num(cost_min, 1)}–{_fmt_num(cost_max, 1)} млн ₽."
        )
    )
    return RobustnessSummary(
        tariff_shift_pct=shift_pct,
        perturbation_mode="relative_modal_tariffs",
        scenarios_tested=len(shock_specs),
        changed_scenarios=changed_scenarios,
        cost_minus_shift_mln_rub=cost_min,
        cost_base_mln_rub=base_cost,
        cost_plus_shift_mln_rub=cost_max,
        allocation_invariant=invariant,
        status=status,
        summary_ru=summary_ru,
    )


def compute_counterfactuals(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
    base_plan: ReroutePlan | None = None,
    solve_core_fn: PlanSolverFn | None = None,
) -> CounterfactualReport:
    """Canonical unified 4-scenario counterfactual engine (single source of truth for API & solver).

    Evaluates four physically valid LP ablations against ``base_plan``:
      1. ``no_lighterage``      — effect of shallow-draft lighterage
      2. ``no_expedite``        — effect of early warning vs reactive horizon (same scenario)
      3. ``no_winter_deferral`` — effect of winter road deferral with strict cargo conservation
      4. ``no_storm``           — cost added by regional hydro-meteorological disruption + water drop
    """
    from solver.optimizer import _decision_date, _ensure_route_forecast

    solver_fn = _resolve_plan_solver(solve_core_fn)
    decision = _decision_date(region, req)
    fc_base = _ensure_route_forecast(region, req, forecast, decision)
    plan = (
        base_plan
        if base_plan is not None
        else solver_fn(region, req, fc_base, True)
    )
    base_s = plan.summary
    fleet = _fleet_map_minimal(region)
    lgt_draft = int(fleet["LIGHTERAGE_BARGE"]["draft_loaded_cm"])
    ukc_cm = int((region.get("navigation_constraints") or {}).get("under_keel_clearance_cm", 15))
    hist = region.get("historical_2026") or {}
    disruption_type = hist.get("disruption_type", "storm_shoaling")

    # 1. No lighterage
    if req.allow_lighterage:
        cf_no_lgt = solver_fn(
            region,
            req.model_copy(update={"allow_lighterage": False}),
            fc_base,
            False,
        ).summary
        lgt_cost_delta = round(cf_no_lgt.total_cost_mln_rub - base_s.total_cost_mln_rub, 1)
        lgt_fl_delta = cf_no_lgt.aviation_flights_count - base_s.aviation_flights_count
        lgt_av_tons = round(cf_no_lgt.aviation_tons - base_s.aviation_tons, 1)
        lgt_unmet_delta = round(cf_no_lgt.unmet_tons - base_s.unmet_tons, 1)
        if base_s.lighterage_tons > 0:
            delta_sign = "+" if lgt_cost_delta >= 0 else "−"
            lgt_expl = (
                f"Без лихтеровки ({_fmt_num(base_s.lighterage_tons)} т) стоимость плана меняется "
                f"с {_fmt_num(base_s.total_cost_mln_rub, 1)} до {_fmt_num(cf_no_lgt.total_cost_mln_rub, 1)} млн ₽ "
                f"({delta_sign}{_fmt_num(abs(lgt_cost_delta), 1)} млн ₽), а число авиарейсов меняется "
                f"с {base_s.aviation_flights_count} до {cf_no_lgt.aviation_flights_count}."
            )
        else:
            lgt_expl = (
                f"При текущей глубине p05 лихтеровка не задействована "
                f"(требуется глубина ≥ {lgt_draft} см при полной загрузке с учётом УКЦ {ukc_cm} см)."
            )
        lgt_cf_cost = cf_no_lgt.total_cost_mln_rub
    else:
        alt_with_lgt = solver_fn(
            region,
            req.model_copy(update={"allow_lighterage": True}),
            fc_base,
            False,
        ).summary
        potential = round(base_s.total_cost_mln_rub - alt_with_lgt.total_cost_mln_rub, 1)
        lgt_cost_delta = 0.0
        lgt_fl_delta = 0
        lgt_av_tons = 0.0
        lgt_unmet_delta = 0.0
        lgt_cf_cost = base_s.total_cost_mln_rub
        lgt_expl = (
            f"Лихтеровка отключена в текущем запросе (включение опции может снизить затраты на "
            f"{_fmt_num(potential, 1)} млн ₽)."
            if potential > 0
            else "Лихтеровка отключена в текущем запросе и при данной глубине не даёт экономии."
        )

    # 2. No early expedite (compare vs reactive warning horizon <= early_warning_days)
    reactive_days = 5 if req.early_warning_days > 5 else 3
    if req.early_warning_days > reactive_days:
        req_reactive = req.model_copy(update={"early_warning_days": reactive_days, "as_of_date": None})
        # R4 #9: реактивный план выпускает прогноз на свою дату решения (forecast=None), а не переиспользует fc_base.
        cf_no_exp = solver_fn(region, req_reactive, None, False).summary
        exp_cost_delta = round(cf_no_exp.total_cost_mln_rub - base_s.total_cost_mln_rub, 1)
        exp_fl_delta = cf_no_exp.aviation_flights_count - base_s.aviation_flights_count
        exp_av_tons = round(cf_no_exp.aviation_tons - base_s.aviation_tons, 1)
        exp_unmet_delta = round(cf_no_exp.unmet_tons - base_s.unmet_tons, 1)
        exp_cf_cost = cf_no_exp.total_cost_mln_rub
        if exp_cost_delta >= 0:
            fl_phrase = (
                f"и предотвращает {exp_fl_delta} авиарейсов"
                if exp_fl_delta >= 0
                else f"при изменении числа авиарейсов на {abs(exp_fl_delta)} вверх"
            )
            exp_expl = (
                f"Раннее предупреждение за {req.early_warning_days} сут "
                f"(против реакции за {reactive_days} сут) экономит {_fmt_num(exp_cost_delta, 1)} млн ₽ "
                f"{fl_phrase}."
            )
        else:
            exp_expl = (
                f"Раннее решение за {req.early_warning_days} сут "
                f"(против реакции за {reactive_days} сут) дороже на {_fmt_num(abs(exp_cost_delta), 1)} млн ₽ "
                f"(число авиарейсов: {base_s.aviation_flights_count} против {cf_no_exp.aviation_flights_count})."
            )
    else:
        exp_cost_delta = 0.0
        exp_fl_delta = 0
        exp_av_tons = 0.0
        exp_unmet_delta = 0.0
        exp_cf_cost = base_s.total_cost_mln_rub
        exp_expl = (
            f"Заблаговременность уже на минимальном реактивном уровне ({req.early_warning_days} сут); "
            "резерва времени для ускорения речных рейсов нет."
        )

    # 3. No winter road deferral (strict cargo conservation with explicit unmet demand penalty -> never negative)
    if req.allow_winter_road:
        cf_no_win = solver_fn(
            region,
            req.model_copy(update={"allow_winter_road": False}),
            fc_base,
            False,
        ).summary
        win_cost_delta = round(cf_no_win.total_cost_mln_rub - base_s.total_cost_mln_rub, 1)
        win_fl_delta = cf_no_win.aviation_flights_count - base_s.aviation_flights_count
        win_av_tons = round(cf_no_win.aviation_tons - base_s.aviation_tons, 1)
        win_unmet_delta = round(cf_no_win.unmet_tons - base_s.unmet_tons, 1)
        win_cf_cost = cf_no_win.total_cost_mln_rub
        if win_cost_delta >= 0:
            win_expl = (
                f"Автозимник предотвращает {win_fl_delta:+d} авиарейсов и закрывает "
                f"{_fmt_num(max(0.0, win_unmet_delta))} т грузов, которые иначе остаются недовезёнными "
                f"(чистая экономия с учётом ущерба недопоставки: {_fmt_num(win_cost_delta, 1)} млн ₽)."
            )
        else:
            win_expl = (
                f"Автозимник увеличивает расчётную стоимость на {_fmt_num(abs(win_cost_delta), 1)} млн ₽ "
                f"(изменение авиарейсов: {win_fl_delta:+d})."
            )
    else:
        alt_with_win = solver_fn(
            region,
            req.model_copy(update={"allow_winter_road": True}),
            fc_base,
            False,
        ).summary
        potential_win = round(base_s.total_cost_mln_rub - alt_with_win.total_cost_mln_rub, 1)
        win_cost_delta = 0.0
        win_fl_delta = 0
        win_av_tons = 0.0
        win_unmet_delta = 0.0
        win_cf_cost = base_s.total_cost_mln_rub
        win_expl = (
            f"Перенос на автозимник отключён (недовоз: {_fmt_num(base_s.unmet_tons)} т); "
            f"включение автозимника снизит полные потери на {_fmt_num(potential_win, 1)} млн ₽."
            if potential_win > 0
            else f"Перенос на автозимник отключён (недовоз: {_fmt_num(base_s.unmet_tons)} т)."
        )

    # 4. Disruption & water drop cost (compare current plan against calm navigation)
    req_calm = req.model_copy(update={"storm_disruption": False, "water_drop_cm": 0})
    fc_calm_src = None if req.water_drop_cm > 0 else fc_base
    fc_calm = _ensure_route_forecast(region, req_calm, fc_calm_src, decision)
    cf_calm = solver_fn(region, req_calm, fc_calm, False).summary
    shock_cost = round(base_s.total_cost_mln_rub - cf_calm.total_cost_mln_rub, 1)
    shock_flights = base_s.aviation_flights_count - cf_calm.aviation_flights_count
    shock_av_tons = round(base_s.aviation_tons - cf_calm.aviation_tons, 1)
    shock_unmet = round(base_s.unmet_tons - cf_calm.unmet_tons, 1)

    if disruption_type == "summer_low_water":
        shock_title = "Цена летнего обмеления и просадки воды"
        shock_factor_ru = "Летнее обмеление"
    else:
        shock_title = "Цена шторма и просадки уровня воды"
        shock_factor_ru = "Штормовой фактор"

    if not req.storm_disruption and req.water_drop_cm == 0:
        shock_expl = "Режим спокойной навигации без аномального срыва и дополнительной просадки воды."
    elif not req.storm_disruption and req.water_drop_cm > 0:
        shock_expl = (
            f"Дополнительная просадка уровня воды −{req.water_drop_cm} см добавляет к плану "
            f"+{_fmt_num(shock_cost, 1)} млн ₽ и +{shock_flights} авиарейсов."
        )
    elif req.water_drop_cm > 0:
        shock_expl = (
            f"{shock_factor_ru} и дополнительная просадка −{req.water_drop_cm} см добавляют к плану "
            f"+{_fmt_num(shock_cost, 1)} млн ₽ и +{shock_flights} авиарейсов."
        )
    else:
        shock_expl = (
            f"{shock_factor_ru} 2026 года добавляет к плану "
            f"+{_fmt_num(shock_cost, 1)} млн ₽ и +{shock_flights} авиарейсов "
            f"относительно спокойной навигации."
        )

    levers = [
        CounterfactualImpact(
            id="no_lighterage",
            lever="no_lighterage",
            title_ru=f"Вклад лихтеровки (паузки ≤ {lgt_draft} см)",
            label_ru="Отключение лихтеровки",
            counterfactual_label_ru="Если отключить лихтеровку",
            cost_saving_mln_rub=lgt_cost_delta,
            cost_delta_mln_rub=lgt_cost_delta,
            avia_flights_saved=max(0, lgt_fl_delta),
            aviation_flights_delta=lgt_fl_delta,
            avia_tons_saved=lgt_av_tons,
            unmet_tons_delta=lgt_unmet_delta,
            counterfactual_cost_mln_rub=lgt_cf_cost,
            direction="saving",
            explanation_ru=lgt_expl,
            provenance="MODEL",
        ),
        CounterfactualImpact(
            id="no_expedite",
            lever="no_expedite",
            title_ru=f"Вклад раннего предупреждения ({req.early_warning_days} сут vs {reactive_days} сут)",
            label_ru=f"Позднее предупреждение ({reactive_days} сут вместо {req.early_warning_days})",
            counterfactual_label_ru=f"Без раннего прогноза (реакция за {reactive_days} сут)",
            cost_saving_mln_rub=exp_cost_delta,
            cost_delta_mln_rub=exp_cost_delta,
            avia_flights_saved=max(0, exp_fl_delta),
            aviation_flights_delta=exp_fl_delta,
            avia_tons_saved=exp_av_tons,
            unmet_tons_delta=exp_unmet_delta,
            counterfactual_cost_mln_rub=exp_cf_cost,
            direction="saving",
            explanation_ru=exp_expl,
            provenance="MODEL",
        ),
        CounterfactualImpact(
            id="no_winter_deferral",
            lever="no_winter_deferral",
            title_ru="Вклад переноса 2-й кат. и резерва на зимник",
            label_ru="Запрет переноса на зимник",
            counterfactual_label_ru="Если запретить перенос на автозимник",
            cost_saving_mln_rub=win_cost_delta,
            cost_delta_mln_rub=win_cost_delta,
            avia_flights_saved=max(0, win_fl_delta),
            aviation_flights_delta=win_fl_delta,
            avia_tons_saved=win_av_tons,
            unmet_tons_delta=win_unmet_delta,
            counterfactual_cost_mln_rub=win_cf_cost,
            direction="saving",
            explanation_ru=win_expl,
            provenance="MODEL",
        ),
        CounterfactualImpact(
            id="no_storm",
            lever="no_storm",
            title_ru=shock_title,
            label_ru="Сравнение со спокойной навигацией",
            counterfactual_label_ru="Сравнение с навигацией без срыва и доп. просадки",
            cost_saving_mln_rub=shock_cost,
            cost_delta_mln_rub=shock_cost,
            avia_flights_saved=shock_flights,
            aviation_flights_delta=shock_flights,
            avia_tons_saved=shock_av_tons,
            unmet_tons_delta=shock_unmet,
            counterfactual_cost_mln_rub=cf_calm.total_cost_mln_rub,
            direction="disruption_cost",
            explanation_ru=shock_expl,
            provenance="MODEL",
        ),
    ]

    return CounterfactualReport(
        region_id=region["region_id"],
        scenario=req.scenario,
        base_summary=base_s,
        fleet_metrics=plan.fleet_metrics,
        levers=levers,
        shadow_prices=list(plan.shadow_prices),
        provenance="MODEL",
    )


def compute_shadow_prices(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
) -> list[ShadowPriceItem]:
    """Compute exact HiGHS LP shadow prices + shoal-depth bottleneck sensitivity."""
    solver_fn = _resolve_plan_solver(None)
    plan = solver_fn(region, req, forecast, True)
    return list(plan.shadow_prices)


def _fmt_signed(val: float, decimals: int = 1) -> str:
    sign = "+" if val > 0 else ("−" if val < 0 else "")
    return f"{sign}{_fmt_num(abs(val), decimals)}"


def explain_pareto_strategy(
    strategy_id: str,
    label_ru: str,
    plan: ReroutePlan,
    base_plan: ReroutePlan,
    shadow_prices: list[ShadowPriceItem],
    *,
    excluded_actions: list[str] | None = None,
    node_caps: dict[str, dict[str, float]] | None = None,
) -> tuple[str, str, list[ShadowPriceItem]]:
    """Generate automated Russian hypothesis_ru & tradeoff_ru grounded in LP dual shadow prices."""
    s = plan.summary
    bs = base_plan.summary

    delta_cost = round(s.total_cost_mln_rub - bs.total_cost_mln_rub, 1)
    delta_cost_pct = (
        round((delta_cost / bs.total_cost_mln_rub) * 100.0, 2)
        if bs.total_cost_mln_rub > 0.0
        else 0.0
    )
    delta_fl = int(s.aviation_flights_count - bs.aviation_flights_count)
    delta_c1_pre = round(s.cat1_timely_pre_freeze_pct - bs.cat1_timely_pre_freeze_pct, 1)
    delta_lgt = round(s.lighterage_tons - bs.lighterage_tons, 1)
    delta_unmet = round(s.unmet_tons - bs.unmet_tons, 1)

    # Pick up to 3 most informative binding LP duals for grounding
    binding_duals = [sp for sp in shadow_prices if sp.is_binding and sp.shadow_price_rub_per_unit > 0.0]
    highlights = sorted(
        binding_duals,
        key=lambda sp: (
            0 if sp.category == "dead_gap_411fz" else (1 if sp.category == "fleet_capacity" else 2),
            -sp.shadow_price_rub_per_unit,
            sp.constraint_id,
        ),
    )[:3]
    if not highlights:
        highlights = list(shadow_prices[:2])

    dual_anchor = ""
    if highlights:
        top = highlights[0]
        dual_anchor = (
            f" Опорная теневая цена LP: «{top.label_ru}» = "
            f"{_fmt_num(top.shadow_price_rub_per_unit)} {top.unit}."
        )

    if strategy_id == "min_budget":
        hypothesis_ru = (
            f"Базовый оптимум HiGHS MILP минимизирует совокупный бюджет "
            f"({_fmt_num(s.total_cost_mln_rub, 1)} млн ₽) при 0 посадок на мель и "
            f"100% закрытии 1-й кат. 411-ФЗ (до ледостава {s.cat1_timely_pre_freeze_pct:.1f}%)."
            f"{dual_anchor}"
        )
        tradeoff_ru = (
            f"Эталон минимальной стоимости: лихтеровка {_fmt_num(s.lighterage_tons)} т, "
            f"зимник {_fmt_num(s.winter_road_tons)} т, авиамост {s.aviation_flights_count} рейс."
        )
    elif strategy_id == "max_cat1_pre_freeze":
        if delta_c1_pre > 0.05:
            # Name the modes that actually carry the extra cat-1 cargo (from the plan, not a template).
            shifts = [
                (name, round(after - before, 1))
                for name, after, before in (
                    ("авиамост", s.aviation_tons, bs.aviation_tons),
                    ("лихтеровка", s.lighterage_tons, bs.lighterage_tons),
                    ("речные рейсы", s.accelerated_river_tons, bs.accelerated_river_tons),
                )
            ]
            grown = [f"{name} {_fmt_signed(d, 0)} т" for name, d in shifts if d > 0.5]
            via = f" за счёт: {', '.join(grown)}" if grown else ""
            pp_ru = f"{delta_c1_pre:.1f}".replace(".", ",")
            hypothesis_ru = (
                f"Расчёт в два этапа: сначала максимум груза 1-й категории до ледостава, затем минимум "
                f"стоимости. Доля своевременного завоза растёт до {s.cat1_timely_pre_freeze_pct:.1f}% "
                f"(+{pp_ru} п.п. к мин. бюджету){via}; осадки не нарушены.{dual_anchor}"
            )
        else:
            hypothesis_ru = (
                f"Расчёт в два этапа: сначала максимум груза 1-й категории до ледостава, затем минимум "
                f"стоимости. При текущих глубинах и разрешённых мерах доля {s.cat1_timely_pre_freeze_pct:.1f}% "
                f"уже максимальна — план совпадает с «Мин. бюджет» по своевременности.{dual_anchor}"
            )
        tradeoff_ru = (
            f"Компромисс к «Мин. бюджет»: {_fmt_signed(delta_cost, 1)} млн ₽ "
            f"({_fmt_signed(delta_cost_pct, 1)}%), авиарейсы {_fmt_signed(delta_fl, 0)}, "
            f"Cat-1 до ледостава {_fmt_signed(delta_c1_pre, 1)} п.п., лихтеровка {_fmt_signed(delta_lgt, 0)} т."
        )
    elif strategy_id == "min_aviation":
        hypothesis_ru = (
            f"ε-ограничение на авиамост и перераспределение мелкосидящего флота под 1-ю категорию "
            f"сокращают вылеты Ан-26/Ми-8 до {s.aviation_flights_count} рейс. "
            f"(минимум, допустимый физикой осадок и защитой «мёртвого зазора» 411-ФЗ).{dual_anchor}"
        )
        tradeoff_ru = (
            f"Компромисс к «Мин. бюджет»: авиарейсы {_fmt_signed(delta_fl, 0)} "
            f"({s.aviation_flights_count} против {bs.aviation_flights_count}), "
            f"бюджет {_fmt_signed(delta_cost, 1)} млн ₽ ({_fmt_signed(delta_cost_pct, 1)}%), "
            f"Cat-1 до ледостава {_fmt_signed(delta_c1_pre, 1)} п.п."
        )
    elif strategy_id == "dispatcher_override":
        n_ex = len(excluded_actions or [])
        n_caps = sum(len(v) for v in (node_caps or {}).values())
        hypothesis_ru = (
            f"План HiGHS MILP с ручными ограничениями диспетчера "
            f"(исключений: {n_ex}, лимитов узлов: {n_caps}): перераспределяет оставшийся "
            f"флот без посадок на мель при строгом сохранении баланса масс.{dual_anchor}"
        )
        unmet_note = f", недовоз {_fmt_signed(delta_unmet, 1)} т" if abs(delta_unmet) > 0.05 else ""
        tradeoff_ru = (
            f"Цена ручных правок к «Мин. бюджет»: {_fmt_signed(delta_cost, 1)} млн ₽ "
            f"({_fmt_signed(delta_cost_pct, 1)}%), авиарейсы {_fmt_signed(delta_fl, 0)}, "
            f"Cat-1 до ледостава {_fmt_signed(delta_c1_pre, 1)} п.п.{unmet_note}."
        )
    else:
        hypothesis_ru = (
            f"Сбалансированный резерв: удерживает 20% запас провозной способности мелкосидящих "
            f"барж против внезапного обмеления/поломки при усиленном приоритете 1-й категории "
            f"({s.cat1_timely_pre_freeze_pct:.1f}% до ледостава).{dual_anchor}"
        )
        tradeoff_ru = (
            f"Компромисс к «Мин. бюджет»: {_fmt_signed(delta_cost, 1)} млн ₽ "
            f"({_fmt_signed(delta_cost_pct, 1)}%), авиарейсы {_fmt_signed(delta_fl, 0)}, "
            f"Cat-1 до ледостава {_fmt_signed(delta_c1_pre, 1)} п.п., лихтеровка {_fmt_signed(delta_lgt, 0)} т."
        )

    return hypothesis_ru, tradeoff_ru, highlights
