from __future__ import annotations
import math
from typing import Any
from ml.forecast_model import build_region_forecast
from solver.models import (
    CorporateFleetMetrics,
    CounterfactualImpact,
    RerouteAction,
    ReroutePlan,
    RerouteRequest,
    RerouteSummary,
    to_dict,
)


def _fleet_map(region: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {f["type"]: f for f in region["fleet"]}


def _compute_plan_core(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
) -> ReroutePlan:
    # Явная связка моделей (ответ Елизаветы #3): солвер работает поверх выхода ml/forecast_model.py
    fc = forecast if forecast is not None else build_region_forecast(region, water_drop_cm=req.water_drop_cm)
    fc_nodes = {n["node_id"]: n for n in fc["nodes"]}

    fleet = _fleet_map(region)
    river_std = fleet["RIVER_STANDARD"]
    lighterage = fleet["LIGHTERAGE_BARGE"]
    winter_road = fleet["WINTER_ROAD"]
    aviation = fleet["AVIATION_AN26"]

    warning_factor = min(0.82, (req.early_warning_days / 28.0) * 0.65 * (1.22 if req.scenario == "optimistic" else 1.0))
    if not req.storm_disruption:
        warning_factor = min(0.92, warning_factor + 0.15)

    actions: list[RerouteAction] = []
    tot_p = tot_d = c1_p = c1_d = c1_timely = tot_c = lgt_t = win_t = av_t = 0.0

    for node in region["nodes"]:
        c1, c2 = float(node["demand_cat1_tons"]), float(node["demand_cat2_tons"])
        if c1 + c2 <= 0:
            continue
        tot_p += c1 + c2
        c1_p += c1

        fc_node = fc_nodes.get(node["id"], {})
        eff_depth = int(fc_node.get("forecast_min_depth_cm", max(70, node["fact_2026_min_depth_cm"] - req.water_drop_cm)))
        # ЖЁСТКАЯ ФИЗИКА ОСАДКИ (фикс бага из CODEX_ARCH_AUDIT.md!):
        # стандартное судно проходит только при depth >= draft_loaded_cm (или в раннее паводковое окно),
        # лихтеровка физически РАЗРЕШЕНА ТОЛЬКО если eff_depth >= lighterage["draft_loaded_cm"]!
        lighterage_physically_possible = eff_depth >= lighterage["draft_loaded_cm"]
        normal_depth = int(node["normal_depth_cm"])
        early_window_possible = normal_depth >= river_std["draft_loaded_cm"] or normal_depth >= lighterage["draft_loaded_cm"]

        cap = round(float(node["delivered_fact_tons"]) * (1.0 - min(0.45, req.water_drop_cm / 200.0)), 1)
        c1_std = min(c1, cap)
        c2_std = min(c2, max(0.0, cap - c1_std))
        c1_sf, c2_sf = max(0.0, c1 - c1_std), max(0.0, c2 - c2_std)

        tot_c += round(((c1_std + c2_std) * river_std["tariff_rub_per_ton"]) / 1_000_000, 2)
        tot_d += c1_std + c2_std
        c1_d += c1_std
        c1_timely += c1_std

        if c1_sf > 0:
            # 1. Ускоренный ранний рейс (пока держится паводковая глубина до спада)
            if early_window_possible:
                acc = round(c1_sf * min(0.55, warning_factor * 0.72), 1)
                if acc > 0:
                    cost = round((acc * river_std["tariff_rub_per_ton"] * 1.08) / 1_000_000, 2)
                    tot_c += cost; tot_d += acc; c1_d += acc; c1_timely += acc
                    c1_sf = max(0.0, round(c1_sf - acc, 1))
                    actions.append(RerouteAction(
                        node_id=node["id"], node_name=node["name"], river=node["river"],
                        measure_type="ACCELERATE_RIVER", measure_label_ru="Ускоренный приоритетный рейс (до спада воды)",
                        cargo_category=1, tons=acc, cost_mln_rub=cost, lead_time_days=max(4, req.early_warning_days - 4),
                        physical_depth_cm=normal_depth, required_draft_cm=river_std["draft_loaded_cm"],
                        explanation_ru=f"По прогнозу ML за {req.early_warning_days} сут до обмеления (спад до {eff_depth} см на «{node['limiting_shoal']}») приоритетно отгружаем {acc:,.0f} т грузов 1-й категории по высокой воде ({normal_depth} см).".replace(",", " "),
                    ))

            # 2. Лихтеровка — ТОЛЬКО при соблюдении физического ограничения eff_depth >= draft_loaded_cm!
            if c1_sf > 0 and req.allow_lighterage and lighterage_physically_possible:
                lt = round(c1_sf * (0.78 if req.scenario == "optimistic" else 0.62), 1)
                if lt > 0:
                    cost = round((lt * lighterage["tariff_rub_per_ton"]) / 1_000_000, 2)
                    tot_c += cost; tot_d += lt; c1_d += lt; c1_timely += lt; lgt_t += lt
                    c1_sf = max(0.0, round(c1_sf - lt, 1))
                    actions.append(RerouteAction(
                        node_id=node["id"], node_name=node["name"], river=node["river"],
                        measure_type="LIGHTERAGE", measure_label_ru="Лихтеровка / паузка (осадка проверена)",
                        cargo_category=1, tons=lt, cost_mln_rub=cost, lead_time_days=12,
                        physical_depth_cm=eff_depth, required_draft_cm=lighterage["draft_loaded_cm"],
                        explanation_ru=f"Прогнозная глубина ({eff_depth} см) >= осадки лихтеровки ({lighterage['draft_loaded_cm']} см), но < полной осадки ({river_std['draft_loaded_cm']} см). Лихтеровка {lt:,.0f} т в {round(aviation['tariff_rub_per_ton']/lighterage['tariff_rub_per_ton'],1)}× дешевле авиа.".replace(",", " "),
                    ))

            # 3. Остаток 1-й категории: критичный минимум на «мёртвый зазор» — авиа; некритичный резерв — зимник
            if c1_sf > 0:
                if req.allow_winter_road:
                    crit_share = 0.04 if req.scenario == "optimistic" else 0.08
                    av = round(c1_sf * crit_share, 1)
                    wt = round(c1_sf - av, 1)
                else:
                    av, wt = c1_sf, 0.0

                if wt > 0:
                    cost = round((wt * winter_road["tariff_rub_per_ton"]) / 1_000_000, 2)
                    tot_c += cost; tot_d += wt; c1_d += wt; win_t += wt
                    reason_lgt = "" if lighterage_physically_possible else f" (лихтеровка заблокирована физически: {eff_depth} см < {lighterage['draft_loaded_cm']} см)"
                    actions.append(RerouteAction(
                        node_id=node["id"], node_name=node["name"], river=node["river"],
                        measure_type="WINTER_ROAD", measure_label_ru="Плановый зимник (резерв сверх мёртвого зазора)",
                        cargo_category=1, tons=wt, cost_mln_rub=cost, lead_time_days=node["dead_gap_days"],
                        physical_depth_cm=eff_depth, required_draft_cm=0,
                        explanation_ru=f"Планово контрактуем автозимник для {wt:,.0f} т резерва ТЭР{reason_lgt}.".replace(",", " "),
                    ))
                if av > 0:
                    cost = round((av * aviation["tariff_rub_per_ton"]) / 1_000_000, 2)
                    tot_c += cost; tot_d += av; c1_d += av; c1_timely += av; av_t += av
                    fl = max(1, math.ceil(av / aviation["capacity_tons"]))
                    actions.append(RerouteAction(
                        node_id=node["id"], node_name=node["name"], river=node["river"],
                        measure_type="AVIATION_LAST_RESORT", measure_label_ru="Точечный авиамост (крайняя мера)",
                        cargo_category=1, tons=av, cost_mln_rub=cost, lead_time_days=3,
                        physical_depth_cm=eff_depth, required_draft_cm=0,
                        explanation_ru=f"Критичный остаток ({av:,.1f} т, ~{fl} рейс.) доставляется авиацией для закрытия «мёртвого зазора» ({node['dead_gap_days']} сут).".replace(",", " "),
                    ))

        if c2_sf > 0 and req.allow_winter_road:
            cost = round((c2_sf * winter_road["tariff_rub_per_ton"]) / 1_000_000, 2)
            tot_c += cost; tot_d += c2_sf; win_t += c2_sf
            actions.append(RerouteAction(
                node_id=node["id"], node_name=node["name"], river=node["river"],
                measure_type="WINTER_ROAD", measure_label_ru="Перенос 2-й категории на автозимник",
                cargo_category=2, tons=c2_sf, cost_mln_rub=cost, lead_time_days=node["dead_gap_days"],
                physical_depth_cm=eff_depth, required_draft_cm=0,
                explanation_ru=f"Грузы 2-й категории ({c2_sf:,.0f} т) перенесены на зимник ради 1-й категории по 411-ФЗ.".replace(",", " "),
            ))

    fl_cnt = int(math.ceil(av_t / aviation["capacity_tons"])) if av_t > 0 else 0
    summary = RerouteSummary(
        total_planned_tons=round(tot_p, 1),
        delivered_tons=round(tot_d, 1),
        completion_pct=round((tot_d / tot_p) * 100, 1) if tot_p else 0.0,
        cat1_planned_tons=round(c1_p, 1),
        cat1_delivered_tons=round(c1_d, 1),
        cat1_completion_pct=round((c1_d / c1_p) * 100, 1) if c1_p else 0.0,
        cat1_timely_pre_freeze_tons=round(c1_timely, 1),
        cat1_timely_pre_freeze_pct=round((c1_timely / c1_p) * 100, 1) if c1_p else 0.0,
        total_cost_mln_rub=round(tot_c, 1),
        lighterage_tons=round(lgt_t, 1),
        winter_road_tons=round(win_t, 1),
        aviation_tons=round(av_t, 1),
        aviation_flights_count=fl_cnt,
    )

    # Корпоративные метрики перевозчика (ПАО «ЛОРП» / АО «ЕРП», Issue #13)
    is_yakutia = region["region_id"] == "yakutia_2026"
    carrier = "ПАО «ЛОРП»" if is_yakutia else "АО «ЕРП»"
    demurrage_rate = 350_000 if is_yakutia else 250_000
    vessels_active = 88 if is_yakutia else 18
    saved_days_per_vessel = (4.5 if req.scenario == "optimistic" else 3.0) * (req.early_warning_days / 14.0)
    saved_vessel_days = round(vessels_active * min(7.0, saved_days_per_vessel), 1)
    demurrage_saving = round((saved_vessel_days * demurrage_rate) / 1_000_000, 1)
    load_factor = round(84.5 if lgt_t == 0 else max(62.0, 84.5 - (lgt_t / max(1.0, tot_p)) * 28.0), 1)

    fleet_metrics = CorporateFleetMetrics(
        carrier_name=carrier,
        demurrage_rate_rub_per_day=demurrage_rate,
        saved_vessel_days=saved_vessel_days,
        demurrage_saving_mln_rub=demurrage_saving,
        fleet_load_factor_pct=load_factor,
    )

    return ReroutePlan(
        region_id=region["region_id"],
        region_name=region["name"],
        scenario=req.scenario,
        forecast_coupled=True,
        request=req,
        summary=summary,
        fleet_metrics=fleet_metrics,
        counterfactuals=[],
        actions=actions,
    )


def solve_reroute(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
    with_counterfactuals: bool = True,
) -> ReroutePlan:
    plan = _compute_plan_core(region, req, forecast=forecast)
    if with_counterfactuals:
        cfs: list[CounterfactualImpact] = []
        ablation_specs = [
            ("no_lighterage", "Отключение лихтеровки", req.copy(update={"allow_lighterage": False}) if hasattr(req, "copy") else req.model_copy(update={"allow_lighterage": False})),
            ("late_warning_5d", "Позднее предупреждение (5 сут вместо " + str(req.early_warning_days) + ")", req.copy(update={"early_warning_days": 5}) if hasattr(req, "copy") else req.model_copy(update={"early_warning_days": 5})),
            ("no_winter_road", "Запрет переноса на зимник", req.copy(update={"allow_winter_road": False}) if hasattr(req, "copy") else req.model_copy(update={"allow_winter_road": False})),
        ]
        for key, label, alt_req in ablation_specs:
            alt = _compute_plan_core(region, alt_req, forecast=forecast)
            cost_delta = round(alt.summary.total_cost_mln_rub - plan.summary.total_cost_mln_rub, 1)
            fl_delta = alt.summary.aviation_flights_count - plan.summary.aviation_flights_count
            cfs.append(CounterfactualImpact(
                lever=key,
                label_ru=label,
                cost_delta_mln_rub=cost_delta,
                aviation_flights_delta=fl_delta,
                explanation_ru=f"При сценарии «{label}» затраты изменяются на {cost_delta:+.1f} млн ₽, авиарейсы на {fl_delta:+d} шт.",
            ))
        plan.counterfactuals = cfs
    return plan


def compare_2026_retrospective(region: dict[str, Any]) -> dict[str, Any]:
    hist, fleet = region["historical_2026"], _fleet_map(region)
    r_c = round((region["delivered_fact_tons"] * fleet["RIVER_STANDARD"]["tariff_rub_per_ton"]) / 1_000_000, 1)
    a_c = round((hist["fact_emergency_aviation_tons"] * fleet["AVIATION_AN26"]["tariff_rub_per_ton"]) / 1_000_000, 1)
    w_c = round((hist["fact_emergency_winter_road_tons"] * fleet["WINTER_ROAD"]["tariff_rub_per_ton"]) / 1_000_000, 1)
    ext = round(a_c + w_c, 1)
    tot = round(r_c + ext, 1)
    fl = int(math.ceil(hist["fact_emergency_aviation_tons"] / fleet["AVIATION_AN26"]["capacity_tons"]))

    fc = build_region_forecast(region, water_drop_cm=0)
    b = solve_reroute(region, RerouteRequest(early_warning_days=14, scenario="baseline"), forecast=fc)
    o = solve_reroute(region, RerouteRequest(early_warning_days=21, scenario="optimistic"), forecast=fc)
    return {
        "region_id": region["region_id"],
        "region_name": region["name"],
        "as_was_2026": {
            "summary_ru": hist["summary"], "planned_tons": region["planned_tons"],
            "river_delivered_tons": region["delivered_fact_tons"], "river_completion_pct": region["fact_completion_pct"],
            "shortfall_tons": hist["fact_shortfall_tons"], "emergency_aviation_tons": hist["fact_emergency_aviation_tons"],
            "emergency_aviation_flights": fl, "estimated_total_cost_mln_rub": tot,
            "extra_emergency_cost_mln_rub": ext, "provenance": "FACT_2026", "provenance_notes": hist["provenance_notes"],
        },
        "baseline_scenario": to_dict(b),
        "optimistic_scenario": to_dict(o),
        "deltas": {
            "baseline_cost_saving_mln_rub": round(tot - b.summary.total_cost_mln_rub, 1),
            "optimistic_cost_saving_mln_rub": round(tot - o.summary.total_cost_mln_rub, 1),
            "baseline_avia_flights_avoided": max(0, fl - b.summary.aviation_flights_count),
            "optimistic_avia_flights_avoided": max(0, fl - o.summary.aviation_flights_count),
            "cat1_completion_baseline_pct": b.summary.cat1_completion_pct,
            "cat1_timely_baseline_pct": b.summary.cat1_timely_pre_freeze_pct,
            "cat1_completion_optimistic_pct": o.summary.cat1_completion_pct,
            "demurrage_saving_baseline_mln_rub": b.fleet_metrics.demurrage_saving_mln_rub,
            "provenance": "MODEL",
        },
    }
