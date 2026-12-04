from __future__ import annotations
import math
from typing import Any
from solver.models import RerouteAction, ReroutePlan, RerouteRequest, RerouteSummary, to_dict

def _fleet_map(region: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {f["type"]: f for f in region["fleet"]}

def solve_reroute(region: dict[str, Any], req: RerouteRequest) -> ReroutePlan:
    fleet = _fleet_map(region)
    river_std, lighterage, winter_road, aviation = fleet["RIVER_STANDARD"], fleet["LIGHTERAGE_BARGE"], fleet["WINTER_ROAD"], fleet["AVIATION_AN26"]
    warning_factor = min(0.82, (req.early_warning_days / 28.0) * 0.65 * (1.22 if req.scenario == "optimistic" else 1.0))
    if not req.storm_disruption:
        warning_factor = min(0.92, warning_factor + 0.15)
    actions: list[RerouteAction] = []
    tot_p = tot_d = c1_p = c1_d = tot_c = lgt_t = win_t = av_t = 0.0
    for node in region["nodes"]:
        c1, c2 = float(node["demand_cat1_tons"]), float(node["demand_cat2_tons"])
        if c1 + c2 <= 0:
            continue
        tot_p += c1 + c2; c1_p += c1
        cap = round(float(node["delivered_fact_tons"]) * (1.0 - min(0.35, req.water_drop_cm / 250.0)), 1)
        c1_std = min(c1, cap); c2_std = min(c2, max(0.0, cap - c1_std))
        c1_sf, c2_sf = max(0.0, c1 - c1_std), max(0.0, c2 - c2_std)
        tot_c += round(((c1_std + c2_std) * river_std["tariff_rub_per_ton"]) / 1_000_000, 2)
        tot_d += c1_std + c2_std; c1_d += c1_std
        eff = max(70, node["fact_2026_min_depth_cm"] - req.water_drop_cm)
        if c1_sf > 0:
            acc = round(c1_sf * min(0.55, warning_factor * 0.72), 1)
            if acc > 0:
                cost = round((acc * river_std["tariff_rub_per_ton"] * 1.08) / 1_000_000, 2)
                tot_c += cost; tot_d += acc; c1_d += acc; c1_sf = max(0.0, round(c1_sf - acc, 1))
                actions.append(RerouteAction(node_id=node["id"], node_name=node["name"], river=node["river"], measure_type="ACCELERATE_RIVER", measure_label_ru="Ускоренный приоритетный рейс (1-я кат.)", cargo_category=1, tons=acc, cost_mln_rub=cost, lead_time_days=max(4, req.early_warning_days - 4), explanation_ru=f"За {req.early_warning_days} сут до падения воды ({eff} см на «{node['limiting_shoal']}») приоритетно отгружаем {acc:,.0f} т грузов 1-й категории.".replace(",", " ")))
            if c1_sf > 0 and req.allow_lighterage:
                lt = round(c1_sf * (0.78 if req.scenario == "optimistic" else 0.62), 1)
                if lt > 0:
                    cost = round((lt * lighterage["tariff_rub_per_ton"]) / 1_000_000, 2)
                    tot_c += cost; tot_d += lt; c1_d += lt; lgt_t += lt; c1_sf = max(0.0, round(c1_sf - lt, 1))
                    actions.append(RerouteAction(node_id=node["id"], node_name=node["name"], river=node["river"], measure_type="LIGHTERAGE", measure_label_ru="Лихтеровка / неполная загрузка (паузка)", cargo_category=1, tons=lt, cost_mln_rub=cost, lead_time_days=12, explanation_ru=f"Глубина ({eff} см) ниже осадки ({river_std['draft_loaded_cm']} см). Лихтеровка до {lighterage['draft_loaded_cm']} см для {lt:,.0f} т в {round(aviation['tariff_rub_per_ton']/lighterage['tariff_rub_per_ton'],1)}× дешевле авиа.".replace(",", " ")))
            if c1_sf > 0:
                av = round(c1_sf * (0.04 if req.scenario == "optimistic" else 0.08), 1) if req.allow_winter_road else c1_sf
                wt = round(c1_sf - av, 1) if req.allow_winter_road else 0.0
                if wt > 0:
                    cost = round((wt * winter_road["tariff_rub_per_ton"]) / 1_000_000, 2)
                    tot_c += cost; tot_d += wt; c1_d += wt; win_t += wt
                    actions.append(RerouteAction(node_id=node["id"], node_name=node["name"], river=node["river"], measure_type="WINTER_ROAD", measure_label_ru="Плановый дозавоз по автозимнику", cargo_category=1, tons=wt, cost_mln_rub=cost, lead_time_days=node["dead_gap_days"], explanation_ru=f"Планово контрактуем автозимник для {wt:,.0f} т резерва ТЭР (сверх запаса на «мёртвый зазор» {node['dead_gap_days']} сут).".replace(",", " ")))
                if av > 0:
                    cost = round((av * aviation["tariff_rub_per_ton"]) / 1_000_000, 2)
                    tot_c += cost; tot_d += av; c1_d += av; av_t += av
                    fl = max(1, math.ceil(av / aviation["capacity_tons"]))
                    actions.append(RerouteAction(node_id=node["id"], node_name=node["name"], river=node["river"], measure_type="AVIATION_LAST_RESORT", measure_label_ru="Точечный авиамост (крайняя мера)", cargo_category=1, tons=av, cost_mln_rub=cost, lead_time_days=3, explanation_ru=f"Только критичный остаток ({av:,.1f} т, ~{fl} рейс.) летит авиацией для закрытия «мёртвого зазора».".replace(",", " ")))
        if c2_sf > 0 and req.allow_winter_road:
            cost = round((c2_sf * winter_road["tariff_rub_per_ton"]) / 1_000_000, 2)
            tot_c += cost; tot_d += c2_sf; win_t += c2_sf
            actions.append(RerouteAction(node_id=node["id"], node_name=node["name"], river=node["river"], measure_type="WINTER_ROAD", measure_label_ru="Перенос 2-й категории на автозимник", cargo_category=2, tons=c2_sf, cost_mln_rub=cost, lead_time_days=node["dead_gap_days"], explanation_ru=f"Грузы 2-й категории ({c2_sf:,.0f} т) переносятся на зимник ради приоритета 1-й категории по 411-ФЗ.".replace(",", " ")))
    fl_cnt = int(math.ceil(av_t / aviation["capacity_tons"])) if av_t > 0 else 0
    s = RerouteSummary(total_planned_tons=round(tot_p, 1), delivered_tons=round(tot_d, 1), completion_pct=round((tot_d / tot_p) * 100, 1) if tot_p else 0.0, cat1_planned_tons=round(c1_p, 1), cat1_delivered_tons=round(c1_d, 1), cat1_completion_pct=round((c1_d / c1_p) * 100, 1) if c1_p else 0.0, total_cost_mln_rub=round(tot_c, 1), lighterage_tons=round(lgt_t, 1), winter_road_tons=round(win_t, 1), aviation_tons=round(av_t, 1), aviation_flights_count=fl_cnt)
    return ReroutePlan(region_id=region["region_id"], region_name=region["name"], scenario=req.scenario, request=req, summary=s, actions=actions)

def compare_2026_retrospective(region: dict[str, Any]) -> dict[str, Any]:
    hist, fleet = region["historical_2026"], _fleet_map(region)
    r_c = round((region["delivered_fact_tons"] * fleet["RIVER_STANDARD"]["tariff_rub_per_ton"]) / 1_000_000, 1)
    a_c = round((hist["fact_emergency_aviation_tons"] * fleet["AVIATION_AN26"]["tariff_rub_per_ton"]) / 1_000_000, 1)
    w_c = round((hist["fact_emergency_winter_road_tons"] * fleet["WINTER_ROAD"]["tariff_rub_per_ton"]) / 1_000_000, 1)
    ext = round(a_c + w_c, 1); tot = round(r_c + ext, 1)
    fl = int(math.ceil(hist["fact_emergency_aviation_tons"] / fleet["AVIATION_AN26"]["capacity_tons"]))
    b = solve_reroute(region, RerouteRequest(early_warning_days=14, scenario="baseline"))
    o = solve_reroute(region, RerouteRequest(early_warning_days=21, scenario="optimistic"))
    return {
        "region_id": region["region_id"], "region_name": region["name"],
        "as_was_2026": {"summary_ru": hist["summary"], "planned_tons": region["planned_tons"], "river_delivered_tons": region["delivered_fact_tons"], "river_completion_pct": region["fact_completion_pct"], "shortfall_tons": hist["fact_shortfall_tons"], "emergency_aviation_tons": hist["fact_emergency_aviation_tons"], "emergency_aviation_flights": fl, "estimated_total_cost_mln_rub": tot, "extra_emergency_cost_mln_rub": ext, "provenance": "FACT_2026", "provenance_notes": hist["provenance_notes"]},
        "baseline_scenario": to_dict(b), "optimistic_scenario": to_dict(o),
        "deltas": {"baseline_cost_saving_mln_rub": round(tot - b.summary.total_cost_mln_rub, 1), "optimistic_cost_saving_mln_rub": round(tot - o.summary.total_cost_mln_rub, 1), "baseline_avia_flights_avoided": max(0, fl - b.summary.aviation_flights_count), "optimistic_avia_flights_avoided": max(0, fl - o.summary.aviation_flights_count), "cat1_completion_baseline_pct": b.summary.cat1_completion_pct, "cat1_completion_optimistic_pct": o.summary.cat1_completion_pct, "provenance": "MODEL"},
    }
