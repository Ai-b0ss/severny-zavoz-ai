from __future__ import annotations

import math
from typing import Any

from ml.forecast_model import build_region_forecast
from solver.models import (
    CorporateFleetMetrics,
    CounterfactualImpact,
    CounterfactualReport,
    RerouteAction,
    ReroutePlan,
    RerouteRequest,
    RerouteSummary,
    to_dict,
)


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


def _compute_plan_core(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
) -> ReroutePlan:
    """Deterministic physics-constrained multi-modal cascade solver (411-FZ priorities).

    All regional specifics (depths, vessel drafts, UKC, tariffs, fleet capacities, carrier
    operating costs, disruption event metadata) are read from `region` (regions_2026.json).
    """
    fc = (
        forecast
        if forecast is not None
        else build_region_forecast(region, water_drop_cm=req.water_drop_cm)
    )
    fc_nodes = {n["node_id"]: n for n in fc.get("nodes", [])}

    fleet = _fleet_map(region)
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
    lgt_draft = int(lighterage["draft_loaded_cm"])
    lgt_hull_draft = int(lighterage.get("draft_hull_cm", max(0, lgt_draft - ukc_cm)))
    # draft_loaded_cm represents required passable channel depth (hull draft + UKC)
    std_req_depth = std_draft
    lgt_req_depth = lgt_draft

    # Early-warning dispatch effectiveness: strictly increasing with early_warning_days,
    # zero extra lead time at minimum reactive floor (3 days).
    ew_norm = max(0.0, (req.early_warning_days - 3.0) / 25.0)
    scenario_mult = 1.22 if req.scenario == "optimistic" else 1.0
    accel_share_cap = min(0.58 if req.scenario == "optimistic" else 0.45, ew_norm * 0.68 * scenario_mult)

    # Regional shallow-draft barge fleet seasonal capacity
    rem_lgt_cap = float(lighterage.get("max_seasonal_capacity_tons", 1e9))
    avia_cap = max(0.1, float(aviation["capacity_tons"]))
    avia_daily_cap = max(1, int(aviation.get("max_daily_flights", 3)))
    lgt_c1_share = 0.72 if req.scenario == "optimistic" else 0.54
    lgt_c2_share = 0.50 if req.scenario == "optimistic" else 0.35

    actions: list[RerouteAction] = []
    tot_p = tot_d = tot_unmet = unmet_c2 = 0.0
    c1_p = c1_d = c1_timely = 0.0
    transport_c = unmet_penalty_c = 0.0
    acc_t = acc_std_t = acc_shallow_t = 0.0
    lgt_t = win_t = av_t = std_river_t = 0.0
    fl_cnt = 0

    for node in region["nodes"]:
        c1 = float(node["demand_cat1_tons"])
        c2 = float(node["demand_cat2_tons"])
        if c1 + c2 <= 0:
            continue
        tot_p += c1 + c2
        c1_p += c1

        fc_node = fc_nodes.get(node["id"], {})
        ref_min_depth = int(node["fact_2026_min_depth_cm"])
        eff_depth = int(
            fc_node.get("forecast_min_depth_cm", max(0, ref_min_depth - req.water_drop_cm))
        )
        normal_depth = int(node["normal_depth_cm"])
        cutoff_gap = int(node.get("logistics_cutoff_gap_days", node["dead_gap_days"]))
        river_transit = int(node.get("river_transit_days", 10))
        lgt_transit = int(node.get("lighterage_transit_days", 14))

        # Physical draft + UKC passability gates (strict invariant)
        std_early_ok = normal_depth >= std_req_depth
        lgt_early_ok = normal_depth >= lgt_req_depth
        lighterage_low_water_ok = eff_depth >= lgt_req_depth

        # Forecast-coupled baseline pre-intervention river delivery:
        # Driven directly by forecast `eff_depth`, `navigable_window_days`, and `storm_disruption`.
        base_c1, base_c2 = _node_base_river_delivery(node, c1, c2)

        if not req.storm_disruption:
            # Calm navigation without the late-season disruption shock recovers part of shortfall
            base_c1 = round(base_c1 + (c1 - base_c1) * calm_recovery, 1)
            base_c2 = round(base_c2 + (c2 - base_c2) * calm_recovery, 1)

        ref_deficit = max(0, std_draft - ref_min_depth)
        ref_window = max(12, int(68 - ref_deficit * 0.45))
        nav_window = int(fc_node.get("navigable_window_days", ref_window))
        # Anchor depth reconciles live ML p50 forecast with 2026 baseline at water_drop_cm=0
        # while ensuring monotonic forecast-coupled degradation whenever eff_depth drops.
        anchor_depth = max(ref_min_depth, eff_depth + req.water_drop_cm)

        if eff_depth < anchor_depth:
            # Progressive degradation with forecast depth drop & shortened navigable window
            # (smoothly declines all the way down to early-season spring flood floor, no plateau).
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
            # Higher forecast water than full-draft requirement improves regular river throughput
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

        # Baseline river transport cost (already shipped prior to late-season disruption)
        std_tons_node = c1_std + c2_std
        transport_c += round((std_tons_node * float(river_std["tariff_rub_per_ton"])) / 1_000_000, 2)
        tot_d += std_tons_node
        std_river_t += std_tons_node
        c1_d += c1_std
        c1_timely += c1_std

        # === CASCADE STEP 1: ACCELERATE_RIVER (Cat1 priority during high-water window) ===
        if c1_sf > 0 and accel_share_cap > 0 and (std_early_ok or lgt_early_ok):
            acc = round(c1_sf * accel_share_cap, 1)
            if acc > 0:
                if std_early_ok:
                    acc_draft = std_draft
                    acc_tariff = float(river_std["tariff_rub_per_ton"]) * (1.0 + accel_premium)
                    acc_label = "Ускоренный приоритетный рейс (до спада воды)"
                    vessel_note = f"стандартным флотом (проходная осадка {std_draft} см: корпус {std_hull_draft} см + УКЦ {ukc_cm} см)"
                    acc_std_t += acc
                else:
                    # Strictly enforce draft physics: standard vessel blocked -> shallow-draft only
                    acc = min(acc, max(0.0, round(rem_lgt_cap * 0.45, 1)))
                    acc_draft = lgt_draft
                    acc_tariff = float(lighterage["tariff_rub_per_ton"]) * (1.0 + accel_premium)
                    acc_label = "Ускоренный ранний рейс (мелкосидящий флот)"
                    vessel_note = (
                        f"мелкосидящим флотом (проходная осадка {lgt_draft} см: корпус {lgt_hull_draft} см + УКЦ {ukc_cm} см; "
                        f"стандартная осадка {std_draft} см не проходит при {normal_depth} см)"
                    )
                    acc_shallow_t += acc
                    rem_lgt_cap = max(0.0, round(rem_lgt_cap - acc, 1))

                if acc > 0:
                    cost = round((acc * acc_tariff) / 1_000_000, 2)
                    transport_c += cost
                    tot_d += acc
                    c1_d += acc
                    c1_timely += acc
                    acc_t += acc
                    c1_sf = max(0.0, round(c1_sf - acc, 1))
                    actions.append(
                        RerouteAction(
                            node_id=node["id"],
                            node_name=node["name"],
                            river=node["river"],
                            measure_type="ACCELERATE_RIVER",
                            measure_label_ru=acc_label,
                            cargo_category=1,
                            tons=acc,
                            cost_mln_rub=cost,
                            lead_time_days=river_transit,
                            physical_depth_cm=normal_depth,
                            required_draft_cm=acc_draft,
                            under_keel_clearance_cm=ukc_cm,
                            explanation_ru=(
                                f"По прогнозу за {req.early_warning_days} сут до спада воды "
                                f"(до {eff_depth} см на «{node['limiting_shoal']}») приоритетно "
                                f"отгружаем {_fmt_num(acc)} т грузов 1-й категории по высокой воде "
                                f"({normal_depth} см) {vessel_note}."
                            ),
                        )
                    )

        # === CASCADE STEP 2: LIGHTERAGE (Cat1 first, then Cat2 if cheaper than winter road) ===
        if req.allow_lighterage and lighterage_low_water_ok and rem_lgt_cap > 0:
            if c1_sf > 0:
                lt_c1 = min(c1_sf, rem_lgt_cap, round(c1_sf * lgt_c1_share, 1))
                if lt_c1 > 0:
                    cost = round((lt_c1 * float(lighterage["tariff_rub_per_ton"])) / 1_000_000, 2)
                    transport_c += cost
                    tot_d += lt_c1
                    c1_d += lt_c1
                    c1_timely += lt_c1
                    lgt_t += lt_c1
                    rem_lgt_cap = max(0.0, round(rem_lgt_cap - lt_c1, 1))
                    c1_sf = max(0.0, round(c1_sf - lt_c1, 1))
                    avia_ratio = round(
                        float(aviation["tariff_rub_per_ton"])
                        / float(lighterage["tariff_rub_per_ton"]),
                        1,
                    )
                    actions.append(
                        RerouteAction(
                            node_id=node["id"],
                            node_name=node["name"],
                            river=node["river"],
                            measure_type="LIGHTERAGE",
                            measure_label_ru="Лихтеровка / паузка (осадка проверена)",
                            cargo_category=1,
                            tons=lt_c1,
                            cost_mln_rub=cost,
                            lead_time_days=lgt_transit,
                            physical_depth_cm=eff_depth,
                            required_draft_cm=lgt_draft,
                            under_keel_clearance_cm=ukc_cm,
                            explanation_ru=(
                                f"Прогнозная глубина ({eff_depth} см) ≥ проходной осадки лихтеровки "
                                f"({lgt_draft} см, вкл. УКЦ {ukc_cm} см), но < полной осадки "
                                f"({std_draft} см). Лихтеровка {_fmt_num(lt_c1)} т грузов "
                                f"1-й категории в {avia_ratio}× дешевле авиамоста."
                            ),
                        )
                    )

            if (
                c2_sf > 0
                and rem_lgt_cap > 0
                and float(lighterage["tariff_rub_per_ton"]) < float(winter_road["tariff_rub_per_ton"])
            ):
                lt_c2 = min(c2_sf, rem_lgt_cap, round(c2_sf * lgt_c2_share, 1))
                if lt_c2 > 0:
                    cost = round((lt_c2 * float(lighterage["tariff_rub_per_ton"])) / 1_000_000, 2)
                    transport_c += cost
                    tot_d += lt_c2
                    lgt_t += lt_c2
                    rem_lgt_cap = max(0.0, round(rem_lgt_cap - lt_c2, 1))
                    c2_sf = max(0.0, round(c2_sf - lt_c2, 1))
                    actions.append(
                        RerouteAction(
                            node_id=node["id"],
                            node_name=node["name"],
                            river=node["river"],
                            measure_type="LIGHTERAGE",
                            measure_label_ru="Лихтеровка / паузка 2-й кат. (дешевле зимника)",
                            cargo_category=2,
                            tons=lt_c2,
                            cost_mln_rub=cost,
                            lead_time_days=lgt_transit,
                            physical_depth_cm=eff_depth,
                            required_draft_cm=lgt_draft,
                            under_keel_clearance_cm=ukc_cm,
                            explanation_ru=(
                                f"Свободная мощность мелкосидящего флота при глубине {eff_depth} см "
                                f"(≥ {lgt_req_depth} см) позволяет довезти {_fmt_num(lt_c2)} т грузов "
                                f"2-й категории дешевле автозимника "
                                f"({_fmt_num(float(lighterage['tariff_rub_per_ton']))} vs "
                                f"{_fmt_num(float(winter_road['tariff_rub_per_ton']))} ₽/т)."
                            ),
                        )
                    )

        # === CASCADE STEP 3: REMAINING CAT1 -> WINTER ROAD (TЭР buffer) + AVIATION (perishables) ===
        if c1_sf > 0:
            if req.allow_winter_road:
                # Same physical perishable/medical share for baseline & optimistic (no ration cutting!)
                av = round(c1_sf * cat1_avia_share, 1)
                wt = round(c1_sf - av, 1)
            else:
                # 411-FZ mandatory Cat1 life support cannot be dropped -> emergency airbridge
                av = c1_sf
                wt = 0.0

            if wt > 0:
                cost = round((wt * float(winter_road["tariff_rub_per_ton"])) / 1_000_000, 2)
                transport_c += cost
                tot_d += wt
                c1_d += wt
                win_t += wt
                reason_lgt = (
                    ""
                    if lighterage_low_water_ok
                    else (
                        f" (лихтеровка заблокирована физически: {eff_depth} см "
                        f"< {lgt_draft} см с учётом УКЦ {ukc_cm} см)"
                    )
                )
                actions.append(
                    RerouteAction(
                        node_id=node["id"],
                        node_name=node["name"],
                        river=node["river"],
                        measure_type="WINTER_ROAD",
                        measure_label_ru="Плановый зимник (резерв ТЭР сверх мёртвого зазора)",
                        cargo_category=1,
                        tons=wt,
                        cost_mln_rub=cost,
                        lead_time_days=cutoff_gap,
                        physical_depth_cm=eff_depth,
                        required_draft_cm=0,
                        under_keel_clearance_cm=0,
                        explanation_ru=(
                            f"Планово контрактуем автозимник для {_fmt_num(wt)} т страхового "
                            f"резерва ТЭР (срок до открытия зимника {cutoff_gap} сут){reason_lgt}."
                        ),
                    )
                )

            if av > 0:
                cost = round((av * float(aviation["tariff_rub_per_ton"])) / 1_000_000, 2)
                transport_c += cost
                tot_d += av
                c1_d += av
                c1_timely += av
                av_t += av
                node_fl = max(1, int(math.ceil(av / avia_cap)))
                fl_cnt += node_fl
                avia_lead = max(3, int(math.ceil(node_fl / avia_daily_cap)))
                actions.append(
                    RerouteAction(
                        node_id=node["id"],
                        node_name=node["name"],
                        river=node["river"],
                        measure_type="AVIATION_LAST_RESORT",
                        measure_label_ru="Точечный авиамост (крайняя мера)",
                        cargo_category=1,
                        tons=av,
                        cost_mln_rub=cost,
                        lead_time_days=avia_lead,
                        physical_depth_cm=eff_depth,
                        required_draft_cm=0,
                        under_keel_clearance_cm=0,
                        explanation_ru=(
                            f"Критичный скоропорт/медикаменты ({_fmt_num(av, 1)} т, ~{node_fl} рейс.) "
                            f"доставляются авиацией для закрытия «мёртвого зазора» "
                            f"({node['dead_gap_days']} сут от ледостава, {cutoff_gap} сут от срыва реки)."
                        ),
                    )
                )

        # === CASCADE STEP 4: REMAINING CAT2 -> WINTER ROAD OR EXPLICIT UNMET DEMAND PENALTY ===
        if c2_sf > 0:
            if req.allow_winter_road:
                cost = round((c2_sf * float(winter_road["tariff_rub_per_ton"])) / 1_000_000, 2)
                transport_c += cost
                tot_d += c2_sf
                win_t += c2_sf
                actions.append(
                    RerouteAction(
                        node_id=node["id"],
                        node_name=node["name"],
                        river=node["river"],
                        measure_type="WINTER_ROAD",
                        measure_label_ru="Перенос 2-й категории на автозимник",
                        cargo_category=2,
                        tons=c2_sf,
                        cost_mln_rub=cost,
                        lead_time_days=cutoff_gap,
                        physical_depth_cm=eff_depth,
                        required_draft_cm=0,
                        under_keel_clearance_cm=0,
                        explanation_ru=(
                            f"Грузы 2-й категории ({_fmt_num(c2_sf)} т) планово перенесены на "
                            f"автозимник ради приоритета 1-й категории по 411-ФЗ."
                        ),
                    )
                )
            else:
                # Strict cargo conservation: never silently drop Cat2 at 0 RUB!
                penalty = round((c2_sf * unmet_cat2_penalty) / 1_000_000, 2)
                unmet_penalty_c += penalty
                tot_unmet += c2_sf
                unmet_c2 += c2_sf
                actions.append(
                    RerouteAction(
                        node_id=node["id"],
                        node_name=node["name"],
                        river=node["river"],
                        measure_type="UNMET_DEMAND",
                        measure_label_ru="Недопоставка 2-й кат. (запрет зимника — штраф/экстренная замена)",
                        cargo_category=2,
                        tons=c2_sf,
                        cost_mln_rub=penalty,
                        lead_time_days=cutoff_gap,
                        physical_depth_cm=eff_depth,
                        required_draft_cm=0,
                        under_keel_clearance_cm=0,
                        explanation_ru=(
                            f"При запрете автозимника {_fmt_num(c2_sf)} т грузов 2-й категории "
                            f"остаются недовезёнными рекой; расчётный ущерб и экстренное замещение "
                            f"составляют {_fmt_num(penalty, 1)} млн ₽ "
                            f"({_fmt_num(unmet_cat2_penalty)} ₽/т)."
                        ),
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
        lighterage_tons=round(lgt_t, 1),
        winter_road_tons=round(win_t, 1),
        aviation_tons=round(av_t, 1),
        aviation_flights_count=fl_cnt,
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

    intervention_water_tons = acc_t + lgt_t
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
        load_factor = round(
            (full_draft_water_tons * base_lf + shallow_water_tons * lgt_lf) / total_water_tons,
            1,
        )
    else:
        load_factor = 0.0

    fleet_metrics = CorporateFleetMetrics(
        carrier_name=carrier_name,
        demurrage_rate_rub_per_day=daily_cost_rub,
        saved_vessel_days=saved_vessel_days,
        demurrage_saving_mln_rub=demurrage_saving,
        fleet_load_factor_pct=load_factor,
        cost_basis_ru=str(
            carrier_cfg.get(
                "notes_ru",
                f"Себестоимость содержания флота {_fmt_num(daily_cost_rub)} ₽/судо-сут.",
            )
        ),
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


def compute_counterfactuals(
    region: dict[str, Any],
    req: RerouteRequest,
    forecast: dict[str, Any] | None = None,
    base_plan: ReroutePlan | None = None,
) -> CounterfactualReport:
    """Canonical unified counterfactual engine (single source of truth for API & solver).

    Evaluates four physically valid ablations against `base_plan`:
      1. `no_lighterage`      — effect of shallow-draft lighterage
      2. `no_expedite`        — effect of early warning vs reactive horizon (same scenario)
      3. `no_winter_deferral` — effect of winter road deferral with strict cargo conservation
      4. `no_storm`           — cost added by regional hydro-meteorological disruption + water drop
    """
    fc_base = (
        forecast
        if forecast is not None
        else build_region_forecast(region, water_drop_cm=req.water_drop_cm)
    )
    plan = (
        base_plan
        if base_plan is not None
        else _compute_plan_core(region, req, forecast=fc_base)
    )
    base_s = plan.summary
    fleet = _fleet_map(region)
    lgt_draft = int(fleet["LIGHTERAGE_BARGE"]["draft_loaded_cm"])
    ukc_cm = int(region.get("navigation_constraints", {}).get("under_keel_clearance_cm", 15))
    hist = region.get("historical_2026", {})
    disruption_type = hist.get("disruption_type", "storm_shoaling")

    # 1. No lighterage
    if req.allow_lighterage:
        cf_no_lgt = _compute_plan_core(
            region,
            req.model_copy(update={"allow_lighterage": False}),
            forecast=fc_base,
        ).summary
        lgt_cost_delta = round(cf_no_lgt.total_cost_mln_rub - base_s.total_cost_mln_rub, 1)
        lgt_fl_delta = cf_no_lgt.aviation_flights_count - base_s.aviation_flights_count
        lgt_av_tons = round(max(0.0, cf_no_lgt.aviation_tons - base_s.aviation_tons), 1)
        lgt_unmet_delta = round(max(0.0, cf_no_lgt.unmet_tons - base_s.unmet_tons), 1)
        if base_s.lighterage_tons > 0:
            lgt_expl = (
                f"Без лихтеровки ({_fmt_num(base_s.lighterage_tons)} т) стоимость плана возрастает "
                f"с {_fmt_num(base_s.total_cost_mln_rub, 1)} до {_fmt_num(cf_no_lgt.total_cost_mln_rub, 1)} млн ₽ "
                f"(+{_fmt_num(lgt_cost_delta, 1)} млн ₽), а число авиарейсов меняется "
                f"с {base_s.aviation_flights_count} до {cf_no_lgt.aviation_flights_count}."
            )
        else:
            lgt_expl = (
                f"При текущей глубине воды лихтеровка не задействована "
                f"(требуется глубина ≥ {lgt_draft} см с учётом запаса под килём {ukc_cm} см)."
            )
        lgt_cf_cost = cf_no_lgt.total_cost_mln_rub
    else:
        alt_with_lgt = _compute_plan_core(
            region,
            req.model_copy(update={"allow_lighterage": True}),
            forecast=fc_base,
        ).summary
        potential = round(max(0.0, base_s.total_cost_mln_rub - alt_with_lgt.total_cost_mln_rub), 1)
        lgt_cost_delta = 0.0
        lgt_fl_delta = 0
        lgt_av_tons = 0.0
        lgt_unmet_delta = 0.0
        lgt_cf_cost = base_s.total_cost_mln_rub
        lgt_expl = (
            f"Лихтеровка отключена в текущем запросе (включение опции может снизить затраты на "
            f"{_fmt_num(potential, 1)} млн ₽)."
            if potential > 0
            else "Лихтеровка отключена в текущем запросе и при данной глубине недоступна."
        )

    # 2. No early expedite (hold scenario constant; compare vs reactive floor <= early_warning_days)
    reactive_days = 5 if req.early_warning_days > 5 else 3
    if req.early_warning_days > reactive_days:
        cf_no_exp = _compute_plan_core(
            region,
            req.model_copy(update={"early_warning_days": reactive_days}),
            forecast=fc_base,
        ).summary
        exp_cost_delta = round(cf_no_exp.total_cost_mln_rub - base_s.total_cost_mln_rub, 1)
        exp_fl_delta = cf_no_exp.aviation_flights_count - base_s.aviation_flights_count
        exp_av_tons = round(max(0.0, cf_no_exp.aviation_tons - base_s.aviation_tons), 1)
        exp_unmet_delta = round(max(0.0, cf_no_exp.unmet_tons - base_s.unmet_tons), 1)
        exp_cf_cost = cf_no_exp.total_cost_mln_rub
        exp_expl = (
            f"Ускоренная отгрузка 1-й категории за {req.early_warning_days} сут "
            f"(против реакции за {reactive_days} сут) экономит {_fmt_num(exp_cost_delta, 1)} млн ₽ "
            f"и предотвращает {max(0, exp_fl_delta)} авиарейсов."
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

    # 3. No winter road deferral (strict cargo conservation with explicit unmet demand penalty)
    if req.allow_winter_road:
        cf_no_win = _compute_plan_core(
            region,
            req.model_copy(update={"allow_winter_road": False}),
            forecast=fc_base,
        ).summary
        win_cost_delta = round(cf_no_win.total_cost_mln_rub - base_s.total_cost_mln_rub, 1)
        win_fl_delta = cf_no_win.aviation_flights_count - base_s.aviation_flights_count
        win_av_tons = round(max(0.0, cf_no_win.aviation_tons - base_s.aviation_tons), 1)
        win_unmet_delta = round(max(0.0, cf_no_win.unmet_tons - base_s.unmet_tons), 1)
        win_cf_cost = cf_no_win.total_cost_mln_rub
        win_expl = (
            f"Автозимник предотвращает +{max(0, win_fl_delta)} авиарейсов на 1-ю кат. и закрывает "
            f"{_fmt_num(win_unmet_delta)} т грузов 2-й кат., которые иначе остаются недовезёнными "
            f"(чистая экономия с учётом ущерба недопоставки: {_fmt_num(win_cost_delta, 1)} млн ₽)."
        )
    else:
        alt_with_win = _compute_plan_core(
            region,
            req.model_copy(update={"allow_winter_road": True}),
            forecast=fc_base,
        ).summary
        potential_win = round(max(0.0, base_s.total_cost_mln_rub - alt_with_win.total_cost_mln_rub), 1)
        win_cost_delta = 0.0
        win_fl_delta = 0
        win_av_tons = 0.0
        win_unmet_delta = 0.0
        win_cf_cost = base_s.total_cost_mln_rub
        win_expl = (
            f"Перенос на автозимник отключён (недовоз 2-й кат.: {_fmt_num(base_s.unmet_tons)} т); "
            f"включение автозимника снизит полные потери на {_fmt_num(potential_win, 1)} млн ₽."
        )

    # 4. Disruption & water drop cost (compare current plan against calm navigation)
    fc_calm = build_region_forecast(region, water_drop_cm=0)
    cf_calm = _compute_plan_core(
        region,
        req.model_copy(update={"storm_disruption": False, "water_drop_cm": 0}),
        forecast=fc_calm,
    ).summary
    shock_cost = round(max(0.0, base_s.total_cost_mln_rub - cf_calm.total_cost_mln_rub), 1)
    shock_flights = max(0, base_s.aviation_flights_count - cf_calm.aviation_flights_count)
    shock_av_tons = round(max(0.0, base_s.aviation_tons - cf_calm.aviation_tons), 1)
    shock_unmet = round(max(0.0, base_s.unmet_tons - cf_calm.unmet_tons), 1)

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
        provenance="MODEL",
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
    plan = _compute_plan_core(region, req, forecast=fc)
    if with_counterfactuals:
        plan.counterfactuals = compute_counterfactuals(
            region, req, forecast=fc, base_plan=plan
        ).levers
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
        fl = int(math.ceil(float(hist["fact_emergency_aviation_tons"]) / float(aviation["capacity_tons"])))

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
