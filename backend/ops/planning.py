"""Сервис оптимизации штаба (Sprint 4B): цели, бюджет, сохранённые планы, «До/После», рекомендации.

Принципы:
- один прогноз ML v3 на ``as_of_date`` (выпуск на эту дату, горизонт 14 сут) для плана «После»;
- «До» — либо сохранённый план ``baseline_plan_id`` того же региона и даты, либо расчётный status quo
  на ту же дату: тот же LP и те же запреты, но глубины «как сегодня» (без прогноза ML), legacy-цель;
- планы неизменяемы (plan_id детерминирован по запросу и версиям), action_id = ``{plan_id}:aNNN``;
- рекомендации — изменившиеся группы (узел × категория) совместного плана; принятие = принятие всего плана
  через LATCH (котировка фиксированного плана + коммит), отклонение — идемпотентно.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from datetime import date
from typing import Any

try:
    import psycopg
except ImportError:  # pragma: no cover
    psycopg = None  # type: ignore[assignment]

from backend.ops.common import (
    FLEET_TYPE_BY_MEASURE,
    OpsError,
    active_model_version,
    average_load_pct,
    clamp_limit,
    data_version,
    decode_cursor_fields,
    display_profile,
    encode_cursor,
    iso_date,
    iso_utc,
    now_utc,
    parse_2026_date,
    require_non_empty_key,
    short_hash,
    validate_scope,
)
from backend.ops.db import jsonb, transaction
from backend.ops.store import (
    DEMO_ACTOR,
    add_audit,
    payload_hash,
    plan_row_to_dto,
    require_plan_row,
    save_plan,
)

MASS_BALANCE_TOL_TONS = 0.05
CHANGE_TOL_TONS = 0.5


# ---------------------------------------------------------------------------
# Forecasts
# ---------------------------------------------------------------------------

def forecast_on(region: dict[str, Any], as_of: date, water_drop_cm: int = 0) -> dict[str, Any]:
    """Прогноз ML v3, выпущенный на ``as_of`` (без будущих данных), 422 вне домена модели."""
    try:
        if int(water_drop_cm) == 0:
            from solver.rolling import cached_region_forecast

            return copy.deepcopy(cached_region_forecast(region, as_of.isoformat()))
        from ml.forecast_model import build_region_forecast

        return build_region_forecast(region, water_drop_cm=int(water_drop_cm), as_of_date=as_of.isoformat())
    except FileNotFoundError as exc:
        raise OpsError(503, "model_unavailable", "Артефакты модели ML v3 недоступны") from exc
    except ValueError as exc:
        raise OpsError(422, "forecast_unavailable", f"Прогноз на {as_of.isoformat()} недоступен: {str(exc)[:200]}") from exc


def status_quo_forecast_on(region: dict[str, Any], as_of: date) -> dict[str, Any]:
    from solver.rolling import MAX_BULLETIN_AGE_DAYS, _bulletin_depths, _status_quo_forecast

    max_age = int((region.get("navigation_constraints") or {}).get("max_bulletin_age_days", MAX_BULLETIN_AGE_DAYS))
    return _status_quo_forecast(region, as_of.isoformat(), _bulletin_depths(), max_age)


# ---------------------------------------------------------------------------
# Optimization run
# ---------------------------------------------------------------------------

def _plan_from_row(row: dict[str, Any]):
    from solver.models import ReroutePlan

    return ReroutePlan.model_validate(row["plan"])


def _dump_plan(plan: Any) -> dict[str, Any]:
    return plan.model_dump(mode="json")


def run_optimization(
    region: dict[str, Any],
    params: Any,
    *,
    source: str,
    job_id: str | None = None,
    forecast: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Выполняет оптимизацию на ``params.as_of_date`` и сохраняет планы «До»/«После», сравнение и рекомендации."""
    from solver.models import RerouteRequest
    from solver.optimizer import _compute_plan_core, compute_plan_sha256, legacy_budget_baseline_request, solve_objective_plan

    as_of = parse_2026_date(params.as_of_date, "as_of_date", required=True)
    assert as_of is not None
    req = RerouteRequest.model_validate(params.model_dump())
    if req.objective is None:
        req = req.model_copy(update={"objective": "balanced"})
    rid = str(region["region_id"])
    mv = active_model_version()
    dv = data_version(region)

    baseline_plan = None
    baseline_row = None
    if req.baseline_plan_id:
        baseline_row = require_plan_row(req.baseline_plan_id)
        if baseline_row["region_id"] != rid:
            raise OpsError(409, "baseline_incompatible", "Базовый план относится к другому региону")
        if iso_date(baseline_row["as_of_date"]) != as_of.isoformat():
            raise OpsError(
                409,
                "baseline_incompatible",
                f"Базовый план рассчитан на {iso_date(baseline_row['as_of_date'])}, запрос — на {as_of.isoformat()}: "
                "сравнение несопоставимо",
            )
        baseline_plan = _plan_from_row(baseline_row)

    fc = forecast if forecast is not None else forecast_on(region, as_of, req.water_drop_cm)
    issue = str(fc.get("as_of_date") or as_of.isoformat())
    proposed = solve_objective_plan(region, req, fc, baseline_plan=baseline_plan)

    sq_plan = None
    if baseline_plan is None:
        sq_req = legacy_budget_baseline_request(req)
        sq_plan = _compute_plan_core(region, sq_req, forecast=status_quo_forecast_on(region, as_of), include_explain=False)
        sq_plan = sq_plan.model_copy(update={"plan_sha256": compute_plan_sha256(sq_plan)})

    req_dump = req.model_dump(mode="json")
    with transaction() as conn:
        if sq_plan is not None:
            sq_dump = _dump_plan(sq_plan)
            sq_dump["comparison_role"] = "status_quo"
            base_id, _ = save_plan(
                conn,
                plan=sq_dump,
                region_id=rid,
                as_of_date=as_of.isoformat(),
                request={**legacy_budget_baseline_request(req).model_dump(mode="json"), "basis": "status_quo_depths_as_today"},
                model_version=None,
                data_ver=dv,
                forecast_issue_date=None,
                source="status_quo",
                kind="status_quo",
                job_id=job_id,
            )
            basis = "computed_status_quo"
        else:
            base_id = baseline_row["plan_id"]
            basis = "saved_plan"
        p_dump = _dump_plan(proposed)
        plan_id, created = save_plan(
            conn,
            plan=p_dump,
            region_id=rid,
            as_of_date=as_of.isoformat(),
            request=req_dump,
            model_version=mv,
            data_ver=dv,
            forecast_issue_date=issue,
            source=source,
            kind="proposed",
            job_id=job_id,
        )
        base_row = require_plan_row(base_id, conn)
        prop_row = require_plan_row(plan_id, conn)
        comparison = build_comparison(region, base_row, prop_row, basis)
        rec_ids = _upsert_recommendations(conn, region, prop_row, base_row, comparison)
        if created:
            from backend.ops.alerts import add_logistics_alerts

            add_logistics_alerts(conn, region, prop_row["plan"], plan_id, as_of.isoformat(), job_id)
            add_audit(
                conn,
                event_type="plan_created",
                actor="system" if job_id else DEMO_ACTOR,
                as_of_date=as_of,
                region_id=rid,
                related={"plan_id": plan_id, "baseline_plan_id": base_id, "job_id": job_id},
                summary_ru=f"Сохранён план {plan_id} (цель {req.objective}) на {as_of.isoformat()}",
                details={"objective": req.objective, "max_budget_increase_pct": req.max_budget_increase_pct},
                dedup_key=f"plan:{plan_id}",
            )
    return {
        "plan_id": plan_id,
        "baseline_plan_id": base_id,
        "comparison_basis": basis,
        "recommendation_ids": rec_ids,
        "forecast_issue_date": issue,
        "created": created,
    }


def solve_and_store_reroute(region: dict[str, Any], req: Any, forecast: dict[str, Any] | None) -> Any:
    """Для /reroute с полями Sprint 4B: тот же расчёт, план сохраняется (если хранилище доступно)."""
    from solver.optimizer import solve_objective_plan

    baseline_plan = None
    if req.baseline_plan_id:
        row = require_plan_row(req.baseline_plan_id)
        if row["region_id"] != region["region_id"]:
            raise OpsError(409, "baseline_incompatible", "Базовый план относится к другому региону")
        baseline_plan = _plan_from_row(row)
    return solve_objective_plan(region, req, forecast, baseline_plan=baseline_plan, include_explain=False)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def _load_items(region: dict[str, Any], actions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float, float]:
    fleet = {f["type"]: f for f in region["fleet"]}
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    deferred = unmet = 0.0
    for a in actions:
        mt = a["measure_type"]
        if mt == "DEFERRED":
            deferred += float(a["tons"])
            continue
        if mt == "UNMET_DEMAND":
            unmet += float(a["tons"])
            continue
        ftype = FLEET_TYPE_BY_MEASURE.get(mt)
        if ftype is None:
            continue
        by_type[ftype].append(a)
    items = []
    for ftype in sorted(by_type):
        acts = by_type[ftype]
        f = fleet.get(ftype, {})
        cap = float(f["capacity_tons"]) if f.get("capacity_tons") else None
        tons = sum(float(a["tons"]) for a in acts)
        voyages_known = all(int(a.get("voyages_count") or 0) > 0 for a in acts)
        voyages = sum(int(a.get("voyages_count") or 0) for a in acts) if voyages_known else None
        try:
            avg = average_load_pct(tons, cap, voyages)
        except ValueError:
            avg = None
        lf = [float(a.get("load_fraction", 1.0)) for a in acts]
        items.append(
            {
                "fleet_type": ftype,
                "display_profile": display_profile(f) if f else None,
                "capacity_tons": cap,
                "tons": round(tons, 3),
                "voyages_count": voyages,
                "average_load_pct": avg,
                "load_fraction_limit": round(min(lf), 4) if lf else None,
                "cost_mln_rub": round(sum(float(a["cost_mln_rub"]) for a in acts), 4),
                "departure_dates": sorted({a["departure_date"] for a in acts if a.get("departure_date")}),
                "arrival_dates": sorted({a["arrival_date"] for a in acts if a.get("arrival_date")}),
                "action_ids": [a["action_id"] for a in acts if a.get("action_id")],
                "per_voyage": None,
                "provenance": "MODEL",
            }
        )
    return items, round(deferred, 3), round(unmet, 3)


def build_comparison(region: dict[str, Any], base_row: dict[str, Any], prop_row: dict[str, Any], basis: str) -> dict[str, Any]:
    nodes = {n["id"]: n for n in region["nodes"]}
    groups_actions: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"before": [], "after": []})
    for side, row in (("before", base_row), ("after", prop_row)):
        for a in row["plan"].get("actions") or []:
            groups_actions[(a["node_id"], int(a["cargo_category"]))][side].append(a)
    groups = []
    for (nid, cat), sides in sorted(groups_actions.items()):
        node = nodes.get(nid, {})
        before, b_def, b_unmet = _load_items(region, sides["before"])
        after, a_def, a_unmet = _load_items(region, sides["after"])
        b_total = sum(float(a["tons"]) for a in sides["before"])
        a_total = sum(float(a["tons"]) for a in sides["after"])
        b_moved = sum(i["tons"] for i in before)
        a_moved = sum(i["tons"] for i in after)
        b_cost = sum(i["cost_mln_rub"] for i in before)
        a_cost = sum(i["cost_mln_rub"] for i in after)
        b_mix = {i["fleet_type"]: i["tons"] for i in before}
        a_mix = {i["fleet_type"]: i["tons"] for i in after}
        mix_changed = any(abs(b_mix.get(k, 0.0) - a_mix.get(k, 0.0)) > CHANGE_TOL_TONS for k in set(b_mix) | set(a_mix))
        def lead(acts: list[dict[str, Any]]) -> float | None:
            moved = [a for a in acts if FLEET_TYPE_BY_MEASURE.get(a["measure_type"]) and float(a["tons"]) > 0]
            tot = sum(float(a["tons"]) for a in moved)
            return sum(float(a.get("lead_time_days") or 0.0) * float(a["tons"]) for a in moved) / tot if tot > 0 else None

        lb, la = lead(sides["before"]), lead(sides["after"])
        deltas = {
            "lead_time_days": round(la - lb, 2) if la is not None and lb is not None else None,
            "risk": None,
            "moved_tons": round(a_moved - b_moved, 3),
            "deferred_tons": round(a_def - b_def, 3),
            "unmet_tons": round(a_unmet - b_unmet, 3),
            "cost_mln_rub": round(a_cost - b_cost, 4),
            "aviation_tons": round(a_mix.get("AVIATION_AN26", 0.0) - b_mix.get("AVIATION_AN26", 0.0), 3),
        }
        changed = mix_changed or abs(deltas["deferred_tons"]) > CHANGE_TOL_TONS or abs(deltas["unmet_tons"]) > CHANGE_TOL_TONS
        parts = []
        for k in sorted(set(b_mix) | set(a_mix)):
            d = a_mix.get(k, 0.0) - b_mix.get(k, 0.0)
            if abs(d) > CHANGE_TOL_TONS:
                parts.append(f"{k}: {'+' if d > 0 else ''}{d:.1f} т")
        if abs(deltas["deferred_tons"]) > CHANGE_TOL_TONS:
            parts.append(f"отложено: {deltas['deferred_tons']:+.1f} т")
        if abs(deltas["unmet_tons"]) > CHANGE_TOL_TONS:
            parts.append(f"недовоз: {deltas['unmet_tons']:+.1f} т")
        groups.append(
            {
                "node_id": nid,
                "node_name": node.get("name", nid),
                "river": node.get("river", ""),
                "cargo_category": cat,
                "demand_remaining_tons": round(a_total, 3),
                "before": before,
                "after": after,
                "before_deferred_tons": b_def,
                "after_deferred_tons": a_def,
                "before_unmet_tons": b_unmet,
                "after_unmet_tons": a_unmet,
                "mass_balance_ok": abs(a_total - b_total) <= MASS_BALANCE_TOL_TONS,
                "deltas": deltas,
                "changed": changed,
                "recommendation_id": recommendation_id_for(prop_row["plan_id"], nid, cat) if changed else None,
                "explanation_ru": ("Изменения: " + "; ".join(parts)) if parts else "Без изменений относительно «До»",
            }
        )
    bs, ps = base_row["summary"], prop_row["summary"]

    def tot(s: dict[str, Any]) -> dict[str, Any]:
        return {
            "transport_cost_mln_rub": s.get("transport_cost_mln_rub"),
            "total_cost_mln_rub": s.get("total_cost_mln_rub"),
            "unmet_tons": s.get("unmet_tons"),
            "deferred_tons": s.get("deferred_tons"),
            "completion_pct": s.get("completion_pct"),
            "aviation_tons": s.get("aviation_tons"),
            "aviation_flights_count": s.get("aviation_flights_count"),
            "cat1_timely_pre_freeze_pct": s.get("cat1_timely_pre_freeze_pct"),
        }

    tb, tp = tot(bs), tot(ps)
    delta = {
        k: (round(float(tp[k]) - float(tb[k]), 4) if tp[k] is not None and tb[k] is not None else None) for k in tb
    }
    descr = (
        "«До» — расчётный status quo на ту же дату: тот же LP и те же запреты, глубины на весь горизонт «как сегодня» "
        "(без прогноза ML v3), legacy-цель. «После» — план по прогнозу ML v3 и выбранной цели."
        if basis == "computed_status_quo"
        else "«До» — сохранённый план-основание (baseline_plan_id) на ту же дату."
    )
    return {
        "baseline_plan_id": base_row["plan_id"],
        "proposed_plan_id": prop_row["plan_id"],
        "region_id": prop_row["region_id"],
        "as_of_date": iso_date(prop_row["as_of_date"]),
        "status": "available",
        "comparison_basis": basis,
        "basis_description_ru": descr,
        "reason_ru": None,
        "groups": groups,
        "totals": {
            "before": tb,
            "after": tp,
            "delta": delta,
            "mass_balance_ok": all(g["mass_balance_ok"] for g in groups),
            "changed_groups": sum(1 for g in groups if g["changed"]),
        },
        "provenance": "MODEL",
    }


def comparison_baseline_row(prop: dict[str, Any]) -> dict[str, Any] | None:
    """«До» для сохранённого плана: baseline_plan_id запроса, иначе status quo той же даты/версии данных."""
    base_id = (prop["request"] or {}).get("baseline_plan_id")
    if base_id is None:
        with transaction() as conn:
            rec = conn.execute(
                "SELECT baseline_plan_id FROM recommendations WHERE plan_id=%s AND baseline_plan_id IS NOT NULL LIMIT 1",
                (prop["plan_id"],),
            ).fetchone()
            if rec:
                base_id = rec["baseline_plan_id"]
            else:
                sq = conn.execute(
                    "SELECT plan_id FROM plans WHERE region_id=%s AND as_of_date=%s AND source='status_quo' "
                    "AND data_version=%s ORDER BY created_at LIMIT 1",
                    (prop["region_id"], prop["as_of_date"], prop["data_version"]),
                ).fetchone()
                base_id = sq["plan_id"] if sq else None
    return require_plan_row(base_id) if base_id else None


def get_comparison(plan_id: str, region: dict[str, Any] | None, resolve_region,
                   baseline_plan_id: str | None = None) -> dict[str, Any]:
    prop = require_plan_row(plan_id)
    region = region or resolve_region(prop["region_id"])
    if prop["source"] == "status_quo":
        return _unavailable(prop, "План является расчётным status quo («До») — сравнивать не с чем")
    if baseline_plan_id:
        base = require_plan_row(baseline_plan_id)
        if base["region_id"] != prop["region_id"]:
            raise OpsError(409, "baseline_incompatible", "Базовый план относится к другому региону")
        if base["as_of_date"] != prop["as_of_date"]:
            return _unavailable(prop, f"Базовый план рассчитан на {iso_date(base['as_of_date'])}, предложенный — на "
                                      f"{iso_date(prop['as_of_date'])}: сравнение несопоставимо")
    else:
        base = comparison_baseline_row(prop)
    if base is None:
        return _unavailable(prop, "Для плана не сохранён сопоставимый «До» (status quo на ту же дату): "
                                  "запустите job optimization на эту дату")
    basis = "computed_status_quo" if base["source"] == "status_quo" else "saved_plan"
    return build_comparison(region, base, prop, basis)


def _unavailable(prop: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "baseline_plan_id": None,
        "proposed_plan_id": prop["plan_id"],
        "region_id": prop["region_id"],
        "as_of_date": iso_date(prop["as_of_date"]),
        "status": "comparison_unavailable",
        "comparison_basis": None,
        "basis_description_ru": None,
        "reason_ru": reason,
        "groups": [],
        "totals": {},
        "provenance": "MODEL",
    }


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------

def recommendation_id_for(plan_id: str, node_id: str, category: int) -> str:
    return "rc-" + short_hash(plan_id, node_id, int(category), length=20)


def _upsert_recommendations(conn: psycopg.Connection, region: dict[str, Any], prop_row: dict[str, Any],
                            base_row: dict[str, Any], comparison: dict[str, Any]) -> list[str]:
    from backend.ops.alerts import active_alert_ids

    as_of = prop_row["as_of_date"]
    ids: list[str] = []
    for g in comparison["groups"]:
        if not g["changed"]:
            continue
        rid = g["recommendation_id"]
        action_ids = [aid for item in g["after"] for aid in item["action_ids"]]
        alert_ids = active_alert_ids(conn, region["region_id"], as_of, g["node_id"])
        moved = ", ".join(f"{i['fleet_type']} {i['tons']:.1f} т" for i in g["after"]) or "без перевозки"
        descr = f"{g['node_name']}, кат. {g['cargo_category']}: {moved}"
        if g["after_deferred_tons"] > CHANGE_TOL_TONS:
            descr += f"; отложено {g['after_deferred_tons']:.1f} т (не доставлено)"
        if g["after_unmet_tons"] > CHANGE_TOL_TONS:
            descr += f"; недовоз {g['after_unmet_tons']:.1f} т"
        reasons = [g["explanation_ru"]]
        acts = [a for a in prop_row["plan"].get("actions") or [] if a.get("action_id") in set(action_ids)]
        reasons += [a["explanation_ru"] for a in acts[:3] if a.get("explanation_ru")]
        if alert_ids:
            reasons.append(f"Активные алерты по узлу на {iso_date(as_of)}: {len(alert_ids)}")
        conn.execute(
            """
            INSERT INTO recommendations (recommendation_id, plan_id, baseline_plan_id, region_id, as_of_date, node_id,
                                         river, cargo_category, action_ids, alert_ids, description_ru, reasons,
                                         metrics, created_at, provenance)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'MODEL')
            ON CONFLICT (recommendation_id) DO NOTHING
            """,
            (rid, prop_row["plan_id"], base_row["plan_id"], region["region_id"], as_of, g["node_id"], g["river"],
             g["cargo_category"], jsonb(action_ids), jsonb(alert_ids), descr, jsonb(reasons),
             jsonb({"deltas": g["deltas"], "before_unmet_tons": g["before_unmet_tons"],
                    "after_unmet_tons": g["after_unmet_tons"], "after_deferred_tons": g["after_deferred_tons"]}),
             now_utc()),
        )
        ids.append(rid)
    return ids


def _rec_to_dto(conn: psycopg.Connection, r: dict[str, Any]) -> dict[str, Any]:
    siblings = [
        x["recommendation_id"]
        for x in conn.execute(
            "SELECT recommendation_id FROM recommendations WHERE plan_id=%s AND recommendation_id<>%s ORDER BY recommendation_id",
            (r["plan_id"], r["recommendation_id"]),
        ).fetchall()
    ]
    decisions = [
        {
            "decision_id": d["decision_id"],
            "decision": d["decision"],
            "actor": d["actor"],
            "reason": d["reason"],
            "commit_id": d["commit_id"],
            "created_at": iso_utc(d["created_at"]),
        }
        for d in conn.execute(
            "SELECT * FROM decisions WHERE recommendation_id=%s ORDER BY created_at", (r["recommendation_id"],)
        ).fetchall()
    ]
    return {
        "recommendation_id": r["recommendation_id"],
        "plan_id": r["plan_id"],
        "baseline_plan_id": r["baseline_plan_id"],
        "action_ids": r["action_ids"],
        "alert_ids": r["alert_ids"],
        "region_id": r["region_id"],
        "river": r["river"],
        "node_id": r["node_id"],
        "cargo_category": r["cargo_category"],
        "status": r["status"],
        "version": r["version"],
        "as_of_date": iso_date(r["as_of_date"]),
        "description_ru": r["description_ru"],
        "reasons_ru": r["reasons"],
        "comparison_ref": f"/api/ops/plans/{r['plan_id']}/comparison",
        "metrics": r["metrics"],
        "part_of_joint_plan": True,
        "sibling_recommendation_ids": siblings,
        "decisions": decisions,
        "created_at": iso_utc(r["created_at"]),
        "provenance": r["provenance"],
    }


def list_recommendations(
    *,
    region: dict[str, Any] | None,
    as_of_date: str | None,
    river: str | None,
    node_id: str | None,
    status: str | None,
    plan_id: str | None,
    cursor: str | None,
    limit: int | None,
) -> dict[str, Any]:
    lim = clamp_limit(limit)
    as_of = parse_2026_date(as_of_date, "as_of_date")
    if region is not None:
        validate_scope(region, river, node_id)
    where, params = ["TRUE"], []
    if region is not None:
        where.append("region_id=%s")
        params.append(region["region_id"])
    if as_of is not None:
        where.append("as_of_date <= %s")
        params.append(as_of)
    for col, val in (("river", river), ("node_id", node_id), ("status", status), ("plan_id", plan_id)):
        if val:
            where.append(f"{col}=%s")
            params.append(val)
    cur = decode_cursor_fields(cursor, ("d", "t", "id"), date_keys=("d",), datetime_keys=("t",))
    if cur:
        where.append("(as_of_date, created_at, recommendation_id) < (%s::date, %s::timestamptz, %s)")
        params += [cur["d"], cur["t"], cur["id"]]
    with transaction() as conn:
        rows = conn.execute(
            f"SELECT * FROM recommendations WHERE {' AND '.join(where)} "
            "ORDER BY as_of_date DESC, created_at DESC, recommendation_id DESC LIMIT %s",
            [*params, lim + 1],
        ).fetchall()
        items = [_rec_to_dto(conn, r) for r in rows[:lim]]
    nxt = None
    if len(rows) > lim:
        last = rows[lim - 1]
        nxt = encode_cursor({"d": iso_date(last["as_of_date"]), "t": iso_utc(last["created_at"]), "id": last["recommendation_id"]})
    return {"items": items, "next_cursor": nxt, "limit": lim}


def get_recommendation(rec_id: str) -> dict[str, Any]:
    with transaction() as conn:
        r = conn.execute("SELECT * FROM recommendations WHERE recommendation_id=%s", (rec_id,)).fetchone()
        if r is None:
            raise OpsError(404, "recommendation_not_found", f"Рекомендация '{rec_id[:64]}' не найдена")
        return _rec_to_dto(conn, r)


def decide_recommendation(rec_id: str, body: Any, resolve_region) -> dict[str, Any]:
    """reject — смена статуса; accept — котировка LATCH сохранённого плана + коммит (журнал Shadow Mode)."""
    from solver.optimizer import quote_from_plans

    from backend.ops.hitl import commit_quote, create_quote

    reason = (body.reason or "").strip() or None
    actor = (body.actor or "").strip() or "demo-operator"
    ph = payload_hash({"rec": rec_id, "decision": body.decision, "reason": reason, "actor": actor})
    idem = require_non_empty_key(body.idempotency_key)

    # 1) Идемпотентный повтор?
    with transaction() as conn:
        prev = conn.execute("SELECT * FROM decisions WHERE idempotency_key=%s", (idem,)).fetchone()
        if prev is not None:
            if prev["payload_hash"] != ph:
                raise OpsError(409, "idempotency_conflict", "Ключ идемпотентности уже использован для другого решения")
            r = conn.execute("SELECT * FROM recommendations WHERE recommendation_id=%s", (rec_id,)).fetchone()
            if r is None:
                raise OpsError(404, "recommendation_not_found", f"Рекомендация '{rec_id[:64]}' не найдена")
            return {
                "recommendation": _rec_to_dto(conn, r),
                "decision_id": prev["decision_id"],
                "idempotent_replay": True,
                "next_step_ru": None,
                "commit_id": prev.get("commit_id"),
            }
        r = conn.execute("SELECT * FROM recommendations WHERE recommendation_id=%s", (rec_id,)).fetchone()
        if r is None:
            raise OpsError(404, "recommendation_not_found", f"Рекомендация '{rec_id[:64]}' не найдена")
        if body.expected_version != r["version"]:
            raise OpsError(409, "version_conflict", f"Версия рекомендации изменилась: ожидалась {body.expected_version}, текущая {r['version']}")
        if r["status"] != "proposed":
            raise OpsError(409, "invalid_state", f"Рекомендация уже в статусе {r['status']}")
        if body.decision == "accept":
            rejected = conn.execute(
                "SELECT recommendation_id FROM recommendations WHERE plan_id=%s AND status='rejected' LIMIT 1", (r["plan_id"],)
            ).fetchone()
            if rejected:
                raise OpsError(
                    409,
                    "joint_plan_conflict",
                    f"Рекомендация — часть совместного плана {r['plan_id']}; связанная рекомендация "
                    f"{rejected['recommendation_id']} отклонена. Пересчитайте план с изменёнными ограничениями.",
                )
    if body.decision == "reject" and not reason:
        raise OpsError(422, "reason_required", "Для отклонения рекомендации требуется reason")

    if body.decision == "accept":
        prop_row = require_plan_row(r["plan_id"])
        base_row = require_plan_row(r["baseline_plan_id"]) if r["baseline_plan_id"] else None
        if base_row is None:
            raise OpsError(409, "comparison_unavailable", "Нет плана «До» для котировки LATCH")
        region = resolve_region(r["region_id"])
        quote_raw = quote_from_plans(region, _plan_from_row(base_row), _plan_from_row(prop_row))
        quote_raw["quoted_plan"] = quote_raw["quoted_plan"].model_copy(update={"plan_id": prop_row["plan_id"]})
        quote = create_quote(r["region_id"], quote_raw, plan_id=r["plan_id"], recommendation_id=rec_id,
                             as_of_date=iso_date(r["as_of_date"]), recommendation_version=int(r["version"]))
        is_red = quote.get("risk_tier") == "red" or quote.get("requires_reason_confirmation")
        if is_red and not reason:
            raise OpsError(
                422,
                "red_gate_confirmation_required",
                "Красный шлюз Anti-Approval-Fatigue: принятие рискового плана требует reason "
                f"(котировка {quote['quote_id']}: {quote['price_of_override_ru']})",
            )
        resp = commit_quote(
            r["region_id"],
            quote_id=quote["quote_id"],
            expected_plan_sha256=quote["plan_sha256"],
            idempotency_key=f"rec:{idem}",
            approved_by=actor,
            reason_code="RECOMMENDATION_ACCEPTED" if is_red else None,
            reason_text=reason,
            confirm_red_override=bool(is_red),
            decision_idempotency_key=idem,
            decision_payload_hash=ph,
        )
        rec = get_recommendation(rec_id)
        return {"recommendation": rec, "decision_id": resp["decision_id"], "idempotent_replay": bool(resp.get("idempotent_replay")),
                "next_step_ru": f"План принят в журнал LATCH ({resp['commit_id']}, Shadow Mode, ФГИС не изменяется). "
                                "Алерты не закрываются автоматически.",
                "commit_id": resp["commit_id"], "quote_id": resp.get("quote_id") or quote["quote_id"], "plan_sha256": resp["plan_sha256"]}

    with transaction() as conn:
        r = conn.execute("SELECT * FROM recommendations WHERE recommendation_id=%s FOR UPDATE", (rec_id,)).fetchone()
        prev = conn.execute("SELECT * FROM decisions WHERE idempotency_key=%s", (idem,)).fetchone()
        if prev is not None:
            if prev["payload_hash"] != ph:
                raise OpsError(409, "idempotency_conflict", "Ключ идемпотентности уже использован для другого решения")
            if r is None:
                raise OpsError(404, "recommendation_not_found", f"Рекомендация '{rec_id[:64]}' не найдена")
            return {"recommendation": _rec_to_dto(conn, r), "decision_id": prev["decision_id"], "idempotent_replay": True,
                    "next_step_ru": None}
        if r is None:
            raise OpsError(404, "recommendation_not_found", f"Рекомендация '{rec_id[:64]}' не найдена")
        if r["version"] != body.expected_version or r["status"] != "proposed":
            raise OpsError(409, "version_conflict", "Рекомендация изменена параллельно")
        decision_id = "dc-" + short_hash(rec_id, idem, length=20)
        conn.execute(
            "INSERT INTO decisions (decision_id, recommendation_id, decision, actor, reason, idempotency_key, payload_hash, "
            "commit_id, as_of_date, region_id, created_at) VALUES (%s,%s,'reject',%s,%s,%s,%s,NULL,%s,%s,%s)",
            (decision_id, rec_id, actor, reason, idem, ph, r["as_of_date"], r["region_id"], now_utc()),
        )
        conn.execute("UPDATE recommendations SET status='rejected', version=version+1 WHERE recommendation_id=%s", (rec_id,))
        add_audit(
            conn,
            event_type="recommendation_rejected",
            actor=f"{actor} (демо, не аутентифицирован)",
            as_of_date=r["as_of_date"],
            region_id=r["region_id"],
            related={"recommendation_id": rec_id, "plan_id": r["plan_id"], "decision_id": decision_id},
            summary_ru=f"Рекомендация {rec_id}: отклонена (действие не запрещается в новых расчётах)",
            details={"reason": reason},
            dedup_key=f"decision:{decision_id}",
        )
        r2 = conn.execute("SELECT * FROM recommendations WHERE recommendation_id=%s", (rec_id,)).fetchone()
        return {"recommendation": _rec_to_dto(conn, r2), "decision_id": decision_id, "idempotent_replay": False,
                "next_step_ru": "Отклонение сохранено; пересчёт и отправка не запускаются."}


def get_plan(plan_id: str) -> dict[str, Any]:
    return plan_row_to_dto(require_plan_row(plan_id))


__all__ = [
    "build_comparison",
    "decide_recommendation",
    "forecast_on",
    "get_comparison",
    "get_plan",
    "get_recommendation",
    "list_recommendations",
    "run_optimization",
]
