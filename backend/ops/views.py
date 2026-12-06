"""Витрины штаба (Sprint 4B): snapshot, timeline, logistics, compare-2026/timeline.

Читают только материализованный индекс (``data/ops_materialized_2026.json``), предрасчитанный скраббер
прогноза и PostgreSQL — слайдер даты не запускает ML/LP. Ряды и состояния строго ≤ ``as_of_date``
(без утечки будущего). Нет данных → null + coverage/reason_ru, не 0.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Callable
from urllib.parse import quote, urlencode

from backend.ops.common import (
    YEAR_END,
    YEAR_START,
    OpsError,
    active_model_version,
    data_version,
    date_range,
    iso_date,
    parse_2026_date,
    validate_scope,
)
from backend.ops.db import transaction
from backend.ops.materialized import region_materialized, risk_level_from_probability, season_state_on

MATERIALIZED_SOURCE = "ops_materialized_2026 (rolling LP по прогнозу ML v3)"
SCRUBBER_SOURCE = "forecast_scrubber_2026 (ML v3, выпуск на дату)"
SEVERITY_ORDER = {"UNKNOWN": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}

ScrubberLoader = Callable[[], dict[str, Any] | None]


def _scrubber_by_date(scrubber: dict[str, Any] | None, rid: str) -> dict[str, dict[str, Any]]:
    reg = ((scrubber or {}).get("regions") or {}).get(rid) or {}
    return {row["as_of_date"]: row for row in reg.get("dates", [])}


def _threshold() -> float:
    from ml.forecast_model import ALERT_THRESHOLD

    return float(ALERT_THRESHOLD)


def _split(key: str) -> list[str]:
    return key.split("|")


def _meta(unit: str, coverage: str, as_of: str, provenance: str, *, source: str | None = None,
          denominator: str | None = None, comparable_to: str | None = None, reason: str | None = None) -> dict[str, Any]:
    return {"unit": unit, "coverage": coverage, "source": source, "denominator": denominator,
            "comparable_to": comparable_to, "as_of_date": as_of, "reason_ru": reason, "provenance": provenance}


def _worst_coverage(values: list[str]) -> str:
    if not values:
        return "no_data"
    if all(v == "available" for v in values):
        return "available"
    if all(v == "no_data" for v in values):
        return "no_data"
    return "partial"


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

def _region_snapshot_parts(region: dict[str, Any], as_of: date, scrubber: dict[str, Any] | None,
                           river: str | None, node_id: str | None) -> dict[str, Any]:
    from backend.ops.refdata import _segments

    rid = region["region_id"]
    iso = as_of.isoformat()
    nodes = [n for n in region["nodes"] if (river is None or n["river"] == river) and (node_id is None or n["id"] == node_id)]
    node_ids = {n["id"] for n in nodes}
    entry, mstatus = region_materialized(region)
    state = sq_state = None
    season_cov = "no_data"
    season_reason = mstatus.get("reason_ru")
    if entry is not None:
        state, sflag = season_state_on(entry, "scenario", as_of)
        sq_state, _ = season_state_on(entry, "status_quo", as_of)
        if sflag == "available":
            season_cov = "partial" if mstatus.get("stale") else "available"
        elif sflag == "before_season":
            season_cov = "available"
            season_reason = f"До начала навигации ({entry['season_start']}): модельных перевозок ещё нет"
        elif sflag == "after_river_season":
            season_cov = "partial"
            season_reason = (f"После ледостава ({entry['freeze_date']}): речной сезон закрыт, зимник/авиация "
                             "дневной динамики в модели не имеют")
    sc_row = _scrubber_by_date(scrubber, rid).get(iso)
    fc_cov = "available" if sc_row else "no_data"
    fc_reason = None if sc_row else "Выпуск прогноза на дату вне предрасчёта скраббера (01.06–15.10.2026)"

    demand = {(n["id"], c): float(n[f"demand_cat{c}_tons"]) for n in nodes for c in (1, 2)}
    delivered = defaultdict(float)
    delivered_mode = defaultdict(float)
    in_transit = defaultdict(float)
    remaining: dict[tuple[str, int], float] = {}
    if state is not None or season_cov == "available":
        st = state or {}
        for k, v in (st.get("delivered_tons") or {}).items():
            nid, cat, mode = _split(k)
            if nid in node_ids:
                delivered[(nid, int(cat))] += v
                delivered_mode[mode] += v
        for k, v in (st.get("in_transit_tons") or {}).items():
            nid, cat, _mode = _split(k)
            if nid in node_ids:
                in_transit[(nid, int(cat))] += v
        rem = st.get("remaining_demand_tons") or {}
        for key in demand:
            remaining[key] = float(rem.get(f"{key[0]}|{key[1]}", demand[key] if state is None else 0.0))
    probs = {nid: float(nd["disruption_probability"]) for nid, nd in ((sc_row or {}).get("nodes") or {}).items() if nid in node_ids}
    thr = _threshold()
    at_risk_nodes = sorted(n for n, p in probs.items() if p >= thr)
    seg_ref = {s["segment_id"]: s for s in _segments(region)}
    seg_states = []
    for sid, s in sorted(((entry or {}).get("segments") or {}).get(iso, {}).items()):
        ref = seg_ref.get(sid, {})
        if river is not None and ref.get("river") != river:
            continue
        if node_id is not None and node_id not in s.get("node_ids", []):
            continue
        seg_states.append({
            "segment_id": sid, "name_ru": ref.get("name_ru"), "region_id": rid, "river": ref.get("river", ""),
            "node_ids": s.get("node_ids", []), "severity": risk_level_from_probability(s.get("p_below_std_draft_max")),
            "p_below_std_draft_max": s.get("p_below_std_draft_max"), "depth_p10_min_cm": s.get("depth_p10_min_cm"),
            "worst_date": s.get("worst_date"), "lat": ref.get("lat"), "lon": ref.get("lon"),
            "geojson_feature_id": sid, "issue_date": iso, "source": SCRUBBER_SOURCE, "alert_ids": [],
        })
    return {
        "region": region, "nodes": nodes, "entry": entry, "mstatus": mstatus, "state": state, "sq_state": sq_state,
        "season_cov": season_cov, "season_reason": season_reason, "sc_row": sc_row, "fc_cov": fc_cov,
        "fc_reason": fc_reason, "demand": demand, "delivered": delivered, "delivered_mode": delivered_mode,
        "in_transit": in_transit, "remaining": remaining, "probs": probs, "at_risk_nodes": at_risk_nodes,
        "seg_states": seg_states, "_scrubber_rows": _scrubber_by_date(scrubber, rid),
    }


def _alert_rows_on(conn: Any, region_ids: list[str], as_of: date, river: str | None, node_id: str | None) -> list[dict[str, Any]]:
    sql = ("SELECT a.alert_id, a.node_id, a.segment_id, a.type, a.river, a.region_id, "
           "(SELECT o.severity FROM alert_observations o WHERE o.alert_id=a.alert_id AND o.as_of_date <= %s "
           " ORDER BY o.as_of_date DESC LIMIT 1) AS sev_on_date, "
           "(SELECT h.to_status FROM alert_history h WHERE h.alert_id=a.alert_id AND "
           " (h.effective_as_of_date IS NULL OR h.effective_as_of_date <= %s) ORDER BY h.version DESC LIMIT 1) AS status_on_date "
           "FROM alerts a WHERE a.region_id = ANY(%s) AND a.first_as_of_date <= %s AND a.last_as_of_date >= %s "
           "AND a.type <> 'technical'")
    params: list[Any] = [as_of, as_of, region_ids, as_of, as_of]
    if river:
        sql += " AND a.river=%s"
        params.append(river)
    if node_id:
        sql += " AND a.node_id=%s"
        params.append(node_id)
    return conn.execute(sql + " ORDER BY a.alert_id", params).fetchall()


def build_snapshot(regions: list[dict[str, Any]], as_of_date: str | None, *, region_id: str | None, river: str | None,
                   node_id: str | None, scrubber: dict[str, Any] | None) -> dict[str, Any]:
    as_of = parse_2026_date(as_of_date, "as_of_date", required=True)
    assert as_of is not None
    iso = as_of.isoformat()
    if region_id is None and (river or node_id):
        raise OpsError(422, "invalid_scope", "river/node_id требуют region_id")
    for r in regions:
        validate_scope(r, river, node_id)
    parts = [_region_snapshot_parts(r, as_of, scrubber, river, node_id) for r in regions]

    demand_total = sum(sum(p["demand"].values()) for p in parts)
    has_season = [p for p in parts if p["season_cov"] != "no_data"]
    delivered_total = sum(sum(p["delivered"].values()) for p in has_season)
    season_cov = _worst_coverage([p["season_cov"] for p in parts])
    fc_cov = _worst_coverage([p["fc_cov"] for p in parts])

    has_season_demand = sum(sum(p["demand"].values()) for p in has_season)
    completion = round(100.0 * delivered_total / has_season_demand, 3) if has_season and has_season_demand > 0 else None
    cargo_risk = None
    if any(p["sc_row"] for p in parts) and any(p["season_cov"] != "no_data" for p in parts):
        cargo_risk = round(sum(p["remaining"].get((nid, c), 0.0) for p in parts for nid in p["at_risk_nodes"] for c in (1, 2)), 3)
    settlements_risk = sum(len(p["at_risk_nodes"]) for p in parts) if any(p["sc_row"] for p in parts) else None
    forecast_completion = round(100.0 * sum(1 for p in parts if p["sc_row"]) / len(parts), 3) if parts else None

    rids = [r["region_id"] for r in regions]
    with transaction() as conn:
        arows = _alert_rows_on(conn, rids, as_of, river, node_id)
        accepted = conn.execute(
            "SELECT count(*) AS n FROM decisions WHERE decision='accept' AND region_id = ANY(%s) AND as_of_date <= %s",
            (rids, as_of),
        ).fetchone()["n"]
        recs = conn.execute(
            "SELECT recommendation_id, plan_id, node_id, cargo_category, status, description_ru, as_of_date "
            "FROM recommendations WHERE region_id = ANY(%s) AND as_of_date <= %s "
            + ("AND river=%s " if river else "") + ("AND node_id=%s " if node_id else "")
            + "ORDER BY as_of_date DESC, created_at DESC LIMIT 5",
            [rids, as_of, *([river] if river else []), *([node_id] if node_id else [])],
        ).fetchall()
        plans = conn.execute(
            "SELECT plan_id, region_id, objective, source, created_at FROM plans WHERE region_id = ANY(%s) AND as_of_date=%s "
            "ORDER BY created_at DESC LIMIT 20",
            (rids, as_of),
        ).fetchall()
        fcs = conn.execute(
            "SELECT forecast_id, region_id, model_version FROM forecasts WHERE region_id = ANY(%s) AND issue_date=%s",
            (rids, as_of),
        ).fetchall()
        # Ожидаемая экономия: последний сохранённый план штаба на эту дату против его «До» (та же дата и спрос),
        # по обобщённой стоимости (транспорт + ожидаемый риск + штраф недовоза). Нет плана → null.
        sav_rows = conn.execute(
            "SELECT DISTINCT ON (p.region_id) p.plan_id, p.region_id, (p.summary->>'total_cost_mln_rub')::float AS after_cost, "
            "(b.summary->>'total_cost_mln_rub')::float AS before_cost, b.plan_id AS baseline_plan_id "
            "FROM plans p JOIN recommendations r ON r.plan_id = p.plan_id JOIN plans b ON b.plan_id = r.baseline_plan_id "
            "WHERE p.region_id = ANY(%s) AND p.as_of_date = %s ORDER BY p.region_id, p.created_at DESC",
            (rids, as_of),
        ).fetchall()
    valid_sav_rows = [
        r
        for r in sav_rows
        if r.get("before_cost") is not None
        and r.get("after_cost") is not None
        and math.isfinite(float(r["before_cost"]))
        and math.isfinite(float(r["after_cost"]))
    ]
    savings = (
        round(sum(float(r["before_cost"]) - float(r["after_cost"]) for r in valid_sav_rows), 4)
        if valid_sav_rows
        else None
    )
    savings_ref = ", ".join(f"{r['plan_id']} vs {r['baseline_plan_id']}" for r in valid_sav_rows) or None
    alert_ids = [a["alert_id"] for a in arows if a["status_on_date"] != "resolved"]
    critical = sum(1 for a in arows if a["status_on_date"] != "resolved" and a["sev_on_date"] == "CRITICAL")
    by_seg: dict[str, list[str]] = defaultdict(list)
    by_node_alerts: dict[str, list[str]] = defaultdict(list)
    for a in arows:
        if a["status_on_date"] == "resolved":
            continue
        by_node_alerts[a["node_id"]].append(a["alert_id"])
        if a["segment_id"]:
            by_seg[a["segment_id"]].append(a["alert_id"])
    seg_states = []
    for p in parts:
        for s in p["seg_states"]:
            s["alert_ids"] = by_seg.get(s["segment_id"], [])
            seg_states.append(s)

    by_node, by_cat, by_river = [], defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float))
    mode_tot = defaultdict(float)
    fleet_out = []
    for p in parts:
        st_avail = p["season_cov"] != "no_data"
        for n in p["nodes"]:
            row = {"region_id": p["region"]["region_id"], "node_id": n["id"], "name": n["name"], "river": n["river"],
                   "lat": float(n["lat"]), "lon": float(n["lon"]),
                   "demand_tons": round(sum(p["demand"][(n["id"], c)] for c in (1, 2)), 3),
                   "delivered_tons": round(sum(p["delivered"][(n["id"], c)] for c in (1, 2)), 3) if st_avail else None,
                   "in_transit_tons": round(sum(p["in_transit"][(n["id"], c)] for c in (1, 2)), 3) if st_avail else None,
                   "remaining_tons": round(sum(p["remaining"].get((n["id"], c), 0.0) for c in (1, 2)), 3) if st_avail else None,
                   "disruption_probability": p["probs"].get(n["id"]),
                   "risk_level": risk_level_from_probability(p["probs"].get(n["id"])),
                   "alert_ids": by_node_alerts.get(n["id"], []),
                   "provenance": "MODEL"}
            by_node.append(row)
            for c in (1, 2):
                bc = by_cat[c]
                bc["demand_tons"] += p["demand"][(n["id"], c)]
                if st_avail:
                    bc["delivered_tons"] += p["delivered"][(n["id"], c)]
                    bc["remaining_tons"] += p["remaining"].get((n["id"], c), 0.0)
            br = by_river[n["river"]]
            br["demand_tons"] += row["demand_tons"]
            if st_avail:
                br["delivered_tons"] += row["delivered_tons"]
                br["remaining_tons"] += row["remaining_tons"]
        for m, v in p["delivered_mode"].items():
            mode_tot[m] += v
        vy = (p["state"] or {}).get("voyages_equivalent") or {}
        from backend.ops.common import display_profile

        for f in p["region"]["fleet"]:
            fleet_out.append({"region_id": p["region"]["region_id"], "fleet_type": f["type"], "name": f.get("name"),
                              "display_profile": display_profile(f), "capacity_tons": f.get("capacity_tons"),
                              "vessels_count": f.get("vessels_count"),
                              "voyages_equivalent_to_date": vy.get(f["type"]) if p["state"] is not None else None,
                              "availability_pct": None,
                              "availability_reason_ru": "Доступность флота по дням не моделируется (нет данных диспетчерской)",
                              "provenance": str(f.get("provenance", "ASSUMPTION"))})

    def rnd(d: dict[str, float]) -> dict[str, float]:
        return {k: round(v, 3) for k, v in d.items()}

    series = _series_upto(parts, as_of)
    versions = {
        "model_version": active_model_version(),
        "data_versions": {p["region"]["region_id"]: data_version(p["region"]) for p in parts},
        "materialized": {p["region"]["region_id"]: p["mstatus"] for p in parts},
        "scrubber_model_version": {p["region"]["region_id"]: (((scrubber or {}).get("regions") or {}).get(p["region"]["region_id"]) or {}).get("model_version") for p in parts},
    }
    sources_cov = {"season_model": season_cov, "forecast": fc_cov}
    reasons = "; ".join(sorted({x for p in parts for x in (p["season_reason"], p["fc_reason"]) if x})) or None
    return {
        "as_of_date": iso,
        "region_id": region_id,
        "river": river,
        "coverage": _worst_coverage(list(sources_cov.values())),
        "coverage_details": {
            "season_model": {"coverage": season_cov, "reason_ru": reasons if season_cov != "available" else None, "source": MATERIALIZED_SOURCE},
            "forecast": {"coverage": fc_cov, "reason_ru": reasons if fc_cov != "available" else None, "source": SCRUBBER_SOURCE},
            "alerts": {"coverage": "available", "reason_ru": None, "source": "PostgreSQL alerts"},
            "fleet_availability": {"coverage": "no_data", "reason_ru": "Нет источника доступности флота", "source": None},
            "warehouses": {"coverage": "no_data", "reason_ru": "Нет данных складов/остатков", "source": None},
        },
        "kpis": {
            "plan_completion_pct": completion,
            "cargo_at_risk_tons": cargo_risk,
            "critical_alerts_count": critical,
            "settlements_at_risk_count": settlements_risk,
            "expected_savings_mln_rub": savings,
            "fleet_availability_pct": None,
            "forecast_completion_pct": forecast_completion,
            "accepted_decisions_count": int(accepted),
        },
        "metric_metadata": {
            "plan_completion_pct": _meta("%", season_cov if completion is not None else "no_data", iso, "MODEL",
                                         source=MATERIALIZED_SOURCE, denominator="годовой спрос узлов кат. 1+2 (т)",
                                         reason=reasons if season_cov != "available" else None),
            "cargo_at_risk_tons": _meta("т", "available" if cargo_risk is not None else "no_data", iso, "MODEL",
                                        source=f"{SCRUBBER_SOURCE} + {MATERIALIZED_SOURCE}",
                                        denominator=f"остаток спроса узлов с P(срыва) ≥ {_threshold():.2f}",
                                        reason=None if cargo_risk is not None else reasons),
            "critical_alerts_count": _meta("шт", "available", iso, "MODEL", source="PostgreSQL alerts (статус и тяжесть на дату)"),
            "settlements_at_risk_count": _meta("шт", "available" if settlements_risk is not None else "no_data", iso, "MODEL",
                                               source=SCRUBBER_SOURCE, reason=None if settlements_risk is not None else reasons),
            "expected_savings_mln_rub": _meta(
                "млн ₽", ("available" if len(sav_rows) == len(parts) else "partial") if savings is not None else "no_data",
                iso, "MODEL", source="PostgreSQL plans (обобщённая стоимость: транспорт + ожидаемый риск + штраф недовоза)",
                comparable_to=savings_ref or "«До» сохранённого плана на ту же дату",
                reason=None if savings is not None else "На дату нет сохранённого плана штаба: запустите job optimization"),
            "fleet_availability_pct": _meta("%", "no_data", iso, "ASSUMPTION", reason="Нет источника доступности флота"),
            "forecast_completion_pct": _meta("%", "available", iso, "MODEL", source=SCRUBBER_SOURCE,
                                             denominator="доля регионов области с выпуском прогноза на дату"),
            "accepted_decisions_count": _meta("шт", "available", iso, "MODEL", source="PostgreSQL decisions (as_of_date ≤ даты)"),
        },
        "series": series,
        "by_river": [{"river": k, **rnd(v)} for k, v in sorted(by_river.items())],
        "by_node": by_node,
        "by_category": [{"cargo_category": c, **rnd(v)} for c, v in sorted(by_cat.items())],
        "transport_breakdown": [{"fleet_type": m, "delivered_tons": round(v, 3), "provenance": "MODEL"} for m, v in sorted(mode_tot.items())],
        "fleet": fleet_out,
        "segment_states": seg_states,
        "alert_ids": alert_ids,
        "latest_recommendations": [{**dict(r), "as_of_date": iso_date(r["as_of_date"])} for r in recs],
        "forecast_refs": (
            [{"forecast_id": f"scrubber:{p['region']['region_id']}:{iso}", "region_id": p["region"]["region_id"],
              "issue_date": iso, "source": SCRUBBER_SOURCE} for p in parts if p["sc_row"]]
            + [{"forecast_id": f["forecast_id"], "region_id": f["region_id"], "issue_date": iso, "source": "job forecast_inference",
                "url": f"/api/ops/forecasts/{f['forecast_id']}"} for f in fcs]
        ),
        "plan_refs": [{"plan_id": p["plan_id"], "region_id": p["region_id"], "objective": p["objective"], "source": p["source"],
                       "url": f"/api/ops/plans/{p['plan_id']}"} for p in plans],
        "versions": versions,
        "provenance": "MODEL",
    }


def _series_upto(parts: list[dict[str, Any]], as_of: date) -> dict[str, Any]:
    """Дневные ряды от начала навигации до as_of включительно (будущего нет)."""
    days: dict[str, dict[str, float]] = defaultdict(lambda: {"scenario_delivered_tons": 0.0, "status_quo_delivered_tons": 0.0})
    covered = False
    for p in parts:
        entry = p["entry"]
        if entry is None:
            continue
        node_ids = {n["id"] for n in p["nodes"]}
        for scen, key in (("scenario", "scenario_delivered_tons"), ("status_quo", "status_quo_delivered_tons")):
            for iso, st in (entry.get("season") or {}).get(scen, {}).items():
                if iso > as_of.isoformat():
                    continue
                covered = True
                days[iso][key] += sum(v for k, v in st["delivered_tons"].items() if k.split("|")[0] in node_ids)
    risk = defaultdict(list)
    for p in parts:
        for iso, row in _scrubber_by_date_from_parts(p).items():
            if iso <= as_of.isoformat():
                risk[iso].append(float(row["overall_disruption_probability"]))
    return {
        # Только имеющиеся ряды: модельные накопленные доставки двух симуляций; дневного факта нет (null),
        # годовой факт не переносится назад на даты.
        "plan_fact_forecast": [
            {"date": d, "model_scenario_delivered_tons": round(days[d]["scenario_delivered_tons"], 3),
             "model_status_quo_delivered_tons": round(days[d]["status_quo_delivered_tons"], 3),
             "fact_delivered_tons": None}
            for d in sorted(days)
        ] if covered else [],
        "plan_fact_forecast_meta": {
            "unit": "т (накопленно на начало дня)",
            "model_scenario_delivered_tons": "MODEL: rolling LP по прогнозу ML v3 (baseline_scenario)",
            "model_status_quo_delivered_tons": "MODEL: тот же LP без прогноза (status_quo_2026)",
            "fact_delivered_tons": "FACT_2026 по дням отсутствует (известен только итог сезона) — null",
        },
        "overall_disruption_probability": [{"date": d, "max": round(max(v), 3)} for d, v in sorted(risk.items())],
        "provenance": "MODEL",
    }


def _scrubber_by_date_from_parts(p: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return p.get("_scrubber_rows") or {}


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------

def build_timeline(regions: list[dict[str, Any]], *, date_from: str | None, date_to: str | None, region_id: str | None,
                   river: str | None, scrubber: dict[str, Any] | None) -> dict[str, Any]:
    d0 = parse_2026_date(date_from, "date_from") or YEAR_START
    d1 = parse_2026_date(date_to, "date_to") or YEAR_END
    if d1 < d0:
        raise OpsError(422, "invalid_date_range", "date_to раньше date_from")
    if region_id is None and river:
        raise OpsError(422, "invalid_scope", "river требует region_id")
    for r in regions:
        validate_scope(r, river, None)
    rids = [r["region_id"] for r in regions]
    sc = {r["region_id"]: _scrubber_by_date(scrubber, r["region_id"]) for r in regions}
    ent = {r["region_id"]: region_materialized(r) for r in regions}
    with transaction() as conn:
        alert_counts = {
            r["d"]: r["n"]
            for r in conn.execute(
                "SELECT g.d::date AS d, count(a.alert_id) AS n FROM generate_series(%s::date, %s::date, interval '1 day') g(d) "
                "LEFT JOIN alerts a ON a.region_id = ANY(%s) AND a.type <> 'technical' AND a.first_as_of_date <= g.d "
                "AND a.last_as_of_date >= g.d" + (" AND a.river = %s" if river else "") + " GROUP BY g.d",
                [d0, d1, rids, *([river] if river else [])],
            ).fetchall()
        }
        plan_counts = {
            r["as_of_date"]: r["n"]
            for r in conn.execute(
                "SELECT as_of_date, count(*) AS n FROM plans WHERE region_id = ANY(%s) AND as_of_date BETWEEN %s AND %s "
                "GROUP BY as_of_date",
                (rids, d0, d1),
            ).fetchall()
        }
    days = []
    fc_dates: list[str] = []
    season_dates: list[str] = []
    for d in date_range(d0, d1):
        iso = d.isoformat()
        fc_any = False
        risk = "UNKNOWN"
        season_any = False
        for r in regions:
            rid = r["region_id"]
            row = sc[rid].get(iso)
            if row is not None:
                if river:
                    probs = [float(nd["disruption_probability"]) for nid, nd in row["nodes"].items()
                             if next((n for n in r["nodes"] if n["id"] == nid and n["river"] == river), None)]
                    lvl = risk_level_from_probability(max(probs)) if probs else "UNKNOWN"
                else:
                    lvl = str(row.get("overall_risk_level") or "UNKNOWN")
                fc_any = True
                if SEVERITY_ORDER.get(lvl, 0) > SEVERITY_ORDER[risk]:
                    risk = lvl
            entry, _ = ent[rid]
            if entry is not None:
                _, flag = season_state_on(entry, "scenario", d)
                season_any = season_any or flag == "available"
        if fc_any:
            fc_dates.append(iso)
        if season_any:
            season_dates.append(iso)
        cov = "available" if (fc_any and season_any) else ("partial" if (fc_any or season_any) else "no_data")
        q_params: list[tuple[str, str]] = [("as_of_date", iso)]
        if region_id:
            q_params.append(("region_id", region_id))
        if river:
            q_params.append(("river", river))
        q = urlencode(q_params, quote_via=quote)
        days.append({
            "date": iso, "coverage": cov, "risk": risk, "forecast_available": fc_any, "season_model_available": season_any,
            "forecast_ref": (f"scrubber:{regions[0]['region_id']}:{iso}" if (fc_any and len(regions) == 1) else None),
            "snapshot_url": f"/api/ops/snapshot?{q}",
            "active_alerts_count": int(alert_counts.get(d, 0)),
            "plans_count": int(plan_counts.get(d, 0)),
        })
    return {
        "date_from": d0.isoformat(),
        "date_to": d1.isoformat(),
        "region_id": region_id,
        "river": river,
        "days": days,
        "data_bounds": {
            "forecast_from": fc_dates[0] if fc_dates else None,
            "forecast_to": fc_dates[-1] if fc_dates else None,
            "season_model_from": season_dates[0] if season_dates else None,
            "season_model_to": season_dates[-1] if season_dates else None,
            "ml_domain": {"from": "2026-05-01", "to": "2026-10-31"},
        },
        "cost_note_ru": "Таймлайн читает только предрасчёт и БД: перемещение по датам не запускает ML/LP.",
    }


# ---------------------------------------------------------------------------
# Logistics
# ---------------------------------------------------------------------------

def build_logistics(region: dict[str, Any], *, as_of_date: str | None, river: str | None, plan_id: str | None) -> dict[str, Any]:
    from backend.ops.common import average_load_pct, display_profile
    from backend.ops.store import require_plan_row

    as_of = parse_2026_date(as_of_date, "as_of_date", required=True)
    assert as_of is not None
    iso = as_of.isoformat()
    validate_scope(region, river, None)
    nodes = {n["id"]: n for n in region["nodes"] if river is None or n["river"] == river}
    fleet = {f["type"]: f for f in region["fleet"]}
    shipments: list[dict[str, Any]] = []
    plan_cov = "no_data"
    plan_reason = "План на дату не сохранён: запустите job optimization"
    prow = None
    if plan_id:
        prow = require_plan_row(plan_id)
        if prow["region_id"] != region["region_id"]:
            raise OpsError(422, "invalid_scope", "План относится к другому региону")
        if prow["as_of_date"] > as_of:
            raise OpsError(422, "future_plan", "План рассчитан на дату позже as_of_date")
    else:
        with transaction() as conn:
            prow = conn.execute(
                "SELECT * FROM plans WHERE region_id=%s AND as_of_date=%s AND source <> 'status_quo' "
                "ORDER BY created_at DESC LIMIT 1",
                (region["region_id"], as_of),
            ).fetchone()
    if prow is not None:
        plan_cov, plan_reason = "available", None
        for a in prow["plan"].get("actions") or []:
            if a["node_id"] not in nodes:
                continue
            ftype = {"ACCELERATE_RIVER": "RIVER_STANDARD", "PARTIAL_LOAD": "RIVER_STANDARD", "LIGHTERAGE": "LIGHTERAGE_BARGE",
                     "WINTER_ROAD": "WINTER_ROAD", "AVIATION_LAST_RESORT": "AVIATION_AN26"}.get(a["measure_type"])
            f = fleet.get(ftype or "", {})
            vc = int(a.get("voyages_count") or 0) or None
            try:
                avg = average_load_pct(float(a["tons"]), f.get("capacity_tons"), vc) if ftype else None
            except ValueError:
                avg = None
            shipments.append({
                "action_id": a.get("action_id"), "plan_id": prow["plan_id"], "node_id": a["node_id"], "river": a["river"],
                "cargo_category": a["cargo_category"], "measure_type": a["measure_type"], "fleet_type": ftype,
                "display_profile": display_profile(f) if f else None, "tons": a["tons"], "voyages_count": vc,
                "capacity_tons": f.get("capacity_tons"), "average_load_pct": avg, "load_fraction": a.get("load_fraction"),
                "departure_date": a.get("departure_date"), "arrival_date": a.get("arrival_date"),
                "delivered": a["measure_type"] not in ("DEFERRED", "UNMET_DEMAND"),
                "cost_mln_rub": a["cost_mln_rub"], "provenance": "MODEL",
            })
    entry, mstatus = region_materialized(region)
    trips = []
    trips_cov = "no_data"
    trips_reason = mstatus.get("reason_ru")
    if entry is not None:
        trips_cov = "partial" if mstatus.get("stale") else "available"
        for t in entry.get("trips", {}).get("scenario", []):
            if t["node_id"] not in nodes or not t.get("departure_date") or t["departure_date"] > iso:
                continue
            if t["outcome"] == "failed_loaded":
                status = "failed" if (t.get("failed_on_date") or "") <= iso else "in_transit"
            else:
                status = "delivered" if (t.get("arrival_date") or "9999") <= iso else "in_transit"
            f = fleet.get(t["fleet_type"], {})
            trips.append({**t, "status_on_date": status, "display_profile": display_profile(f) if f else None,
                          "outcome": t["outcome"] if status != "in_transit" else None, "provenance": "MODEL"})
    st, flag = season_state_on(entry, "scenario", as_of) if entry is not None else (None, "no_data")
    settlements = []
    for nid, n in nodes.items():
        dem = float(n["demand_cat1_tons"]) + float(n["demand_cat2_tons"])
        if entry is None:
            delivered = remaining = None
        elif st is None:
            delivered, remaining = 0.0, dem
        else:
            delivered = round(sum(v for k, v in st["delivered_tons"].items() if k.startswith(nid + "|")), 3)
            remaining = round(sum(v for k, v in st["remaining_demand_tons"].items() if k.startswith(nid + "|")), 3)
        settlements.append({"node_id": nid, "name": n["name"], "river": n["river"], "lat": float(n["lat"]), "lon": float(n["lon"]),
                            "demand_tons": round(dem, 3), "delivered_model_tons": delivered, "remaining_model_tons": remaining,
                            "delivered_fact_tons": n.get("delivered_fact_tons"), "provenance": "MODEL"})
    return {
        "region_id": region["region_id"],
        "as_of_date": iso,
        "river": river,
        "plan_id": prow["plan_id"] if prow is not None else None,
        "coverage": _worst_coverage([plan_cov, trips_cov]),
        "coverage_details": {
            "shipments": {"coverage": plan_cov, "reason_ru": plan_reason, "source": "PostgreSQL plans"},
            "simulated_trips": {"coverage": trips_cov, "reason_ru": trips_reason if trips_cov != "available" else None,
                                "source": MATERIALIZED_SOURCE},
            "season_state": {"coverage": "available" if flag in ("available", "before_season") else ("partial" if flag == "after_river_season" else "no_data"),
                             "reason_ru": None, "source": MATERIALIZED_SOURCE},
        },
        "shipments": shipments,
        "simulated_trips": trips,
        "fleet": [{"fleet_type": f["type"], "name": f.get("name"), "display_profile": display_profile(f),
                   "capacity_tons": f.get("capacity_tons"), "vessels_count": f.get("vessels_count"),
                   "provenance": str(f.get("provenance", "ASSUMPTION"))} for f in region["fleet"]],
        "settlements": settlements,
        "warehouses": {"coverage": "no_data", "reason_ru": "Нет данных складов/остатков в источниках 2026", "source": None},
        "provenance": "MODEL",
    }


# ---------------------------------------------------------------------------
# Compare-2026 timeline (P1)
# ---------------------------------------------------------------------------

def build_compare_timeline(region: dict[str, Any], *, date_from: str | None, date_to: str | None, scenario: str) -> dict[str, Any]:
    d0 = parse_2026_date(date_from, "date_from") or YEAR_START
    d1 = parse_2026_date(date_to, "date_to") or YEAR_END
    if d1 < d0:
        raise OpsError(422, "invalid_date_range", "date_to раньше date_from")
    entry, mstatus = region_materialized(region)
    hist = region.get("historical_2026") or {}
    fact = {"planned_tons": region.get("planned_tons"), "delivered_fact_tons": region.get("delivered_fact_tons"),
            "summary_ru": hist.get("summary"), "provenance": "FACT_2026",
            "note_ru": "Факт 2026 известен только итогом сезона (без дневной динамики)"}
    if entry is None:
        return {"region_id": region["region_id"], "date_from": d0.isoformat(), "date_to": d1.isoformat(), "scenario": scenario,
                "coverage": "no_data", "reason_ru": mstatus.get("reason_ru"), "days": [], "fact": fact,
                "versions": {"model_version": active_model_version()}, "provenance": "MODEL"}
    scen = ["status_quo", "scenario"] if scenario == "both" else (["status_quo"] if scenario == "status_quo_2026" else ["scenario"])
    days = []
    for d in date_range(d0, d1):
        row: dict[str, Any] = {"date": d.isoformat()}
        flags = []
        for s in scen:
            st, flag = season_state_on(entry, s, d)
            flags.append(flag)
            key = "status_quo_2026" if s == "status_quo" else "baseline_scenario"
            row[key] = None if st is None and flag != "before_season" else {
                "delivered_tons": round(sum((st or {}).get("delivered_tons", {}).values()), 3),
                "in_transit_tons": round(sum((st or {}).get("in_transit_tons", {}).values()), 3),
                "remaining_tons": round(sum((st or {}).get("remaining_demand_tons", {}).values()), 3) if st else None,
                "failed_trips_loaded": (st or {}).get("failed_trips_loaded", 0),
                "freight_mln_rub": (st or {}).get("freight_mln_rub", 0.0),
                "demurrage_mln_rub": (st or {}).get("demurrage_mln_rub", 0.0),
            }
        row["coverage"] = "available" if all(f == "available" for f in flags) else (
            "partial" if any(f in ("available", "after_river_season", "before_season") for f in flags) else "no_data")
        days.append(row)
    return {
        "region_id": region["region_id"], "date_from": d0.isoformat(), "date_to": d1.isoformat(), "scenario": scenario,
        "coverage": _worst_coverage([d["coverage"] for d in days]),
        "reason_ru": "Вне сезона навигации дневная динамика — последний речной снимок или нулевое состояние" ,
        "days": days, "fact": fact,
        "versions": {"model_version": entry.get("model_version"), "data_version": entry.get("data_version"),
                     "stale": mstatus.get("stale")},
        "provenance": "MODEL",
    }


__all__ = ["build_compare_timeline", "build_logistics", "build_snapshot", "build_timeline"]
_ = timedelta
