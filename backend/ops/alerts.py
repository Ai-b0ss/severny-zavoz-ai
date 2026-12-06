"""Реестр алертов (Sprint 4B).

Генерация (детерминированно, без дублей; GET ничего не пишет):
- forecast: узел с disruption_probability ≥ ALERT_THRESHOLD (0.45, ml.forecast_model) на дату выпуска.
  Подряд идущие даты одного узла = один эпизод: ``al-fc-{region}-{node}-{дата начала}``; severity по
  существующей шкале _risk_level (≥0.75 CRITICAL, ≥0.45 HIGH). Источник: скраббер прогноза 01.06–15.10
  (синхронизация при старте) и job ``forecast_inference`` (новые даты/версии).
- forecast (CUSUM): sensor_health.cusum_early_drop_signal узла прогноза job → ``al-cusum-{region}-{node}-{trigger}``.
- logistics: план с недовозом кат. 1 или отказом солвера → ``al-lg-{plan_id}-{node}``.
- technical: неуспешный job → ``al-tech-{job_id}`` (без геопривязки, на карте не рисуется).
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

try:
    import psycopg
except ImportError:  # pragma: no cover
    psycopg = None  # type: ignore[assignment]

from backend.ops.common import (
    OpsError,
    clamp_limit,
    decode_cursor_fields,
    encode_cursor,
    finite_or_none,
    iso_date,
    iso_utc,
    now_utc,
    parse_2026_date,
    validate_scope,
)
from backend.ops.db import jsonb, transaction
from backend.ops.materialized import region_materialized, risk_level_from_probability
from backend.ops.store import add_audit

SEVERITY_ORDER = {"UNKNOWN": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
STATUS_FLOW = ["detected", "reviewed", "decision_made", "resolved"]


def _alert_threshold() -> float:
    from ml.forecast_model import ALERT_THRESHOLD

    return float(ALERT_THRESHOLD)


def _upsert_episode_alert(
    conn: psycopg.Connection,
    *,
    region: dict[str, Any],
    node: dict[str, Any],
    start: str,
    observations: list[tuple[str, float]],
    source: str,
    forecast_id: str | None,
    segment: dict[str, Any] | None,
) -> str:
    rid = region["region_id"]
    alert_id = f"al-fc-{rid}-{node['id']}-{start}"
    severities = [risk_level_from_probability(p) for _, p in observations]
    severity = max(severities, key=lambda s: SEVERITY_ORDER[s])
    last = max(d for d, _ in observations)
    peak = max(p for _, p in observations)
    title = f"Риск срыва прохода: {node['name']}"
    desc = (
        f"Вероятность срыва прохода стандартного флота по прогнозу ML v3 ≥ {_alert_threshold():.2f} "
        f"(пик {peak:.3f}) с {start}. Узел: {node['name']}, р. {node['river']}."
    )
    details = {"threshold": _alert_threshold(), "rule": "node.disruption_probability >= ALERT_THRESHOLD",
               "worst_segment": segment}
    conn.execute(
        """
        INSERT INTO alerts (alert_id, type, severity, title, description, region_id, river, node_id, segment_id,
                            lat, lon, first_as_of_date, last_as_of_date, detected_at, source, forecast_id,
                            episode_key, details, provenance)
        VALUES (%s, 'forecast', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'MODEL')
        ON CONFLICT (alert_id) DO UPDATE SET
            last_as_of_date = GREATEST(alerts.last_as_of_date, EXCLUDED.last_as_of_date),
            severity = CASE WHEN %s > (CASE alerts.severity WHEN 'CRITICAL' THEN 4 WHEN 'HIGH' THEN 3
                                       WHEN 'MEDIUM' THEN 2 WHEN 'LOW' THEN 1 ELSE 0 END)
                            THEN EXCLUDED.severity ELSE alerts.severity END
        """,
        (
            alert_id, severity, title, desc, rid, node["river"], node["id"],
            (segment or {}).get("segment_id"),
            float(node["lat"]), float(node["lon"]), start, last, now_utc(), source, forecast_id,
            f"{rid}|{node['id']}", jsonb(details), SEVERITY_ORDER[severity],
        ),
    )
    for d, p in observations:
        conn.execute(
            "INSERT INTO alert_observations (alert_id, as_of_date, severity, probability) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (alert_id, as_of_date) DO NOTHING",
            (alert_id, d, risk_level_from_probability(p), round(float(p), 4)),
        )
    return alert_id


def _worst_segment(entry: dict[str, Any] | None, iso: str, node_id: str) -> dict[str, Any] | None:
    if not entry:
        return None
    segs = (entry.get("segments") or {}).get(iso) or {}
    cands = [(sid, s) for sid, s in segs.items() if node_id in s.get("node_ids", [])]
    if not cands:
        return None
    sid, s = max(cands, key=lambda kv: kv[1].get("p_below_std_draft_max", 0.0))
    return {"segment_id": sid, "p_below_std_draft_max": s.get("p_below_std_draft_max"), "worst_date": s.get("worst_date")}


def sync_scrubber_alerts(region: dict[str, Any], scrubber_region: dict[str, Any]) -> int:
    """Идемпотентная материализация forecast-алертов из предрасчитанного скраббера."""
    thr = _alert_threshold()
    entry, _ = region_materialized(region)
    nodes = {n["id"]: n for n in region["nodes"]}
    series: dict[str, list[tuple[str, float]]] = {nid: [] for nid in nodes}
    for row in scrubber_region.get("dates", []):
        for nid, nd in (row.get("nodes") or {}).items():
            if nid in series:
                series[nid].append((row["as_of_date"], float(nd["disruption_probability"])))
    count = 0
    with transaction() as conn:
        for nid, pts in series.items():
            pts.sort()
            episode: list[tuple[str, float]] = []
            prev: date | None = None
            for iso, p in pts + [("9999-12-31", -1.0)]:
                d = date.fromisoformat(iso)
                hit = p >= thr
                contiguous = prev is not None and d == prev + timedelta(days=1)
                if episode and (not hit or not contiguous):
                    start = episode[0][0]
                    _upsert_episode_alert(
                        conn, region=region, node=nodes[nid], start=start, observations=episode,
                        source="forecast_scrubber_2026 (ML v3, предрасчёт)",
                        forecast_id=f"scrubber:{region['region_id']}:{start}",
                        segment=_worst_segment(entry, start, nid),
                    )
                    count += 1
                    episode = []
                if hit:
                    episode.append((iso, p))
                prev = d
        add_audit(
            conn,
            event_type="alerts_materialized",
            summary_ru=f"Материализованы forecast-алерты региона {region['region_id']} из скраббера ({count} эпизодов)",
            region_id=region["region_id"],
            details={"episodes": count, "threshold": thr, "model_version": scrubber_region.get("model_version")},
            dedup_key=f"alerts_materialized:{region['region_id']}:{scrubber_region.get('model_version')}:{count}",
        )
    return count


def ingest_forecast(conn: psycopg.Connection, region: dict[str, Any], fc: dict[str, Any], forecast_id: str) -> list[str]:
    """Алерты из нового выпуска прогноза (job): продлевает соседний эпизод или открывает новый."""
    thr = _alert_threshold()
    iso = str(fc["as_of_date"])
    d = date.fromisoformat(iso)
    nodes = {n["id"]: n for n in region["nodes"]}
    out: list[str] = []
    for fn in fc.get("nodes", []):
        nid = str(fn["node_id"])
        if nid not in nodes:
            continue
        p = finite_or_none(fn.get("disruption_probability"))
        if p is None:
            p = 0.0
        if p >= thr:
            row = conn.execute(
                "SELECT alert_id, first_as_of_date FROM alerts WHERE type='forecast' AND episode_key=%s "
                "AND first_as_of_date <= %s AND last_as_of_date >= %s ORDER BY first_as_of_date LIMIT 1",
                (f"{region['region_id']}|{nid}", d + timedelta(days=1), d - timedelta(days=1)),
            ).fetchone()
            start = iso_date(row["first_as_of_date"]) if row else iso
            worst = None
            route = fn.get("route") or []
            if route:
                seg = max(
                    route,
                    key=lambda s: max(
                        (finite_or_none(x.get("p_below_std_draft")) or 0.0 for x in s.get("days", [])),
                        default=0.0,
                    ),
                )
                worst = {"segment_id": seg["segment_id"]}
            out.append(
                _upsert_episode_alert(
                    conn, region=region, node=nodes[nid], start=start, observations=[(iso, p)],
                    source="job forecast_inference (ML v3)", forecast_id=forecast_id, segment=worst,
                )
            )
        sh = fn.get("sensor_health") or {}
        if sh.get("cusum_early_drop_signal") and sh.get("cusum_trigger_date"):
            trig = str(sh["cusum_trigger_date"])
            if trig > iso:
                continue
            aid = f"al-cusum-{region['region_id']}-{nid}-{trig}"
            node = nodes[nid]
            conn.execute(
                """
                INSERT INTO alerts (alert_id, type, severity, title, description, region_id, river, node_id, lat, lon,
                                    first_as_of_date, last_as_of_date, detected_at, source, forecast_id, episode_key,
                                    details, provenance)
                VALUES (%s, 'forecast', 'MEDIUM', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'MODEL')
                ON CONFLICT (alert_id) DO UPDATE SET last_as_of_date = GREATEST(alerts.last_as_of_date, EXCLUDED.last_as_of_date)
                """,
                (
                    aid, f"CUSUM: раннее падение уровня — {node['name']}",
                    sh.get("summary_ru") or "Сигнал CUSUM раннего падения по ряду наблюдений",
                    region["region_id"], node["river"], nid, float(node["lat"]), float(node["lon"]),
                    trig, iso, now_utc(), "sensor_health.cusum (ML v3)", forecast_id, f"{region['region_id']}|{nid}|cusum",
                    jsonb(
                        {
                            "cusum_drop_stat": finite_or_none(sh.get("cusum_drop_stat")),
                            "data_health_score": finite_or_none(sh.get("data_health_score")),
                        }
                    ),
                ),
            )
            conn.execute(
                "INSERT INTO alert_observations (alert_id, as_of_date, severity, probability) VALUES (%s,%s,'MEDIUM',NULL) "
                "ON CONFLICT DO NOTHING",
                (aid, iso),
            )
            out.append(aid)
    return out


def add_logistics_alerts(conn: psycopg.Connection, region: dict[str, Any], plan: dict[str, Any], plan_id: str,
                         as_of_date: str, job_id: str | None) -> list[str]:
    out: list[str] = []
    nodes = {n["id"]: n for n in region["nodes"]}
    status = plan.get("solver_status")
    unmet_cat1: dict[str, float] = {}
    for a in plan.get("actions", []):
        if a["measure_type"] == "UNMET_DEMAND" and int(a["cargo_category"]) == 1 and a["tons"] > 0.5:
            unmet_cat1[a["node_id"]] = unmet_cat1.get(a["node_id"], 0.0) + float(a["tons"])
    targets = dict(unmet_cat1)
    if status == "INFEASIBLE_REFUSAL" and not targets:
        targets = {nid: 0.0 for nid in nodes}
    for nid, tons in targets.items():
        node = nodes.get(nid)
        if node is None:
            continue
        aid = f"al-lg-{plan_id}-{nid}"
        sev = "CRITICAL" if tons > 0 else "HIGH"
        desc = (f"План {plan_id}: недовоз кат. 1 {tons:.1f} т по узлу {node['name']}" if tons > 0
                else f"План {plan_id}: солвер вернул отказ ({status})")
        conn.execute(
            """
            INSERT INTO alerts (alert_id, type, severity, title, description, region_id, river, node_id, lat, lon,
                                first_as_of_date, last_as_of_date, detected_at, source, run_id, episode_key, details, provenance)
            VALUES (%s, 'logistics', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'solver.optimize', %s, %s, %s, 'MODEL')
            ON CONFLICT (alert_id) DO NOTHING
            """,
            (aid, sev, f"Недовоз кат. 1: {node['name']}" if tons > 0 else f"Отказ солвера: {node['name']}", desc,
             region["region_id"], node["river"], nid, float(node["lat"]), float(node["lon"]), as_of_date, as_of_date,
             now_utc(), job_id or plan_id, f"{region['region_id']}|{nid}|logistics",
             jsonb({"plan_id": plan_id, "unmet_cat1_tons": round(tons, 3), "solver_status": status})),
        )
        conn.execute(
            "INSERT INTO alert_observations (alert_id, as_of_date, severity, probability) VALUES (%s,%s,%s,NULL) ON CONFLICT DO NOTHING",
            (aid, as_of_date, sev),
        )
        out.append(aid)
    return out


def add_technical_alert(conn: psycopg.Connection, *, job_id: str, kind: str, region_id: str | None,
                        error_code: str, message: str) -> str:
    aid = f"al-tech-{job_id}"
    conn.execute(
        """
        INSERT INTO alerts (alert_id, type, severity, title, description, region_id, detected_at, source, run_id,
                            episode_key, details, provenance)
        VALUES (%s, 'technical', 'MEDIUM', %s, %s, %s, %s, 'jobs', %s, %s, %s, 'MODEL')
        ON CONFLICT (alert_id) DO NOTHING
        """,
        (aid, f"Ошибка вычисления: {kind}", message[:500], region_id, now_utc(), job_id, f"job|{job_id}",
         jsonb({"error_code": error_code})),
    )
    return aid


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def _history(conn: psycopg.Connection, alert_id: str, as_of: date | None) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM alert_history WHERE alert_id=%s ORDER BY version", (alert_id,)
    ).fetchall()
    out = []
    for r in rows:
        eff = r["effective_as_of_date"]
        if as_of is not None and eff is not None and eff > as_of:
            continue
        out.append({
            "from_status": r["from_status"], "to_status": r["to_status"], "version": r["version"], "actor": r["actor"],
            "reason": r["reason"], "effective_as_of_date": iso_date(eff), "decision_ref": r["decision_ref"],
            "occurred_at": iso_utc(r["occurred_at"]),
        })
    return out


def _to_dto(conn: psycopg.Connection, r: dict[str, Any], as_of: date | None) -> dict[str, Any]:
    history = _history(conn, r["alert_id"], as_of)
    status = history[-1]["to_status"] if history else "detected"
    severity = r["severity"]
    active = None
    if as_of is not None:
        obs = conn.execute(
            "SELECT severity FROM alert_observations WHERE alert_id=%s AND as_of_date <= %s ORDER BY as_of_date DESC LIMIT 1",
            (r["alert_id"], as_of),
        ).fetchone()
        if obs:
            severity = obs["severity"]
        first, last = r["first_as_of_date"], r["last_as_of_date"]
        if first is None:
            active = status != "resolved"
        else:
            active = first <= as_of <= (last or first) and status != "resolved"
    recs = conn.execute(
        "SELECT recommendation_id FROM recommendations WHERE alert_ids @> %s ORDER BY recommendation_id",
        (jsonb([r["alert_id"]]),),
    ).fetchall()
    return {
        "alert_id": r["alert_id"],
        "type": r["type"],
        "severity": severity,
        "title": r["title"],
        "description": r["description"],
        "region_id": r["region_id"],
        "river": r["river"],
        "node_id": r["node_id"],
        "segment_id": r["segment_id"],
        "lat": r["lat"],
        "lon": r["lon"],
        "geo": r["lat"] is not None and r["type"] != "technical",
        "detected_at": iso_utc(r["detected_at"]),
        "as_of_date": as_of.isoformat() if as_of else iso_date(r["first_as_of_date"]),
        "first_as_of_date": iso_date(r["first_as_of_date"]),
        "last_as_of_date": iso_date(r["last_as_of_date"]),
        "active_on_date": active,
        "status": status,
        "version": (history[-1]["version"] if history else 1) if as_of is not None else r["version"],
        "status_history": history,
        "source": r["source"],
        "forecast_id": r["forecast_id"],
        "run_id": r["run_id"],
        "recommendation_ids": [x["recommendation_id"] for x in recs],
        "details": r["details"],
        "provenance": r["provenance"],
    }


MAX_ALERT_SCAN = 5000


def list_alerts(
    *,
    as_of_date: str | None,
    region_id: str | None,
    region: dict[str, Any] | None,
    river: str | None,
    severity: str | None,
    status: str | None,
    alert_type: str | None,
    active_only: bool,
    cursor: str | None,
    limit: int | None,
) -> dict[str, Any]:
    """Стабильная сортировка (first_as_of_date, alert_id); курсор = последний ключ страницы.

    Статус/severity/активность вычисляются на as_of_date (история с effective_as_of_date ≤ даты),
    поэтому эти фильтры применяются после вычисления; БД-фильтры — регион/река/тип/дата начала.
    """
    lim = clamp_limit(limit)
    as_of = parse_2026_date(as_of_date, "as_of_date")
    if river is not None and region is not None:
        validate_scope(region, river=river)
    cur = decode_cursor_fields(cursor, ("o", "id"))
    if cur is not None and cur["o"] != "0000":
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", cur["o"]):
            raise OpsError(422, "invalid_cursor", "Некорректная дата в cursor ('o')")
        try:
            cur["o"] = date.fromisoformat(cur["o"]).isoformat()
        except ValueError as exc:
            raise OpsError(422, "invalid_cursor", "Некорректная дата в cursor ('o')") from exc
    where = ["TRUE"]
    params: list[Any] = []
    if region_id:
        where.append("region_id = %s")
        params.append(region_id)
    if river:
        where.append("river = %s")
        params.append(river)
    if alert_type:
        where.append("type = %s")
        params.append(alert_type)
    if as_of is not None:
        where.append("(first_as_of_date IS NULL OR first_as_of_date <= %s)")
        params.append(as_of)
    if cur:
        where.append("(COALESCE(first_as_of_date::text, '0000'), alert_id) > (%s, %s)")
        params.extend([cur["o"], cur["id"]])
    sql = (f"SELECT *, COALESCE(first_as_of_date::text, '0000') AS sort_key FROM alerts WHERE {' AND '.join(where)} "
           "ORDER BY sort_key, alert_id LIMIT %s")
    items: list[dict[str, Any]] = []
    next_cursor = None
    with transaction() as conn:
        rows = conn.execute(sql, (*params, MAX_ALERT_SCAN)).fetchall()
        for r in rows:
            dto = _to_dto(conn, r, as_of)
            if severity and dto["severity"] != severity:
                continue
            if status and dto["status"] != status:
                continue
            if active_only and as_of is not None and not dto["active_on_date"]:
                continue
            if len(items) == lim:
                last = items[-1]
                next_cursor = encode_cursor({"o": last["first_as_of_date"] or "0000", "id": last["alert_id"]})
                break
            items.append(dto)
    return {"items": items, "next_cursor": next_cursor, "limit": lim, "as_of_date": as_of.isoformat() if as_of else None}


def get_alert(alert_id: str, as_of_date: str | None = None) -> dict[str, Any]:
    as_of = parse_2026_date(as_of_date, "as_of_date")
    with transaction() as conn:
        r = conn.execute("SELECT * FROM alerts WHERE alert_id=%s", (alert_id,)).fetchone()
        if r is None:
            raise OpsError(404, "alert_not_found", f"Алерт '{alert_id[:80]}' не найден")
        return _to_dto(conn, r, as_of)


def active_alert_ids(conn: psycopg.Connection, region_id: str, as_of: date, node_id: str | None = None) -> list[str]:
    sql = ("SELECT alert_id FROM alerts WHERE region_id=%s AND first_as_of_date <= %s AND last_as_of_date >= %s "
           "AND type <> 'technical'")
    params: list[Any] = [region_id, as_of, as_of]
    if node_id:
        sql += " AND node_id=%s"
        params.append(node_id)
    return [r["alert_id"] for r in conn.execute(sql + " ORDER BY alert_id", params).fetchall()]


# ---------------------------------------------------------------------------
# Patch (lifecycle)
# ---------------------------------------------------------------------------

def patch_alert(alert_id: str, body: Any) -> dict[str, Any]:
    eff = parse_2026_date(body.effective_as_of_date, "effective_as_of_date")
    with transaction() as conn:
        r = conn.execute("SELECT * FROM alerts WHERE alert_id=%s FOR UPDATE", (alert_id,)).fetchone()
        if r is None:
            raise OpsError(404, "alert_not_found", f"Алерт '{alert_id[:80]}' не найден")
        current = r["status"]
        if body.status == current and current != "detected":
            # Идемпотентный повтор того же перехода (в т.ч. с устаревшей expected_version): событие не пишется.
            return _to_dto(conn, r, None)
        if body.expected_version != r["version"]:
            raise OpsError(409, "version_conflict",
                           f"Версия алерта изменилась: ожидалась {body.expected_version}, текущая {r['version']}")
        idx_from = STATUS_FLOW.index(current)
        if body.status not in STATUS_FLOW or STATUS_FLOW.index(body.status) != idx_from + 1:
            raise OpsError(422, "invalid_transition", f"Переход {current} → {body.status} недопустим (порядок: {' → '.join(STATUS_FLOW)})")
        reason = (body.reason or "").strip() or None
        if body.status == "decision_made":
            if body.decision_ref:
                ok = conn.execute(
                    "SELECT 1 FROM decisions WHERE decision_id=%s OR commit_id=%s OR recommendation_id=%s "
                    "UNION SELECT 1 FROM hitl_commits WHERE commit_id=%s LIMIT 1",
                    (body.decision_ref, body.decision_ref, body.decision_ref, body.decision_ref),
                ).fetchone()
                if not ok:
                    raise OpsError(422, "decision_ref_not_found", f"Решение '{body.decision_ref[:80]}' не найдено")
            elif not reason:
                raise OpsError(422, "decision_basis_required", "decision_made требует decision_ref или документированного основания (reason)")
        if body.status == "resolved":
            if not reason:
                raise OpsError(422, "resolution_basis_required", "resolved требует reason (основание устранения)")
            if body.evidence_ref:
                ok = conn.execute(
                    "SELECT 1 FROM forecasts WHERE forecast_id=%s UNION SELECT 1 FROM plans WHERE plan_id=%s "
                    "UNION SELECT 1 FROM jobs WHERE job_id=%s LIMIT 1",
                    (body.evidence_ref, body.evidence_ref, body.evidence_ref),
                ).fetchone()
                if not ok:
                    raise OpsError(422, "evidence_ref_not_found", f"Подтверждение '{body.evidence_ref[:80]}' не найдено")
            elif not body.confirm_resolution:
                raise OpsError(422, "resolution_basis_required",
                               "resolved требует evidence_ref (новый прогноз/план/job) или confirm_resolution=true")
        new_version = r["version"] + 1
        effective = eff or r["first_as_of_date"]
        actor = (body.actor or "").strip() or "demo-operator"
        conn.execute(
            "INSERT INTO alert_history (alert_id, from_status, to_status, version, actor, reason, effective_as_of_date, "
            "decision_ref, occurred_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (alert_id, current, body.status, new_version, actor, reason, effective,
             body.decision_ref or body.evidence_ref, now_utc()),
        )
        conn.execute("UPDATE alerts SET status=%s, version=%s WHERE alert_id=%s", (body.status, new_version, alert_id))
        add_audit(
            conn,
            event_type="alert_status_changed",
            actor=f"{actor} (демо, не аутентифицирован)",
            as_of_date=effective,
            region_id=r["region_id"],
            related={"alert_id": alert_id, "decision_ref": body.decision_ref, "evidence_ref": body.evidence_ref},
            summary_ru=f"Алерт {alert_id}: {current} → {body.status}",
            details={"reason": reason, "version": new_version},
            dedup_key=f"alert:{alert_id}:v{new_version}",
        )
        r2 = conn.execute("SELECT * FROM alerts WHERE alert_id=%s", (alert_id,)).fetchone()
        return _to_dto(conn, r2, None)
