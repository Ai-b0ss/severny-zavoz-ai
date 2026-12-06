"""Репозитории PostgreSQL: планы, прогнозы, аудит, HITL, рекомендации, решения.

Все записи — транзакционные и идемпотентные (детерминированные ID + ON CONFLICT DO NOTHING / dedup_key).
"""
from __future__ import annotations

import copy
import uuid
from datetime import date
from typing import Any

try:
    import psycopg
except ImportError:  # pragma: no cover
    psycopg = None  # type: ignore[assignment]

from backend.ops.common import (
    OpsError,
    canonical_json,
    iso_date,
    iso_utc,
    now_utc,
    short_hash,
)
from backend.ops.db import jsonb, transaction

DEMO_ACTOR = "demo-operator (не аутентифицирован)"


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def add_audit(
    conn: psycopg.Connection,
    *,
    event_type: str,
    summary_ru: str,
    actor: str = "system",
    as_of_date: date | str | None = None,
    region_id: str | None = None,
    related: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
    dedup_key: str | None = None,
) -> str | None:
    event_id = f"ev-{uuid.uuid4().hex[:16]}"
    row = conn.execute(
        """
        INSERT INTO audit_events (event_id, event_type, actor, occurred_at, as_of_date, region_id, related,
                                  summary_ru, details, dedup_key)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (dedup_key) DO NOTHING
        RETURNING event_id
        """,
        (
            event_id,
            event_type,
            actor,
            now_utc(),
            as_of_date,
            region_id,
            jsonb(related or {}),
            summary_ru,
            jsonb(details or {}),
            dedup_key,
        ),
    ).fetchone()
    return row["event_id"] if row else None


def audit_row_to_dto(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "event_id": r["event_id"],
        "event_type": r["event_type"],
        "actor": r["actor"],
        "occurred_at": iso_utc(r["occurred_at"]),
        "as_of_date": iso_date(r["as_of_date"]),
        "region_id": r["region_id"],
        "related": r["related"],
        "summary_ru": r["summary_ru"],
        "details": r["details"],
    }


# ---------------------------------------------------------------------------
# Forecasts (immutable)
# ---------------------------------------------------------------------------

def forecast_id_for(region_id: str, issue_date: str, water_drop_cm: int, model_version: str | None, data_ver: str) -> str:
    return "fc-" + short_hash(region_id, issue_date, int(water_drop_cm), model_version, data_ver)


def save_forecast(
    conn: psycopg.Connection,
    *,
    region_id: str,
    issue_date: str,
    water_drop_cm: int,
    model_version: str | None,
    data_ver: str,
    payload: dict[str, Any],
    job_id: str | None,
) -> tuple[str, bool]:
    fid = forecast_id_for(region_id, issue_date, water_drop_cm, model_version, data_ver)
    row = conn.execute(
        """
        INSERT INTO forecasts (forecast_id, region_id, issue_date, water_drop_cm, model_version, data_version,
                               computed_at, job_id, payload)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (forecast_id) DO NOTHING
        RETURNING forecast_id
        """,
        (fid, region_id, issue_date, int(water_drop_cm), model_version, data_ver, now_utc(), job_id, jsonb(payload)),
    ).fetchone()
    return fid, row is not None


def get_forecast(forecast_id: str) -> dict[str, Any] | None:
    with transaction() as conn:
        return conn.execute("SELECT * FROM forecasts WHERE forecast_id = %s", (forecast_id,)).fetchone()


# ---------------------------------------------------------------------------
# Plans (immutable)
# ---------------------------------------------------------------------------

def plan_id_for(region_id: str, request: dict[str, Any], model_version: str | None, data_ver: str,
                forecast_issue_date: str | None, kind: str) -> str:
    return "pl-" + short_hash(region_id, request, model_version, data_ver, forecast_issue_date, kind, length=20)


def action_id_for(plan_id: str, index: int) -> str:
    return f"{plan_id}:a{index:03d}"


def save_plan(
    conn: psycopg.Connection,
    *,
    plan: dict[str, Any],
    region_id: str,
    as_of_date: str,
    request: dict[str, Any],
    model_version: str | None,
    data_ver: str,
    forecast_issue_date: str | None,
    source: str,
    kind: str,
    job_id: str | None = None,
) -> tuple[str, bool]:
    """Сохраняет неизменяемый план. Повтор того же расчёта (запрос+версии) возвращает прежний plan_id."""
    pid = plan_id_for(region_id, request, model_version, data_ver, forecast_issue_date, kind)
    stored = copy.deepcopy(plan)
    stored["plan_id"] = pid
    for i, action in enumerate(stored.get("actions") or []):
        action["action_id"] = action_id_for(pid, i)
    row = conn.execute(
        """
        INSERT INTO plans (plan_id, region_id, as_of_date, horizon_days, objective, request, request_hash,
                           model_version, data_version, forecast_issue_date, plan_sha256, source, job_id,
                           summary, plan, created_at, provenance)
        VALUES (%s, %s, %s, 14, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'MODEL')
        ON CONFLICT (plan_id) DO NOTHING
        RETURNING plan_id
        """,
        (
            pid,
            region_id,
            as_of_date,
            request.get("objective"),
            jsonb(request),
            short_hash(request),
            model_version,
            data_ver,
            forecast_issue_date,
            stored.get("plan_sha256") or "",
            source,
            job_id,
            jsonb(stored.get("summary") or {}),
            jsonb(stored),
            now_utc(),
        ),
    ).fetchone()
    return pid, row is not None


def get_plan_row(plan_id: str, conn: psycopg.Connection | None = None) -> dict[str, Any] | None:
    if conn is not None:
        return conn.execute("SELECT * FROM plans WHERE plan_id = %s", (plan_id,)).fetchone()
    with transaction() as c:
        return c.execute("SELECT * FROM plans WHERE plan_id = %s", (plan_id,)).fetchone()


def require_plan_row(plan_id: str, conn: psycopg.Connection | None = None) -> dict[str, Any]:
    row = get_plan_row(plan_id, conn)
    if row is None:
        raise OpsError(404, "plan_not_found", f"План '{plan_id[:64]}' не найден")
    return row


def plan_row_to_dto(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "plan_id": r["plan_id"],
        "region_id": r["region_id"],
        "as_of_date": iso_date(r["as_of_date"]),
        "horizon_days": r["horizon_days"],
        "objective": r["objective"],
        "source": r["source"],
        "job_id": r["job_id"],
        "request": r["request"],
        "model_version": r["model_version"],
        "data_version": r["data_version"],
        "forecast_issue_date": iso_date(r["forecast_issue_date"]),
        "plan_sha256": r["plan_sha256"],
        "created_at": iso_utc(r["created_at"]),
        "summary": r["summary"],
        "plan": r["plan"],
        "provenance": r["provenance"],
        "links": {
            "self": f"/api/ops/plans/{r['plan_id']}",
            "comparison": f"/api/ops/plans/{r['plan_id']}/comparison",
        },
    }


# ---------------------------------------------------------------------------
# HITL (LATCH) persistence
# ---------------------------------------------------------------------------

def save_quote(record: dict[str, Any], *, plan_id: str | None, recommendation_id: str | None) -> None:
    with transaction() as conn:
        conn.execute(
            "INSERT INTO hitl_quotes (quote_id, region_id, plan_id, recommendation_id, created_at, record) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (record["quote_id"], record["region_id"], plan_id, recommendation_id, now_utc(), jsonb(record)),
        )
        add_audit(
            conn,
            event_type="hitl_quote_created",
            actor=DEMO_ACTOR,
            region_id=record["region_id"],
            as_of_date=record.get("as_of_date"),
            related={"quote_id": record["quote_id"], "plan_id": plan_id, "recommendation_id": recommendation_id},
            summary_ru=f"Котировка LATCH {record['quote_id']}: {record.get('price_of_override_ru', '')}",
            details={"plan_sha256": record.get("plan_sha256"), "risk_tier": record.get("risk_tier")},
            dedup_key=f"hitl_quote:{record['quote_id']}",
        )


def get_quote(conn: psycopg.Connection, quote_id: str) -> dict[str, Any] | None:
    return conn.execute("SELECT * FROM hitl_quotes WHERE quote_id = %s FOR SHARE", (quote_id,)).fetchone()


def get_commit_by_key(conn: psycopg.Connection, region_id: str, idem_key: str) -> dict[str, Any] | None:
    return conn.execute(
        "SELECT * FROM hitl_commits WHERE region_id = %s AND idempotency_key = %s", (region_id, idem_key)
    ).fetchone()


def insert_commit(conn: psycopg.Connection, *, entry: dict[str, Any], response: dict[str, Any]) -> bool:
    row = conn.execute(
        """
        INSERT INTO hitl_commits (commit_id, region_id, idempotency_key, quote_id, plan_sha256, committed_at, entry, response)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (region_id, idempotency_key) DO NOTHING
        RETURNING commit_id
        """,
        (
            entry["commit_id"],
            entry["region_id"],
            entry["idempotency_key"],
            entry["quote_id"],
            entry["plan_sha256"],
            now_utc(),
            jsonb(entry),
            jsonb(response),
        ),
    ).fetchone()
    return row is not None


def journal_entries(region_id: str, limit: int = 200) -> list[dict[str, Any]]:
    with transaction() as conn:
        rows = conn.execute(
            "SELECT entry FROM (SELECT entry, committed_at, commit_id FROM hitl_commits WHERE region_id = %s "
            "ORDER BY committed_at DESC, commit_id DESC LIMIT %s) t ORDER BY committed_at ASC, commit_id ASC",
            (region_id, limit),
        ).fetchall()
    return [r["entry"] for r in rows]


def payload_hash(payload: dict[str, Any]) -> str:
    return short_hash(payload, length=32)


def stable_uuid(*parts: Any) -> str:
    return uuid.uuid5(uuid.NAMESPACE_URL, canonical_json(list(parts))).hex[:16]
