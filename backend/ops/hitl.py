"""LATCH HITL (quote → approve SHA-256 → idempotent commit) на PostgreSQL.

Заменяет in-memory словари main.py: котировки, ключи идемпотентности и журнал спорных рейсов
переживают перезапуск. Тексты ошибок 404/409/422 сохранены дословно (обратная совместимость), к ним
добавлен ``error_code``. Shadow Mode: ``fgis_write_back=false`` всегда.
"""
from __future__ import annotations

import copy
import hmac
import uuid
from typing import Any

from backend.ops.common import OpsError, iso_utc, now_utc, require_non_empty_key, short_hash
from backend.ops.db import jsonb, transaction
from backend.ops.store import DEMO_ACTOR, add_audit, get_commit_by_key, insert_commit, save_quote


def create_quote(
    region_id: str,
    quote_raw: dict[str, Any],
    *,
    plan_id: str | None = None,
    recommendation_id: str | None = None,
    as_of_date: str | None = None,
    recommendation_version: int | None = None,
) -> dict[str, Any]:
    record = {k: (v.model_dump(mode="json") if hasattr(v, "model_dump") else v) for k, v in quote_raw.items()}
    record["quote_id"] = f"q-{uuid.uuid4().hex[:12]}"
    record["created_at_utc"] = iso_utc(now_utc())
    record["region_id"] = region_id
    if as_of_date is not None:
        record["as_of_date"] = as_of_date
    if plan_id is not None:
        record["plan_id"] = plan_id
    if recommendation_id is not None:
        record["recommendation_id"] = recommendation_id
        record["recommendation_version"] = recommendation_version
    save_quote(record, plan_id=plan_id, recommendation_id=recommendation_id)
    return record


def _advisory_key(region_id: str, idem_key: str) -> int:
    import hashlib

    return int.from_bytes(hashlib.sha256(f"{region_id}|{idem_key}".encode()).digest()[:8], "big", signed=True)


def commit_quote(
    region_id: str,
    *,
    quote_id: str,
    expected_plan_sha256: str,
    idempotency_key: str,
    approved_by: str | None,
    reason_code: str | None,
    reason_text: str | None,
    confirm_red_override: bool,
    decision_idempotency_key: str | None = None,
    decision_payload_hash: str | None = None,
) -> dict[str, Any]:
    """Фаза 2–3 LATCH. Возвращает dict HitlCommitResponse (``idempotent_replay`` при повторе ключа).

    Если котировка относится к рекомендации, в той же транзакции фиксируются решение ``accept``,
    статус рекомендаций совместного плана и аудит (единообразно и после рестарта)."""
    with transaction() as c:
        return _commit(c, region_id, quote_id, expected_plan_sha256, idempotency_key, approved_by,
                       reason_code, reason_text, confirm_red_override, decision_idempotency_key, decision_payload_hash)


def _accept_recommendation(conn: Any, quote: dict[str, Any], commit_id: str, actor: str, reason: str | None,
                           decision_key: str, payload_hash: str) -> tuple[str, list[str]]:
    rec_id = quote["recommendation_id"]
    r = conn.execute("SELECT * FROM recommendations WHERE recommendation_id=%s FOR UPDATE", (rec_id,)).fetchone()
    if r is None:
        raise OpsError(404, "recommendation_not_found", f"Рекомендация '{rec_id[:64]}' не найдена")
    if quote.get("recommendation_version") is not None and int(quote["recommendation_version"]) != int(r["version"]):
        raise OpsError(409, "stale_quote", "Котировка устарела: рекомендация изменилась после котировки — запросите новую")
    if r["status"] != "proposed":
        raise OpsError(409, "invalid_state", f"Рекомендация уже в статусе {r['status']}")
    rejected = conn.execute(
        "SELECT recommendation_id FROM recommendations WHERE plan_id=%s AND status='rejected' LIMIT 1", (r["plan_id"],)
    ).fetchone()
    if rejected:
        raise OpsError(409, "joint_plan_conflict",
                       f"Связанная рекомендация {rejected['recommendation_id']} совместного плана {r['plan_id']} отклонена")
    decision_id = "dc-" + short_hash(rec_id, decision_key, length=20)
    conn.execute(
        "INSERT INTO decisions (decision_id, recommendation_id, decision, actor, reason, idempotency_key, payload_hash, "
        "commit_id, as_of_date, region_id, created_at) VALUES (%s,%s,'accept',%s,%s,%s,%s,%s,%s,%s,%s)",
        (decision_id, rec_id, actor, reason, decision_key, payload_hash, commit_id, r["as_of_date"], r["region_id"], now_utc()),
    )
    # Принят совместный план целиком: все предложенные рекомендации плана — accepted (алерты НЕ resolved).
    conn.execute("UPDATE recommendations SET status='accepted', version=version+1 WHERE plan_id=%s AND status='proposed'",
                 (r["plan_id"],))
    add_audit(
        conn,
        event_type="recommendation_accepted",
        actor=f"{actor} (демо, не аутентифицирован)",
        as_of_date=r["as_of_date"],
        region_id=r["region_id"],
        related={"recommendation_id": rec_id, "plan_id": r["plan_id"], "decision_id": decision_id, "commit_id": commit_id},
        summary_ru=f"Рекомендация {rec_id}: принят совместный план {r['plan_id']} через LATCH ({commit_id})",
        details={"reason": reason},
        dedup_key=f"decision:{decision_id}",
    )
    return decision_id, list(r["alert_ids"] or [])


def _commit(conn: Any, region_id: str, quote_id: str, expected_plan_sha256: str, idempotency_key: str,
            approved_by: str | None, reason_code: str | None, reason_text: str | None,
            confirm_red_override: bool, decision_key: str | None = None,
            decision_payload_hash: str | None = None) -> dict[str, Any]:
    idem_key = require_non_empty_key(idempotency_key)
    expected_hash = expected_plan_sha256.strip().lower()
    # Сериализация конкурентных коммитов с одним ключом (без гонки «оба не нашли — оба вставили»).
    conn.execute("SELECT pg_advisory_xact_lock(%s)", (_advisory_key(region_id, idem_key),))
    existing = get_commit_by_key(conn, region_id, idem_key)
    if existing is not None:
        stored_entry = existing["entry"]
        if decision_key and decision_payload_hash:
            prev_dec = conn.execute(
                "SELECT payload_hash FROM decisions WHERE idempotency_key=%s",
                (decision_key,),
            ).fetchone()
            if (
                prev_dec is not None
                and prev_dec["payload_hash"] == decision_payload_hash
                and hmac.compare_digest(expected_hash, str(stored_entry["plan_sha256"]).lower())
            ):
                replay = copy.deepcopy(existing["response"])
                replay["idempotent_replay"] = True
                return replay
            raise OpsError(
                409,
                "idempotency_conflict",
                "Ключ идемпотентности уже привязан к другой котировке или SHA-256 плана",
            )
        if stored_entry["quote_id"] != quote_id or not hmac.compare_digest(
            expected_hash, str(stored_entry["plan_sha256"]).lower()
        ):
            raise OpsError(
                409,
                "idempotency_conflict",
                "Ключ идемпотентности уже привязан к другой котировке или SHA-256 плана",
            )
        replay = copy.deepcopy(existing["response"])
        replay["idempotent_replay"] = True
        return replay

    row = conn.execute("SELECT * FROM hitl_quotes WHERE quote_id = %s FOR SHARE", (quote_id,)).fetchone()
    quote = row["record"] if row else None
    if quote is None or quote.get("region_id") != region_id:
        raise OpsError(
            404,
            "quote_not_found",
            f"Котировка LATCH '{quote_id[:64]}' для региона '{region_id[:64]}' не найдена",
        )
    actual_hash = str(quote["plan_sha256"]).lower()
    if not hmac.compare_digest(expected_hash, actual_hash):
        raise OpsError(
            409,
            "plan_sha256_mismatch",
            "Конфликт целостности LATCH: expected_plan_sha256 не совпадает с SHA-256 "
            "зафиксированной котировки плана.",
        )
    if quote.get("risk_tier") == "red" or quote.get("requires_reason_confirmation"):
        if not confirm_red_override or not (reason_code or "").strip():
            raise OpsError(
                422,
                "red_gate_confirmation_required",
                "Красный шлюз Anti-Approval-Fatigue: для рискового вмешательства обязательны "
                "confirm_red_override=true и непустой reason_code.",
            )

    commit_id = f"c-{uuid.uuid4().hex[:12]}"
    entry: dict[str, Any] = {
        "commit_id": commit_id,
        "quote_id": quote_id,
        "region_id": region_id,
        "scenario": quote["scenario"],
        "idempotency_key": idem_key,
        "committed_at_utc": iso_utc(now_utc()),
        "approved_by": (approved_by or "Диспетчер штаба").strip() or "Диспетчер штаба",
        "reason_code": (reason_code or "").strip() or None,
        "reason_text": (reason_text or "").strip() or None,
        "excluded_actions": list(quote.get("excluded_actions", [])),
        "node_caps": copy.deepcopy(quote.get("node_caps", {})),
        "plan_sha256": quote["plan_sha256"],
        "baseline_sha256": quote["baseline_sha256"],
        "risk_tier": quote["risk_tier"],
        "critical_budget_impact": bool(quote.get("critical_budget_impact", False)),
        "slo_411fz_status": quote["slo_411fz_status"],
        "delta_cost_mln_rub": quote["delta_cost_mln_rub"],
        "delta_cost_pct": quote["delta_cost_pct"],
        "delta_aviation_flights": quote["delta_aviation_flights"],
        "delta_cat1_timely_pre_freeze_pct": quote["delta_cat1_timely_pre_freeze_pct"],
        "delta_unmet_tons": quote["delta_unmet_tons"],
        "price_of_override_ru": quote["price_of_override_ru"],
        "quoted_summary": copy.deepcopy(quote["quoted_summary"]),
        "fgis_write_back": False,
        "provenance": "MODEL",
    }
    response: dict[str, Any] = {
        "committed": True,
        "idempotent_replay": False,
        "commit_id": commit_id,
        "quote_id": quote_id,
        "region_id": region_id,
        "plan_sha256": quote["plan_sha256"],
        "risk_tier": quote["risk_tier"],
        "slo_411fz_status": quote["slo_411fz_status"],
        "entry": entry,
        "committed_plan": copy.deepcopy(quote["quoted_plan"]),
        "fgis_write_back": False,
        "provenance": "MODEL",
    }
    if quote.get("plan_id"):
        response["plan_id"] = quote["plan_id"]
    insert_commit(conn, entry=entry, response=response)
    if quote.get("recommendation_id"):
        dkey = decision_key or f"hitl:{region_id}:{idem_key}"
        decision_id, alert_ids = _accept_recommendation(
            conn, quote, commit_id, entry["approved_by"], entry["reason_text"] or entry["reason_code"], dkey,
            decision_payload_hash or short_hash("hitl", quote_id, idem_key),
        )
        response["decision_id"] = decision_id
        response["recommendation_id"] = quote["recommendation_id"]
        response["alert_ids"] = alert_ids
        conn.execute("UPDATE hitl_commits SET response=%s WHERE commit_id=%s", (jsonb(response), commit_id))
    add_audit(
        conn,
        event_type="hitl_commit",
        actor=entry["approved_by"] if approved_by else DEMO_ACTOR,
        region_id=region_id,
        as_of_date=quote.get("as_of_date"),
        related={
            "commit_id": commit_id,
            "quote_id": quote_id,
            "plan_id": quote.get("plan_id"),
            "recommendation_id": quote.get("recommendation_id"),
        },
        summary_ru=f"Коммит LATCH {commit_id} (журнал Shadow Mode, ФГИС не изменяется): {quote['price_of_override_ru']}",
        details={"plan_sha256": quote["plan_sha256"], "risk_tier": quote["risk_tier"], "reason_code": entry["reason_code"]},
        dedup_key=f"hitl_commit:{commit_id}",
    )
    return response


__all__ = ["commit_quote", "create_quote"]
