"""PostgreSQL-хранилище Оперативного штаба (Sprint 4B).

- Подключение: ``OPS_DATABASE_URL`` (libpq URI), например ``postgresql://ops@127.0.0.1:5432/severny_ops``.
  Сервер локальный (docker-compose ``postgres`` или локальный кластер); внешних сетевых вызовов нет.
- Схема создаётся/мигрирует при старте (версионные миграции под advisory lock, в транзакции).
- Пул соединений psycopg_pool; каждая доменная операция — одна транзакция.
- Без настроенной БД доменные ручки отвечают 503 ``storage_unavailable`` (никаких записей «в памяти»).
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from typing import Any, Iterator

try:
    import psycopg
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb
    from psycopg_pool import ConnectionPool
except ImportError:  # pragma: no cover
    psycopg = None  # type: ignore[assignment]
    dict_row = None  # type: ignore[assignment]
    Jsonb = None  # type: ignore[assignment]
    ConnectionPool = None  # type: ignore[assignment]

MIGRATION_LOCK_KEY = 7_402_026  # pg_advisory_xact_lock key для миграций

MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS forecasts (
            forecast_id TEXT PRIMARY KEY,
            region_id TEXT NOT NULL,
            issue_date DATE NOT NULL,
            water_drop_cm INTEGER NOT NULL,
            model_version TEXT,
            data_version TEXT NOT NULL,
            computed_at TIMESTAMPTZ NOT NULL,
            job_id TEXT,
            payload JSONB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_forecasts_region_date ON forecasts (region_id, issue_date);

        CREATE TABLE IF NOT EXISTS plans (
            plan_id TEXT PRIMARY KEY,
            region_id TEXT NOT NULL,
            as_of_date DATE NOT NULL,
            horizon_days INTEGER NOT NULL,
            objective TEXT,
            request JSONB NOT NULL,
            request_hash TEXT NOT NULL,
            model_version TEXT,
            data_version TEXT NOT NULL,
            forecast_issue_date DATE,
            plan_sha256 TEXT NOT NULL,
            source TEXT NOT NULL,
            job_id TEXT,
            summary JSONB NOT NULL,
            plan JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            provenance TEXT NOT NULL DEFAULT 'MODEL'
        );
        CREATE INDEX IF NOT EXISTS ix_plans_region_date ON plans (region_id, as_of_date, created_at);

        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed')),
            region_id TEXT,
            as_of_date DATE,
            parameters JSONB NOT NULL,
            idempotency_key TEXT UNIQUE,
            request_hash TEXT NOT NULL,
            requested_at TIMESTAMPTZ NOT NULL,
            started_at TIMESTAMPTZ,
            finished_at TIMESTAMPTZ,
            elapsed_ms DOUBLE PRECISION,
            stage TEXT,
            progress_pct DOUBLE PRECISION,
            error_code TEXT,
            error_message TEXT,
            result_ref JSONB,
            result JSONB,
            model_version TEXT,
            data_version TEXT,
            cache_hit BOOLEAN NOT NULL DEFAULT FALSE
        );
        CREATE INDEX IF NOT EXISTS ix_jobs_requested ON jobs (requested_at DESC, job_id DESC);
        CREATE INDEX IF NOT EXISTS ix_jobs_kind_status ON jobs (kind, status);

        CREATE TABLE IF NOT EXISTS model_versions (
            version TEXT PRIMARY KEY,
            status TEXT NOT NULL CHECK (status IN ('active','candidate','failed','archived')),
            trained_at TIMESTAMPTZ,
            registered_at TIMESTAMPTZ NOT NULL,
            model_bundle_sha256 TEXT,
            data_sha256 TEXT,
            metrics JSONB NOT NULL,
            limitations JSONB NOT NULL,
            validation JSONB,
            job_id TEXT,
            artifact_dir TEXT,
            source TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS alerts (
            alert_id TEXT PRIMARY KEY,
            type TEXT NOT NULL CHECK (type IN ('forecast','logistics','technical')),
            severity TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            region_id TEXT,
            river TEXT,
            node_id TEXT,
            segment_id TEXT,
            lat DOUBLE PRECISION,
            lon DOUBLE PRECISION,
            first_as_of_date DATE,
            last_as_of_date DATE,
            detected_at TIMESTAMPTZ NOT NULL,
            source TEXT NOT NULL,
            forecast_id TEXT,
            run_id TEXT,
            episode_key TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'detected',
            version INTEGER NOT NULL DEFAULT 1,
            details JSONB NOT NULL,
            provenance TEXT NOT NULL DEFAULT 'MODEL'
        );
        CREATE INDEX IF NOT EXISTS ix_alerts_region_dates ON alerts (region_id, first_as_of_date, last_as_of_date);

        CREATE TABLE IF NOT EXISTS alert_observations (
            alert_id TEXT NOT NULL REFERENCES alerts(alert_id) ON DELETE CASCADE,
            as_of_date DATE NOT NULL,
            severity TEXT NOT NULL,
            probability DOUBLE PRECISION,
            PRIMARY KEY (alert_id, as_of_date)
        );

        CREATE TABLE IF NOT EXISTS alert_history (
            id BIGSERIAL PRIMARY KEY,
            alert_id TEXT NOT NULL REFERENCES alerts(alert_id) ON DELETE CASCADE,
            from_status TEXT,
            to_status TEXT NOT NULL,
            version INTEGER NOT NULL,
            actor TEXT NOT NULL,
            reason TEXT,
            effective_as_of_date DATE,
            decision_ref TEXT,
            occurred_at TIMESTAMPTZ NOT NULL,
            UNIQUE (alert_id, version)
        );

        CREATE TABLE IF NOT EXISTS recommendations (
            recommendation_id TEXT PRIMARY KEY,
            plan_id TEXT NOT NULL REFERENCES plans(plan_id),
            baseline_plan_id TEXT REFERENCES plans(plan_id),
            region_id TEXT NOT NULL,
            as_of_date DATE NOT NULL,
            node_id TEXT NOT NULL,
            river TEXT,
            cargo_category INTEGER NOT NULL,
            action_ids JSONB NOT NULL,
            alert_ids JSONB NOT NULL,
            status TEXT NOT NULL DEFAULT 'proposed' CHECK (status IN ('proposed','accepted','rejected')),
            version INTEGER NOT NULL DEFAULT 1,
            description_ru TEXT NOT NULL,
            reasons JSONB NOT NULL,
            metrics JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            provenance TEXT NOT NULL DEFAULT 'MODEL'
        );
        CREATE INDEX IF NOT EXISTS ix_recs_region_date ON recommendations (region_id, as_of_date);

        CREATE TABLE IF NOT EXISTS hitl_quotes (
            quote_id TEXT PRIMARY KEY,
            region_id TEXT NOT NULL,
            plan_id TEXT,
            recommendation_id TEXT,
            created_at TIMESTAMPTZ NOT NULL,
            record JSONB NOT NULL
        );

        CREATE TABLE IF NOT EXISTS hitl_commits (
            commit_id TEXT PRIMARY KEY,
            region_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            quote_id TEXT NOT NULL REFERENCES hitl_quotes(quote_id),
            plan_sha256 TEXT NOT NULL,
            committed_at TIMESTAMPTZ NOT NULL,
            entry JSONB NOT NULL,
            response JSONB NOT NULL,
            UNIQUE (region_id, idempotency_key)
        );
        CREATE INDEX IF NOT EXISTS ix_hitl_commits_region ON hitl_commits (region_id, committed_at);

        CREATE TABLE IF NOT EXISTS decisions (
            decision_id TEXT PRIMARY KEY,
            recommendation_id TEXT NOT NULL REFERENCES recommendations(recommendation_id),
            decision TEXT NOT NULL CHECK (decision IN ('accept','reject')),
            actor TEXT NOT NULL,
            reason TEXT,
            idempotency_key TEXT NOT NULL UNIQUE,
            payload_hash TEXT NOT NULL,
            commit_id TEXT REFERENCES hitl_commits(commit_id),
            as_of_date DATE,
            region_id TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL
        );

        CREATE TABLE IF NOT EXISTS audit_events (
            event_id TEXT PRIMARY KEY,
            event_type TEXT NOT NULL,
            actor TEXT NOT NULL,
            occurred_at TIMESTAMPTZ NOT NULL,
            as_of_date DATE,
            region_id TEXT,
            related JSONB NOT NULL,
            summary_ru TEXT NOT NULL,
            details JSONB NOT NULL,
            dedup_key TEXT UNIQUE
        );
        CREATE INDEX IF NOT EXISTS ix_audit_time ON audit_events (occurred_at DESC, event_id DESC);
        """,
    ),
]


class StorageUnavailable(RuntimeError):
    """PostgreSQL не настроен или недоступен."""


_POOL: ConnectionPool | None = None
_POOL_URL: str | None = None
_POOL_LOCK = threading.Lock()


def database_url() -> str | None:
    url = os.environ.get("OPS_DATABASE_URL", "").strip()
    return url or None


def _configure(conn: psycopg.Connection) -> None:
    conn.execute("SET TIME ZONE 'UTC'")
    conn.commit()


def _pool_max_size() -> int:
    raw = os.environ.get("OPS_DB_POOL_MAX", "8").strip()
    try:
        val = int(raw)
    except ValueError:
        return 8
    return max(1, min(64, val))


def get_pool() -> ConnectionPool:
    if psycopg is None or ConnectionPool is None:
        raise StorageUnavailable("Драйвер psycopg/psycopg_pool не установлен: PostgreSQL-хранилище штаба недоступно")
    global _POOL, _POOL_URL
    url = database_url()
    if url is None:
        raise StorageUnavailable("OPS_DATABASE_URL не задан: PostgreSQL-хранилище штаба не настроено")
    with _POOL_LOCK:
        if _POOL is not None and _POOL_URL == url:
            return _POOL
        if _POOL is not None:
            _POOL.close()
            _POOL, _POOL_URL = None, None
        pool = ConnectionPool(
            url,
            min_size=1,
            max_size=_pool_max_size(),
            kwargs={"row_factory": dict_row, "connect_timeout": 3},
            configure=_configure,
            open=False,
        )
        try:
            pool.open(wait=True, timeout=5)
        except Exception as exc:  # noqa: BLE001 — любой отказ подключения = хранилище недоступно
            pool.close()
            raise StorageUnavailable("PostgreSQL недоступен по OPS_DATABASE_URL") from exc
        try:
            _migrate(pool)
        except Exception:
            pool.close()
            raise
        _POOL, _POOL_URL = pool, url
        return pool


def close_pool() -> None:
    global _POOL, _POOL_URL
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.close()
        _POOL, _POOL_URL = None, None


def _migrate(pool: ConnectionPool) -> None:
    with pool.connection() as conn, conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (MIGRATION_LOCK_KEY,))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
        )
        applied = {r["version"] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()}
        for version, sql in MIGRATIONS:
            if version in applied:
                continue
            conn.execute(sql)
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))


@contextmanager
def transaction() -> Iterator[psycopg.Connection]:
    """Одна транзакция на доменную операцию (commit при выходе, rollback при исключении)."""
    try:
        pool = get_pool()
    except StorageUnavailable:
        raise
    try:
        conn_cm = pool.connection(timeout=10)
        conn = conn_cm.__enter__()
    except Exception as exc:  # noqa: BLE001
        raise StorageUnavailable("Нет свободного соединения с PostgreSQL") from exc
    try:
        with conn.transaction():
            yield conn
    finally:
        conn_cm.__exit__(None, None, None)


def is_available() -> bool:
    try:
        with transaction() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:  # noqa: BLE001 — health-probe никогда не должен падать с 500/503
        return False


def jsonb(value: Any) -> Jsonb:
    if Jsonb is None:
        raise StorageUnavailable("Драйвер psycopg не установлен")
    return Jsonb(value, dumps=lambda v: json.dumps(v, ensure_ascii=False, default=str, allow_nan=False))


def truncate_all_for_tests() -> None:
    """Очистка доменных таблиц (только тестовая БД; вызывается clear_hitl_state)."""
    with transaction() as conn:
        conn.execute(
            "TRUNCATE decisions, hitl_commits, hitl_quotes, recommendations, alert_history, alert_observations, "
            "alerts, audit_events, jobs, plans, forecasts, model_versions RESTART IDENTITY CASCADE"
        )
