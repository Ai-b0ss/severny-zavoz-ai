"""Асинхронные вычисления штаба (Sprint 4B): forecast_inference, optimization, model_training.

- Персистентность: таблица ``jobs`` (PostgreSQL). POST возвращает 202 + job; статус опрашивается GET.
- Исполнитель: ThreadPoolExecutor процесса API (``OPS_JOB_WORKERS``, по умолчанию 2); обучение — строго
  одно одновременно (pg_advisory_lock + проверка активных job).
- Перезапуск: при старте queued/running помечаются failed с ``interrupted_by_restart`` (не теряются молча).
- Идемпотентность: тот же ``idempotency_key`` + тот же запрос → прежний job; другой запрос → 409.
- Обучение: только параметры whitelist (profile/jobs/optuna_trials), запуск ``python -m ml.train`` и
  ``python -m ml.rebase_segment_normals`` в staging-каталоге (``SZ_ML_ARTIFACTS_DIR``), smoke-проверка
  инференса, критерий деградации (pinball daily CV и тест-2026 не хуже +5 %), архив старой версии и
  атомарная замена файлов (``os.replace`` по файлу). При любой ошибке активная модель не меняется.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from backend.ops.common import (
    ROOT_DIR,
    OpsError,
    active_model_version,
    clamp_limit,
    data_version,
    decode_cursor_fields,
    encode_cursor,
    file_sha256,
    iso_date,
    iso_utc,
    now_utc,
    parse_2026_date,
    require_non_empty_key,
    short_hash,
)
from backend.ops.db import jsonb, transaction
from backend.ops.store import DEMO_ACTOR, add_audit, save_forecast

TRAINING_LOCK_KEY = 7_402_027
DEGRADATION_TOLERANCE = 0.05
RUNTIME_DIR = Path(os.environ.get("OPS_RUNTIME_DIR", str(ROOT_DIR / "runtime")))
ARTIFACT_FILES = (
    "metrics_report.json",
    "rating_curves.json",
    "optuna_study_summary.json",
    "serving_eval_2026.json",
    "manifest.json",
    "forecast_bundle_v3.joblib",  # последним: версия модели = sha256 бандла
)
POLL_AFTER_MS = {"forecast_inference": 1000, "optimization": 1000, "model_training": 5000}

_EXECUTOR: ThreadPoolExecutor | None = None
_EXECUTOR_LOCK = threading.Lock()
_REGION_RESOLVER: Callable[[str], dict[str, Any]] | None = None
_ON_MODEL_PUBLISHED: Callable[[], None] | None = None


def configure(region_resolver: Callable[[str], dict[str, Any]], on_model_published: Callable[[], None] | None = None) -> None:
    global _REGION_RESOLVER, _ON_MODEL_PUBLISHED
    _REGION_RESOLVER = region_resolver
    _ON_MODEL_PUBLISHED = on_model_published


def _job_workers() -> int:
    raw = os.environ.get("OPS_JOB_WORKERS", "2")
    try:
        parsed = int(raw)
    except ValueError:
        parsed = 2
    return max(1, min(16, parsed))


def _training_timeout_s() -> int:
    raw = os.environ.get("OPS_TRAINING_TIMEOUT_S", "3600")
    try:
        parsed = int(raw)
    except ValueError:
        parsed = 3600
    return max(1, parsed)


def _executor() -> ThreadPoolExecutor:
    global _EXECUTOR
    with _EXECUTOR_LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = ThreadPoolExecutor(max_workers=_job_workers(), thread_name_prefix="ops-job")
        return _EXECUTOR


def wait_idle(timeout: float = 120.0) -> None:
    """Для тестов: дождаться завершения всех поставленных задач."""
    global _EXECUTOR
    with _EXECUTOR_LOCK:
        ex, _EXECUTOR = _EXECUTOR, None
    if ex is not None:
        ex.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------

def training_capability() -> dict[str, Any]:
    limits = {"profiles": ["fast", "full"], "jobs": [1, 8], "optuna_trials": [0, 30],
              "degradation_tolerance_pct": DEGRADATION_TOLERANCE * 100}
    if os.environ.get("OPS_TRAINING_ENABLED", "0") != "1":
        return {"available": False, "profiles": [], "limits": limits,
                "reason_ru": "Переобучение выключено (OPS_TRAINING_ENABLED≠1): демо-стенд работает на опубликованной модели"}
    try:
        import lightgbm  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError:
        return {"available": False, "profiles": [], "limits": limits,
                "reason_ru": "В окружении нет зависимостей обучения (ml/requirements.txt: lightgbm, scikit-learn)"}
    return {"available": True, "profiles": ["fast", "full"], "limits": limits, "reason_ru": None}


def inference_capability() -> dict[str, Any]:
    mv = active_model_version()
    if mv is None:
        return {"available": False, "profiles": [], "limits": {}, "reason_ru": "Нет опубликованного бандла ML v3"}
    return {"available": True, "profiles": [], "limits": {"horizon_days": 14}, "reason_ru": None}


# ---------------------------------------------------------------------------
# DTO
# ---------------------------------------------------------------------------

def job_to_dto(r: dict[str, Any]) -> dict[str, Any]:
    status = r["status"]
    return {
        "job_id": r["job_id"],
        "kind": r["kind"],
        "status": status,
        "region_id": r["region_id"],
        "as_of_date": iso_date(r["as_of_date"]),
        "parameters": r["parameters"],
        "requested_at": iso_utc(r["requested_at"]),
        "started_at": iso_utc(r["started_at"]),
        "finished_at": iso_utc(r["finished_at"]),
        "elapsed_ms": r["elapsed_ms"],
        "stage": r["stage"],
        "progress_pct": r["progress_pct"],
        "error_code": r["error_code"],
        "error_message": r["error_message"],
        "result_ref": r["result_ref"],
        "result": r["result"],
        "model_version": r["model_version"],
        "data_version": r["data_version"],
        "cache_hit": bool(r["cache_hit"]),
        "poll_after_ms": POLL_AFTER_MS.get(r["kind"]) if status in ("queued", "running") else None,
    }


def get_job(job_id: str) -> dict[str, Any]:
    with transaction() as conn:
        r = conn.execute("SELECT * FROM jobs WHERE job_id=%s", (job_id,)).fetchone()
    if r is None:
        raise OpsError(404, "job_not_found", f"Задача '{job_id[:64]}' не найдена")
    return job_to_dto(r)


def list_jobs(*, kind: str | None, status: str | None, region_id: str | None, cursor: str | None,
              limit: int | None) -> dict[str, Any]:
    lim = clamp_limit(limit)
    where, params = ["TRUE"], []
    for col, val in (("kind", kind), ("status", status), ("region_id", region_id)):
        if val:
            where.append(f"{col}=%s")
            params.append(val)
    cur = decode_cursor_fields(cursor, ("t", "id"), datetime_keys=("t",))
    if cur:
        where.append("(requested_at, job_id) < (%s::timestamptz, %s)")
        params += [cur["t"], cur["id"]]
    with transaction() as conn:
        rows = conn.execute(
            f"SELECT * FROM jobs WHERE {' AND '.join(where)} ORDER BY requested_at DESC, job_id DESC LIMIT %s",
            [*params, lim + 1],
        ).fetchall()
    nxt = None
    if len(rows) > lim:
        last = rows[lim - 1]
        nxt = encode_cursor({"t": iso_utc(last["requested_at"]), "id": last["job_id"]})
    return {"items": [job_to_dto(r) for r in rows[:lim]], "next_cursor": nxt, "limit": lim}


# ---------------------------------------------------------------------------
# Submit
# ---------------------------------------------------------------------------

def submit_job(kind: str, *, region_id: str | None, as_of_date: str | None, parameters: dict[str, Any],
               idempotency_key: str | None) -> tuple[dict[str, Any], bool]:
    """Ставит задачу в очередь. Возвращает (job, created)."""
    if kind in ("forecast_inference", "optimization"):
        as_of = parse_2026_date(as_of_date, "as_of_date", required=True)
        if not region_id:
            raise OpsError(422, "region_id_required", "Для данного типа задачи требуется region_id")
        if _REGION_RESOLVER is not None:
            _REGION_RESOLVER(region_id)  # 404, если региона нет
        if inference_capability()["available"] is False:
            raise OpsError(503, "model_unavailable", "Нет опубликованного бандла ML v3 — инференс недоступен")
    else:
        as_of = None
        cap = training_capability()
        if not cap["available"]:
            raise OpsError(503, "training_unavailable", cap["reason_ru"])
    request_hash = short_hash(kind, region_id, iso_date(as_of), parameters, length=32)
    idem = require_non_empty_key(idempotency_key) if idempotency_key is not None else None
    job_id = f"job-{uuid.uuid4().hex[:16]}"
    with transaction() as conn:
        if idem:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (int(short_hash("job-idem", idem, length=15), 16),))
            prev = conn.execute("SELECT * FROM jobs WHERE idempotency_key=%s", (idem,)).fetchone()
            if prev is not None:
                if prev["request_hash"] != request_hash:
                    raise OpsError(409, "idempotency_conflict",
                                   "idempotency_key уже использован для задачи с другими параметрами")
                return job_to_dto(prev), False
        if kind == "model_training":
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (TRAINING_LOCK_KEY,))
            busy = conn.execute(
                "SELECT job_id FROM jobs WHERE kind='model_training' AND status IN ('queued','running') LIMIT 1"
            ).fetchone()
            if busy:
                raise OpsError(409, "training_in_progress", f"Обучение уже выполняется: {busy['job_id']}")
        mv = active_model_version()
        dv = None
        if region_id and _REGION_RESOLVER is not None:
            dv = data_version(_REGION_RESOLVER(region_id))
        r = conn.execute(
            """
            INSERT INTO jobs (job_id, kind, status, region_id, as_of_date, parameters, idempotency_key, request_hash,
                              requested_at, stage, progress_pct, model_version, data_version)
            VALUES (%s,%s,'queued',%s,%s,%s,%s,%s,%s,'queued',0,%s,%s) RETURNING *
            """,
            (job_id, kind, region_id, as_of, jsonb(parameters), idem, request_hash, now_utc(), mv, dv),
        ).fetchone()
        add_audit(conn, event_type="job_queued", actor=DEMO_ACTOR, as_of_date=as_of, region_id=region_id,
                  related={"job_id": job_id}, summary_ru=f"Поставлена задача {kind} ({job_id})",
                  details={"parameters": parameters}, dedup_key=f"job:{job_id}:queued")
    _executor().submit(_run_job, job_id)
    return job_to_dto(r), True


def recover_interrupted_jobs() -> int:
    """Старт API: незавершённые задачи прошлого процесса → failed/interrupted_by_restart."""
    with transaction() as conn:
        rows = conn.execute(
            "UPDATE jobs SET status='failed', error_code='interrupted_by_restart', finished_at=%s, stage='interrupted', "
            "error_message='Процесс API перезапущен во время выполнения; повторите запрос (активная модель не менялась)' "
            "WHERE status IN ('queued','running') RETURNING job_id, kind, region_id",
            (now_utc(),),
        ).fetchall()
        for r in rows:
            add_audit(conn, event_type="job_failed", actor="system", region_id=r["region_id"],
                      related={"job_id": r["job_id"]}, summary_ru=f"Задача {r['job_id']} прервана перезапуском",
                      details={"error_code": "interrupted_by_restart"}, dedup_key=f"job:{r['job_id']}:failed")
    return len(rows)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

class JobFailure(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _set_stage(job_id: str, stage: str, progress: float) -> None:
    with transaction() as conn:
        conn.execute("UPDATE jobs SET stage=%s, progress_pct=%s WHERE job_id=%s", (stage, progress, job_id))


def _run_job(job_id: str) -> None:
    t0 = time.perf_counter()
    try:
        with transaction() as conn:
            job = conn.execute(
                "UPDATE jobs SET status='running', started_at=%s, stage='running', progress_pct=5 "
                "WHERE job_id=%s AND status='queued' RETURNING *",
                (now_utc(), job_id),
            ).fetchone()
        if job is None:
            return
        handler = {"forecast_inference": _run_forecast, "optimization": _run_optimization,
                   "model_training": _run_training}[job["kind"]]
        out = handler(job)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        with transaction() as conn:
            conn.execute(
                "UPDATE jobs SET status='succeeded', finished_at=%s, elapsed_ms=%s, stage='done', progress_pct=100, "
                "result_ref=%s, result=%s, cache_hit=%s, model_version=COALESCE(%s, model_version) WHERE job_id=%s",
                (now_utc(), elapsed, jsonb(out.get("result_ref")), jsonb(out.get("result") or {}),
                 bool(out.get("cache_hit")), out.get("model_version"), job_id),
            )
            add_audit(conn, event_type="job_succeeded", actor="system", as_of_date=job["as_of_date"],
                      region_id=job["region_id"], related={"job_id": job_id, **({"result": out["result_ref"]} if out.get("result_ref") else {})},
                      summary_ru=f"Задача {job['kind']} ({job_id}) выполнена за {elapsed:.0f} мс",
                      details={"cache_hit": bool(out.get("cache_hit"))}, dedup_key=f"job:{job_id}:succeeded")
    except Exception as exc:  # noqa: BLE001 — любая ошибка фиксируется в job и техническом алерте
        code = exc.code if isinstance(exc, JobFailure) else (exc.error_code if isinstance(exc, OpsError) else "internal_error")
        msg = exc.message if isinstance(exc, JobFailure) else (str(exc.detail) if isinstance(exc, OpsError) else
                                                               f"{type(exc).__name__}: {str(exc)[:300]}")
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        try:
            from backend.ops.alerts import add_technical_alert

            with transaction() as conn:
                row = conn.execute(
                    "UPDATE jobs SET status='failed', finished_at=%s, elapsed_ms=%s, stage='failed', error_code=%s, "
                    "error_message=%s WHERE job_id=%s RETURNING kind, region_id, as_of_date",
                    (now_utc(), elapsed, code, msg[:1000], job_id),
                ).fetchone()
                if row is not None:
                    add_technical_alert(conn, job_id=job_id, kind=row["kind"], region_id=row["region_id"],
                                        error_code=code, message=msg)
                    add_audit(conn, event_type="job_failed", actor="system", as_of_date=row["as_of_date"],
                              region_id=row["region_id"], related={"job_id": job_id},
                              summary_ru=f"Задача {row['kind']} ({job_id}) завершилась ошибкой: {code}",
                              details={"error_code": code, "message": msg[:500]}, dedup_key=f"job:{job_id}:failed")
        except Exception:  # noqa: BLE001 — хранилище недоступно: процесс не падает
            pass


def _region(job: dict[str, Any]) -> dict[str, Any]:
    assert _REGION_RESOLVER is not None
    return _REGION_RESOLVER(job["region_id"])


def _run_forecast(job: dict[str, Any]) -> dict[str, Any]:
    from backend.ops.alerts import ingest_forecast
    from backend.ops.planning import forecast_on

    region = _region(job)
    params = job["parameters"] or {}
    drop = int(params.get("water_drop_cm", 0))
    as_of = job["as_of_date"]
    _set_stage(job["job_id"], "inference", 30)
    if params.get("force_refresh"):
        from ml.forecast_model import build_region_forecast

        fc = build_region_forecast(region, water_drop_cm=drop, as_of_date=as_of.isoformat())
    else:
        fc = forecast_on(region, as_of, drop)
    mv = active_model_version()
    dv = data_version(region)
    _set_stage(job["job_id"], "persist", 80)
    with transaction() as conn:
        fid, created = save_forecast(conn, region_id=region["region_id"], issue_date=as_of.isoformat(), water_drop_cm=drop,
                                     model_version=mv, data_ver=dv, payload=fc, job_id=job["job_id"])
        alert_ids = ingest_forecast(conn, region, fc, fid) if drop == 0 else []
    return {
        "result_ref": {"type": "forecast", "id": fid, "url": f"/api/ops/forecasts/{fid}"},
        "result": {"forecast_id": fid, "issue_date": as_of.isoformat(), "alert_ids": alert_ids,
                   "nodes_count": len(fc.get("nodes", []))},
        "cache_hit": not created,
        "model_version": mv,
    }


def _run_optimization(job: dict[str, Any]) -> dict[str, Any]:
    from backend.ops.planning import run_optimization
    from backend.ops.schemas import OptimizationParams

    region = _region(job)
    params = OptimizationParams.model_validate({**(job["parameters"] or {}), "as_of_date": job["as_of_date"].isoformat()})
    _set_stage(job["job_id"], "solve", 30)
    res = run_optimization(region, params, source="job", job_id=job["job_id"])
    return {
        "result_ref": {"type": "plan", "id": res["plan_id"], "url": f"/api/ops/plans/{res['plan_id']}"},
        "result": res,
        "cache_hit": not res["created"],
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _active_artifacts_dir() -> Path:
    from ml.config import ARTIFACTS_DIR

    return Path(ARTIFACTS_DIR)


def run_training_subprocess(staging: Path, params: dict[str, Any], log_path: Path) -> None:
    """Запуск обучения в staging (отдельный процесс; без сети: OFFLINE_MODE=1). Переопределяется в тестах."""
    env = {**os.environ, "SZ_ML_ARTIFACTS_DIR": str(staging), "OFFLINE_MODE": "1", "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, "-m", "ml.train", "--jobs", str(int(params["jobs"])), "--optuna-trials", str(int(params["optuna_trials"]))]
    if params.get("profile", "fast") == "fast":
        cmd.append("--fast")
    timeout = _training_timeout_s()
    with log_path.open("w", encoding="utf-8") as log:
        for argv in (cmd, [sys.executable, "-m", "ml.rebase_segment_normals"]):
            proc = subprocess.run(argv, cwd=str(ROOT_DIR), env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            if proc.returncode != 0:
                raise JobFailure("training_failed", f"{' '.join(argv[1:4])} завершился с кодом {proc.returncode} (лог: {log_path})")


def validate_staging_subprocess(staging: Path) -> dict[str, Any]:
    """Smoke-инференс на staging-бандле в отдельном процессе: прогноз строится, значения конечны."""
    code = (
        "import json, math, sys\n"
        "from ml.forecast_model import build_region_forecast\n"
        "regions = json.load(open('data/regions_2026.json', encoding='utf-8'))['regions']\n"
        "out = {}\n"
        "for r in regions:\n"
        "    if r['region_id'] not in ('yakutia_2026', 'evenkia_2026'):\n"
        "        continue\n"
        "    fc = build_region_forecast(r, water_drop_cm=0, as_of_date='2026-08-12')\n"
        "    vals = [d['depth_p10_cm'] for n in fc['nodes'] for s in n.get('route', []) for d in s.get('days', [])]\n"
        "    assert vals and all(math.isfinite(float(v)) for v in vals), r['region_id']\n"
        "    out[r['region_id']] = len(vals)\n"
        "print(json.dumps(out))\n"
    )
    env = {**os.environ, "SZ_ML_ARTIFACTS_DIR": str(staging), "OFFLINE_MODE": "1"}
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT_DIR), env=env, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise JobFailure("validation_failed", f"Smoke-инференс кандидата не прошёл: {proc.stderr.strip()[-400:]}")
    return {"smoke_inference": json.loads(proc.stdout.strip().splitlines()[-1])}


def _finite_number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _key_metrics(report: dict[str, Any]) -> dict[str, float | None]:
    daily = (report.get("layers") or {}).get("daily") or {}

    def get(k: str) -> float | None:
        return _finite_number((daily.get(k) or {}).get("pinball_mean"))

    return {"daily_cv_2012_2025_pinball": get("cv_2012_2025"), "daily_test_2026_glofas_pinball": get("test_2026_glofas")}


def compare_metrics(old: dict[str, float | None], new: dict[str, float | None]) -> tuple[bool, dict[str, Any]]:
    checks = {}
    ok = True
    for k, raw_ov in old.items():
        ov = _finite_number(raw_ov)
        nv = _finite_number(new.get(k))
        if ov is None or nv is None:
            checks[k] = {"old": ov, "new": nv, "passed": False, "reason_ru": "метрика отсутствует или не конечна"}
            ok = False
            continue
        passed = nv <= ov * (1.0 + DEGRADATION_TOLERANCE)
        change_pct = round(100.0 * (nv - ov) / ov, 3) if ov != 0.0 else None
        checks[k] = {"old": ov, "new": nv, "change_pct": change_pct, "passed": passed}
        ok = ok and passed
    return ok, checks


def _run_training(job: dict[str, Any]) -> dict[str, Any]:
    from backend.ops.db import get_pool

    params = job["parameters"] or {}
    job_id = job["job_id"]
    active_dir = _active_artifacts_dir()
    work = RUNTIME_DIR / "ml_staging" / job_id
    staging = work / "artifacts"
    pool = get_pool()
    with pool.connection() as lock_conn:
        got = lock_conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (TRAINING_LOCK_KEY,)).fetchone()["ok"]
        if not got:
            raise JobFailure("training_in_progress", "Другой процесс уже обучает модель")
        try:
            old_version = active_model_version()
            old_report = json.loads((active_dir / "metrics_report.json").read_text(encoding="utf-8"))
            work.mkdir(parents=True, exist_ok=True)
            if staging.exists():
                shutil.rmtree(staging)
            shutil.copytree(active_dir, staging, ignore=shutil.ignore_patterns("*.npz"))
            _set_stage(job_id, "training", 15)
            run_training_subprocess(staging, params, work / "train.log")
            _set_stage(job_id, "validation", 70)
            validation = validate_staging_subprocess(staging)
            new_report = json.loads((staging / "metrics_report.json").read_text(encoding="utf-8"))
            ok, checks = compare_metrics(_key_metrics(old_report), _key_metrics(new_report))
            validation["metric_checks"] = checks
            new_sha = file_sha256(staging / "forecast_bundle_v3.joblib")
            new_version = "v3-" + (new_sha or "")[:8]
            _register_version(new_version, "candidate" if ok else "failed", new_report, validation, job_id, new_sha,
                              str(staging))
            if not ok:
                raise JobFailure(
                    "quality_degraded",
                    "Кандидат хуже активной модели более чем на 5 % по pinball (daily CV 2012–2025 / тест 2026); "
                    f"активная {old_version} сохранена",
                )
            _set_stage(job_id, "publish", 90)
            archive = RUNTIME_DIR / "ml_archive" / (old_version or "unknown")
            archive.mkdir(parents=True, exist_ok=True)
            for name in ARTIFACT_FILES:
                if (active_dir / name).exists():
                    shutil.copy2(active_dir / name, archive / name)
            for name in ARTIFACT_FILES:
                src = staging / name
                if not src.exists():
                    continue
                tmp = active_dir / f".{name}.{job_id}.tmp"
                shutil.copy2(src, tmp)
                os.replace(tmp, active_dir / name)
            with transaction() as conn:
                conn.execute("UPDATE model_versions SET status='archived', artifact_dir=%s WHERE status='active'", (str(archive),))
                conn.execute("UPDATE model_versions SET status='active', artifact_dir=%s WHERE version=%s",
                             (str(active_dir), new_version))
                add_audit(conn, event_type="model_published", actor="system",
                          related={"job_id": job_id, "model_version": new_version, "previous_version": old_version},
                          summary_ru=f"Опубликована модель {new_version} (предыдущая {old_version} в архиве)",
                          details={"metric_checks": checks}, dedup_key=f"model:{new_version}:published:{job_id}")
            if _ON_MODEL_PUBLISHED is not None:
                _ON_MODEL_PUBLISHED()
            return {
                "result_ref": {"type": "model_version", "id": new_version, "url": f"/api/ml/models/{new_version}"},
                "result": {"model_version": new_version, "previous_version": old_version, "validation": validation,
                           "materialized_stale": True,
                           "note_ru": "Предрасчёты (скраббер, ops_materialized) помечены устаревшими до пересборки"},
                "model_version": new_version,
            }
        finally:
            lock_conn.execute("SELECT pg_advisory_unlock(%s)", (TRAINING_LOCK_KEY,))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

LIMITATIONS_RU = [
    "Горизонт прогноза 1–14 сут; домен рядов 01.05–31.10.2026",
    "Реки Яна, Индигирка, Нижняя Тунгуска; Колыма — только drop-in шаблон без обученной модели",
    "Глубины по бюллетеням — цензурированные (нижняя граница) на части участков",
    "Модельные значения (MODEL), не фактические замеры; ФГИС не изменяется (Shadow Mode)",
]


def _register_version(version: str, status: str, report: dict[str, Any], validation: dict[str, Any] | None,
                      job_id: str | None, sha: str | None, artifact_dir: str | None, source: str = "training_job",
                      trained_at: Any = None) -> None:
    metrics = {
        **_key_metrics(report),
        "training_seconds": report.get("training_seconds"),
        "metric_definitions_ru": {
            "daily_cv_2012_2025_pinball": "Средний pinball loss квантилей p01–p90 дневного слоя, CV по годам 2012–2025, горизонт 1–14 сут, GloFAS-реанализ",
            "daily_test_2026_glofas_pinball": "Тот же pinball на отложенном 2026 (GloFAS), горизонт 1–14 сут",
        },
        "source": "ml/artifacts/metrics_report.json",
    }
    with transaction() as conn:
        conn.execute(
            """
            INSERT INTO model_versions (version, status, trained_at, registered_at, model_bundle_sha256, data_sha256,
                                        metrics, limitations, validation, job_id, artifact_dir, source)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (version) DO UPDATE SET status=EXCLUDED.status, validation=EXCLUDED.validation,
                job_id=EXCLUDED.job_id, artifact_dir=EXCLUDED.artifact_dir
            """,
            (version, status, trained_at or (now_utc() if source == "training_job" else None), now_utc(), sha,
             file_sha256(ROOT_DIR / "data" / "inputs" / "points" / "manifest.json"), jsonb(metrics),
             jsonb(LIMITATIONS_RU), jsonb(validation), job_id, artifact_dir, source),
        )


def ensure_active_registered() -> str | None:
    """Старт API: активный бандл регистрируется (trained_at=null — время обучения в артефактах не хранится)."""
    mv = active_model_version()
    if mv is None:
        return None
    active_dir = _active_artifacts_dir()
    with transaction() as conn:
        row = conn.execute("SELECT status FROM model_versions WHERE version=%s", (mv,)).fetchone()
        if row is not None and row["status"] == "active":
            return mv
        conn.execute("UPDATE model_versions SET status='archived' WHERE status='active' AND version<>%s", (mv,))
    try:
        report = json.loads((active_dir / "metrics_report.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        report = {}
    _register_version(mv, "active", report, None, None, file_sha256(active_dir / "forecast_bundle_v3.joblib"),
                      str(active_dir), source="published_artifacts")
    with transaction() as conn:
        conn.execute("UPDATE model_versions SET status='active' WHERE version=%s", (mv,))
    return mv


def _model_row_to_dto(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": r["version"],
        "status": r["status"],
        "trained_at": iso_utc(r["trained_at"]),
        "registered_at": iso_utc(r["registered_at"]),
        "model_bundle_sha256": r["model_bundle_sha256"],
        "data_sha256": r["data_sha256"],
        "metrics": r["metrics"],
        "limitations_ru": r["limitations"],
        "validation": r["validation"],
        "job_id": r["job_id"],
        "source": r["source"],
    }


def get_model_version(version: str) -> dict[str, Any]:
    with transaction() as conn:
        r = conn.execute("SELECT * FROM model_versions WHERE version=%s", (version,)).fetchone()
    if r is None:
        raise OpsError(404, "model_version_not_found", f"Версия модели '{version[:64]}' не найдена")
    return _model_row_to_dto(r)


def model_registry() -> dict[str, Any]:
    with transaction() as conn:
        rows = conn.execute(
            "SELECT * FROM model_versions ORDER BY (status='active') DESC, registered_at DESC"
        ).fetchall()
    items = [_model_row_to_dto(r) for r in rows]
    return {
        "items": items,
        "active_version": active_model_version(),
        "training": training_capability(),
        "inference": inference_capability(),
    }


__all__ = [
    "configure",
    "ensure_active_registered",
    "get_job",
    "list_jobs",
    "model_registry",
    "recover_interrupted_jobs",
    "submit_job",
    "wait_idle",
]
