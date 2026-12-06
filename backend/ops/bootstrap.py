"""Ленивая идемпотентная инициализация слоя штаба (старт API или первый запрос /api/ops).

- Один раз на процесс: пул PostgreSQL + миграции, незавершённые job прошлого процесса → failed
  (``interrupted_by_restart``), регистрация активной версии модели.
- После очистки тестовой БД: повторная материализация forecast-алертов из скраббера (идемпотентно).
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from backend.ops import jobs as jobs_svc
from backend.ops.db import StorageUnavailable, get_pool

log = logging.getLogger("severny.ops")

_LOCK = threading.Lock()
_PROCESS_READY = False
_DATA_READY = False
_RESOLVERS: dict[str, Callable[..., Any]] = {}


def configure(get_region: Callable[[str], dict[str, Any]], list_regions: Callable[[], list[dict[str, Any]]],
              load_scrubber: Callable[[], dict[str, Any] | None]) -> None:
    _RESOLVERS.update(get_region=get_region, list_regions=list_regions, load_scrubber=load_scrubber)
    jobs_svc.configure(get_region, on_model_published=_on_model_published)


def _on_model_published() -> None:
    invalidate_data()
    cb = _RESOLVERS.get("on_model_published")
    if cb is not None:
        cb()


def set_model_published_hook(cb: Callable[[], None]) -> None:
    _RESOLVERS["on_model_published"] = cb


def invalidate_data() -> None:
    global _DATA_READY
    with _LOCK:
        _DATA_READY = False


def ensure_ready() -> None:
    """Зависимость всех /api/ops маршрутов. Без PostgreSQL → StorageUnavailable (503)."""
    global _PROCESS_READY, _DATA_READY
    if _PROCESS_READY and _DATA_READY:
        return
    with _LOCK:
        get_pool()
        if not _PROCESS_READY:
            n = jobs_svc.recover_interrupted_jobs()
            if n:
                log.warning("ops: %d незавершённых задач помечены interrupted_by_restart", n)
            _PROCESS_READY = True
        if not _DATA_READY:
            from backend.ops.alerts import sync_scrubber_alerts

            jobs_svc.ensure_active_registered()
            scrubber = _RESOLVERS["load_scrubber"]() if "load_scrubber" in _RESOLVERS else None
            regions_payload = (scrubber or {}).get("regions") or {}
            for region in _RESOLVERS["list_regions"]() if "list_regions" in _RESOLVERS else []:
                sc = regions_payload.get(region["region_id"])
                if sc:
                    sync_scrubber_alerts(region, sc)
            _DATA_READY = True


def try_startup() -> None:
    try:
        ensure_ready()
    except StorageUnavailable as exc:
        log.warning("ops: PostgreSQL недоступен при старте (%s) — эндпоинты штаба вернут 503", exc)
    except Exception as exc:  # noqa: BLE001 — не ронять старт офлайн-сервиса при сбое миграции/БД
        log.warning("ops: ошибка инициализации хранилища штаба при старте (%s) — легаси-эндпоинты доступны", exc)


__all__ = ["configure", "ensure_ready", "invalidate_data", "try_startup"]
