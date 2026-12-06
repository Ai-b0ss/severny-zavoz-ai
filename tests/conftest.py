"""Общая настройка тестов: временный кластер PostgreSQL для слоя штаба (Sprint 4B).

Порядок выбора БД:
1. ``OPS_TEST_DATABASE_URL`` — готовая тестовая БД (CI/docker); таблицы очищаются тестами.
2. Иначе, если в PATH есть ``initdb``/``pg_ctl`` — поднимается временный кластер в tmp (порт свободный),
   останавливается и удаляется в конце сессии.
3. Иначе тесты, требующие PostgreSQL (LATCH HITL и /api/ops), пропускаются с явной причиной.

Переменная окружения выставляется до импорта ``backend.main``.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import pytest

_PG_TMP: Path | None = None
_PG_SKIP_REASON: str | None = None
DB_REQUIRED_FILES = {"test_hitl_latch_pareto.py"}
DB_REQUIRED_PREFIX = "test_ops_"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_temp_cluster() -> str | None:
    global _PG_TMP, _PG_SKIP_REASON
    initdb = shutil.which("initdb")
    pg_ctl = shutil.which("pg_ctl")
    if not initdb or not pg_ctl:
        for cand in ("/opt/homebrew/opt/postgresql@18/bin", "/opt/homebrew/opt/postgresql@16/bin",
                     "/usr/local/opt/postgresql@16/bin", "/usr/lib/postgresql/16/bin", "/usr/lib/postgresql/15/bin"):
            if Path(cand, "initdb").exists():
                initdb, pg_ctl = str(Path(cand, "initdb")), str(Path(cand, "pg_ctl"))
                break
    if not initdb or not pg_ctl:
        _PG_SKIP_REASON = "PostgreSQL недоступен: задайте OPS_TEST_DATABASE_URL или установите initdb/pg_ctl"
        return None
    _PG_TMP = Path(tempfile.mkdtemp(prefix="sz_pg_"))
    data = _PG_TMP / "data"
    env = {**os.environ, "LC_ALL": "C", "LANG": "C"}
    try:
        subprocess.run([initdb, "-D", str(data), "-U", "ops", "--auth=trust", "--locale=C", "-E", "UTF8"],
                       check=True, capture_output=True, env=env, timeout=120)
        port = _free_port()
        subprocess.run([pg_ctl, "-D", str(data), "-o", f"-p {port} -k {_PG_TMP} -c listen_addresses=127.0.0.1",
                        "-l", str(_PG_TMP / "pg.log"), "-w", "start"], check=True, capture_output=True, env=env, timeout=60)
        subprocess.run([str(Path(pg_ctl).with_name("createdb")), "-h", "127.0.0.1", "-p", str(port), "-U", "ops", "severny_test"],
                       check=True, capture_output=True, env=env, timeout=30)
    except (subprocess.SubprocessError, OSError) as exc:
        _PG_SKIP_REASON = f"Не удалось поднять временный PostgreSQL: {exc}"
        return None
    return f"postgresql://ops@127.0.0.1:{port}/severny_test"


def _stop_temp_cluster() -> None:
    if _PG_TMP is None:
        return
    pg_ctl = shutil.which("pg_ctl") or next(
        (str(Path(c, "pg_ctl")) for c in ("/opt/homebrew/opt/postgresql@18/bin", "/opt/homebrew/opt/postgresql@16/bin",
                                           "/usr/local/opt/postgresql@16/bin", "/usr/lib/postgresql/16/bin",
                                           "/usr/lib/postgresql/15/bin") if Path(c, "pg_ctl").exists()), None)
    if pg_ctl:
        subprocess.run([pg_ctl, "-D", str(_PG_TMP / "data"), "-m", "immediate", "stop"], capture_output=True, timeout=60)
    shutil.rmtree(_PG_TMP, ignore_errors=True)


_url = os.environ.get("OPS_TEST_DATABASE_URL") or _start_temp_cluster()
if _url:
    os.environ["OPS_DATABASE_URL"] = _url
else:
    os.environ.pop("OPS_DATABASE_URL", None)
# Фоновое переобучение в тестах выключено, если тест явно не включит его.
os.environ.setdefault("OPS_TRAINING_ENABLED", "0")
os.environ.setdefault("OPS_RUNTIME_DIR", str(Path(tempfile.gettempdir()) / "sz_ops_runtime_test"))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _url:
        return
    marker = pytest.mark.skip(reason=_PG_SKIP_REASON or "PostgreSQL недоступен")
    for item in items:
        name = Path(str(item.fspath)).name
        if name in DB_REQUIRED_FILES or name.startswith(DB_REQUIRED_PREFIX):
            item.add_marker(marker)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    try:
        from backend.ops import jobs
        from backend.ops.db import close_pool

        jobs.wait_idle()
        close_pool()
    except Exception:  # noqa: BLE001
        pass
    _stop_temp_cluster()


@pytest.fixture
def ops_db() -> str:
    """Чистая БД штаба для теста (таблицы очищены, алерты скраббера будут пересинхронизированы)."""
    if not _url:
        pytest.skip(_PG_SKIP_REASON or "PostgreSQL недоступен")
    from backend.main import clear_hitl_state

    clear_hitl_state()
    return _url
