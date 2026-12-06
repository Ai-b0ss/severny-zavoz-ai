"""Общие помощники Sprint 4B: ошибки с error_code, идентификаторы, версии, курсоры, даты."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import HTTPException

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
YEAR = 2026
YEAR_START = date(YEAR, 1, 1)
YEAR_END = date(YEAR, 12, 31)
MAX_PAGE_LIMIT = 200
DEFAULT_PAGE_LIMIT = 50


class OpsError(HTTPException):
    """HTTP-ошибка с machine-readable ``error_code`` (формат совместим: ``{"detail": str, "error_code": str}``)."""

    def __init__(self, status_code: int, error_code: str, detail_ru: str) -> None:
        super().__init__(status_code=status_code, detail=detail_ru)
        self.error_code = error_code


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def iso_date(value: date | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return value.isoformat()


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


def parse_date(value: str | None, field: str, *, required: bool = False) -> date | None:
    if value is None or value == "":
        if required:
            raise OpsError(422, "invalid_date", f"Параметр {field} обязателен (YYYY-MM-DD)")
        return None
    raw = str(value).strip()
    if not _ISO_DATE_RE.fullmatch(raw):
        raise OpsError(422, "invalid_date", f"Параметр {field}='{raw[:32]}' не является датой YYYY-MM-DD")
    try:
        parsed = date.fromisoformat(raw)
    except ValueError as exc:
        raise OpsError(422, "invalid_date", f"Параметр {field}='{raw[:32]}' не является датой YYYY-MM-DD") from exc
    return parsed


def parse_2026_date(value: str | None, field: str, *, required: bool = False) -> date | None:
    d = parse_date(value, field, required=required)
    if d is not None and not (YEAR_START <= d <= YEAR_END):
        raise OpsError(422, "date_out_of_range", f"{field}={d.isoformat()} вне 2026 года (01.01–31.12)")
    return d


def date_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def short_hash(*parts: Any, length: int = 16) -> str:
    return hashlib.sha256(canonical_json(list(parts)).encode("utf-8")).hexdigest()[:length]


def finite_or_none(value: Any, ndigits: int | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits) if ndigits is not None else f


def encode_cursor(payload: dict[str, Any]) -> str:
    return base64.urlsafe_b64encode(canonical_json(payload).encode("utf-8")).decode("ascii").rstrip("=")


def decode_cursor(cursor: str | None) -> dict[str, Any] | None:
    if not cursor:
        return None
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError
        return data
    except Exception as exc:  # noqa: BLE001
        raise OpsError(422, "invalid_cursor", "Некорректный cursor пагинации") from exc


def decode_cursor_fields(
    cursor: str | None,
    required_keys: tuple[str, ...],
    *,
    date_keys: tuple[str, ...] = (),
    datetime_keys: tuple[str, ...] = (),
) -> dict[str, str] | None:
    """Декодирует курсор и валидирует обязательные строковые поля и ISO-даты/timestamps (422 вместо 500)."""
    data = decode_cursor(cursor)
    if data is None:
        return None
    out: dict[str, str] = {}
    for key in required_keys:
        raw = data.get(key)
        if not isinstance(raw, str) or not raw.strip():
            raise OpsError(422, "invalid_cursor", f"Некорректный cursor пагинации: отсутствует поле '{key}'")
        val = raw.strip()
        if key in date_keys:
            if not _ISO_DATE_RE.fullmatch(val):
                raise OpsError(422, "invalid_cursor", f"Некорректная дата в cursor ('{key}')")
            try:
                val = date.fromisoformat(val).isoformat()
            except ValueError as exc:
                raise OpsError(422, "invalid_cursor", f"Некорректная дата в cursor ('{key}')") from exc
        if key in datetime_keys:
            if not _ISO_DATETIME_RE.match(val):
                raise OpsError(422, "invalid_cursor", f"Некорректная метка времени в cursor ('{key}')")
            try:
                parsed_dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
            except ValueError as exc:
                raise OpsError(422, "invalid_cursor", f"Некорректная метка времени в cursor ('{key}')") from exc
            val = iso_utc(parsed_dt) or val
        out[key] = val
    return out


def require_non_empty_key(value: str, field: str = "idempotency_key") -> str:
    cleaned = str(value).strip()
    if not cleaned:
        raise OpsError(422, "invalid_idempotency_key", f"Поле {field} не может состоять только из пробелов")
    return cleaned


def clamp_limit(limit: int | None) -> int:
    if limit is None:
        return DEFAULT_PAGE_LIMIT
    if limit < 1 or limit > MAX_PAGE_LIMIT:
        raise OpsError(422, "invalid_limit", f"limit должен быть в 1..{MAX_PAGE_LIMIT}")
    return int(limit)


def file_sha256(path: Path) -> str | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return _file_sha256_cached(str(path), st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=64)
def _file_sha256_cached(path: str, _mtime: int, _size: int) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_version(region: dict[str, Any]) -> str:
    """Версия входных данных региона: конфиг региона + бюллетени + манифест рядов точек."""
    from ml.config import BULLETIN_DIR, POINTS_DIR

    return "d-" + short_hash(
        region,
        file_sha256(BULLETIN_DIR / "depths_2026.csv"),
        file_sha256(BULLETIN_DIR / "levels_2026.csv"),
        file_sha256(POINTS_DIR / "manifest.json"),
        length=12,
    )


def active_model_version() -> str | None:
    try:
        from ml.forecast_model import load_v3_bundle

        return load_v3_bundle()[1]
    except (FileNotFoundError, ValueError, OSError):
        return None


def region_rivers(region: dict[str, Any]) -> list[str]:
    rivers = list(region.get("rivers") or [])
    for node in region.get("nodes", []):
        r = str(node.get("river", ""))
        if r and r not in rivers:
            rivers.append(r)
    return rivers


def validate_scope(region: dict[str, Any], river: str | None = None, node_id: str | None = None) -> None:
    if river is not None and river not in region_rivers(region):
        raise OpsError(
            422,
            "invalid_scope",
            f"Река '{river[:64]}' не относится к региону '{region['region_id']}' (допустимо: {', '.join(region_rivers(region))})",
        )
    if node_id is not None:
        node = next((n for n in region.get("nodes", []) if n["id"] == node_id), None)
        if node is None:
            raise OpsError(422, "invalid_scope", f"Узел '{node_id[:64]}' не найден в регионе '{region['region_id']}'")
        if river is not None and node.get("river") != river:
            raise OpsError(422, "invalid_scope", f"Узел '{node_id[:64]}' не на реке '{river[:64]}'")


FLEET_TYPE_BY_MEASURE = {
    "ACCELERATE_RIVER": "RIVER_STANDARD",
    "PARTIAL_LOAD": "RIVER_STANDARD",
    "LIGHTERAGE": "LIGHTERAGE_BARGE",
    "WINTER_ROAD": "WINTER_ROAD",
    "AVIATION_LAST_RESORT": "AVIATION_AN26",
}


def display_profile(fleet_item: dict[str, Any]) -> str | None:
    """SVG-профиль фронта по типу и названию флота из справочника (без угадывания по категории груза)."""
    ftype = str(fleet_item.get("type"))
    name = str(fleet_item.get("name", "")).lower()
    if ftype == "RIVER_STANDARD":
        if "толкач" in name:
            return "pusherBarge"
        if "танкер" in name and "сухогруз" not in name:
            return "tanker"
        return "dryCargo"
    return {"LIGHTERAGE_BARGE": "barge", "WINTER_ROAD": "truck", "AVIATION_AN26": "an26"}.get(ftype)


def average_load_pct(tons: float, capacity_tons: float | None, voyages: int | None) -> float | None:
    """100·tons/(capacity·voyages); null при неизвестной вместимости/рейсах. >100% (кроме округления) — ошибка данных."""
    if not capacity_tons or not voyages or capacity_tons <= 0 or voyages <= 0:
        return None
    pct = 100.0 * float(tons) / (float(capacity_tons) * int(voyages))
    if pct > 100.0 + 1e-6:
        raise ValueError(f"Средняя загрузка {pct:.3f}% > 100%: несогласованы тоннаж, вместимость и число рейсов")
    return round(pct, 6)
