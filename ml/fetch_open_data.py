"""Download and validate GloFAS v4, ERA5, and ERA5-Land point series.

GloFAS ``river_discharge`` is the default v4 seamless/consolidated product. The
Flood API has no ``models`` selector; ensemble statistics are forecast-only and
are intentionally not requested for historical data. ERA5 supplies daily
weather and ERA5-Land supplies snow at 00:00 UTC.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import requests

from ml.config import DATA_DIR, POINTS_DIR

FLOOD_API_URL = "https://flood-api.open-meteo.com/v1/flood"
ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"
POINTS_PATH = DATA_DIR / "hydro_points.json"
MANIFEST_PATH = POINTS_DIR / "manifest.json"
RAW_DIR = POINTS_DIR / "_raw"

START_DATE = "1996-01-01"  # GloFAS consolidated discharge is null before 1997 (F8); 1996 gives lag history
ERA5_GRID_DEG = 0.25  # requests are snapped to the ERA5 grid so neighbouring points share one cached series
SNOW_WINDOW_MMDD = ("04-10", "04-16")  # ERA5-Land snow only around the seasonal issue date (15 Apr), basin points only
SNOW_YEARS = range(1997, 2027)
END_DATE = "2026-11-30"
TIMEZONE = "GMT"
SNAP_START_DATE = "2024-06-01"
SNAP_END_DATE = "2024-09-01"
SNAP_OFFSETS = (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15)
CHUNK_YEARS = 10
REQUEST_TIMEOUT_SEC = 120
MAX_RETRIES = 4
MAX_RATE_LIMIT_WAITS = 150  # 429: Open-Meteo hourly/daily quota; wait up to ~2.7 h before giving up
RETRY_BACKOFF_SEC = 2.0
RATE_LIMIT_RETRY_SEC = 65.0
REQUEST_PAUSE_SEC = 1.0
MAX_MISSING_FRACTION = 0.05

CSV_COLUMNS = (
    "date",
    "river_discharge_m3s",
    "temperature_2m_mean_c",
    "precipitation_sum_mm",
    "snowfall_sum_cm",
    "wind_speed_10m_max_ms",
    "wind_gusts_10m_max_ms",
    "wind_direction_10m_dominant_deg",
    "snow_depth_m",
    "swe_mm",
)
DAILY_VARIABLES = (
    "temperature_2m_mean",
    "precipitation_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
)
# Basin points feed only the seasonal layer (snow, precipitation, temperature); wind is not needed there,
# so they request fewer variables to save Open-Meteo quota (weight grows with the number of variables).
BASIN_DAILY_VARIABLES = (
    "temperature_2m_mean",
    "precipitation_sum",
    "snowfall_sum",
)
WIND_COLUMNS = {"wind_speed_10m_max_ms", "wind_gusts_10m_max_ms", "wind_direction_10m_dominant_deg"}
DAILY_OUTPUT_COLUMNS = {
    "temperature_2m_mean": "temperature_2m_mean_c",
    "precipitation_sum": "precipitation_sum_mm",
    "snowfall_sum": "snowfall_sum_cm",
    "wind_speed_10m_max": "wind_speed_10m_max_ms",
    "wind_gusts_10m_max": "wind_gusts_10m_max_ms",
    "wind_direction_10m_dominant": "wind_direction_10m_dominant_deg",
}
PHYSICAL_RANGES = {
    "river_discharge_m3s": (0.0, 200_000.0),
    "temperature_2m_mean_c": (-100.0, 60.0),
    "precipitation_sum_mm": (0.0, 2_000.0),
    "snowfall_sum_cm": (0.0, 1_000.0),
    "wind_speed_10m_max_ms": (0.0, 150.0),
    "wind_gusts_10m_max_ms": (0.0, 180.0),
    "wind_direction_10m_dominant_deg": (0.0, 360.0),
    "snow_depth_m": (0.0, 20.0),
    "swe_mm": (0.0, 5_000.0),
}

# Legacy training still imports these station definitions and its old CSV validator.
STATIONS: dict[str, dict[str, Any]] = {
    "yana_nizhneyansk": {
        "weather_coords": (71.4406, 136.1469),
        "river_coords": (71.2906, 135.9469),
        "node_aliases": ["yana_bar"],
        "min_peak_discharge": 1000.0,
    },
    "indigirka_belaya_gora": {
        "weather_coords": (68.5375, 146.1933),
        "river_coords": (68.5375, 146.0933),
        "node_aliases": ["indigirka_sypnoy"],
        "min_peak_discharge": 1500.0,
    },
    "evenkia_tura": {
        "weather_coords": (64.2833, 100.2167),
        "river_coords": (64.2833, 100.2167),
        "node_aliases": ["evenkia_tura"],
        "min_peak_discharge": 500.0,
    },
}

class DailyQuotaExceeded(RuntimeError):
    """Open-Meteo daily request limit is exhausted; waiting minutes will not help."""


JsonFetcher = Callable[[requests.Session, str, dict[str, Any]], Any]


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dates(start: str = START_DATE, end: str = END_DATE) -> Iterable[str]:
    current = date.fromisoformat(start)
    last = date.fromisoformat(end)
    while current <= last:
        yield current.isoformat()
        current += timedelta(days=1)


def _chunks(start: str = START_DATE, end: str = END_DATE) -> Iterable[tuple[str, str]]:
    current = date.fromisoformat(start)
    last = date.fromisoformat(end)
    while current <= last:
        chunk_end = min(date(current.year + CHUNK_YEARS - 1, 12, 31), last)
        yield current.isoformat(), chunk_end.isoformat()
        current = chunk_end + timedelta(days=1)


def fetch_json_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
) -> Any:
    """GET JSON with retries only for transient network and HTTP failures."""
    last_error: Exception | None = None
    rate_waits = 0
    attempt = 0
    while attempt < MAX_RETRIES:
        attempt += 1
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT_SEC)
            if response.status_code == 429 and "daily" in response.text.lower():
                raise DailyQuotaExceeded(
                    "Open-Meteo: исчерпан ДНЕВНОЙ лимит запросов (Daily API request limit exceeded). "
                    "Скачанное сохранено в data/raw_cache/points/_raw; перезапустите ту же команду "
                    "после сброса лимита (00:00 UTC) или из другой сети — загрузка продолжится с места остановки."
                )
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(
                    f"HTTP {response.status_code}: {response.text[:200]}",
                    response=response,
                )
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(f"Open-Meteo error: {payload.get('reason', payload)}")
            return payload
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            last_error = exc
            status = exc.response.status_code if isinstance(exc, requests.HTTPError) and exc.response is not None else None
            if status is not None and status not in {429, 500, 502, 503, 504}:
                raise
            if status == 429 and rate_waits < MAX_RATE_LIMIT_WAITS:
                rate_waits += 1
                attempt -= 1  # quota waits do not consume transient-error attempts
                print(f"  429 quota wait {rate_waits}/{MAX_RATE_LIMIT_WAITS}; sleep {RATE_LIMIT_RETRY_SEC:g}s", flush=True)
                time.sleep(RATE_LIMIT_RETRY_SEC)
                continue
            if attempt == MAX_RETRIES:
                break
            wait_sec = RETRY_BACKOFF_SEC * (2 ** (attempt - 1))
            print(f"  Retry {attempt}/{MAX_RETRIES - 1} after {exc}; sleep {wait_sec:g}s", flush=True)
            time.sleep(wait_sec)
    raise RuntimeError(f"Failed to fetch {url} after {MAX_RETRIES} attempts: {last_error}")


def _cache_path(
    raw_dir: Path,
    kind: str,
    url: str,
    params: dict[str, Any],
) -> Path:
    prepared_url = requests.Request("GET", url, params=params).prepare().url or url
    digest = hashlib.sha256(prepared_url.encode("utf-8")).hexdigest()[:16]
    start = str(params.get("start_date", "snap")).replace("-", "")
    end = str(params.get("end_date", "snap")).replace("-", "")
    return raw_dir / f"{kind}_{start}_{end}_{digest}.json"


def _cached_fetch_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    raw_dir: Path,
    kind: str,
    force: bool,
) -> Any:
    path = _cache_path(raw_dir, kind, url, params)
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))
    payload = fetch_json_with_retry(session, url, params)
    _atomic_write_json(path, payload)
    time.sleep(REQUEST_PAUSE_SEC)
    return payload


def _finite_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def wind_to_ms(value: Any, unit: str | None) -> float | None:
    """Convert Open-Meteo wind values to m/s; reject unknown units."""
    number = _finite_or_none(value)
    if number is None:
        return None
    normalized = (unit or "").strip().lower().replace(" ", "")
    if normalized in {"m/s", "ms", "mps"}:
        return number
    if normalized in {"km/h", "kmh", "kph", "km/hour"}:
        return number / 3.6
    raise ValueError(f"Unsupported wind unit: {unit!r}")


def parse_flood_payload(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    daily = payload.get("daily") or {}
    times = daily.get("time") or []
    values = daily.get("river_discharge") or []
    if len(times) != len(values):
        raise ValueError("GloFAS time/value length mismatch")
    unit = (payload.get("daily_units") or {}).get("river_discharge", "m³/s")
    if unit not in {"m³/s", "m3/s", "m^3/s"}:
        raise ValueError(f"Unexpected discharge unit: {unit!r}")
    return {
        timestamp: {"river_discharge_m3s": _finite_or_none(values[index])}
        for index, timestamp in enumerate(times)
    }


def parse_era5_daily_payload(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map an ERA5 daily response to the v3 CSV schema, normalizing wind to m/s."""
    daily = payload.get("daily") or {}
    units = payload.get("daily_units") or {}
    times = daily.get("time") or []
    present = [variable for variable in DAILY_VARIABLES if variable in daily]
    if not present:
        raise ValueError("ERA5 response has no daily variables")
    for variable in present:
        if len(daily.get(variable) or []) != len(times):
            raise ValueError(f"ERA5 time/value length mismatch for {variable}")
    rows: dict[str, dict[str, Any]] = {}
    for index, timestamp in enumerate(times):
        row: dict[str, Any] = {}
        for variable, output_column in DAILY_OUTPUT_COLUMNS.items():
            if variable not in present:
                continue
            value = daily[variable][index]
            if variable in {"wind_speed_10m_max", "wind_gusts_10m_max"}:
                row[output_column] = wind_to_ms(value, units.get(variable))
            else:
                row[output_column] = _finite_or_none(value)
        rows[timestamp] = row
    return rows


def _swe_to_mm(value: Any, unit: str | None) -> float | None:
    number = _finite_or_none(value)
    if number is None:
        return None
    normalized = (unit or "").strip().lower().replace(" ", "")
    if normalized in {"mm", "kg/m2", "kg/m²"}:
        return number
    if normalized in {"m", "meter", "metre"}:
        return number * 1000.0
    if normalized in {"cm", "centimeter", "centimetre"}:
        return number * 10.0
    raise ValueError(f"Unsupported snow-water-equivalent unit: {unit!r}")


def parse_era5_land_snow_payload(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Select the instantaneous 00:00 UTC snow depth and available SWE."""
    hourly = payload.get("hourly") or {}
    units = payload.get("hourly_units") or {}
    times = hourly.get("time") or []
    depth = hourly.get("snow_depth") or []
    swe = hourly.get("snow_depth_water_equivalent") or [None] * len(times)
    if len(depth) != len(times) or len(swe) != len(times):
        raise ValueError("ERA5-Land hourly time/value length mismatch")
    depth_unit = (units.get("snow_depth") or "m").lower()
    if depth_unit not in {"m", "meter", "metre"}:
        raise ValueError(f"Unexpected snow-depth unit: {depth_unit!r}")
    rows: dict[str, dict[str, Any]] = {}
    for index, timestamp in enumerate(times):
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if parsed.hour != 0 or parsed.minute != 0:
            continue
        rows[parsed.date().isoformat()] = {
            "snow_depth_m": _finite_or_none(depth[index]),
            "swe_mm": _swe_to_mm(swe[index], units.get("snow_depth_water_equivalent")),
        }
    return rows


def _search_glofas_grid(
    session: requests.Session,
    lat: float,
    lon: float,
    fetcher: JsonFetcher = fetch_json_with_retry,
) -> tuple[float, float, float]:
    """Return the cell with the greatest median discharge in a ±0.15° grid."""
    candidates = [
        (round(lat + dlat, 4), round(lon + dlon, 4))
        for dlat in SNAP_OFFSETS
        for dlon in SNAP_OFFSETS
    ]
    params = {
        "latitude": ",".join(f"{candidate[0]:.4f}" for candidate in candidates),
        "longitude": ",".join(f"{candidate[1]:.4f}" for candidate in candidates),
        "start_date": SNAP_START_DATE,
        "end_date": SNAP_END_DATE,
        "daily": "river_discharge",
        "timezone": TIMEZONE,
        "cell_selection": "nearest",
    }
    payload = fetcher(session, FLOOD_API_URL, params)
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(candidates):
        raise ValueError(f"GloFAS snapping returned {len(items)} cells for {len(candidates)} coordinates")

    best: tuple[float, float, float] | None = None
    best_median = -math.inf
    best_distance = math.inf
    cos_lat = math.cos(math.radians(lat))
    for (candidate_lat, candidate_lon), item in zip(candidates, items):
        values = [
            value
            for value in (
                _finite_or_none(raw)
                for raw in (item.get("daily", {}).get("river_discharge") or [])
            )
            if value is not None and value >= 0.0
        ]
        if not values:
            continue
        median = float(statistics.median(values))
        distance = (candidate_lat - lat) ** 2 + ((candidate_lon - lon) * cos_lat) ** 2
        if median > best_median + 1e-9 or (
            abs(best_median - median) <= 1e-9 and distance < best_distance
        ):
            best_median = median
            best_distance = distance
            best = (float(item.get("latitude", candidate_lat)), float(item.get("longitude", candidate_lon)), median)
    if best is None:
        raise RuntimeError(f"No valid GloFAS discharge cell within ±0.15° of ({lat}, {lon})")
    return best


def snap_to_river_cell(
    lat: float,
    lon: float,
    session: requests.Session | None = None,
    fetcher: JsonFetcher = fetch_json_with_retry,
) -> tuple[float, float]:
    """Snap to the nearby main-channel cell using summer median, not peak, discharge."""
    own_session = session is None
    active_session = requests.Session() if own_session else session
    try:
        snapped_lat, snapped_lon, median = _search_glofas_grid(active_session, lat, lon, fetcher)
        print(
            f"  Snap ({lat}, {lon}) -> ({snapped_lat}, {snapped_lon}); "
            f"2024 summer median Q={median:.2f} m3/s",
            flush=True,
        )
        return snapped_lat, snapped_lon
    finally:
        if own_session:
            active_session.close()


def _merge(target: dict[str, dict[str, Any]], source: dict[str, dict[str, Any]]) -> None:
    for timestamp, values in source.items():
        target.setdefault(timestamp, {}).update(values)


GLOFAS_CONSOLIDATED_START = "1997-01-01"  # Observed API coverage; 1984–1996 discharge is null.


def validate_rows(
    rows: list[dict[str, Any]],
    role: str,
    start: str = START_DATE,
    end: str = END_DATE,
) -> dict[str, Any]:
    """Validate exact daily coverage, missing fractions, units, and physical ranges."""
    expected_dates = list(_dates(start, end))
    if len(rows) != len(expected_dates):
        raise ValueError(f"Expected {len(expected_dates)} rows, got {len(rows)}")
    missing_counts = {column: 0 for column in CSV_COLUMNS[1:]}
    numeric_values: dict[str, list[float]] = {column: [] for column in CSV_COLUMNS[1:]}
    summer_discharge: list[float] = []

    for index, (row, expected) in enumerate(zip(rows, expected_dates)):
        timestamp = str(row.get("date", ""))
        if timestamp != expected:
            raise ValueError(f"Non-contiguous dates at row {index + 2}: expected {expected}, got {timestamp!r}")
        for column in CSV_COLUMNS[1:]:
            value = _finite_or_none(row.get(column))
            if value is None:
                missing_counts[column] += 1
                continue
            lower, upper = PHYSICAL_RANGES[column]
            if not lower <= value <= upper:
                raise ValueError(f"{column}={value} outside [{lower}, {upper}] on {timestamp}")
            numeric_values[column].append(value)
            if column == "river_discharge_m3s" and 6 <= date.fromisoformat(timestamp).month <= 9:
                summer_discharge.append(value)

    missing_fraction = {
        column: round(count / len(rows), 6) for column, count in missing_counts.items()
    }
    sparse = {"swe_mm", "snow_depth_m", "river_discharge_m3s"}
    if role == "gauge":
        sparse |= set(CSV_COLUMNS[2:])
    if role == "basin":
        sparse |= WIND_COLUMNS
    for column, fraction in missing_fraction.items():
        if column in sparse:
            continue
        if fraction > MAX_MISSING_FRACTION:
            raise ValueError(f"{column} missing fraction {fraction:.3%} exceeds {MAX_MISSING_FRACTION:.1%}")
    consolidated_rows = [
        row for row, timestamp in zip(rows, expected_dates) if timestamp >= GLOFAS_CONSOLIDATED_START
    ]
    consolidated_missing = sum(
        _finite_or_none(row.get("river_discharge_m3s")) is None for row in consolidated_rows
    )
    consolidated_missing_fraction = (
        consolidated_missing / len(consolidated_rows) if consolidated_rows else 0.0
    )
    if role != "basin" and consolidated_missing_fraction > MAX_MISSING_FRACTION:
        raise ValueError(
            f"river_discharge_m3s missing fraction since {GLOFAS_CONSOLIDATED_START} "
            f"is {consolidated_missing_fraction:.3%}, above {MAX_MISSING_FRACTION:.1%}"
        )
    if role != "basin" and not numeric_values["river_discharge_m3s"]:
        raise ValueError("No valid river discharge values")
    for column in CSV_COLUMNS[2:]:
        if column in sparse:
            continue
        if not numeric_values[column]:
            raise ValueError(f"No valid {column} values")

    return {
        "rows": len(rows),
        "start_date": expected_dates[0],
        "end_date": expected_dates[-1],
        "missing_fraction": missing_fraction,
        "glofas_consolidated_start": GLOFAS_CONSOLIDATED_START,
        "glofas_missing_fraction_since_1997": round(consolidated_missing_fraction, 6),
        "summer_median_discharge_m3s": (
            round(float(statistics.median(summer_discharge)), 3) if summer_discharge else None
        ),
        "wind_speed_unit": "m/s",
        "snow_aggregation": "ERA5-Land instantaneous value at 00:00 UTC",
        "validation": "ok",
    }


def validate_point_csv(
    csv_path: Path,
    role: str,
    start: str = START_DATE,
    end: str = END_DATE,
) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or []) != CSV_COLUMNS:
            raise ValueError(f"{csv_path.name}: invalid columns {reader.fieldnames}")
        rows = list(reader)
    return validate_rows(rows, role, start, end)


def _write_point_csv(path: Path, rows_by_date: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for timestamp in _dates():
            row = {"date": timestamp}
            values = rows_by_date.get(timestamp, {})
            for column in CSV_COLUMNS[1:]:
                value = values.get(column)
                row[column] = "" if value is None else value
            writer.writerow(row)
    temporary.replace(path)


def _url_templates() -> dict[str, str]:
    flood = (
        f"{FLOOD_API_URL}?latitude={{snapped_lat}}&longitude={{snapped_lon}}"
        f"&daily=river_discharge&start_date={START_DATE}&end_date={END_DATE}"
        "&timezone=GMT&cell_selection=nearest"
    )
    daily = (
        f"{ARCHIVE_API_URL}?latitude={{lat}}&longitude={{lon}}"
        f"&daily={','.join(DAILY_VARIABLES)}&start_date={{chunk_start}}&end_date={{chunk_end}}"
        "&wind_speed_unit=ms&timezone=GMT&models=era5&cell_selection=nearest"
    )
    snow = (
        f"{ARCHIVE_API_URL}?latitude={{lat}}&longitude={{lon}}"
        "&hourly=snow_depth,snow_depth_water_equivalent"
        "&start_date={chunk_start}&end_date={chunk_end}&timezone=GMT&models=era5_land&cell_selection=nearest"
    )
    return {
        "glofas_v4_consolidated": flood,
        "era5_daily": daily,
        "era5_land_snow_hourly": snow,
    }


def _manifest_entry(
    point: dict[str, Any],
    csv_path: Path,
    validation: dict[str, Any],
) -> dict[str, Any]:
    return {
        "point_id": point["point_id"],
        "role": point["role"],
        "river": point["river"],
        "requested_lat": point["lat"],
        "requested_lon": point["lon"],
        "snapped_lat": point.get("snapped_lat"),
        "snapped_lon": point.get("snapped_lon"),
        "csv": csv_path.name,
        "sha256": _sha256(csv_path),
        "url_templates": _url_templates(),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": {
            "discharge": "GloFAS v4 seamless/consolidated river_discharge; no ensemble",
            "daily_weather": "era5",
            "daily_weather_variables": list(
                BASIN_DAILY_VARIABLES if point["role"] == "basin" else DAILY_VARIABLES
            ) if point["role"] != "gauge" else [],
            "snow": "era5_land",
        },
        "swe_note": (
            "Open-Meteo may return snow_depth_water_equivalent with unit 'undefined' and nulls; "
            "undefined values are kept missing rather than assigned an invented unit."
        ),
        **validation,
    }


def fetch_point(
    point: dict[str, Any],
    session: requests.Session,
    force: bool = False,
    existing_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    point_id = point["point_id"]
    role = point["role"]
    output_path = POINTS_DIR / f"{point_id}.csv"
    if output_path.exists() and existing_entry and not force:
        validation = validate_point_csv(output_path, role)
        point["snapped_lat"] = existing_entry.get("snapped_lat")
        point["snapped_lon"] = existing_entry.get("snapped_lon")
        return _manifest_entry(point, output_path, validation)

    raw_dir = RAW_DIR / point_id
    lat = float(point["lat"])
    lon = float(point["lon"])
    river_lat = float(point.get("river_lat", lat))
    river_lon = float(point.get("river_lon", lon))
    rows_by_date: dict[str, dict[str, Any]] = {}

    if role in {"segment", "gauge"}:
        if force or point.get("snapped_lat") is None or point.get("snapped_lon") is None:
            def snap_fetcher(active_session: requests.Session, url: str, params: dict[str, Any]) -> Any:
                return _cached_fetch_json(active_session, url, params, raw_dir, "snap", force)

            snapped_lat, snapped_lon = snap_to_river_cell(river_lat, river_lon, session, snap_fetcher)
            point["snapped_lat"] = snapped_lat
            point["snapped_lon"] = snapped_lon
        params = {
            "latitude": point["snapped_lat"],
            "longitude": point["snapped_lon"],
            "daily": "river_discharge",
            "start_date": START_DATE,
            "end_date": END_DATE,
            "timezone": TIMEZONE,
            "cell_selection": "nearest",
        }
        payload = _cached_fetch_json(session, FLOOD_API_URL, params, raw_dir, "glofas", force)
        _merge(rows_by_date, parse_flood_payload(payload))

    era5_lat = round(round(lat / ERA5_GRID_DEG) * ERA5_GRID_DEG, 4)
    era5_lon = round(round(lon / ERA5_GRID_DEG) * ERA5_GRID_DEG, 4)
    point["era5_lat"], point["era5_lon"] = era5_lat, era5_lon
    shared_raw = RAW_DIR / "_era5_cells"
    if role in {"segment", "basin"}:
        for chunk_start, chunk_end in _chunks():
            daily_params = {
                "latitude": era5_lat,
                "longitude": era5_lon,
                "daily": ",".join(BASIN_DAILY_VARIABLES if role == "basin" else DAILY_VARIABLES),
                "start_date": chunk_start,
                "end_date": chunk_end,
                "wind_speed_unit": "ms",
                "timezone": TIMEZONE,
                "models": "era5",
                "cell_selection": "nearest",
            }
            daily_payload = _cached_fetch_json(
                session, ARCHIVE_API_URL, daily_params, shared_raw, "era5_daily", force
            )
            _merge(rows_by_date, parse_era5_daily_payload(daily_payload))

    if role == "basin":
        for year in SNOW_YEARS:
            snow_params = {
                "latitude": era5_lat,
                "longitude": era5_lon,
                "hourly": "snow_depth,snow_depth_water_equivalent",
                "start_date": f"{year}-{SNOW_WINDOW_MMDD[0]}",
                "end_date": f"{year}-{SNOW_WINDOW_MMDD[1]}",
                "timezone": TIMEZONE,
                "models": "era5_land",
                "cell_selection": "nearest",
            }
            snow_payload = _cached_fetch_json(
                session, ARCHIVE_API_URL, snow_params, shared_raw, "era5_land_snow", force
            )
            _merge(rows_by_date, parse_era5_land_snow_payload(snow_payload))

    # fill the full date grid so CSVs stay contiguous (missing values stay empty)
    for day in _dates():
        rows_by_date.setdefault(day, {"date": day})

    _write_point_csv(output_path, rows_by_date)
    validation = validate_point_csv(output_path, role)
    return _manifest_entry(point, output_path, validation)


def _load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        return {"schema_version": "3.0", "points": {}}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def main(points: str | None = None, force: bool = False, jobs: int = 2) -> int:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if not 1 <= jobs <= 8:
        raise ValueError("jobs must be between 1 and 8")
    registry = json.loads(POINTS_PATH.read_text(encoding="utf-8"))
    selected_ids = set(points.split(",")) if points else None
    targets = [
        point for point in registry["points"]
        if selected_ids is None or point["point_id"] in selected_ids
    ]
    if selected_ids is not None:
        found = {point["point_id"] for point in targets}
        unknown = sorted(selected_ids - found)
        if unknown:
            raise ValueError(f"Unknown point ids: {', '.join(unknown)}")

    POINTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()
    manifest.setdefault("schema_version", "3.0")
    manifest.setdefault("points", {})
    manifest["period"] = {"start_date": START_DATE, "end_date": END_DATE}
    manifest["csv_columns"] = list(CSV_COLUMNS)

    import threading

    quota_exhausted = threading.Event()

    def work(point: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        point_id = point["point_id"]
        if quota_exhausted.is_set():
            raise DailyQuotaExceeded("пропущено: дневной лимит Open-Meteo исчерпан")
        print(f"Fetching {point_id} ({point['role']})", flush=True)
        worker_point = point.copy()
        with requests.Session() as session:
            session.headers["User-Agent"] = "severny-zavoz-ai/3.0 (open-data research)"
            entry = fetch_point(
                worker_point,
                session,
                force=force,
                existing_entry=manifest["points"].get(point_id),
            )
        return worker_point, entry

    errors: list[str] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        future_points = {executor.submit(work, point): point for point in targets}
        for future in as_completed(future_points):
            source_point = future_points[future]
            try:
                point, entry = future.result()
            except DailyQuotaExceeded as exc:
                quota_exhausted.set()
                message = f"{source_point['point_id']}: {exc}"
                errors.append(message)
                print(f"ERROR {message}", flush=True)
                continue
            except Exception as exc:
                message = f"{source_point['point_id']}: {exc}"
                errors.append(message)
                print(f"ERROR {message}", flush=True)
                continue
            completed += 1
            point_id = point["point_id"]
            manifest["points"][point_id] = entry
            manifest["points"] = dict(sorted(manifest["points"].items()))
            manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
            _atomic_write_json(MANIFEST_PATH, manifest)

            current_registry = json.loads(POINTS_PATH.read_text(encoding="utf-8"))
            for current_point in current_registry["points"]:
                if current_point["point_id"] == point_id:
                    current_point["snapped_lat"] = point.get("snapped_lat")
                    current_point["snapped_lon"] = point.get("snapped_lon")
                    break
            _atomic_write_json(POINTS_PATH, current_registry)
            print(
                f"[{completed}/{len(targets)}] OK {point_id}: rows={entry['rows']}, "
                f"summer median Q={entry['summer_median_discharge_m3s']}, "
                f"missing since 1997={entry['glofas_missing_fraction_since_1997']:.2%}",
                flush=True,
            )
    if quota_exhausted.is_set():
        print(
            "\nСТОП: дневной лимит Open-Meteo исчерпан. Готово точек в этом запуске: "
            f"{completed}/{len(targets)}. Перезапустите ту же команду после 03:00 МСК (00:00 UTC) "
            "или из другой сети/IP — уже скачанные куски не перекачиваются.",
            flush=True,
        )
        return 3
    if errors:
        raise RuntimeError("Some points failed:\n" + "\n".join(errors))
    return 0


def validate_station_csv(
    csv_path: Path,
    min_peak_discharge: float = 500.0,
) -> dict[str, Any]:
    """Legacy validator for old ``*_2015_2026.csv`` files used by train_forecast."""
    required = ("river_discharge", "temperature_2m_mean", "precipitation_sum", "wind_speed_10m_max")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(column not in rows[0] for column in required):
        raise ValueError(f"{csv_path.name}: missing legacy columns or empty dataset")
    discharge = [_finite_or_none(row.get("river_discharge")) for row in rows]
    valid_discharge = [value for value in discharge if value is not None]
    if not valid_discharge or max(valid_discharge) < min_peak_discharge:
        raise ValueError(f"{csv_path.name}: GloFAS river-snapping sanity gate failed")
    for row in rows:
        for column in required:
            if _finite_or_none(row.get(column)) is None:
                raise ValueError(f"{csv_path.name}: missing/non-finite {column}")
    summer = [
        value
        for row, value in zip(rows, discharge)
        if value is not None and 6 <= date.fromisoformat(row["date"]).month <= 9
    ]
    return {
        "file": csv_path.name,
        "rows": len(rows),
        "min_date": rows[0]["date"],
        "max_date": rows[-1]["date"],
        "null_count": 0,
        "max_discharge_m3s": round(max(valid_discharge), 2),
        "summer_median_discharge_m3s": round(float(statistics.median(summer)), 2) if summer else 0.0,
        "wind_unit": "ms",
        "glofas_snapping_ok": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch v3 Open-Meteo point series into data/raw_cache/points.")
    parser.add_argument("--points", help="Comma-separated point ids; default is every registry point.")
    parser.add_argument("--force", action="store_true", help="Redownload raw responses and rebuild selected CSV files.")
    parser.add_argument("--jobs", type=int, default=2, help="Concurrent points to download (1–8, default 2).")
    arguments = parser.parse_args()
    raise SystemExit(main(points=arguments.points, force=arguments.force, jobs=arguments.jobs))
