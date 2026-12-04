"""Fetch and cache daily Open-Meteo Flood and Historical Weather data for 3 Arctic stations."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

FLOOD_API_URL = "https://flood-api.open-meteo.com/v1/flood"
ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2015-01-01"
END_DATE = "2026-10-15"
TIMEZONE = "GMT"

SNAP_START_DATE = "2024-06-01"
SNAP_END_DATE = "2024-09-01"
SNAP_OFFSETS_PRIMARY = [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]
SNAP_OFFSETS_EXTENDED = [-0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
MIN_MAIN_CHANNEL_DISCHARGE = 1000.0

# Original station coordinates are used for weather (Open-Meteo Archive);
# river_coords are snapped to the GloFAS (0.05 deg) main river channel cell
# so repeat runs are instant without extra API calls.
STATIONS: dict[str, dict[str, tuple[float, float] | None]] = {
    "yana_nizhneyansk": {
        "weather_coords": (71.4406, 136.1469),
        "river_coords": (71.2906, 135.9469),  # GloFAS main Yana channel cell (71.275, 135.925)
    },
    "indigirka_belaya_gora": {
        "weather_coords": (68.5375, 146.1933),
        "river_coords": (68.5375, 146.0933),  # GloFAS main Indigirka channel cell (68.525, 146.075)
    },
    "evenkia_tura": {
        "weather_coords": (64.2833, 100.2167),
        "river_coords": (64.2833, 100.2167),  # GloFAS main N. Tunguska cell at Tura (64.275, 100.225)
    },
}

REQUEST_TIMEOUT_SEC = 60
MAX_RETRIES = 4
RETRY_BACKOFF_SEC = 5


def fetch_json_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
) -> Any:
    """Perform a GET request with simple retry and backoff on timeout or transient errors."""
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT_SEC)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(
                    f"HTTP {response.status_code}: {response.text[:200]}",
                    response=response,
                )
            response.raise_for_status()
            return response.json()
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            last_error = exc
            if attempt == MAX_RETRIES:
                break
            wait_sec = RETRY_BACKOFF_SEC * attempt
            print(
                f"  [retry {attempt}/{MAX_RETRIES - 1}] {url} failed ({exc}); "
                f"waiting {wait_sec}s..."
            )
            time.sleep(wait_sec)
    raise RuntimeError(f"Failed to fetch {url} after {MAX_RETRIES} attempts: {last_error}")


def _search_glofas_grid(
    session: requests.Session,
    lat: float,
    lon: float,
    offsets: list[float],
    batch_size: int = 49,
) -> tuple[float, float, float]:
    """Query GloFAS peak discharge over a grid of offsets and return (best_lat, best_lon, peak)."""
    candidates = [
        (round(lat + dlat, 4), round(lon + dlon, 4))
        for dlat in offsets
        for dlon in offsets
    ]
    cos_lat = math.cos(math.radians(lat))

    best_lat, best_lon = lat, lon
    best_peak = -1.0
    best_dist_sq = float("inf")

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        params = {
            "latitude": ",".join(f"{c[0]:.4f}" for c in batch),
            "longitude": ",".join(f"{c[1]:.4f}" for c in batch),
            "start_date": SNAP_START_DATE,
            "end_date": SNAP_END_DATE,
            "daily": "river_discharge",
            "timezone": TIMEZONE,
        }
        payload = fetch_json_with_retry(session, FLOOD_API_URL, params)
        items = payload if isinstance(payload, list) else [payload]

        for (cand_lat, cand_lon), item in zip(batch, items):
            values = [
                v for v in (item.get("daily", {}).get("river_discharge") or []) if v is not None
            ]
            peak = max(values) if values else 0.0
            dist_sq = (cand_lat - lat) ** 2 + ((cand_lon - lon) * cos_lat) ** 2
            if peak > best_peak + 1e-6 or (abs(peak - best_peak) <= 1e-6 and dist_sq < best_dist_sq):
                best_peak = peak
                best_lat, best_lon = cand_lat, cand_lon
                best_dist_sq = dist_sq

        if start + batch_size < len(candidates):
            time.sleep(0.5)

    return best_lat, best_lon, best_peak


def snap_to_river_cell(
    lat: float,
    lon: float,
    session: requests.Session | None = None,
    min_peak_discharge: float = MIN_MAIN_CHANNEL_DISCHARGE,
) -> tuple[float, float]:
    """Find the nearby GloFAS grid cell with maximum summer peak river_discharge.

    Searches offsets [-0.15..+0.15] (0.05 deg step) around (lat, lon) over 2024-06-01..2024-09-01.
    If the main river channel is not yet reached (peak < min_peak_discharge, e.g. at high Arctic
    latitudes where 0.15 deg longitude is only ~5 km), automatically widens to [-0.25..+0.25].
    """
    own_session = session is None
    active_session = requests.Session() if own_session else session
    try:
        best_lat, best_lon, best_peak = _search_glofas_grid(
            active_session, lat, lon, SNAP_OFFSETS_PRIMARY
        )
        if best_peak < min_peak_discharge:
            best_lat, best_lon, best_peak = _search_glofas_grid(
                active_session, lat, lon, SNAP_OFFSETS_EXTENDED
            )
        print(
            f"  [snap_to_river_cell] ({lat}, {lon}) -> ({best_lat}, {best_lon}) | "
            f"2024 summer peak river_discharge = {best_peak:.2f} m3/s"
        )
        return best_lat, best_lon
    finally:
        if own_session:
            active_session.close()


def fetch_flood_df(session: requests.Session, lat: float, lon: float) -> pd.DataFrame:
    """Fetch daily river_discharge from Open-Meteo Flood API."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": "river_discharge",
        "timezone": TIMEZONE,
    }
    payload = fetch_json_with_retry(session, FLOOD_API_URL, params)
    daily = payload["daily"]
    return pd.DataFrame(
        {
            "date": daily["time"],
            "river_discharge": daily["river_discharge"],
        }
    )


def fetch_weather_df(session: requests.Session, lat: float, lon: float) -> pd.DataFrame:
    """Fetch daily temperature, precipitation, and max wind speed from Open-Meteo Archive API."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": "temperature_2m_mean,precipitation_sum,wind_speed_10m_max",
        "timezone": TIMEZONE,
    }
    payload = fetch_json_with_retry(session, ARCHIVE_API_URL, params)
    daily = payload["daily"]
    return pd.DataFrame(
        {
            "date": daily["time"],
            "temperature_2m_mean": daily["temperature_2m_mean"],
            "precipitation_sum": daily["precipitation_sum"],
            "wind_speed_10m_max": daily["wind_speed_10m_max"],
        }
    )


def main(resnap: bool = False) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    output_dir = repo_root / "data" / "raw_cache"
    output_dir.mkdir(parents=True, exist_ok=True)

    with requests.Session() as session:
        for station_id, cfg in STATIONS.items():
            weather_lat, weather_lon = cfg["weather_coords"]  # type: ignore[misc]
            river_coords = cfg.get("river_coords")
            if resnap or river_coords is None:
                river_lat, river_lon = snap_to_river_cell(weather_lat, weather_lon, session=session)
                time.sleep(1)
            else:
                river_lat, river_lon = river_coords

            print(
                f"Fetching {station_id} | weather=({weather_lat}, {weather_lon}) | "
                f"glofas_river=({river_lat}, {river_lon})..."
            )
            flood_df = fetch_flood_df(session, river_lat, river_lon)
            time.sleep(1)
            weather_df = fetch_weather_df(session, weather_lat, weather_lon)
            time.sleep(1)

            merged_df = (
                pd.merge(flood_df, weather_df, on="date", how="outer")
                .sort_values("date")
                .reset_index(drop=True)
            )

            out_path = output_dir / f"{station_id}_2015_2026.csv"
            merged_df.to_csv(out_path, index=False)

            min_date = merged_df["date"].min()
            max_date = merged_df["date"].max()
            nan_count = int(merged_df.isna().sum().sum())
            max_q = float(merged_df["river_discharge"].max())
            mean_q = float(merged_df["river_discharge"].mean())
            print(
                f"  Saved {out_path} | rows: {len(merged_df)} | NaN: {nan_count} | "
                f"dates: {min_date} .. {max_date} | "
                f"river_discharge max={max_q:.2f}, mean={mean_q:.2f} m3/s"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch Open-Meteo Flood & Archive CSV caches.")
    parser.add_argument(
        "--resnap",
        action="store_true",
        help="Re-run snap_to_river_cell() instead of using cached river_coords in STATIONS.",
    )
    args = parser.parse_args()
    main(resnap=args.resnap)
