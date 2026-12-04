"""Fetch and cache daily Open-Meteo Flood and Historical Weather data for 3 Arctic stations."""

from __future__ import annotations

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

STATIONS: dict[str, tuple[float, float]] = {
    "yana_nizhneyansk": (71.4406, 136.1469),
    "indigirka_belaya_gora": (68.5375, 146.1933),
    "evenkia_tura": (64.2833, 100.2167),
}

REQUEST_TIMEOUT_SEC = 60
MAX_RETRIES = 4
RETRY_BACKOFF_SEC = 5


def fetch_json_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
) -> dict[str, Any]:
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


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    output_dir = repo_root / "data" / "raw_cache"
    output_dir.mkdir(parents=True, exist_ok=True)

    with requests.Session() as session:
        for station_id, (lat, lon) in STATIONS.items():
            print(f"Fetching {station_id} ({lat}, {lon})...")
            flood_df = fetch_flood_df(session, lat, lon)
            time.sleep(1)
            weather_df = fetch_weather_df(session, lat, lon)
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
            print(
                f"  Saved {out_path} | rows: {len(merged_df)} | "
                f"dates: {min_date} .. {max_date}"
            )


if __name__ == "__main__":
    main()