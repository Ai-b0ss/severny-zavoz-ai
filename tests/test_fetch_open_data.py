from __future__ import annotations

import copy

import pytest

from ml import fetch_open_data as fetch


def _daily_payload(wind_unit: str = "m/s") -> dict:
    return {
        "daily_units": {
            "temperature_2m_mean": "°C",
            "precipitation_sum": "mm",
            "snowfall_sum": "cm",
            "wind_speed_10m_max": wind_unit,
            "wind_gusts_10m_max": wind_unit,
            "wind_direction_10m_dominant": "°",
        },
        "daily": {
            "time": ["2020-01-01", "2020-01-02"],
            "temperature_2m_mean": [-20.0, -21.0],
            "precipitation_sum": [1.2, 0.0],
            "snowfall_sum": [0.7, None],
            "wind_speed_10m_max": [36.0, 18.0],
            "wind_gusts_10m_max": [72.0, 36.0],
            "wind_direction_10m_dominant": [180, 270],
        },
    }


def _valid_row(timestamp: str) -> dict:
    return {
        "date": timestamp,
        "river_discharge_m3s": 10.0,
        "temperature_2m_mean_c": -10.0,
        "precipitation_sum_mm": 1.0,
        "snowfall_sum_cm": 0.5,
        "wind_speed_10m_max_ms": 5.0,
        "wind_gusts_10m_max_ms": 8.0,
        "wind_direction_10m_dominant_deg": 90.0,
        "snow_depth_m": 0.4,
        "swe_mm": "",
    }


def test_parse_flood_payload_to_contract_column() -> None:
    payload = {
        "daily_units": {"river_discharge": "m³/s"},
        "daily": {"time": ["2020-01-01", "2020-01-02"], "river_discharge": [12.5, None]},
    }
    assert fetch.parse_flood_payload(payload) == {
        "2020-01-01": {"river_discharge_m3s": 12.5},
        "2020-01-02": {"river_discharge_m3s": None},
    }


def test_parse_daily_payload_converts_wind_units() -> None:
    rows = fetch.parse_era5_daily_payload(_daily_payload("km/h"))
    assert rows["2020-01-01"]["temperature_2m_mean_c"] == -20.0
    assert rows["2020-01-01"]["precipitation_sum_mm"] == 1.2
    assert rows["2020-01-01"]["wind_speed_10m_max_ms"] == pytest.approx(10.0)
    assert rows["2020-01-01"]["wind_gusts_10m_max_ms"] == pytest.approx(20.0)
    assert rows["2020-01-02"]["snowfall_sum_cm"] is None
    with pytest.raises(ValueError, match="Unsupported wind unit"):
        fetch.parse_era5_daily_payload(_daily_payload("knots"))


def test_parse_snow_selects_utc_midnight_and_converts_swe() -> None:
    payload = {
        "hourly_units": {"snow_depth": "m", "snow_depth_water_equivalent": "mm"},
        "hourly": {
            "time": ["2020-01-01T00:00", "2020-01-01T01:00", "2020-01-02T00:00"],
            "snow_depth": [0.20, 0.21, 0.25],
            "snow_depth_water_equivalent": [40.0, 41.0, 50.0],
        },
    }
    assert fetch.parse_era5_land_snow_payload(payload) == {
        "2020-01-01": {"snow_depth_m": 0.20, "swe_mm": 40.0},
        "2020-01-02": {"snow_depth_m": 0.25, "swe_mm": 50.0},
    }


def test_undefined_swe_remains_missing() -> None:
    payload = {
        "hourly_units": {"snow_depth": "m", "snow_depth_water_equivalent": "undefined"},
        "hourly": {
            "time": ["2020-01-01T00:00"],
            "snow_depth": [0.2],
            "snow_depth_water_equivalent": [None],
        },
    }
    assert fetch.parse_era5_land_snow_payload(payload)["2020-01-01"]["swe_mm"] is None


def test_validation_accepts_contiguous_rows_and_computes_missing() -> None:
    rows = [_valid_row("2020-01-01"), _valid_row("2020-01-02")]
    result = fetch.validate_rows(rows, "segment", "2020-01-01", "2020-01-02")
    assert result["rows"] == 2
    assert result["missing_fraction"]["swe_mm"] == 1.0
    assert result["wind_speed_unit"] == "m/s"


def test_validation_rejects_date_gap_and_negative_discharge() -> None:
    with pytest.raises(ValueError, match="Non-contiguous dates"):
        fetch.validate_rows([_valid_row("2020-01-02")], "segment", "2020-01-01", "2020-01-01")
    rows = [_valid_row("2020-01-01")]
    rows[0]["river_discharge_m3s"] = -1.0
    with pytest.raises(ValueError, match="outside"):
        fetch.validate_rows(rows, "segment", "2020-01-01", "2020-01-01")


def test_snapping_uses_maximum_median_not_peak() -> None:
    def fake_fetcher(session, url, params):
        assert session is not None
        assert url == fetch.FLOOD_API_URL
        latitudes = [float(value) for value in params["latitude"].split(",")]
        longitudes = [float(value) for value in params["longitude"].split(",")]
        items = []
        for lat, lon in zip(latitudes, longitudes):
            values = [1.0, 1.0, 1.0]
            if (lat, lon) == (64.0, 100.0):
                values = [1.0, 1.0, 10000.0]
            if (lat, lon) == (64.05, 99.95):
                values = [100.0, 100.0, 100.0]
            items.append({
                "latitude": lat,
                "longitude": lon,
                "daily": {"river_discharge": values},
            })
        return items

    snapped = fetch.snap_to_river_cell(64.0, 100.0, session=object(), fetcher=fake_fetcher)
    assert snapped == (64.05, 99.95)


def test_snapping_rejects_empty_neighbourhood() -> None:
    def fake_fetcher(session, url, params):
        count = len(params["latitude"].split(","))
        return [{"daily": {"river_discharge": [None]}} for _ in range(count)]

    with pytest.raises(RuntimeError, match="No valid GloFAS"):
        fetch.snap_to_river_cell(64.0, 100.0, session=object(), fetcher=fake_fetcher)


def test_validation_does_not_mutate_input_rows() -> None:
    rows = [_valid_row("2020-01-01")]
    original = copy.deepcopy(rows)
    fetch.validate_rows(rows, "segment", "2020-01-01", "2020-01-01")
    assert rows == original


def test_validation_allows_only_pre_1997_glofas_gap() -> None:
    dates = ["1996-12-30", "1996-12-31", "1997-01-01", "1997-01-02"]
    rows = [_valid_row(timestamp) for timestamp in dates]
    rows[0]["river_discharge_m3s"] = ""
    rows[1]["river_discharge_m3s"] = None
    result = fetch.validate_rows(rows, "segment", dates[0], dates[-1])
    assert result["missing_fraction"]["river_discharge_m3s"] == 0.5
    assert result["glofas_missing_fraction_since_1997"] == 0.0

    rows[3]["river_discharge_m3s"] = ""
    with pytest.raises(ValueError, match="since 1997"):
        fetch.validate_rows(rows, "segment", dates[0], dates[-1])


def test_api_payloads_are_written_to_contract_csv(tmp_path, monkeypatch) -> None:
    import csv

    dates = ["2020-01-01", "2020-01-02"]
    monkeypatch.setattr(fetch, "_dates", lambda: iter(dates))
    rows: dict[str, dict] = {}
    fetch._merge(rows, fetch.parse_flood_payload({
        "daily_units": {"river_discharge": "m³/s"},
        "daily": {"time": dates, "river_discharge": [12.5, 13.0]},
    }))
    fetch._merge(rows, fetch.parse_era5_daily_payload(_daily_payload("km/h")))
    fetch._merge(rows, fetch.parse_era5_land_snow_payload({
        "hourly_units": {"snow_depth": "m", "snow_depth_water_equivalent": "mm"},
        "hourly": {
            "time": ["2020-01-01T00:00", "2020-01-02T00:00"],
            "snow_depth": [0.2, 0.25],
            "snow_depth_water_equivalent": [40.0, 50.0],
        },
    }))
    output = tmp_path / "point.csv"
    fetch._write_point_csv(output, rows)

    with output.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or []) == fetch.CSV_COLUMNS
        written = list(reader)
    assert [row["date"] for row in written] == dates
    assert written[0]["river_discharge_m3s"] == "12.5"
    assert float(written[0]["wind_speed_10m_max_ms"]) == pytest.approx(10.0)
    assert written[0]["snow_depth_m"] == "0.2"
    assert written[0]["swe_mm"] == "40.0"


def test_retry_waits_for_minute_limit_reset(monkeypatch) -> None:
    import requests

    class Response:
        def __init__(self, status: int) -> None:
            self.status_code = status
            self.text = "rate limited" if status == 429 else "bad request"

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise requests.HTTPError(response=self)

        def json(self) -> dict:
            return {"daily": {"time": [], "river_discharge": []}}

    class Session:
        def __init__(self, statuses: list[int]) -> None:
            self.responses = [Response(status) for status in statuses]
            self.calls = 0

        def get(self, url: str, params: dict, timeout: int) -> Response:
            self.calls += 1
            return self.responses.pop(0)

    sleeps: list[float] = []
    monkeypatch.setattr(fetch.time, "sleep", sleeps.append)
    session = Session([429, 200])
    assert fetch.fetch_json_with_retry(session, fetch.FLOOD_API_URL, {}) == {
        "daily": {"time": [], "river_discharge": []}
    }
    assert session.calls == 2
    assert sleeps == [fetch.RATE_LIMIT_RETRY_SEC]

    permanent = Session([400, 200])
    with pytest.raises(requests.HTTPError):
        fetch.fetch_json_with_retry(permanent, fetch.FLOOD_API_URL, {})
    assert permanent.calls == 1


def test_basin_daily_payload_without_wind_parses():
    from ml import fetch_open_data as f

    payload = {
        "daily": {
            "time": ["2026-04-15"],
            "temperature_2m_mean": [-10.5],
            "precipitation_sum": [0.4],
            "snowfall_sum": [0.3],
        },
        "daily_units": {},
    }
    rows = f.parse_era5_daily_payload(payload)
    assert rows["2026-04-15"]["temperature_2m_mean_c"] == -10.5
    assert "wind_speed_10m_max_ms" not in rows["2026-04-15"]


def test_daily_quota_stops_immediately(monkeypatch):
    import pytest
    from ml import fetch_open_data as f

    class Resp:
        status_code = 429
        text = '{"error":true,"reason":"Daily API request limit exceeded. Please try again tomorrow."}'

    class Session:
        calls = 0

        def get(self, *args, **kwargs):
            Session.calls += 1
            return Resp()

    monkeypatch.setattr(f.time, "sleep", lambda *_: None)
    with pytest.raises(f.DailyQuotaExceeded):
        f.fetch_json_with_retry(Session(), "https://example.invalid", {})
    assert Session.calls == 1
