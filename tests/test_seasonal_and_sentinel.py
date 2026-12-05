from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.main as backend_main
from backend.main import CSV_EXPORT_COLUMNS, SEASON_SPECS, SentinelEvenkiaResponse, app

ROOT = Path(__file__).resolve().parent.parent
SENTINEL_JSON_PATH = ROOT / "data" / "sentinel_evenkia_2026.json"
SENTINEL_PNG_PATH = ROOT / "docs" / "assets" / "sentinel_evenkia_compare.png"
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_seasonal_api_filter_regions_geo_forecast_reroute_csv(client: TestClient):
    valid_seasons = ("all", "navigation", "dead_gap", "winter", "winter_road")

    for season in valid_seasons:
        r_reg = client.get(f"/api/regions?season={season}")
        assert r_reg.status_code == 200
        rows = r_reg.json()
        assert len(rows) >= 2
        for row in rows:
            assert row["season_filter"] == season
            meta = row["season_meta"]
            assert meta["season"] == season
            assert meta["freeze_up_date"]
            assert meta["winter_road_open_date"]
            assert isinstance(meta["dead_gap_days"], int) and meta["dead_gap_days"] > 0

    for rid in ("yakutia_2026", "evenkia_2026"):
        # GeoJSON seasonal filter
        for season in ("all", "navigation", "dead_gap", "winter"):
            r_geo = client.get(f"/api/regions/{rid}/geo?season={season}")
            assert r_geo.status_code == 200
            geo = r_geo.json()
            assert geo["season_filter"] == season
            assert geo["season_meta"]["season"] == season
            allowed_kinds = SEASON_SPECS[season]["geo_kinds"]
            if allowed_kinds is not None:
                for feat in geo["features"]:
                    assert feat["properties"].get("kind") in allowed_kinds

        # Forecast seasonal timeline filtering (must match real ML period labels, not fall back to all 6)
        fc_all = client.get(f"/api/regions/{rid}/forecast?season=all").json()
        fc_nav = client.get(f"/api/regions/{rid}/forecast?season=navigation").json()
        fc_gap = client.get(f"/api/regions/{rid}/forecast?season=dead_gap").json()
        fc_win = client.get(f"/api/regions/{rid}/forecast?season=winter").json()

        all_periods = [p["period"] for p in fc_all["nodes"][0]["timeline"]]
        nav_periods = [p["period"] for p in fc_nav["nodes"][0]["timeline"]]
        gap_periods = [p["period"] for p in fc_gap["nodes"][0]["timeline"]]
        win_periods = [p["period"] for p in fc_win["nodes"][0]["timeline"]]

        assert all_periods[-1] == "Прогноз (14 сут)" and 2 <= len(all_periods) <= 6
        assert 1 <= len(nav_periods) < len(all_periods)
        assert 1 <= len(gap_periods) < len(all_periods)
        assert 1 <= len(win_periods) < len(all_periods)
        assert set(nav_periods).issubset(SEASON_SPECS["navigation"]["periods"])
        assert set(gap_periods).issubset(SEASON_SPECS["dead_gap"]["periods"])
        assert set(win_periods).issubset(SEASON_SPECS["winter"]["periods"])

        # Reroute & CSV seasonal measure_type filtering
        for season in ("navigation", "dead_gap", "winter"):
            allowed_measures = SEASON_SPECS[season]["measure_types"]
            r_rr = client.post(
                f"/api/regions/{rid}/reroute?season={season}",
                json={"water_drop_cm": 15, "early_warning_days": 14, "scenario": "baseline"},
            )
            assert r_rr.status_code == 200
            for act in r_rr.json()["actions"]:
                assert act["measure_type"] in allowed_measures

            r_csv = client.get(f"/api/regions/{rid}/export-csv?water_drop_cm=15&season={season}")
            assert r_csv.status_code == 200
            assert f"_{season}_plan.csv" in r_csv.headers.get("content-disposition", "")
            csv_rows = list(csv.reader(io.StringIO(r_csv.content.decode("utf-8-sig")), delimiter=";"))
            assert csv_rows[0] == CSV_EXPORT_COLUMNS
            m_idx = CSV_EXPORT_COLUMNS.index("measure_type")
            for row in csv_rows[1:]:
                assert row[m_idx] in allowed_measures

    # Invalid season must return 422 on every seasonal endpoint
    assert client.get("/api/regions?season=INVALID").status_code == 422
    assert client.get("/api/regions/yakutia_2026/geo?season=INVALID").status_code == 422
    assert client.get("/api/regions/yakutia_2026/forecast?season=INVALID").status_code == 422
    assert client.post("/api/regions/yakutia_2026/reroute?season=INVALID", json={}).status_code == 422
    assert client.get("/api/regions/yakutia_2026/export-csv?season=INVALID").status_code == 422


def test_sentinel_endpoints_return_404_when_missing(client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(backend_main, "SENTINEL_EVENKIA_DATA_PATH", tmp_path / "missing_sentinel.json")
    monkeypatch.setattr(backend_main, "SENTINEL_EVENKIA_IMAGE_PATH", tmp_path / "missing_sentinel.png")

    r_json = client.get("/api/sentinel/evenkia_2026")
    assert r_json.status_code == 404
    assert "detail" in r_json.json()

    r_img = client.get("/api/sentinel/evenkia_2026/image")
    assert r_img.status_code == 404
    assert "detail" in r_img.json()


def test_sentinel_evenkia_artifact_schema_and_endpoints(client: TestClient):
    assert SENTINEL_JSON_PATH.is_file(), "data/sentinel_evenkia_2026.json missing"
    assert SENTINEL_PNG_PATH.is_file(), "docs/assets/sentinel_evenkia_compare.png missing"

    raw = json.loads(SENTINEL_JSON_PATH.read_text(encoding="utf-8"))
    parsed = SentinelEvenkiaResponse.model_validate(raw)

    assert parsed.region_id == "evenkia_2026"
    assert parsed.asset_image == "/api/sentinel/evenkia_2026/image"
    assert parsed.repo_image_path == "docs/assets/sentinel_evenkia_compare.png"
    assert parsed.provenance == "FACT_SENTINEL2_STAC"
    assert len(parsed.bbox) == 4
    assert parsed.high_water.stac_id != parsed.low_water.stac_id
    assert ISO_DATE_RE.fullmatch(parsed.high_water.date)
    assert ISO_DATE_RE.fullmatch(parsed.low_water.date)
    assert parsed.high_water.water_width_proxy_m > 0
    assert parsed.low_water.water_width_proxy_m > 0
    assert len(parsed.delta.summary_ru.strip()) >= 20

    r_api = client.get("/api/sentinel/evenkia_2026")
    assert r_api.status_code == 200
    assert r_api.json() == raw

    r_img = client.get("/api/sentinel/evenkia_2026/image")
    assert r_img.status_code == 200
    assert "image/png" in r_img.headers["content-type"]
    assert r_img.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(r_img.content) > 5000

    r_shoals = client.get("/api/sentinel/evenkia_2026/shoals")
    assert r_shoals.status_code == 200
    assert "geo+json" in r_shoals.headers["content-type"]
    assert r_shoals.json()["metadata"]["provenance"] == "FACT_SENTINEL1_SAR"


def test_sentinel_yakutia_sar_artifact_schema_and_endpoints(client: TestClient):
    yak_json_path = ROOT / "data" / "sentinel_yakutia_2026.json"
    assert yak_json_path.is_file(), "data/sentinel_yakutia_2026.json missing"

    raw = json.loads(yak_json_path.read_text(encoding="utf-8"))
    parsed = SentinelEvenkiaResponse.model_validate(raw)

    assert parsed.region_id == "yakutia_2026"
    assert parsed.asset_image == "/api/sentinel/yakutia_2026/image"
    assert parsed.provenance == "FACT_SENTINEL1_SAR"
    assert len(parsed.bbox) == 4
    assert parsed.high_water.stac_id != parsed.low_water.stac_id
    assert ISO_DATE_RE.fullmatch(parsed.high_water.date)
    assert ISO_DATE_RE.fullmatch(parsed.low_water.date)
    assert (ROOT / parsed.repo_image_path).is_file()

    r_api = client.get("/api/sentinel/yakutia_2026")
    assert r_api.status_code == 200
    assert r_api.json() == raw

    r_img = client.get("/api/sentinel/yakutia_2026/image")
    assert r_img.status_code == 200
    assert "image/png" in r_img.headers["content-type"]
    assert r_img.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(r_img.content) > 5000

    r_shoals = client.get("/api/sentinel/yakutia_2026/shoals")
    assert r_shoals.status_code == 200
    assert "geo+json" in r_shoals.headers["content-type"]
    fc = r_shoals.json()
    assert fc["type"] == "FeatureCollection"
    assert fc["metadata"]["provenance"] == "FACT_SENTINEL1_SAR"
    assert len(fc["features"]) >= 4
