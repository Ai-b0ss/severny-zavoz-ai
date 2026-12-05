"""Read-only adapters the Operations HQ relies on: region catalogs and the forecast scrubber domain."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app

ROOT = Path(__file__).resolve().parent.parent
REGIONS = {r["region_id"]: r for r in json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))["regions"]}


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_regions_expose_fleet_capacity_straight_from_dataset(client: TestClient) -> None:
    items = client.get("/api/regions").json()
    assert items, "no regions"
    for item in items:
        src = REGIONS.get(item["region_id"])
        if src is None:
            continue
        assert [f["capacity_tons"] for f in item["fleet"]] == [f["capacity_tons"] for f in src["fleet"]]
        assert [f["type"] for f in item["fleet"]] == [f["type"] for f in src["fleet"]]
        assert {n["node_id"] for n in item["nodes"]} == {n["id"] for n in src["nodes"]}
        for n in item["nodes"]:
            raw = next(x for x in src["nodes"] if x["id"] == n["node_id"])
            assert n["population"] == raw.get("population")
            assert n["river"] == raw["river"]


@pytest.mark.parametrize("region_id", ["yakutia_2026", "evenkia_2026"])
def test_forecast_scrubber_gives_the_geo_timeline_a_daily_issue(client: TestClient, region_id: str) -> None:
    """The Geo timeline colours rifts from the ML v3 issue of each day (lead Д+1): every day of the
    window must carry one issue, for every forecast node, with a next-day quantile row."""
    sc = client.get(f"/api/regions/{region_id}/forecast-scrubber").json()
    fc = client.get(f"/api/regions/{region_id}/forecast").json()
    start, end = date.fromisoformat(sc["date_from"]), date.fromisoformat(sc["date_to"])
    issued = [d["as_of_date"] for d in sc["dates"]]
    assert issued == [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    node_ids = {n["node_id"] for n in fc["nodes"]}
    as_of = fc["as_of_date"]
    assert sc["date_from"] <= as_of <= sc["date_to"]
    for snap in sc["dates"]:
        assert set(snap["nodes"]) == node_ids
        for issue in snap["nodes"].values():
            first = issue["days"][0]
            assert first["h"] == 1
            assert first["depth_p05_cm"] <= first["depth_p50_cm"]


def test_forecast_scrubber_unknown_region_is_404(client: TestClient) -> None:
    assert client.get("/api/regions/nope_2026/forecast-scrubber").status_code == 404
