"""Read-only adapters the Operations HQ relies on: region catalogs and the forecast scrubber domain."""

from __future__ import annotations

import json
from datetime import date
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
def test_forecast_scrubber_covers_only_real_data(client: TestClient, region_id: str) -> None:
    sc = client.get(f"/api/regions/{region_id}/forecast-scrubber").json()
    fc = client.get(f"/api/regions/{region_id}/forecast").json()
    assert sc["as_of_date"] == fc["as_of_date"]
    assert sc["horizon_days"] == fc["metrics"]["horizon_days"] == 14
    kinds = [s["kind"] for s in sc["segments"]]
    assert kinds.count("forecast") == 1 and kinds[-1] == "forecast"
    fc_seg = sc["segments"][-1]
    as_of = date.fromisoformat(fc["as_of_date"])
    assert fc_seg["date_from"] == as_of.isoformat()
    assert (date.fromisoformat(fc_seg["date_to"]) - as_of).days == 14
    assert sc["date_from"] == "2026-06-01"
    assert sc["date_to"] == max(s["date_to"] for s in sc["segments"])
    observed = [s["period"] for s in sc["segments"] if s["kind"] == "observed"]
    timeline = [p["period"] for p in fc["nodes"][0]["timeline"] if p["period"] != "Прогноз (14 сут)"]
    assert observed == timeline


def test_forecast_scrubber_unknown_region_is_404(client: TestClient) -> None:
    assert client.get("/api/regions/nope_2026/forecast-scrubber").status_code == 404
