"""Integrity of the bundled basin satellite pyramid and the surveyed target rivers."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_MAP = ROOT / "frontend" / "public" / "map"
STATIC_MAP = ROOT / "frontend" / "static_app" / "map"
SAT = PUBLIC_MAP / "tiles" / "sat_basins"


def _manifest_tiles() -> set[str]:
    manifest = json.loads((SAT / "manifest.json").read_text(encoding="utf-8"))
    return {
        f"{z}/{x}/{y}.webp"
        for z, columns in manifest["levels"].items()
        for x, spans in columns.items()
        for first, last in spans
        for y in range(first, last + 1)
    }


def test_manifest_matches_files_on_disk_and_stays_within_weight_budget() -> None:
    listed = _manifest_tiles()
    on_disk = {p.relative_to(SAT).as_posix() for p in SAT.rglob("*.webp")}
    assert listed == on_disk
    assert {int(t.split("/")[0]) for t in listed} == set(range(6, 13))
    weight_mb = sum((SAT / t).stat().st_size for t in listed) / 1e6
    assert 4.0 <= weight_mb <= 16.0, f"satellite pyramid weighs {weight_mb:.1f} MB"


def test_static_app_ships_every_satellite_tile() -> None:
    shipped = STATIC_MAP / "tiles" / "sat_basins"
    missing = [t for t in _manifest_tiles() if not (shipped / t).is_file()]
    assert not missing, f"{len(missing)} tiles missing from static_app, e.g. {missing[:3]}"


def test_target_rivers_are_surveyed_and_keep_region_binding() -> None:
    rivers = json.loads((PUBLIC_MAP / "rivers_target.geojson").read_text(encoding="utf-8"))["features"]
    by_name = {f["properties"]["name"]: f for f in rivers}
    assert {"Yana", "Indigirka", "Lower Tunguska"} <= set(by_name)
    assert by_name["Yana"]["properties"]["region_id"] == "yakutia_2026"
    assert by_name["Lower Tunguska"]["properties"]["region_id"] == "evenkia_2026"
    for feature in rivers:
        stem = feature["geometry"]["coordinates"][0]
        assert len(stem) > 500, f"{feature['properties']['name']} main stem is too coarse"
