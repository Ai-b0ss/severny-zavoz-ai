"""One-off offline generator of the basin satellite tiles (not used at runtime).

Builds the high-detail pyramid behind the "tactical hybrid" map of the three Arctic basins and
writes WebP tiles to ``frontend/public/map/tiles/sat_basins/{z}/{x}/{y}.webp`` plus a
``manifest.json`` listing every tile, so the offline protocol never requests a missing one.

Coverage (kept within a repository-friendly weight):

* z6            Siberian Arctic frame — soft hand-over from the globe raster
* z7, z8        padded basin boxes (Yana + Indigirka, Lower Tunguska, Kolyma)
* z9, z10       corridors along the target rivers
* z11, z12      ports and limiting shoals

Tiles on the edge of a level fade out in their alpha channel, so every level dissolves into the
coarser one underneath (and z6 into the globe raster) without a visible seam.

Imagery: Sentinel-2 cloudless 2016 by EOX IT Services GmbH
(contains modified Copernicus Sentinel data 2016 & 2017), CC BY 4.0, https://s2maps.eu
The 2016 mosaic is used on purpose: later yearly mosaics are licensed non-commercial.

River corridors are read from ``rivers_target.geojson`` (run ``refine_target_rivers.py`` first).
Source JPEGs are cached in ``data/raw_cache/sat`` and are not committed.

Usage::

    python scripts/build_basin_satellite_tiles.py [--quality 74]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend" / "static_app" / "map" / "tiles" / "sat_basins"
CACHE = ROOT / "data" / "raw_cache" / "sat"
RIVERS = ROOT / "frontend" / "static_app" / "map" / "rivers_target.geojson"
SOURCE = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg"
USER_AGENT = "arctic-tile-builder/1.0"
ATTRIBUTION = "Sentinel-2 cloudless 2016 © EOX (Copernicus Sentinel data), CC BY 4.0"
TILE = 256
FEATHER_PX = 112
# Shadows of the mosaic are lifted slightly so the tundra matches the brighter globe raster.
GAMMA = 0.8

Box = tuple[float, float, float, float]  # lon_min, lat_min, lon_max, lat_max
Tile = tuple[int, int]

OVERVIEW: Box = (84.5, 56.5, 168.5, 75.5)
BASINS: dict[str, Box] = {
    "yakutia_2026": (131.0, 66.8, 152.0, 72.6),
    "evenkia_2026": (93.0, 60.8, 108.0, 66.2),
    "kolyma_2026": (148.5, 64.6, 163.5, 70.2),
}
BASIN_PADDING = {7: (3.0, 1.2), 8: (0.6, 0.3)}
# zoom -> corridor half-width in tiles around the river line
CORRIDOR_RADIUS = {9: 1, 10: 1}

# Ports, settlements and limiting shoals (lon, lat) that receive z11..z12 detail.
SPOTS: dict[str, tuple[float, float]] = {
    "nizhneyansk_yana_bar": (136.12, 71.44),
    "ust_kuyga_diring_ayan": (135.55, 70.00),
    "chokurdakh": (147.90, 70.62),
    "belaya_gora_sypnoy_yar": (146.19, 68.54),
    "tura": (100.22, 64.27),
    "ilimpiya_upper_shoals": (103.97, 63.62),
    "baykit": (96.37, 61.67),
    "zyryanka": (150.89, 65.74),
    "srednekolymsk": (153.71, 67.46),
    "chersky": (161.33, 68.75),
}
SPOT_RADIUS_KM = {11: 15.0, 12: 8.5}


def tile_x(lon: float, z: int) -> float:
    return (lon + 180.0) / 360.0 * 2**z


def tile_y(lat: float, z: int) -> float:
    return (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * 2**z


def box_tiles(box: Box, z: int) -> set[Tile]:
    lon0, lat0, lon1, lat1 = box
    xs = range(int(tile_x(lon0, z)), int(tile_x(lon1, z) - 1e-9) + 1)
    ys = range(int(tile_y(lat1, z)), int(tile_y(lat0, z) - 1e-9) + 1)
    return {(x, y) for x in xs for y in ys}


def river_lines() -> list[tuple[str, list[list[float]]]]:
    collection = json.loads(RIVERS.read_text(encoding="utf-8"))
    out = []
    for feature in collection["features"]:
        region = feature["properties"]["region_id"]
        out.extend((region, line) for line in feature["geometry"]["coordinates"])
    return out


def corridor_tiles(z: int, radius: int) -> set[Tile]:
    tiles: set[Tile] = set()
    for region, line in river_lines():
        lon0, lat0, lon1, lat1 = BASINS[region]
        for (ax, ay), (bx, by) in zip(line, line[1:]):
            steps = max(1, int(math.hypot(tile_x(bx, z) - tile_x(ax, z), tile_y(by, z) - tile_y(ay, z)) * 4) + 1)
            for i in range(steps + 1):
                lon, lat = ax + (bx - ax) * i / steps, ay + (by - ay) * i / steps
                if not (lon0 <= lon <= lon1 and lat0 <= lat <= lat1):
                    continue
                cx, cy = int(tile_x(lon, z)), int(tile_y(lat, z))
                tiles.update((cx + dx, cy + dy) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1))
    return tiles


def spot_tiles(z: int, radius_km: float) -> set[Tile]:
    tiles: set[Tile] = set()
    for lon, lat in SPOTS.values():
        dlat = radius_km / 111.2
        dlon = dlat / math.cos(math.radians(lat))
        tiles |= box_tiles((lon - dlon, lat - dlat, lon + dlon, lat + dlat), z)
    return tiles


def plan() -> dict[int, set[Tile]]:
    levels: dict[int, set[Tile]] = {6: box_tiles(OVERVIEW, 6)}
    for z, (pad_lon, pad_lat) in BASIN_PADDING.items():
        levels[z] = set()
        for lon0, lat0, lon1, lat1 in BASINS.values():
            levels[z] |= box_tiles((lon0 - pad_lon, lat0 - pad_lat, lon1 + pad_lon, lat1 + pad_lat), z)
    for z, radius in CORRIDOR_RADIUS.items():
        levels[z] = corridor_tiles(z, radius)
    # Ports and shoals are also guaranteed at z9..z10, even where no river line passes.
    for z in CORRIDOR_RADIUS:
        levels[z] |= spot_tiles(z, SPOT_RADIUS_KM[11])
    for z, radius_km in SPOT_RADIUS_KM.items():
        levels[z] = spot_tiles(z, radius_km)
    return levels


def fetch(job: tuple[int, int, int]) -> Path:
    z, x, y = job
    cached = CACHE / str(z) / str(x) / f"{y}.jpg"
    if cached.is_file() and cached.stat().st_size > 0:
        return cached
    url = SOURCE.format(z=z, x=x, y=y)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=40) as resp:
                payload = resp.read()
            Image.open(io.BytesIO(payload)).verify()
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(payload)
            return cached
        except Exception as exc:  # network hiccups are expected on a few thousand requests
            if attempt == 5:
                raise RuntimeError(f"{url}: {exc}") from exc
            time.sleep(2.0 * (attempt + 1))
    raise AssertionError("unreachable")


def edge_alpha(tile: Tile, level: set[Tile]) -> np.ndarray | None:
    """Alpha ramp towards every uncovered neighbour; ``None`` for interior tiles."""
    x, y = tile
    missing = [
        (dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and (x + dx, y + dy) not in level
    ]
    if not missing:
        return None
    axis = np.arange(TILE) + 0.5
    alpha = np.ones((TILE, TILE))
    for dx, dy in missing:
        dist_x = axis if dx < 0 else (TILE - axis if dx > 0 else np.zeros(TILE))
        dist_y = axis if dy < 0 else (TILE - axis if dy > 0 else np.zeros(TILE))
        dist = np.hypot(dist_x[None, :], dist_y[:, None])
        t = np.clip(dist / FEATHER_PX, 0.0, 1.0)
        alpha = np.minimum(alpha, t * t * (3.0 - 2.0 * t))
    return (alpha * 255.0).round().astype(np.uint8)


def convert(job: tuple[int, int, int], level: set[Tile], quality: int) -> int:
    z, x, y = job
    rgb = np.asarray(Image.open(fetch(job)).convert("RGB"), dtype=np.float64) / 255.0
    image = Image.fromarray((np.power(rgb, GAMMA) * 255.0).round().astype(np.uint8), "RGB")
    alpha = edge_alpha((x, y), level)
    if alpha is not None:
        image.putalpha(Image.fromarray(alpha, "L"))
    dst = OUT / str(z) / str(x) / f"{y}.webp"
    dst.parent.mkdir(parents=True, exist_ok=True)
    image.save(dst, "WEBP", quality=quality, alpha_quality=60, method=6)
    return dst.stat().st_size


def ranges(values: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for v in sorted(values):
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quality", type=int, default=74, help="WebP quality (72..78)")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--dry-run", action="store_true", help="print the tile plan and exit")
    args = ap.parse_args()

    levels = plan()
    total = sum(map(len, levels.values()))
    print("Plan:", ", ".join(f"z{z}={len(t)}" for z, t in sorted(levels.items())), f"-> {total} tiles")
    if args.dry_run:
        return

    jobs = [(z, x, y) for z, tiles in sorted(levels.items()) for x, y in sorted(tiles)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(fetch, jobs), start=1):
            if done % 250 == 0:
                print(f"  fetched {done}/{total}", flush=True)

    shutil.rmtree(OUT, ignore_errors=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        sizes = list(pool.map(lambda j: convert(j, levels[j[0]], args.quality), jobs))

    by_zoom: dict[int, int] = {}
    for (z, _, _), size in zip(jobs, sizes):
        by_zoom[z] = by_zoom.get(z, 0) + size
    manifest = {
        "attribution": ATTRIBUTION,
        "quality": args.quality,
        "levels": {
            str(z): {str(x): ranges([ty for tx, ty in tiles if tx == x]) for x in sorted({t[0] for t in tiles})}
            for z, tiles in sorted(levels.items())
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n", "utf-8")
    for z in sorted(by_zoom):
        print(f"  z{z}: {len(levels[z]):5d} tiles  {by_zoom[z] / 1e6:6.2f} MB")
    print(f"Done: {total} WebP tiles in {OUT.relative_to(ROOT)} ({sum(sizes) / 1e6:.2f} MB, q={args.quality})")


if __name__ == "__main__":
    main()
