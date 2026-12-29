"""One-off offline generator of the NASA Blue Marble globe tiles (not used at runtime).

Reads a Public Domain NASA Blue Marble Next Generation equirectangular image
(e.g. ``world.topo.bathy.200407.3x5400x2700.jpg``, July 2004 — summer Arctic) and writes a
Web-Mercator WebP pyramid z0..z4 (341 tiles) plus an Arctic-only z5 level to
``frontend/public/map/tiles/bluemarble/{z}/{x}/{y}.webp``.

Vite copies it to ``frontend/static_app/map/tiles/bluemarble/`` and the existing FastAPI
``/map`` mount serves it — no backend change. ``vite.config.ts`` enables the globe raster
only when ``4/15/15.webp`` exists, so a checkout without tiles never requests them.

The source image itself is not committed.

Usage::

    python scripts/build_bluemarble_tiles.py path/to/world.topo.bathy.200407.3x5400x2700.jpg
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend" / "static_app" / "map" / "tiles" / "bluemarble"
TILE = 256
# lon_min, lat_min, lon_max, lat_max — mirrored by the ``bluemarble-arctic`` source bounds in ArcticMap.tsx
ARCTIC_BOUNDS = (60.0, 50.0, 180.0, 82.0)


def tile_lat(y: np.ndarray, z: int) -> np.ndarray:
    n = math.pi - 2.0 * math.pi * y / (2**z)
    return np.degrees(np.arctan(np.sinh(n)))


def lonlat_to_tile(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2**z
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def build(src: Path, max_zoom: int, quality: int, arctic_zoom: int | None = None) -> int:
    img = np.asarray(Image.open(src).convert("RGB"))
    h, w, _ = img.shape
    count = 0
    zooms = list(range(0, max_zoom + 1))
    if arctic_zoom is not None and arctic_zoom > max_zoom:
        zooms.append(arctic_zoom)
    for z in zooms:
        n_tiles = 2**z
        x_range: range = range(n_tiles)
        y_range: range = range(n_tiles)
        if z > max_zoom:
            # Arctic-only extra level: bounds [60°E..180°E, 50°N..82°N] (Siberian basins).
            x0, y0 = lonlat_to_tile(ARCTIC_BOUNDS[0], ARCTIC_BOUNDS[3], z)
            x1, y1 = lonlat_to_tile(ARCTIC_BOUNDS[2] - 1e-6, ARCTIC_BOUNDS[1], z)
            x_range, y_range = range(x0, x1 + 1), range(y0, y1 + 1)
        for x in x_range:
            px = (np.arange(TILE) + 0.5) / TILE
            lon = ((x + px) / n_tiles) * 360.0 - 180.0
            sx = np.clip(((lon + 180.0) / 360.0 * w).astype(int), 0, w - 1)
            for y in y_range:
                lat = tile_lat(y + (np.arange(TILE) + 0.5) / TILE, z)
                sy = np.clip(((90.0 - lat) / 180.0 * h).astype(int), 0, h - 1)
                tile = img[sy[:, None], sx[None, :]]
                dst = OUT / str(z) / str(x) / f"{y}.webp"
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(tile).save(dst, "WEBP", quality=quality, method=6)
                count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="NASA BMNG equirectangular JPEG/PNG")
    ap.add_argument("--max-zoom", type=int, default=4)
    ap.add_argument("--quality", type=int, default=78)
    ap.add_argument("--arctic-zoom", type=int, default=5, help="extra zoom level limited to ARCTIC_BOUNDS (0 = off)")
    args = ap.parse_args()
    n = build(args.source, args.max_zoom, args.quality, args.arctic_zoom or None)
    size_mb = sum(p.stat().st_size for p in OUT.rglob("*.webp")) / 1e6
    print(f"Done: {n} WebP tiles in {OUT.relative_to(ROOT)} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
