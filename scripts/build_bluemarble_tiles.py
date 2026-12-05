"""One-off offline generator of the NASA Blue Marble globe tiles (not used at runtime).

Reads a Public Domain NASA Blue Marble Next Generation equirectangular image
(e.g. ``world.topo.bathy.200407.3x5400x2700.jpg``, July 2004 — summer Arctic) and writes a
Web-Mercator WebP pyramid z0..z4 (341 tiles, ~3–5 MB) to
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
OUT = ROOT / "frontend" / "public" / "map" / "tiles" / "bluemarble"
TILE = 256


def tile_lat(y: np.ndarray, z: int) -> np.ndarray:
    n = math.pi - 2.0 * math.pi * y / (2**z)
    return np.degrees(np.arctan(np.sinh(n)))


def build(src: Path, max_zoom: int, quality: int) -> int:
    img = np.asarray(Image.open(src).convert("RGB"))
    h, w, _ = img.shape
    count = 0
    for z in range(0, max_zoom + 1):
        n_tiles = 2**z
        for x in range(n_tiles):
            px = (np.arange(TILE) + 0.5) / TILE
            lon = ((x + px) / n_tiles) * 360.0 - 180.0
            sx = np.clip(((lon + 180.0) / 360.0 * w).astype(int), 0, w - 1)
            for y in range(n_tiles):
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
    args = ap.parse_args()
    n = build(args.source, args.max_zoom, args.quality)
    size_mb = sum(p.stat().st_size for p in OUT.rglob("*.webp")) / 1e6
    print(f"Done: {n} WebP tiles in {OUT.relative_to(ROOT)} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
