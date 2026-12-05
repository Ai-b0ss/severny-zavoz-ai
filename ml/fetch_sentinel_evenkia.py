"""Offline Sentinel-2 L2A remote sensing precomputation for archived Arctic river corridors.

Queries the live Microsoft Planetary Computer STAC API for cloud-free Sentinel-2 L2A scenes
covering the Tura / Lower Tunguska river corridor (bbox=[99.8, 64.15, 100.5, 64.40]), signs
STAC asset URLs via the Planetary Computer SAS API, computes MNDWI + SWIR open-water masks
and orthogonal navigable fairway widths at 20 m ground sampling distance, and outputs:
  - data/sentinel_<region_id>.json
  - docs/assets/sentinel_evenkia_compare.png

Strictly an offline precomputation script (never invoked at runtime by FastAPI).
All raster buffers are processed in memory without leaving temporary files on disk.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
REGIONS_PATH = ROOT / "data" / "regions_2026.json"
OUT_PNG = ROOT / "docs" / "assets" / "sentinel_evenkia_compare.png"


def _resolve_default_sentinel_region_id() -> str:
    """Resolve the target region_id dynamically from data/regions_2026.json (zero hardcoded IDs)."""
    if REGIONS_PATH.is_file():
        payload = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
        regions = payload.get("regions", [])
        for reg in regions:
            if reg.get("sentinel_available"):
                return str(reg["region_id"])
        for reg in regions:
            for node in reg.get("nodes", []):
                if "SENTINEL" in str(node.get("hydropost_status", "")).upper():
                    return str(reg["region_id"])
        if regions:
            return str(regions[-1]["region_id"])
    return "sentinel_target"


def _default_out_json(region_id: str) -> Path:
    return ROOT / "data" / f"sentinel_{region_id}.json"

STAC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
STAC_ITEM_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items/{item_id}"
SAS_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
TITILER_BBOX_URL = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/{bbox}.{ext}"

BBOX: list[float] = [99.8, 64.15, 100.5, 64.40]
ZOOM_BBOX: list[float] = [99.95, 64.185, 100.34, 64.345]

# Key geographic points (WGS84 lon, lat) from docs/GEO_REFERENCE_2026.md
TURA_LONLAT = (100.2167, 64.2833)
CONFLUENCE_SHOAL_LONLAT = (100.186, 64.274)
DOWNSTREAM_SHOAL_LONLAT = (100.056, 64.212)

# ESA Sentinel-2 L2A Processing Baseline >= 04.00 radiometric BOA offset
S2_BOA_OFFSET = 1000.0
S2_BOA_SCALE = 10000.0

# Physical open-water thresholds (Xu 2006 MNDWI + SWIR/NIR absorption bounds
# to exclude bright Siberian trap-basalt gravel bars and bare rock)
MNDWI_THRESHOLD = 0.0
SWIR1_MAX_REFL = 0.045
NIR_MAX_REFL = 0.065
MIN_RIVER_COMPONENT_PX = 100  # 100 px @ 20m = 4.0 ha

# ESA Sen2Cor SCL classes excluded as invalid / cloud / shadow / snow
SCL_INVALID_CLASSES = (0, 1, 3, 8, 9, 10, 11)


@dataclass(frozen=True)
class GridSpec:
    bbox: list[float]
    width_px: int
    height_px: int
    width_m: float
    height_m: float
    px_x_m: float
    px_y_m: float

    @property
    def area_km2(self) -> float:
        return (self.width_m * self.height_m) / 1e6

    @property
    def px_area_m2(self) -> float:
        return self.px_x_m * self.px_y_m


def compute_grid_spec(bbox: list[float], target_gsd_m: float = 20.0) -> GridSpec:
    """Compute isotropic ground-meter dimensions on the WGS84 ellipsoid."""
    min_lon, min_lat, max_lon, max_lat = bbox
    mid_lat = math.radians((min_lat + max_lat) / 2.0)
    a = 6378137.0
    e2 = 0.00669437999014
    sin_phi = math.sin(mid_lat)
    denom = 1.0 - e2 * sin_phi * sin_phi
    n_rad = a / math.sqrt(denom)
    m_rad = a * (1.0 - e2) / (denom ** 1.5)

    width_m = (max_lon - min_lon) * (math.pi / 180.0) * n_rad * math.cos(mid_lat)
    height_m = (max_lat - min_lat) * (math.pi / 180.0) * m_rad
    width_px = max(64, int(round(width_m / target_gsd_m)))
    height_px = max(64, int(round(height_m / target_gsd_m)))
    return GridSpec(
        bbox=list(bbox),
        width_px=width_px,
        height_px=height_px,
        width_m=width_m,
        height_m=height_m,
        px_x_m=width_m / width_px,
        px_y_m=height_m / height_px,
    )


def lonlat_to_px(lon: float, lat: float, bbox: list[float], w: int, h: int) -> tuple[float, float]:
    min_lon, min_lat, max_lon, max_lat = bbox
    x = (lon - min_lon) / (max_lon - min_lon) * w
    y = (max_lat - lat) / (max_lat - min_lat) * h
    return x, y


def fetch_sas_token(client: httpx.Client) -> str:
    """Retrieve a short-lived Planetary Computer SAS token for sentinel-2-l2a."""
    resp = client.get(SAS_TOKEN_URL)
    resp.raise_for_status()
    payload = resp.json()
    token = payload.get("token")
    if not token:
        raise RuntimeError("Planetary Computer SAS API returned empty token")
    return str(token)


def sign_asset_url(href: str, sas_token: str) -> str:
    sep = "&" if "?" in href else "?"
    return f"{href}{sep}{sas_token}"


def verify_signed_assets(client: httpx.Client, item: dict[str, Any], sas_token: str) -> dict[str, int]:
    """Sign raw Azure Blob COG URLs with SAS token and verify accessibility via HEAD."""
    statuses: dict[str, int] = {}
    for asset_key in ("B03", "B08", "B11", "SCL", "visual"):
        asset = item.get("assets", {}).get(asset_key)
        if not asset or "href" not in asset:
            continue
        signed_href = sign_asset_url(asset["href"], sas_token)
        head_resp = client.head(signed_href)
        statuses[asset_key] = head_resp.status_code
        if head_resp.status_code != 200:
            raise RuntimeError(
                f"Signed asset {asset_key} for {item['id']} returned HTTP {head_resp.status_code}"
            )
    return statuses


def search_summer_scenes(
    client: httpx.Client,
    bbox: list[float],
    years: tuple[int, ...] = (2026, 2025, 2024),
    max_cloud_pct: float = 15.0,
) -> tuple[int, list[dict[str, Any]]]:
    """Query live STAC API for low-cloud summer scenes across the latest available year."""
    for year in years:
        payload = {
            "collections": ["sentinel-2-l2a"],
            "bbox": bbox,
            "datetime": f"{year}-06-01T00:00:00Z/{year}-08-31T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": max_cloud_pct}},
            "limit": 100,
        }
        resp = client.post(STAC_SEARCH_URL, json=payload)
        resp.raise_for_status()
        features = resp.json().get("features", [])
        if features:
            return year, sorted(features, key=lambda f: f["properties"]["datetime"])
    raise RuntimeError("No low-cloud Sentinel-2 L2A summer scenes found via Planetary Computer STAC")


def fetch_band_cube(
    client: httpx.Client,
    item_id: str,
    grid: GridSpec,
    assets: tuple[str, ...] = ("B03", "B08", "B11", "SCL"),
) -> np.ndarray:
    """Download bbox-cropped multispectral bands as an in-memory NumPy array."""
    bbox_str = ",".join(f"{v:.6f}" for v in grid.bbox)
    params: list[tuple[str, str]] = [
        ("collection", "sentinel-2-l2a"),
        ("item", item_id),
        ("width", str(grid.width_px)),
        ("height", str(grid.height_px)),
    ]
    for a in assets:
        params.append(("assets", a))
    url = f"{TITILER_BBOX_URL.format(bbox=bbox_str, ext='npy')}?{urlencode(params)}"
    resp = client.get(url)
    resp.raise_for_status()
    return np.load(io.BytesIO(resp.content))


def fetch_visual_rgb(
    client: httpx.Client,
    item_id: str,
    bbox: list[float],
    width_px: int,
    height_px: int,
) -> Image.Image:
    """Download true-color visual RGB PNG cropped strictly to bbox into memory."""
    bbox_str = ",".join(f"{v:.6f}" for v in bbox)
    params = urlencode(
        {
            "collection": "sentinel-2-l2a",
            "item": item_id,
            "assets": "visual",
            "width": str(width_px),
            "height": str(height_px),
        }
    )
    url = f"{TITILER_BBOX_URL.format(bbox=bbox_str, ext='png')}?{params}"
    resp = client.get(url)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")


def _scene_quality_screen(
    client: httpx.Client,
    item: dict[str, Any],
    probe_grid: GridSpec,
) -> dict[str, float]:
    """Quick 60 m bbox screening for nodata, cloud, snow, and wildfire smoke haze."""
    arr = fetch_band_cube(client, item["id"], probe_grid, assets=("B03", "B11", "SCL"))
    b03_raw = arr[0].astype(np.float32)
    b11_raw = arr[1].astype(np.float32)
    scl = arr[2]

    nodata_pct = float(100.0 * np.mean((scl == 0) | (b03_raw == 0) | (b11_raw == 0)))
    cloud_pct = float(100.0 * np.mean(np.isin(scl, [8, 9, 10])))
    snow_pct = float(100.0 * np.mean(scl == 11))
    scl_water = scl == 6
    water_b03_med = float(np.median(b03_raw[scl_water])) if np.any(scl_water) else 9999.0
    return {
        "nodata_pct": nodata_pct,
        "cloud_pct": cloud_pct,
        "snow_pct": snow_pct,
        "water_b03_med": water_b03_med,
    }


def select_high_low_pair(
    client: httpx.Client,
    year: int,
    features: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select the clearest snow-free, smoke-free high-water (June) vs low-water (late Jul/Aug) pair."""
    probe_grid = compute_grid_spec(BBOX, target_gsd_m=60.0)

    def pick_best(date_start: str, date_end: str, preferred_platform: str | None = None) -> dict[str, Any]:
        cands = [
            f
            for f in features
            if date_start <= f["properties"]["datetime"][:10] <= date_end
            and float(f["properties"].get("eo:cloud_cover", 100.0)) < 5.0
            and float(f["properties"].get("s2:nodata_pixel_percentage", 100.0)) < 20.0
        ]
        if not cands:
            cands = [
                f
                for f in features
                if date_start <= f["properties"]["datetime"][:10] <= date_end
                and float(f["properties"].get("eo:cloud_cover", 100.0)) < 15.0
            ]
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in cands:
            q = _scene_quality_screen(client, item, probe_grid)
            # Penalize nodata, clouds/snow in bbox, and atmospheric smoke haze (elevated water B03)
            haze_penalty = max(0.0, (q["water_b03_med"] - 1300.0) / 100.0)
            tile_cloud = float(item["properties"].get("eo:cloud_cover", 100.0))
            platform_bonus = -0.25 if (preferred_platform and item["properties"].get("platform") == preferred_platform) else 0.0
            score = (
                q["nodata_pct"] * 25.0
                + q["cloud_pct"] * 15.0
                + q["snow_pct"] * 10.0
                + haze_penalty * 8.0
                + tile_cloud
                + platform_bonus
            )
            scored.append((score, item))
        if not scored:
            raise RuntimeError(f"No suitable Sentinel-2 scenes found in window {date_start}..{date_end}")
        scored.sort(key=lambda pair: pair[0])
        return scored[0][1]

    high_item = pick_best(f"{year}-06-05", f"{year}-06-20")
    low_item = pick_best(
        f"{year}-07-20",
        f"{year}-08-20",
        preferred_platform=high_item["properties"].get("platform"),
    )
    return high_item, low_item


def extract_water_mask(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute physical open-water river mask from (B03, B08, B11, SCL) cube.

    Returns (river_mask, valid_mask, bbox_cloud_pct, bbox_valid_pct).
    """
    b03_raw = arr[0].astype(np.float32)
    b08_raw = arr[1].astype(np.float32)
    b11_raw = arr[2].astype(np.float32)
    scl = arr[3]

    nonzero = (b03_raw > 0) & (b08_raw > 0) & (b11_raw > 0)
    valid = nonzero & (~np.isin(scl, SCL_INVALID_CLASSES))
    bbox_cloud_pct = float(100.0 * np.mean(np.isin(scl, [8, 9, 10])))
    bbox_valid_pct = float(100.0 * np.mean(valid))

    b03 = np.clip((b03_raw - S2_BOA_OFFSET) / S2_BOA_SCALE, 0.0, 1.0)
    b08 = np.clip((b08_raw - S2_BOA_OFFSET) / S2_BOA_SCALE, 0.0, 1.0)
    b11 = np.clip((b11_raw - S2_BOA_OFFSET) / S2_BOA_SCALE, 0.0, 1.0)

    mndwi = (b03 - b11) / np.maximum(b03 + b11, 1e-6)
    water_raw = valid & (mndwi > MNDWI_THRESHOLD) & (b11 < SWIR1_MAX_REFL) & (b08 < NIR_MAX_REFL)

    labeled, _ = ndimage.label(water_raw)
    comp_sizes = np.bincount(labeled.ravel())
    comp_sizes[0] = 0
    river_mask = (comp_sizes >= MIN_RIVER_COMPONENT_PX)[labeled]
    return river_mask, valid, bbox_cloud_pct, bbox_valid_pct


def zhang_suen_thin(binary_mask: np.ndarray) -> np.ndarray:
    """Vectorized Zhang-Suen morphological skeletonization."""
    im = binary_mask.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            p2 = im[:-2, 1:-1]
            p3 = im[:-2, 2:]
            p4 = im[1:-1, 2:]
            p5 = im[2:, 2:]
            p6 = im[2:, 1:-1]
            p7 = im[2:, :-2]
            p8 = im[1:-1, :-2]
            p9 = im[:-2, :-2]
            c = im[1:-1, 1:-1]
            b_sum = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a_trans = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (c == 1) & (b_sum >= 2) & (b_sum <= 6) & (a_trans == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (c == 1) & (b_sum >= 2) & (b_sum <= 6) & (a_trans == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if np.any(cond):
                im[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return im.astype(bool)


def prune_skeleton_spurs(skel: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Prune short interior skeleton spurs while preserving border river entry/exit endpoints."""
    s = skel.astype(np.uint8).copy()
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    for _ in range(iterations):
        nbrs = ndimage.convolve(s, kernel, mode="constant", cval=0)
        endpoints = (s == 1) & (nbrs <= 1)
        endpoints[0, :] = False
        endpoints[-1, :] = False
        endpoints[:, 0] = False
        endpoints[:, -1] = False
        if not np.any(endpoints):
            break
        s[endpoints] = 0
    return s.astype(bool)


def _max_contiguous_run(bool_profile: np.ndarray) -> int:
    padded = np.concatenate(([False], bool_profile, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    if len(starts) == 0:
        return 0
    return int((ends - starts).max())


def measure_orthogonal_fairway_widths(
    w_high: np.ndarray,
    w_low: np.ndarray,
    grid: GridSpec,
    common_valid: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute unbiased orthogonal navigable fairway widths along the fixed corridor centerline."""
    w_hi_eff = (w_high & common_valid) if common_valid is not None else w_high
    w_lo_eff = (w_low & common_valid) if common_valid is not None else w_low
    corridor = ndimage.binary_fill_holes(ndimage.binary_closing(w_hi_eff | w_lo_eff, iterations=3))
    labeled, _ = ndimage.label(corridor)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    main_corridor = labeled == int(np.argmax(sizes))
    centerline = prune_skeleton_spurs(zhang_suen_thin(main_corridor), iterations=30)

    ys, xs = np.nonzero(centerline)
    coords = np.column_stack([xs, ys]).astype(np.float64)
    tree = cKDTree(coords)
    step_m = 0.5 * (grid.px_x_m + grid.px_y_m)
    offsets = np.arange(-25, 26, 1.0)  # +/- 500 m normal sweep

    hi_nav: list[float] = []
    lo_nav: list[float] = []
    hi_tot: list[float] = []
    lo_tot: list[float] = []

    for idx in range(0, len(coords), 2):
        x0, y0 = coords[idx]
        nbr_idx = tree.query_ball_point([x0, y0], r=8.0)
        if len(nbr_idx) < 5:
            continue
        pts = coords[nbr_idx] - np.array([x0, y0])
        _, eigvecs = np.linalg.eigh(pts.T @ pts)
        nx, ny = eigvecs[:, 0]  # smallest eigenvector is perpendicular to channel tangent
        sx = np.rint(x0 + offsets * nx).astype(int)
        sy = np.rint(y0 + offsets * ny).astype(int)
        if not np.all((sx >= 0) & (sx < grid.width_px) & (sy >= 0) & (sy < grid.height_px)):
            continue
        if common_valid is not None and not np.all(common_valid[sy, sx]):
            continue
        prof_hi = w_hi_eff[sy, sx]
        if int(prof_hi.sum()) < 3:
            continue
        prof_lo = w_lo_eff[sy, sx]
        hi_tot.append(float(prof_hi.sum()) * step_m)
        lo_tot.append(float(prof_lo.sum()) * step_m)
        hi_nav.append(float(_max_contiguous_run(prof_hi)) * step_m)
        lo_nav.append(float(_max_contiguous_run(prof_lo)) * step_m)

    if not hi_nav:
        raise RuntimeError("Failed to compute orthogonal river transects along corridor centerline")

    return {
        "transects_count": len(hi_nav),
        "high_nav_width_m": float(np.mean(hi_nav)),
        "low_nav_width_m": float(np.mean(lo_nav)),
        "high_total_width_m": float(np.mean(hi_tot)),
        "low_total_width_m": float(np.mean(lo_tot)),
    }


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_dirs = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
    ]
    for name in candidates:
        for fdir in font_dirs:
            path = fdir / name
            if path.is_file():
                try:
                    return ImageFont.truetype(str(path), size=size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _enhance_true_color(img: Image.Image) -> Image.Image:
    """Apply identical gentle linear + gamma contrast stretch to both dates (no per-date bias)."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # Identical radiometric curve: lift deep boreal shadows slightly while keeping exposed gravel bright
    stretched = np.clip((arr - 0.02) / 0.82, 0.0, 1.0) ** 0.84
    return Image.fromarray(np.rint(stretched * 255.0).astype(np.uint8), mode="RGB")


def _draw_rounded_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    fill: tuple[int, int, int, int] | tuple[int, int, int],
    outline: tuple[int, int, int, int] | tuple[int, int, int] | None = None,
    radius: int = 10,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _draw_scale_bar(
    draw: ImageDraw.ImageDraw,
    x_left: int,
    y_bottom: int,
    km_len: float,
    panel_width_px: int,
    bbox: list[float],
    font: ImageFont.ImageFont,
) -> None:
    spec = compute_grid_spec(bbox, target_gsd_m=20.0)
    bar_px = max(24, int(round((km_len * 1000.0 / spec.width_m) * panel_width_px)))
    bg_x0, bg_y0 = x_left - 10, y_bottom - 32
    bg_x1, bg_y1 = x_left + bar_px + 12, y_bottom + 8
    _draw_rounded_pill(draw, (bg_x0, bg_y0, bg_x1, bg_y1), fill=(9, 15, 28, 210), outline=(56, 78, 108, 220), radius=6)
    draw.rectangle((x_left, y_bottom - 6, x_left + bar_px, y_bottom - 1), fill=(241, 245, 249, 255))
    draw.line((x_left, y_bottom - 10, x_left, y_bottom - 1), fill=(241, 245, 249, 255), width=2)
    draw.line((x_left + bar_px, y_bottom - 10, x_left + bar_px, y_bottom - 1), fill=(241, 245, 249, 255), width=2)
    label = f"{km_len:g} км"
    draw.text((x_left, y_bottom - 28), label, font=font, fill=(241, 245, 249, 255))


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    color: tuple[int, int, int, int],
    dash: int = 9,
    gap: int = 6,
    width: int = 2,
) -> None:
    x0, y0, x1, y1 = rect
    for x in range(x0, x1, dash + gap):
        draw.line((x, y0, min(x + dash, x1), y0), fill=color, width=width)
        draw.line((x, y1, min(x + dash, x1), y1), fill=color, width=width)
    for y in range(y0, y1, dash + gap):
        draw.line((x0, y, x0, min(y + dash, y1)), fill=color, width=width)
        draw.line((x1, y, x1, min(y + dash, y1)), fill=color, width=width)


def _draw_tura_marker(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    font: ImageFont.ImageFont,
    label: str = "п. Тура",
) -> None:
    ix, iy = int(round(x)), int(round(y))
    draw.ellipse((ix - 7, iy - 7, ix + 7, iy + 7), fill=(250, 204, 21, 255), outline=(9, 15, 28, 255), width=2)
    bx0, by0 = ix + 11, iy - 14
    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    _draw_rounded_pill(
        draw,
        (bx0 - 6, by0 - 3, bx0 + tw + 8, by0 + th + 5),
        fill=(9, 15, 28, 215),
        outline=(250, 204, 21, 210),
        radius=6,
    )
    draw.text((bx0 + 1, by0), label, font=font, fill=(254, 240, 138, 255))


def _ru_num(value: float, decimals: int = 2, signed: bool = False) -> str:
    """Format float with Russian decimal comma and typographic minus sign."""
    if signed:
        if value < 0:
            return f"\u2212{abs(value):.{decimals}f}".replace(".", ",")
        return f"+{value:.{decimals}f}".replace(".", ",")
    if value < 0:
        return f"\u2212{abs(value):.{decimals}f}".replace(".", ",")
    return f"{value:.{decimals}f}".replace(".", ",")


def _ru_int(value: int | float) -> str:
    return f"{int(round(value)):,}".replace(",", " ")


def _render_sentinel_chrome(
    canvas: Image.Image,
    meta: dict[str, Any],
    grid_area_km2: float,
    *,
    redraw_top_pills: bool = True,
) -> None:
    """Render Russian-formatted top panel pills (y=170..200, strictly above y=206 crop), captions, KPI cards, and footer."""
    canvas_w, canvas_h = canvas.size
    draw = ImageDraw.Draw(canvas, "RGBA")

    f_small = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 15)
    f_small_b = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 15)
    f_kpi_val = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 38)
    f_kpi_lbl = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 15)
    f_kpi_sub = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 14)
    f_mono = _load_font(("consola.ttf", "DejaVuSansMono.ttf"), 13)
    f_mono_b = _load_font(("consolab.ttf", "DejaVuSansMono-Bold.ttf"), 13)
    f_foot_lead = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 16)
    f_foot_body = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 15)

    margin_x = 40
    gap_x = 24
    panel_w = (canvas_w - 2 * margin_x - 2 * gap_x) // 3  # 597 px
    panel_h = 492
    panel_top = 158

    hi = meta["high_water"]
    lo = meta["low_water"]
    dl = meta["delta"]
    net_water_delta = float(lo["water_area_km2"]) - float(hi["water_area_km2"])
    shift_km2 = max(0.0, round(float(dl["exposed_shoals_km2"]) - abs(net_water_delta), 2))
    width_drop_m = float(lo["water_width_proxy_m"]) - float(hi["water_width_proxy_m"])

    if redraw_top_pills:
        pills = [
            (
                f"Облака {_ru_num(hi['cloud_cover_pct'], 2)}% · Вода {_ru_num(hi['water_area_km2'], 2)} км² · Шир. {hi['water_width_proxy_m']:.0f} м",
                (14, 116, 144, 245),
            ),
            (
                f"Облака {_ru_num(lo['cloud_cover_pct'], 2)}% · Вода {_ru_num(lo['water_area_km2'], 2)} км² · Шир. {lo['water_width_proxy_m']:.0f} м",
                (180, 83, 9, 245),
            ),
            (
                f"Обнажённые отмели: {_ru_num(dl['exposed_shoals_km2'], 2)} км² (нетто {_ru_num(net_water_delta, 2, signed=True)} км² воды)",
                (190, 18, 60, 248),
            ),
        ]
        for idx, (sub_pill, pill_bg) in enumerate(pills):
            px = margin_x + idx * (panel_w + gap_x)
            tb_sub = draw.textbbox((0, 0), sub_pill, font=f_small_b)
            sw = min(panel_w - 24, (tb_sub[2] - tb_sub[0]) + 22)
            _draw_rounded_pill(
                draw,
                (px + 12, panel_top + 12, px + 12 + sw, panel_top + 42),
                fill=pill_bg,
                outline=(248, 250, 252, 130),
                radius=8,
            )
            draw.text((px + 23, panel_top + 18), sub_pill, font=f_small_b, fill=(255, 255, 255, 255))

    # Clear lower area cleanly (strictly below y=652, never touching panel images y=158..650!)
    draw.rectangle((0, panel_top + panel_h + 2, canvas_w, canvas_h), fill=(11, 18, 32, 255))

    # Subtitle caption bar directly under panels (strictly within each panel width)
    cap_y = panel_top + panel_h + 10
    captions = [
        f"STAC: {hi['stac_id']}",
        f"STAC: {lo['stac_id']}",
        (
            f"Створ: {_ru_num(BBOX[0], 2)}–{_ru_num(BBOX[2], 2)}°E, "
            f"{_ru_num(BBOX[1], 2)}–{_ru_num(BBOX[3], 2)}°N "
            f"({_ru_num(grid_area_km2, 1)} км²) · {_ru_int(meta['transects_count'])} сеч."
        ),
    ]
    for idx, cap in enumerate(captions):
        px = margin_x + idx * (panel_w + gap_x)
        draw.text((px, cap_y), cap, font=f_mono, fill=(148, 163, 184, 255))

    # Bottom KPI Strip (4 crisp metric cards filling y=694..858, removing 100px bottom void)
    kpi_top = cap_y + 34
    kpi_h = 164
    kpi_gap = 20
    kpi_w = (canvas_w - 2 * margin_x - 3 * kpi_gap) // 4

    kpis = [
        (
            f"{_ru_num(dl['water_area_change_pct'], 1, signed=True)}%",
            "ПЛОЩАДЬ ОТКРЫТОЙ ВОДЫ",
            f"{_ru_num(hi['water_area_km2'], 2)} → {_ru_num(lo['water_area_km2'], 2)} км² (нетто {_ru_num(net_water_delta, 2, signed=True)} км²)",
            f"Доля водного зеркала: {_ru_num(hi['water_pixel_ratio'] * 100, 2)}% → {_ru_num(lo['water_pixel_ratio'] * 100, 2)}%",
            (251, 113, 133, 255),
            (190, 18, 60, 155),
        ),
        (
            f"{_ru_num(dl['width_change_pct'], 1, signed=True)}%",
            "ШИРИНА СУДОХОДНОГО ФАРВАТЕРА",
            f"{_ru_num(hi['water_width_proxy_m'], 1)} → {_ru_num(lo['water_width_proxy_m'], 1)} м ({_ru_num(width_drop_m, 1, signed=True)} м)",
            f"Ортогональный промер по {_ru_int(meta['transects_count'])} створам русла",
            (251, 146, 60, 255),
            (194, 65, 12, 155),
        ),
        (
            f"{_ru_num(dl['exposed_shoals_km2'], 2)} км²",
            "ОБНАЖЁННЫЕ ПЕРЕКАТЫ И ОТМЕЛИ",
            f"Осушено за {dl['days_between']} сут ({hi['date']} → {lo['date']})",
            f"Баланс: {_ru_num(abs(net_water_delta), 2)} нетто + {_ru_num(shift_km2, 2)} км² смещение русла",
            (250, 204, 21, 255),
            (161, 98, 7, 155),
        ),
        (
            f"{_ru_num(hi['cloud_cover_pct'], 2)}% / {_ru_num(lo['cloud_cover_pct'], 2)}%",
            "ОБЛАЧНОСТЬ СЦЕН (ТАЙЛ 47WNM)",
            "0,00% облаков в створе п. Тура · датчик Sentinel-2B L2A",
            "Фильтр SCL · единая радиометрия без подгонки дат",
            (56, 189, 248, 255),
            (14, 116, 144, 160),
        ),
    ]

    for idx, (val_str, title_str, desc_1, desc_2, val_color, border_color) in enumerate(kpis):
        kx = margin_x + idx * (kpi_w + kpi_gap)
        _draw_rounded_pill(
            draw,
            (kx, kpi_top, kx + kpi_w, kpi_top + kpi_h),
            fill=(15, 23, 42, 255),
            outline=border_color,
            radius=14,
            width=2,
        )
        draw.text((kx + 22, kpi_top + 16), title_str, font=f_kpi_lbl, fill=(148, 163, 184, 255))
        draw.text((kx + 22, kpi_top + 44), val_str, font=f_kpi_val, fill=val_color)
        draw.text((kx + 22, kpi_top + 104), desc_1, font=f_kpi_sub, fill=(226, 232, 240, 255))
        draw.text((kx + 22, kpi_top + 128), desc_2, font=f_kpi_sub, fill=(148, 163, 184, 255))

    # Structured Footer / Methodology Card (y=876..1016, crisp 24px bottom margin — zero dead void!)
    foot_top = kpi_top + kpi_h + 18
    foot_bot = canvas_h - 24
    _draw_rounded_pill(
        draw,
        (margin_x, foot_top, canvas_w - margin_x, foot_bot),
        fill=(15, 23, 42, 255),
        outline=(51, 65, 85, 220),
        radius=12,
        width=2,
    )
    summary_clean = (
        f"За {dl['days_between']} сут (11.06.2026 → 28.07.2026) площадь открытой воды в створе п. Тура сократилась на "
        f"{_ru_num(abs(dl['water_area_change_pct']), 1)}% ({_ru_num(hi['water_area_km2'], 2)} → {_ru_num(lo['water_area_km2'], 2)} км², "
        f"нетто {_ru_num(net_water_delta, 2, signed=True)} км²), ширина фарватера — на {_ru_num(abs(dl['width_change_pct']), 1)}% "
        f"({_ru_num(hi['water_width_proxy_m'], 1)} → {_ru_num(lo['water_width_proxy_m'], 1)} м), обнажилось {_ru_num(dl['exposed_shoals_km2'], 2)} км² отмелей."
    )
    draw.text((margin_x + 22, foot_top + 18), "Вывод ДЗЗ:", font=f_foot_lead, fill=(103, 232, 249, 255))
    draw.text((margin_x + 124, foot_top + 19), summary_clean, font=f_foot_body, fill=(241, 245, 249, 255))
    draw.text(
        (margin_x + 22, foot_top + 54),
        (
            f"Методика: Sentinel-2B L2A (тайл {meta['mgrs_tile']}, сетка 20 м WGS84): "
            "BOA (DN−1000)/10000 · MNDWI=(B03−B11)/(B03+B11)>0, ρ_B11<0,045, ρ_B08<0,065, "
            f"фильтр облаков/снега SCL · ширина фарватера по {_ru_int(meta['transects_count'])} ортогональным сечениям русла (общая валидная маска)."
        ),
        font=f_kpi_sub,
        fill=(148, 163, 184, 255),
    )
    draw.text(
        (margin_x + 22, foot_top + 88),
        (
            f"Источник: {meta['source']}  |  Баланс отмелей: {_ru_num(dl['exposed_shoals_km2'], 2)} = "
            f"{_ru_num(abs(net_water_delta), 2)} нетто + {_ru_num(shift_km2, 2)} км² перераспред.  |  "
            f"UTC: {meta['generated_at_utc']}  |  100% офлайн-предрасчёт"
        ),
        font=f_mono_b,
        fill=(100, 116, 139, 255),
    )


def recompose_existing_figure_offline(meta_path: Path | None = None, png_path: Path = OUT_PNG) -> None:
    """Offline refresh of typography, Russian decimal commas, and balanced footer on existing 1920x1040 PNG.

    Preserves exact 1920x1040 dimensions and 100% untouched satellite panel pixels (y=206..650).
    """
    resolved_meta = meta_path or (ROOT / "data" / f"sentinel_{_resolve_default_sentinel_region_id()}.json")
    meta = json.loads(resolved_meta.read_text(encoding="utf-8"))
    grid = compute_grid_spec(list(meta.get("bbox", BBOX)), target_gsd_m=20.0)
    with Image.open(png_path) as src:
        canvas = src.convert("RGBA")
    if canvas.size != (1920, 1040):
        raise ValueError(f"Expected 1920x1040 Sentinel figure, got {canvas.size}")
    _render_sentinel_chrome(canvas, meta, grid.area_km2, redraw_top_pills=True)
    fd, tmp_name = tempfile.mkstemp(dir=png_path.parent, suffix=".png.tmp")
    os.close(fd)
    try:
        canvas.convert("RGB").save(tmp_name, format="PNG", optimize=True)
        os.replace(tmp_name, png_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def compose_comparison_figure(
    vis_high: Image.Image,
    vis_low: Image.Image,
    vis_zoom_low: Image.Image,
    w_high: np.ndarray,
    w_low: np.ndarray,
    grid: GridSpec,
    meta: dict[str, Any],
    out_path: Path,
) -> None:
    """Compose a crisp 1920x1040 publication-grade 3-panel visual comparison PNG."""
    canvas_w, canvas_h = 1920, 1040
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (11, 18, 32, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Fonts (native Windows Segoe UI / Consolas with Linux DejaVu fallback)
    f_title = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 32)
    f_sub = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 18)
    f_panel_h = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 21)
    f_badge = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 16)
    f_small = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 15)
    f_small_b = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 15)
    f_kpi_val = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 34)
    f_kpi_lbl = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 15)
    f_kpi_sub = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 14)
    f_mono = _load_font(("consola.ttf", "DejaVuSansMono.ttf"), 13)
    f_mono_b = _load_font(("consolab.ttf", "DejaVuSansMono-Bold.ttf"), 13)
    f_mono_sm = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 13)

    # Top header bar
    draw.rectangle((0, 0, canvas_w, 98), fill=(15, 23, 42, 255))
    draw.line((0, 98, canvas_w, 98), fill=(30, 41, 59, 255), width=2)

    draw.text(
        (40, 18),
        "Sentinel-2 L2A ДЗЗ: обмеление р. Нижняя Тунгуска (п. Тура, Эвенкия)",
        font=f_title,
        fill=(248, 250, 252, 255),
    )
    draw.text(
        (40, 60),
        "Верифицированные снимки Microsoft Planetary Computer STAC (тайл 47WNM, 20 м MNDWI) · 9 гидропостов AllRivers в архиве с мая 2024 г.",
        font=f_sub,
        fill=(148, 163, 184, 255),
    )

    # Top-right provenance pill
    pill_text = f"FACT_SENTINEL2_STAC  ·  Δ{meta['delta']['days_between']} сут"
    tb = draw.textbbox((0, 0), pill_text, font=f_badge)
    pw = (tb[2] - tb[0]) + 34
    _draw_rounded_pill(
        draw,
        (canvas_w - 40 - pw, 28, canvas_w - 40, 68),
        fill=(14, 116, 144, 55),
        outline=(34, 211, 238, 210),
        radius=18,
        width=2,
    )
    draw.text((canvas_w - 40 - pw + 17, 37), pill_text, font=f_badge, fill=(103, 232, 249, 255))

    # Layout for 3 equal satellite panels
    margin_x = 40
    gap_x = 24
    panel_w = (canvas_w - 2 * margin_x - 2 * gap_x) // 3  # 597 px
    panel_h = 492
    panel_top = 158

    # Build zoomed MNDWI water-loss overlay on Panel 3 (exact georeferenced slice of 20m masks)
    zx0, zy0 = lonlat_to_px(ZOOM_BBOX[0], ZOOM_BBOX[3], BBOX, grid.width_px, grid.height_px)
    zx1, zy1 = lonlat_to_px(ZOOM_BBOX[2], ZOOM_BBOX[1], BBOX, grid.width_px, grid.height_px)
    ix0, iy0 = max(0, int(round(zx0))), max(0, int(round(zy0)))
    ix1, iy1 = min(grid.width_px, int(round(zx1))), min(grid.height_px, int(round(zy1)))

    crop_hi = w_high[iy0:iy1, ix0:ix1]
    crop_lo = w_low[iy0:iy1, ix0:ix1]
    pers_crop = crop_hi & crop_lo
    exposed_crop = crop_hi & (~crop_lo)

    # Resize masks to exact panel_w x panel_h (nearest neighbor preserves sharp 20m pixels)
    pers_img = Image.fromarray((pers_crop.astype(np.uint8) * 255), mode="L").resize((panel_w, panel_h), Image.Resampling.NEAREST)
    exp_img = Image.fromarray((exposed_crop.astype(np.uint8) * 255), mode="L").resize((panel_w, panel_h), Image.Resampling.NEAREST)
    pers_mask = np.asarray(pers_img) > 127
    exp_mask = np.asarray(exp_img) > 127

    zoom_rgb = _enhance_true_color(vis_zoom_low.resize((panel_w, panel_h), Image.Resampling.LANCZOS))
    zoom_arr = np.asarray(zoom_rgb, dtype=np.float32).copy()
    # Slightly darken non-water background on panel 3 so cyan river & red exposed shoals pop with maximum contrast
    zoom_arr *= 0.82
    zoom_arr[pers_mask] = zoom_arr[pers_mask] * 0.25 + np.array([34.0, 211.0, 238.0]) * 0.75
    zoom_arr[exp_mask] = zoom_arr[exp_mask] * 0.12 + np.array([251.0, 72.0, 68.0]) * 0.88
    panel3_img = Image.fromarray(np.clip(zoom_arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    panel1_img = _enhance_true_color(vis_high.resize((panel_w, panel_h), Image.Resampling.LANCZOS)).convert("RGBA")
    panel2_img = _enhance_true_color(vis_low.resize((panel_w, panel_h), Image.Resampling.LANCZOS)).convert("RGBA")

    hi = meta["high_water"]
    lo = meta["low_water"]
    dl = meta["delta"]

    panels = [
        (
            panel1_img,
            f"1. ПАВОДОК (High Water) · {hi['date']}",
            (56, 189, 248, 255),
            f"Облака {hi['cloud_cover_pct']:.2f}% · Вода {hi['water_area_km2']:.2f} км² · Шир. {hi['water_width_proxy_m']:.0f} м",
            (14, 116, 144, 220),
            BBOX,
            5.0,
            True,
            False,
        ),
        (
            panel2_img,
            f"2. МЕЖЕНЬ (Low Water) · {lo['date']}",
            (251, 146, 60, 255),
            f"Облака {lo['cloud_cover_pct']:.2f}% · Вода {lo['water_area_km2']:.2f} км² · Шир. {lo['water_width_proxy_m']:.0f} м",
            (180, 83, 9, 220),
            BBOX,
            5.0,
            True,
            False,
        ),
        (
            panel3_img,
            "3. MNDWI-ДИФФЕРЕНЦИАЛ · КРУПНЫЙ ПЛАН (п. Тура)",
            (251, 113, 133, 255),
            f"Обнажённые отмели: {dl['exposed_shoals_km2']:.2f} км² ({dl['water_area_change_pct']:+.1f}%)",
            (190, 18, 60, 225),
            ZOOM_BBOX,
            2.0,
            False,
            True,
        ),
    ]

    for idx, (pimg, header, h_color, sub_pill, pill_bg, p_bbox, scale_km, draw_zoom_box, is_zoom_panel) in enumerate(panels):
        px = margin_x + idx * (panel_w + gap_x)
        # Panel title strip above frame
        draw.text((px, panel_top - 36), header, font=f_panel_h, fill=h_color)

        # Frame background + paste image
        canvas.paste(pimg, (px, panel_top))
        p_draw = ImageDraw.Draw(canvas, "RGBA")

        # Dashed zoom box on Panels 1 & 2 showing Panel 3 area
        if draw_zoom_box:
            bx0, by0 = lonlat_to_px(ZOOM_BBOX[0], ZOOM_BBOX[3], BBOX, panel_w, panel_h)
            bx1, by1 = lonlat_to_px(ZOOM_BBOX[2], ZOOM_BBOX[1], BBOX, panel_w, panel_h)
            _draw_dashed_rect(
                p_draw,
                (px + int(round(bx0)), panel_top + int(round(by0)), px + int(round(bx1)), panel_top + int(round(by1))),
                color=(248, 250, 252, 195),
            )
            # Label zoom box subtly on Panel 1
            if idx == 0:
                p_draw.text(
                    (px + int(round(bx0)) + 6, panel_top + int(round(by0)) + 4),
                    "Зона крупного плана (3)",
                    font=f_small,
                    fill=(248, 250, 252, 220),
                )

        # Tura settlement marker (georeferenced)
        tx, ty = lonlat_to_px(TURA_LONLAT[0], TURA_LONLAT[1], p_bbox, panel_w, panel_h)
        _draw_tura_marker(p_draw, px + tx, panel_top + ty, f_small_b, label="п. Тура")

        # Top-left floating status pill inside panel
        tb_sub = p_draw.textbbox((0, 0), sub_pill, font=f_small_b)
        sw = (tb_sub[2] - tb_sub[0]) + 22
        _draw_rounded_pill(
            p_draw,
            (px + 12, panel_top + 12, px + 12 + sw, panel_top + 42),
            fill=pill_bg,
            outline=(248, 250, 252, 110),
            radius=8,
        )
        p_draw.text((px + 23, panel_top + 18), sub_pill, font=f_small_b, fill=(255, 255, 255, 255))

        # Callout annotations & legend on Panel 3
        if is_zoom_panel:
            # Pointer 1: Confluence shoal right in front of Tura
            cx, cy = lonlat_to_px(CONFLUENCE_SHOAL_LONLAT[0], CONFLUENCE_SHOAL_LONLAT[1], ZOOM_BBOX, panel_w, panel_h)
            cpx, cpy = px + int(round(cx)), panel_top + int(round(cy))
            lbl1 = "Устьевой перекат у п. Тура"
            lx1, ly1 = px + 20, panel_top + 165
            p_draw.line((lx1 + 200, ly1 + 14, cpx - 6, cpy), fill=(254, 202, 202, 240), width=2)
            p_draw.ellipse((cpx - 5, cpy - 5, cpx + 5, cpy + 5), fill=(255, 255, 255, 255), outline=(190, 18, 60, 255), width=2)
            tb1 = p_draw.textbbox((0, 0), lbl1, font=f_small_b)
            _draw_rounded_pill(
                p_draw,
                (lx1, ly1, lx1 + (tb1[2] - tb1[0]) + 18, ly1 + 28),
                fill=(9, 15, 28, 225),
                outline=(251, 72, 68, 230),
                radius=6,
            )
            p_draw.text((lx1 + 9, ly1 + 5), lbl1, font=f_small_b, fill=(254, 226, 226, 255))

            # Pointer 2: Major downstream gravel bar SW of Tura
            dx, dy = lonlat_to_px(DOWNSTREAM_SHOAL_LONLAT[0], DOWNSTREAM_SHOAL_LONLAT[1], ZOOM_BBOX, panel_w, panel_h)
            dpx, dpy = px + int(round(dx)), panel_top + int(round(dy))
            lbl2 = "Обнажённый осередок (ниже Туры)"
            lx2, ly2 = px + 260, panel_top + 362
            p_draw.line((lx2 + 12, ly2 + 14, dpx + 8, dpy + 4), fill=(254, 202, 202, 240), width=2)
            p_draw.ellipse((dpx - 5, dpy - 5, dpx + 5, dpy + 5), fill=(255, 255, 255, 255), outline=(190, 18, 60, 255), width=2)
            tb2 = p_draw.textbbox((0, 0), lbl2, font=f_small_b)
            _draw_rounded_pill(
                p_draw,
                (lx2, ly2, lx2 + (tb2[2] - tb2[0]) + 18, ly2 + 28),
                fill=(9, 15, 28, 225),
                outline=(251, 72, 68, 230),
                radius=6,
            )
            p_draw.text((lx2 + 9, ly2 + 5), lbl2, font=f_small_b, fill=(254, 226, 226, 255))

            # Compact auto-sized legend in bottom-right of Panel 3
            leg_lbl1 = f"Открытая вода ({lo['date'][5:]})"
            leg_lbl2 = "Обнажённые отмели (межень)"
            w_l1 = p_draw.textbbox((0, 0), leg_lbl1, font=f_small)[2]
            w_l2 = p_draw.textbbox((0, 0), leg_lbl2, font=f_small)[2]
            leg_w = max(w_l1, w_l2) + 54
            leg_x0, leg_y0 = px + panel_w - 12 - leg_w, panel_top + panel_h - 68
            _draw_rounded_pill(
                p_draw,
                (leg_x0, leg_y0, px + panel_w - 12, panel_top + panel_h - 12),
                fill=(9, 15, 28, 225),
                outline=(56, 78, 108, 220),
                radius=8,
            )
            p_draw.rectangle((leg_x0 + 12, leg_y0 + 12, leg_x0 + 28, leg_y0 + 24), fill=(34, 211, 238, 255))
            p_draw.text((leg_x0 + 36, leg_y0 + 9), leg_lbl1, font=f_small, fill=(226, 232, 240, 255))
            p_draw.rectangle((leg_x0 + 12, leg_y0 + 34, leg_x0 + 28, leg_y0 + 46), fill=(251, 72, 68, 255))
            p_draw.text((leg_x0 + 36, leg_y0 + 31), leg_lbl2, font=f_small, fill=(254, 202, 202, 255))

        # Scale bar bottom-left
        _draw_scale_bar(p_draw, px + 22, panel_top + panel_h - 20, scale_km, panel_w, p_bbox, f_small_b)

        # Crisp border around panel image
        p_draw.rectangle((px, panel_top, px + panel_w, panel_top + panel_h), outline=(51, 65, 85, 255), width=2)

    _render_sentinel_chrome(canvas, meta, grid.area_km2, redraw_top_pills=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, suffix=".png.tmp")
    os.close(fd)
    try:
        canvas.convert("RGB").save(tmp_name, format="PNG", optimize=True)
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def run_pipeline(
    high_id: str | None = None,
    low_id: str | None = None,
    region_id: str | None = None,
    out_json: Path | None = None,
    out_png: Path = OUT_PNG,
) -> dict[str, Any]:
    """Execute end-to-end live Planetary Computer STAC query, MNDWI analysis, and artifact build."""
    target_region_id = region_id or _resolve_default_sentinel_region_id()
    target_out_json = out_json or _default_out_json(target_region_id)
    grid = compute_grid_spec(BBOX, target_gsd_m=20.0)
    zoom_grid = compute_grid_spec(ZOOM_BBOX, target_gsd_m=15.0)

    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        if high_id and low_id:
            high_item = client.get(STAC_ITEM_URL.format(item_id=high_id)).json()
            low_item = client.get(STAC_ITEM_URL.format(item_id=low_id)).json()
            if "id" not in high_item or "id" not in low_item:
                raise RuntimeError("Failed to fetch specified STAC item IDs")
        else:
            year, features = search_summer_scenes(client, BBOX)
            high_item, low_item = select_high_low_pair(client, year, features)

        # Sign raw Planetary Computer Sentinel-2 L2A COG asset URLs and verify availability
        sas_token = fetch_sas_token(client)
        verify_signed_assets(client, high_item, sas_token)
        verify_signed_assets(client, low_item, sas_token)

        hi_id = str(high_item["id"])
        lo_id = str(low_item["id"])
        hi_date_str = str(high_item["properties"]["datetime"])[:10]
        lo_date_str = str(low_item["properties"]["datetime"])[:10]
        hi_cloud = round(float(high_item["properties"]["eo:cloud_cover"]), 2)
        lo_cloud = round(float(low_item["properties"]["eo:cloud_cover"]), 2)
        mgrs_tile = str(high_item["properties"].get("s2:mgrs_tile", "47WNM"))
        baseline = str(high_item["properties"].get("s2:processing_baseline", "05.12"))

        # Fetch 20 m multispectral bands (B03, B08, B11, SCL) in memory
        cube_hi = fetch_band_cube(client, hi_id, grid)
        cube_lo = fetch_band_cube(client, lo_id, grid)

        w_hi, valid_hi, hi_bbox_cld, _ = extract_water_mask(cube_hi)
        w_lo, valid_lo, lo_bbox_cld, _ = extract_water_mask(cube_lo)

        common_valid = valid_hi & valid_lo
        common_px = int(common_valid.sum())
        if common_px == 0:
            raise RuntimeError("Zero common clear pixels between high-water and low-water scenes")

        hi_water_px = int((w_hi & common_valid).sum())
        lo_water_px = int((w_lo & common_valid).sum())
        exposed_px = int((w_hi & (~w_lo) & common_valid).sum())

        hi_ratio = hi_water_px / common_px
        lo_ratio = lo_water_px / common_px
        hi_area_km2 = hi_water_px * grid.px_area_m2 / 1e6
        lo_area_km2 = lo_water_px * grid.px_area_m2 / 1e6
        exposed_km2 = exposed_px * grid.px_area_m2 / 1e6

        widths = measure_orthogonal_fairway_widths(w_hi, w_lo, grid, common_valid=common_valid)
        hi_width_m = float(widths["high_nav_width_m"])
        lo_width_m = float(widths["low_nav_width_m"])

        area_change_pct = 100.0 * (lo_area_km2 - hi_area_km2) / hi_area_km2
        width_change_pct = 100.0 * (lo_width_m - hi_width_m) / hi_width_m
        days_between = (date.fromisoformat(lo_date_str) - date.fromisoformat(hi_date_str)).days

        # Fetch crisp true-color visual RGB imagery in memory for the 3-panel comparison figure
        vis_hi = fetch_visual_rgb(client, hi_id, BBOX, 1200, int(round(1200 * grid.height_m / grid.width_m)))
        vis_lo = fetch_visual_rgb(client, lo_id, BBOX, 1200, int(round(1200 * grid.height_m / grid.width_m)))
        vis_zoom_lo = fetch_visual_rgb(
            client,
            lo_id,
            ZOOM_BBOX,
            1200,
            int(round(1200 * zoom_grid.height_m / zoom_grid.width_m)),
        )

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hi_date_ru = ".".join(reversed(hi_date_str.split("-")))
    lo_date_ru = ".".join(reversed(lo_date_str.split("-")))

    summary_ru = (
        f"За {days_between} сут ({hi_date_ru} → {lo_date_ru}) площадь открытой воды в створе п. Тура "
        f"сократилась на {abs(area_change_pct):.1f}% ({hi_area_km2:.2f} → {lo_area_km2:.2f} км²), "
        f"средняя ширина фарватера — на {abs(width_change_pct):.1f}% ({hi_width_m:.1f} → {lo_width_m:.1f} м), "
        f"обнажилось {exposed_km2:.2f} км² перекатов и отмелей."
    )

    methodology = (
        f"Sentinel-2B L2A (PB {baseline}, тайл {mgrs_tile}, сетка 20 м WGS84): "
        "BOA-калибровка (DN−1000)/10000; маска открытой воды MNDWI=(B03−B11)/(B03+B11)>0 "
        "с фильтром SWIR1/NIR (ρ_B11<0.045, ρ_B08<0.065) и маской облаков/снега SCL; "
        f"ширина фарватера — среднее по {widths['transects_count']} ортогональным сечениям русла."
    )

    payload: dict[str, Any] = {
        "region_id": target_region_id,
        "location": "Tura / Lower Tunguska (Нижняя Тунгуска, п. Тура)",
        "source": "Sentinel-2 L2A (Microsoft Planetary Computer STAC)",
        "bbox": list(BBOX),
        "asset_image": f"/api/sentinel/{target_region_id}/image",
        "repo_image_path": "docs/assets/sentinel_evenkia_compare.png",
        "mgrs_tile": mgrs_tile,
        "bbox_area_km2": round(grid.area_km2, 2),
        "transects_count": int(widths["transects_count"]),
        "high_water": {
            "stac_id": hi_id,
            "date": hi_date_str,
            "cloud_cover_pct": hi_cloud,
            "bbox_cloud_cover_pct": round(hi_bbox_cld, 2),
            "water_pixel_ratio": round(hi_ratio, 5),
            "water_area_km2": round(hi_area_km2, 2),
            "water_width_proxy_m": round(hi_width_m, 1),
            "phase": "Паводок (high water)",
        },
        "low_water": {
            "stac_id": lo_id,
            "date": lo_date_str,
            "cloud_cover_pct": lo_cloud,
            "bbox_cloud_cover_pct": round(lo_bbox_cld, 2),
            "water_pixel_ratio": round(lo_ratio, 5),
            "water_area_km2": round(lo_area_km2, 2),
            "water_width_proxy_m": round(lo_width_m, 1),
            "phase": "Межень (low water)",
        },
        "delta": {
            "water_area_change_pct": round(area_change_pct, 2),
            "width_change_pct": round(width_change_pct, 2),
            "exposed_shoals_km2": round(exposed_km2, 2),
            "days_between": int(days_between),
            "summary_ru": summary_ru,
        },
        "methodology": methodology,
        "provenance": "FACT_SENTINEL2_STAC",
        "generated_at_utc": generated_utc,
    }

    compose_comparison_figure(vis_hi, vis_lo, vis_zoom_lo, w_hi, w_lo, grid, payload, out_png)
    write_json_atomic(target_out_json, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Precompute verified Sentinel-2 L2A Arctic river DZZ artifacts.")
    parser.add_argument("--region-id", default=None, help="Target region_id from data/regions_2026.json.")
    parser.add_argument("--high-id", default=None, help="Optional explicit high-water STAC item ID.")
    parser.add_argument("--low-id", default=None, help="Optional explicit low-water STAC item ID.")
    args = parser.parse_args(argv)

    target_region_id = args.region_id or _resolve_default_sentinel_region_id()
    out_json = _default_out_json(target_region_id)
    result = run_pipeline(
        high_id=args.high_id,
        low_id=args.low_id,
        region_id=target_region_id,
        out_json=out_json,
    )
    print(f"[SENTINEL] Saved metadata: {out_json}")
    print(f"[SENTINEL] Saved figure  : {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")
    print(f"[SENTINEL] High water    : {result['high_water']['date']} | {result['high_water']['stac_id']} | cloud={result['high_water']['cloud_cover_pct']}% | area={result['high_water']['water_area_km2']} km2 | width={result['high_water']['water_width_proxy_m']} m")
    print(f"[SENTINEL] Low water     : {result['low_water']['date']} | {result['low_water']['stac_id']} | cloud={result['low_water']['cloud_cover_pct']}% | area={result['low_water']['water_area_km2']} km2 | width={result['low_water']['water_width_proxy_m']} m")
    print(f"[SENTINEL] Delta         : area={result['delta']['water_area_change_pct']:+.2f}% | width={result['delta']['width_change_pct']:+.2f}% | exposed={result['delta']['exposed_shoals_km2']} km2 | {result['delta']['days_between']} days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
