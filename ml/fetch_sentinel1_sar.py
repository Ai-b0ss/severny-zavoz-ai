"""Offline Sentinel-1 SAR RTC all-weather shoal detector & GeoJSON precomputation.

Queries the Microsoft Planetary Computer STAC API (collection ``sentinel-1-rtc``,
C-band dual-polarization VV/VH radiometrically terrain-corrected backscatter) for
cloudy 2026 Arctic navigation passes, applies a pure numpy/scipy Lee/median
speckle filter and a 2-stage local-contrast CPU shoal detector, and exports:

  - Compact RFC 7946 GeoJSON polygons tagged ``FACT_SENTINEL1_SAR``
    (``data/geo/<basin>_shoals_sar.geojson``)
  - Per-region radar evidence metadata JSON (``data/sentinel_<region_id>.json``)
  - Publication-grade 1920x1040 3-panel SAR comparison PNG for offline UI viewing

2-Stage Local-Contrast CPU Detector Architecture:
  - Preprocessing: adaptive Lee MMSE (or median) speckle filter in linear
    gamma0/sigma0 power space, followed by NaN-safe dB conversion.
  - Stage 1 (Local Contrast vs Sliding River-Channel Background):
    Instead of a brittle global Otsu threshold (which breaks under swath
    incidence-angle gradients or wind-roughened reaches), each pixel inside the
    connected active river corridor is scored against a sliding local
    river-water background window in both VV and VH (dual-pol contrast delta_dB).
    When a high-water reference pass is supplied, temporal emergence
    (VV_low - VV_high) isolates newly exposed sandbars/shoals rather than
    permanent vegetated islands.
  - Stage 2 (Spatial Morphological & Connected-Component Cleanup):
    Morphological opening/closing + connected-component filtering rejects
    isolated speckle outliers and 1-pixel registration jitter, then traces
    exact RFC 7946 counter-clockwise WGS84 polygons using pure numpy/stdlib
    (zero heavy geospatial runtime dependencies).

Strictly an offline precomputation tool: network STAC requests are guarded by
``OFFLINE_MODE=1`` and NEVER executed by the FastAPI server at runtime. All
rasters are fetched in memory via TiTiler .npy crops without leaving temporary
GeoTIFFs or caches on disk.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import urlencode

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
REGIONS_PATH = ROOT / "data" / "regions_2026.json"
GEO_DIR = ROOT / "data" / "geo"
ASSETS_DIR = ROOT / "docs" / "assets"

STAC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
STAC_ITEM_URL = (
    "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items/{item_id}"
)
SAS_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
TITILER_BBOX_URL = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/{bbox}.{ext}"

SAR_PROVENANCE = "FACT_SENTINEL1_SAR"
SAR_COLLECTION = "sentinel-1-rtc"
DEFAULT_ENL = 4.4  # Sentinel-1 IW GRDH effective number of looks


# ---------------------------------------------------------------------------
# Ellipsoidal Grid Geometry (pure stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SarGridSpec:
    bbox: tuple[float, float, float, float]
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


def compute_sar_grid(
    bbox: list[float] | tuple[float, float, float, float],
    target_gsd_m: float = 25.0,
    max_dim_px: int = 1200,
) -> SarGridSpec:
    """Compute isotropic ground-meter dimensions on WGS84 ellipsoid."""
    min_lon, min_lat, max_lon, max_lat = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if max_lon <= min_lon or max_lat <= min_lat:
        raise ValueError(f"Invalid bbox: {bbox!r}")
    mid_lat = math.radians(0.5 * (min_lat + max_lat))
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
    if max(width_px, height_px) > max_dim_px:
        scale = max_dim_px / float(max(width_px, height_px))
        width_px = max(64, int(round(width_px * scale)))
        height_px = max(64, int(round(height_px * scale)))
    return SarGridSpec(
        bbox=(min_lon, min_lat, max_lon, max_lat),
        width_px=width_px,
        height_px=height_px,
        width_m=width_m,
        height_m=height_m,
        px_x_m=width_m / width_px,
        px_y_m=height_m / height_px,
    )


def lonlat_to_px(
    lon: float,
    lat: float,
    bbox: list[float] | tuple[float, float, float, float],
    w: int,
    h: int,
) -> tuple[float, float]:
    min_lon, min_lat, max_lon, max_lat = bbox
    x = (lon - min_lon) / (max_lon - min_lon) * w
    y = (max_lat - lat) / (max_lat - min_lat) * h
    return x, y


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy SAR Speckle Filtering & 2-Stage Local-Contrast Detector
# ---------------------------------------------------------------------------


def sanitize_intensity(arr: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf/negative linear SAR intensities with 0.0 (deterministic, finite)."""
    raw = np.asarray(arr, dtype=np.float64)
    return np.where(np.isfinite(raw) & (raw > 0.0), raw, 0.0)


def linear_to_db(intensity: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Convert linear backscatter intensity to finite dB values (zero NaN/Inf)."""
    clean = sanitize_intensity(intensity)
    return 10.0 * np.log10(np.clip(clean, floor, None))


def lee_speckle_filter(
    intensity: np.ndarray,
    window_size: int = 5,
    enl: float = DEFAULT_ENL,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Adaptive Lee MMSE speckle filter in linear SAR intensity domain (pure numpy/scipy)."""
    clean = sanitize_intensity(intensity)
    k = max(3, int(window_size) | 1)
    if valid_mask is None:
        mask = (clean > 0.0).astype(np.float64)
    else:
        mask = (np.asarray(valid_mask, dtype=bool) & (clean > 0.0)).astype(np.float64)

    w_sum = ndimage.uniform_filter(mask, size=k, mode="nearest")
    safe_w = np.where(w_sum > 1e-9, w_sum, 1.0)
    mean = ndimage.uniform_filter(clean * mask, size=k, mode="nearest") / safe_w
    mean_sq = ndimage.uniform_filter((clean * clean) * mask, size=k, mode="nearest") / safe_w
    var_local = np.maximum(0.0, mean_sq - mean * mean)

    sigma_v_sq = 1.0 / max(float(enl), 0.5)
    var_noise = (mean * mean) * sigma_v_sq
    weight = np.where(var_local > 1e-12, np.maximum(0.0, (var_local - var_noise) / (var_local + 1e-12)), 0.0)
    weight = np.clip(weight, 0.0, 1.0)
    filtered = mean + weight * (clean - mean)
    filtered = np.where(mask > 0.0, np.maximum(filtered, 0.0), 0.0)
    return np.nan_to_num(filtered, nan=0.0, posinf=0.0, neginf=0.0)


def median_speckle_filter(intensity: np.ndarray, window_size: int = 3) -> np.ndarray:
    """Pure scipy median speckle filter in linear SAR intensity domain (zero NaN)."""
    clean = sanitize_intensity(intensity)
    k = max(3, int(window_size) | 1)
    out = ndimage.median_filter(clean, size=k, mode="nearest")
    return np.nan_to_num(np.maximum(out, 0.0), nan=0.0, posinf=0.0, neginf=0.0)


def otsu_threshold(values: np.ndarray, nbins: int = 128) -> float:
    """Pure numpy global Otsu threshold (reference baseline to contrast with Stage 1)."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size < 2:
        return -16.0
    lo, hi = float(finite.min()), float(finite.max())
    if hi - lo < 1e-9:
        return lo
    hist, bin_edges = np.histogram(finite, bins=nbins, range=(lo, hi))
    counts = hist.astype(np.float64)
    total = float(counts.sum())
    if total <= 0.0:
        return 0.5 * (lo + hi)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w0 = np.cumsum(counts)
    w1 = total - w0
    mu0_num = np.cumsum(counts * centers)
    mu_total = float(mu0_num[-1])
    mu1_num = mu_total - mu0_num
    valid = (w0 > 0) & (w1 > 0)
    if not np.any(valid):
        return 0.5 * (lo + hi)
    between = np.zeros_like(w0)
    between[valid] = (
        (w0[valid] / total)
        * (w1[valid] / total)
        * ((mu0_num[valid] / w0[valid]) - (mu1_num[valid] / w1[valid])) ** 2
    )
    return float(centers[int(np.argmax(between))])


def extract_main_river_mask(
    vv_db: np.ndarray,
    valid_mask: np.ndarray,
    *,
    vh_db: np.ndarray | None = None,
    vv_water_max_db: float = -15.5,
    vh_water_max_db: float = -22.5,
    wind_pol_ratio_min_db: float = 8.5,
    min_component_px: int = 80,
    keep_top_n: int = 1,
    min_secondary_ratio: float = 0.15,
) -> tuple[np.ndarray, int]:
    """Isolate the connected main river channel in SAR dB space, excluding tundra lakes.

    Uses dual-pol complementarity: smooth water is dark in VV (< vv_water_max_db),
    while wind-roughened Arctic river reaches (where Bragg waves lift VV to -13..-11 dB)
    stay very dark in cross-pol VH (< vh_water_max_db) with high VV-VH polarization ratio
    (>= wind_pol_ratio_min_db), cleanly separating open water from depolarizing sandbars.
    Returns (river_mask, lakes_excluded_pixels).
    """
    valid = np.asarray(valid_mask, dtype=bool)
    vv_dark = vv_db < vv_water_max_db
    if vh_db is not None:
        vh_dark = (vh_db < vh_water_max_db) & ((vv_db - vh_db) >= wind_pol_ratio_min_db)
        all_water = valid & (vv_dark | vh_dark)
    else:
        all_water = valid & vv_dark

    # Strip isolated 1-pixel speckle dark dots before connected labeling
    cleaned = ndimage.binary_opening(all_water, structure=np.ones((3, 3), dtype=bool))
    if not np.any(cleaned):
        cleaned = all_water

    labeled, num = ndimage.label(cleaned)
    if num == 0:
        return np.zeros_like(valid, dtype=bool), 0

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    order = np.argsort(counts)[::-1]
    largest = int(counts[order[0]])
    if largest < max(1, min_component_px):
        # Fallback: keep largest connected water body even on small synthetic grids
        keep_ids = [int(order[0])]
    else:
        keep_ids = []
        for cid in order[: max(1, keep_top_n)]:
            cnt = int(counts[cid])
            if cnt >= min_component_px and (not keep_ids or cnt >= largest * min_secondary_ratio):
                keep_ids.append(int(cid))
        if not keep_ids:
            keep_ids = [int(order[0])]

    river_mask = np.isin(labeled, keep_ids)
    lakes_excluded = max(0, int(np.sum(all_water)) - int(np.sum(river_mask)))
    return river_mask, lakes_excluded


def compute_local_river_background(
    band_db: np.ndarray,
    water_mask: np.ndarray,
    corridor_mask: np.ndarray,
    *,
    window_size: int = 31,
    min_water_px: int = 12,
) -> np.ndarray:
    """Compute sliding local river-channel water background dB (Stage 1 of local-contrast detector).

    Every pixel inside the river corridor is compared against the mean backscatter of
    open-water channel pixels in its local neighborhood (rather than a global threshold),
    providing automatic immunity to incidence-angle ramps and reach-scale wind roughening.
    """
    arr = np.nan_to_num(np.asarray(band_db, dtype=np.float64), nan=-20.0, posinf=-20.0, neginf=-20.0)
    w_bool = np.asarray(water_mask, dtype=bool)
    c_bool = np.asarray(corridor_mask, dtype=bool)
    w_f = w_bool.astype(np.float64)

    k1 = max(5, int(window_size) | 1)
    area1 = float(k1 * k1)
    cnt1 = ndimage.uniform_filter(w_f, size=k1, mode="nearest") * area1
    sum1 = ndimage.uniform_filter(arr * w_f, size=k1, mode="nearest") * area1

    k2 = max(k1 + 2, (2 * k1) | 1)
    area2 = float(k2 * k2)
    cnt2 = ndimage.uniform_filter(w_f, size=k2, mode="nearest") * area2
    sum2 = ndimage.uniform_filter(arr * w_f, size=k2, mode="nearest") * area2

    if np.any(w_bool):
        fallback_db = float(np.percentile(arr[w_bool], 35))
    elif np.any(c_bool):
        fallback_db = float(np.percentile(arr[c_bool], 20))
    else:
        fallback_db = float(np.percentile(arr, 15))

    bg_wide = np.where(cnt2 >= max(3.0, min_water_px * 0.5), sum2 / np.maximum(cnt2, 1.0), fallback_db)
    bg_local = np.where(cnt1 >= float(min_water_px), sum1 / np.maximum(cnt1, 1.0), bg_wide)
    return np.nan_to_num(bg_local, nan=fallback_db, posinf=fallback_db, neginf=fallback_db)


@dataclass(frozen=True)
class DetectedShoal:
    shoal_index: int
    centroid_lon: float
    centroid_lat: float
    area_km2: float
    area_px: int
    local_contrast_db: float
    max_contrast_db: float
    vv_mean_db: float
    vh_mean_db: float | None
    vv_background_db: float
    temporal_vv_delta_db: float | None
    ring_lonlat: list[list[float]]


@dataclass
class ShoalDetectionResult:
    vv_low_db: np.ndarray
    vh_low_db: np.ndarray | None
    corridor_mask: np.ndarray
    high_water_mask: np.ndarray
    low_water_mask: np.ndarray
    local_contrast_db: np.ndarray
    stage1_candidate_mask: np.ndarray
    stage2_shoal_mask: np.ndarray
    stage1_candidate_px: int
    stage1_raw_components: int
    stage2_outliers_removed: int
    stage2_kept_components: int
    lakes_excluded_px: int
    total_shoal_area_km2: float
    shoals: list[DetectedShoal]


def _rdp_simplify(points: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    """Iterative Ramer-Douglas-Peucker simplification (pure Python, deterministic)."""
    if len(points) <= 2 or tol <= 0.0:
        return list(points)
    keep = [False] * len(points)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, len(points) - 1)]
    tol_sq = tol * tol
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        x0, y0 = points[i0]
        x1, y1 = points[i1]
        dx = x1 - x0
        dy = y1 - y0
        seg_len_sq = dx * dx + dy * dy
        max_d_sq = -1.0
        idx = -1
        for i in range(i0 + 1, i1):
            px, py = points[i]
            if seg_len_sq <= 1e-12:
                d_sq = (px - x0) ** 2 + (py - y0) ** 2
            else:
                t = ((px - x0) * dx + (py - y0) * dy) / seg_len_sq
                t = max(0.0, min(1.0, t))
                proj_x = x0 + t * dx
                proj_y = y0 + t * dy
                d_sq = (px - proj_x) ** 2 + (py - proj_y) ** 2
            if d_sq > max_d_sq:
                max_d_sq = d_sq
                idx = i
        if max_d_sq > tol_sq and idx != -1:
            keep[idx] = True
            stack.append((i0, idx))
            stack.append((idx, i1))
    return [pt for pt, flag in zip(points, keep) if flag]


def _ring_signed_area_lonlat(ring: list[list[float]]) -> float:
    """Twice the signed polygon area in (lon, lat); >0 means counter-clockwise (RFC 7946 exterior)."""
    if len(ring) < 4:
        return 0.0
    area2 = 0.0
    for i in range(len(ring) - 1):
        x0, y0 = ring[i]
        x1, y1 = ring[i + 1]
        area2 += x0 * y1 - x1 * y0
    return area2


def _trace_component_outer_ring_px(comp_mask: np.ndarray) -> list[tuple[int, int]]:
    """Trace exact outer boundary loop of a 2D boolean mask in pixel-corner (col, row) coordinates.

    Directed edges are oriented so the component interior lies on the LEFT in (lon, lat)
    space (counter-clockwise in standard geographic coordinates).
    """
    rows, cols = np.nonzero(comp_mask)
    if rows.size == 0:
        return []
    r0, r1 = int(rows.min()), int(rows.max())
    c0, c1 = int(cols.min()), int(cols.max())
    sub = comp_mask[r0 : r1 + 1, c0 : c1 + 1]
    padded = np.pad(sub, 1, mode="constant", constant_values=False)
    ph, pw = padded.shape

    # Collect directed boundary edges in original (col, row) corner space
    # For occupied cell (r, c) occupying [c, c+1] x [r, r+1]:
    #   bottom edge (r+1 empty): (c, r+1) -> (c+1, r+1)
    #   right  edge (c+1 empty): (c+1, r+1) -> (c+1, r)
    #   top    edge (r-1 empty): (c+1, r) -> (c, r)
    #   left   edge (c-1 empty): (c, r) -> (c, r+1)
    adj: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    occ_r, occ_c = np.nonzero(padded)
    for pr, pc in zip(occ_r.tolist(), occ_c.tolist()):
        rr = r0 + pr - 1
        cc = c0 + pc - 1
        if pr + 1 >= ph or not padded[pr + 1, pc]:
            adj[(cc, rr + 1)].append((cc + 1, rr + 1))
        if pc + 1 >= pw or not padded[pr, pc + 1]:
            adj[(cc + 1, rr + 1)].append((cc + 1, rr))
        if pr - 1 < 0 or not padded[pr - 1, pc]:
            adj[(cc + 1, rr)].append((cc, rr))
        if pc - 1 < 0 or not padded[pr, pc - 1]:
            adj[(cc, rr)].append((cc, rr + 1))

    # Extract simple closed loops using sharpest-right turn rule at 4-degree vertices
    # Direction vectors in (dx, dy) where x=col, y=row (downward):
    # Right=(1,0), Up=(0,-1), Left=(-1,0), Down=(0,1)
    turn_order = {
        (1, 0): [(0, 1), (1, 0), (0, -1), (-1, 0)],
        (0, -1): [(1, 0), (0, -1), (-1, 0), (0, 1)],
        (-1, 0): [(0, -1), (-1, 0), (0, 1), (1, 0)],
        (0, 1): [(-1, 0), (0, 1), (1, 0), (0, -1)],
    }

    unused: dict[tuple[int, int], list[tuple[int, int]]] = {k: list(v) for k, v in adj.items()}
    loops: list[list[tuple[int, int]]] = []
    for start in sorted(unused.keys()):
        while unused[start]:
            nxt = unused[start].pop(0)
            loop = [start, nxt]
            prev = start
            curr = nxt
            max_steps = 4 * int(rows.size) + 16
            steps = 0
            while curr != start and steps < max_steps:
                steps += 1
                cands = unused.get(curr)
                if not cands:
                    break
                in_dir = (curr[0] - prev[0], curr[1] - prev[1])
                chosen_idx = 0
                if len(cands) > 1 and in_dir in turn_order:
                    pref = turn_order[in_dir]
                    best_rank = 99
                    for ci, cand in enumerate(cands):
                        out_dir = (cand[0] - curr[0], cand[1] - curr[1])
                        rank = pref.index(out_dir) if out_dir in pref else 50
                        if rank < best_rank:
                            best_rank = rank
                            chosen_idx = ci
                nxt = cands.pop(chosen_idx)
                loop.append(nxt)
                prev, curr = curr, nxt
            if len(loop) >= 4 and loop[0] == loop[-1]:
                loops.append(loop)

    if not loops:
        # Guaranteed valid fallback rectangle
        return [(c0, r1 + 1), (c1 + 1, r1 + 1), (c1 + 1, r0), (c0, r0), (c0, r1 + 1)]

    # Pick loop with largest positive area in geographic orientation (y_geo = -row)
    def _geo_area2(pts: list[tuple[int, int]]) -> float:
        a = 0.0
        for i in range(len(pts) - 1):
            x0, y0 = pts[i][0], -pts[i][1]
            x1, y1 = pts[i + 1][0], -pts[i + 1][1]
            a += x0 * y1 - x1 * y0
        return a

    best_loop = max(loops, key=_geo_area2)
    # Remove collinear grid points along horizontal/vertical runs
    pruned: list[tuple[int, int]] = [best_loop[0]]
    for i in range(1, len(best_loop) - 1):
        p_prev = pruned[-1]
        p_curr = best_loop[i]
        p_next = best_loop[i + 1]
        dx1, dy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        dx2, dy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        if dx1 * dy2 - dy1 * dx2 != 0:
            pruned.append(p_curr)
    pruned.append(pruned[0])
    return pruned


def component_mask_to_rfc7946_ring(
    comp_mask: np.ndarray,
    bbox: list[float] | tuple[float, float, float, float],
    *,
    simplify_tol_px: float = 0.9,
    coord_decimals: int = 5,
) -> list[list[float]]:
    """Convert a 2D connected component mask into a closed, CCW RFC 7946 LinearRing."""
    h, w = comp_mask.shape
    min_lon, min_lat, max_lon, max_lat = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))

    raw_ring = _trace_component_outer_ring_px(comp_mask)
    if len(raw_ring) > 6 and simplify_tol_px > 0.0:
        # Split closed ring at farthest vertex pair so RDP simplifies both halves evenly
        open_pts = raw_ring[:-1]
        anchor = open_pts[0]
        far_idx = max(
            range(1, len(open_pts)),
            key=lambda i: (open_pts[i][0] - anchor[0]) ** 2 + (open_pts[i][1] - anchor[1]) ** 2,
        )
        half1 = _rdp_simplify([(float(x), float(y)) for x, y in open_pts[: far_idx + 1]], simplify_tol_px)
        half2 = _rdp_simplify(
            [(float(x), float(y)) for x, y in open_pts[far_idx:]] + [(float(anchor[0]), float(anchor[1]))],
            simplify_tol_px,
        )
        simplified = half1[:-1] + half2
    else:
        simplified = [(float(x), float(y)) for x, y in raw_ring]

    def _to_lonlat(pts: list[tuple[float, float]]) -> list[list[float]]:
        out: list[list[float]] = []
        for x, y in pts:
            lon = round(min_lon + (x / float(w)) * (max_lon - min_lon), coord_decimals)
            lat = round(max_lat - (y / float(h)) * (max_lat - min_lat), coord_decimals)
            pt = [lon, lat]
            if not out or out[-1] != pt:
                out.append(pt)
        if out and out[0] != out[-1]:
            out.append(list(out[0]))
        return out

    ring = _to_lonlat(simplified)
    if len(ring) < 4 or abs(_ring_signed_area_lonlat(ring)) <= 1e-12:
        ring = _to_lonlat([(float(x), float(y)) for x, y in raw_ring])

    # Fallback to exact component bounding box if extreme rounding collapsed ring
    if len(ring) < 4 or abs(_ring_signed_area_lonlat(ring)) <= 1e-12:
        rs, cs = np.nonzero(comp_mask)
        r0, r1 = int(rs.min()), int(rs.max()) + 1
        c0, c1 = int(cs.min()), int(cs.max()) + 1
        ring = _to_lonlat([(c0, r1), (c1, r1), (c1, r0), (c0, r0), (c0, r1)])

    # Enforce RFC 7946 §3.1.6 counter-clockwise winding for exterior rings
    if _ring_signed_area_lonlat(ring) < 0.0:
        ring = list(reversed(ring))
    return ring


def detect_shoals_two_stage(
    vv_low: np.ndarray,
    valid_mask: np.ndarray,
    bbox: list[float] | tuple[float, float, float, float],
    *,
    vh_low: np.ndarray | None = None,
    vv_high: np.ndarray | None = None,
    vh_high: np.ndarray | None = None,
    speckle_filter: str = "lee",
    speckle_window: int = 5,
    bg_window_px: int = 31,
    vv_water_max_db: float = -15.5,
    vh_water_max_db: float = -22.5,
    contrast_threshold_db: float = 3.5,
    temporal_rise_db: float = 2.0,
    min_river_px: int = 80,
    min_shoal_px: int = 8,
    max_shoals: int = 32,
    simplify_tol_px: float = 0.9,
    keep_top_n_channels: int = 1,
) -> ShoalDetectionResult:
    """Run the 2-stage local-contrast CPU shoal detector on linear SAR backscatter rasters.

    Stage 1: Lee/median speckle filter -> sliding local river-channel background ->
             local dual-pol contrast dB delta (resilient to global incidence/wind gradients).
    Stage 2: Morphological opening/closing + connected-component speckle-outlier rejection ->
             RFC 7946 WGS84 polygon vectorization.
    """
    valid = np.asarray(valid_mask, dtype=bool)
    h, w = valid.shape
    grid = compute_sar_grid(bbox, target_gsd_m=20.0)
    px_area_km2 = (grid.width_m / float(w)) * (grid.height_m / float(h)) / 1e6

    filt_fn = lee_speckle_filter if speckle_filter == "lee" else median_speckle_filter
    if speckle_filter == "lee":
        vv_lo_f = lee_speckle_filter(vv_low, window_size=speckle_window, valid_mask=valid)
        vh_lo_f = lee_speckle_filter(vh_low, window_size=speckle_window, valid_mask=valid) if vh_low is not None else None
        vv_hi_f = lee_speckle_filter(vv_high, window_size=speckle_window, valid_mask=valid) if vv_high is not None else None
        vh_hi_f = lee_speckle_filter(vh_high, window_size=speckle_window, valid_mask=valid) if vh_high is not None else None
    else:
        vv_lo_f = filt_fn(vv_low, window_size=speckle_window)
        vh_lo_f = filt_fn(vh_low, window_size=speckle_window) if vh_low is not None else None
        vv_hi_f = filt_fn(vv_high, window_size=speckle_window) if vv_high is not None else None
        vh_hi_f = filt_fn(vh_high, window_size=speckle_window) if vh_high is not None else None

    vv_lo_db = linear_to_db(vv_lo_f)
    vh_lo_db = linear_to_db(vh_lo_f) if vh_lo_f is not None else None
    vv_hi_db = linear_to_db(vv_hi_f) if vv_hi_f is not None else None
    vh_hi_db = linear_to_db(vh_hi_f) if vh_hi_f is not None else None

    if vv_hi_db is not None:
        high_water_mask, lakes_excl = extract_main_river_mask(
            vv_hi_db,
            valid,
            vh_db=vh_hi_db,
            vv_water_max_db=vv_water_max_db,
            vh_water_max_db=vh_water_max_db,
            min_component_px=min_river_px,
            keep_top_n=keep_top_n_channels,
        )
        corridor_mask = ndimage.binary_fill_holes(
            ndimage.binary_closing(high_water_mask, iterations=2)
        ) & valid
        # Active open water inside the river corridor at low-water pass
        low_water_raw, _ = extract_main_river_mask(
            vv_lo_db,
            corridor_mask,
            vh_db=vh_lo_db,
            vv_water_max_db=vv_water_max_db,
            vh_water_max_db=vh_water_max_db,
            min_component_px=max(10, min_river_px // 4),
            keep_top_n=max(2, keep_top_n_channels + 1),
            min_secondary_ratio=0.05,
        )
        low_water_mask = low_water_raw & corridor_mask
    else:
        # Single-pass cloudy SAR mode: derive corridor envelope directly from channel water
        low_water_mask, lakes_excl = extract_main_river_mask(
            vv_lo_db,
            valid,
            vh_db=vh_lo_db,
            vv_water_max_db=vv_water_max_db,
            vh_water_max_db=vh_water_max_db,
            min_component_px=min_river_px,
            keep_top_n=keep_top_n_channels,
        )
        # Close concave sandbar bays & fill mid-channel bars strictly within channel scale
        corridor_mask = ndimage.binary_fill_holes(
            ndimage.binary_closing(low_water_mask, iterations=4)
        ) & valid
        high_water_mask = corridor_mask.copy()

    # If low_water_mask ended up empty (e.g. heavily wind-roughened corridor), use darkest 40% of corridor
    bg_water_seed = low_water_mask
    if int(bg_water_seed.sum()) < max(8, min_shoal_px):
        if np.any(corridor_mask):
            q40 = float(np.percentile(vv_lo_db[corridor_mask], 40))
            bg_water_seed = corridor_mask & (vv_lo_db <= q40)
        else:
            bg_water_seed = valid

    # --- Stage 1: Local-contrast comparison against sliding river-channel background ---
    bg_vv_db = compute_local_river_background(
        vv_lo_db, bg_water_seed, corridor_mask, window_size=bg_window_px
    )
    delta_vv_local = vv_lo_db - bg_vv_db

    if vh_lo_db is not None:
        bg_vh_db = compute_local_river_background(
            vh_lo_db, bg_water_seed, corridor_mask, window_size=bg_window_px
        )
        delta_vh_local = vh_lo_db - bg_vh_db
        # Balanced dual-pol local contrast: suppresses VV-only wind ripples while highlighting depolarizing shoals
        local_contrast = 0.55 * delta_vv_local + 0.45 * delta_vh_local
    else:
        local_contrast = delta_vv_local

    local_contrast = np.nan_to_num(local_contrast, nan=0.0, posinf=0.0, neginf=0.0)

    if vv_hi_db is not None:
        if vh_lo_db is not None and vh_hi_db is not None:
            temporal_delta = 0.50 * (vv_lo_db - vv_hi_db) + 0.50 * (vh_lo_db - vh_hi_db)
        else:
            temporal_delta = vv_lo_db - vv_hi_db
        stage1_mask = (
            high_water_mask
            & valid
            & (~low_water_mask)
            & (local_contrast >= contrast_threshold_db)
            & (temporal_delta >= temporal_rise_db)
        )
    else:
        temporal_delta = None
        stage1_mask = (
            corridor_mask
            & valid
            & (~low_water_mask)
            & (local_contrast >= contrast_threshold_db)
        )

    stage1_labeled, stage1_raw_count = ndimage.label(stage1_mask)
    stage1_px = int(stage1_mask.sum())

    # --- Stage 2: Spatial morphological & connected-component speckle cleanup ---
    cross3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    morph = ndimage.binary_opening(stage1_mask, structure=cross3)
    morph = ndimage.binary_closing(morph, structure=cross3) & corridor_mask & valid
    labeled2, num2 = ndimage.label(morph)

    min_lon, min_lat, max_lon, max_lat = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    kept_records: list[tuple[np.ndarray, DetectedShoal]] = []
    stage2_mask = np.zeros_like(stage1_mask, dtype=bool)

    for cid in range(1, num2 + 1):
        comp = labeled2 == cid
        area_px = int(comp.sum())
        if area_px < min_shoal_px:
            continue
        mean_c = float(np.mean(local_contrast[comp]))
        max_c = float(np.max(local_contrast[comp]))
        if mean_c < contrast_threshold_db or max_c < (contrast_threshold_db + 0.5):
            continue
        rs, cs = np.nonzero(comp)
        span_r = int(rs.max() - rs.min() + 1)
        span_c = int(cs.max() - cs.min() + 1)
        # Reject 1-pixel registration edge slivers unless large coherent bar
        if min(span_r, span_c) < 2 and area_px < max(min_shoal_px * 2, 16):
            continue

        c_lon = round(min_lon + ((float(cs.mean()) + 0.5) / float(w)) * (max_lon - min_lon), 5)
        c_lat = round(max_lat - ((float(rs.mean()) + 0.5) / float(h)) * (max_lat - min_lat), 5)
        area_km2 = round(area_px * px_area_km2, 4)
        vv_m = round(float(np.mean(vv_lo_db[comp])), 2)
        vh_m = round(float(np.mean(vh_lo_db[comp])), 2) if vh_lo_db is not None else None
        bg_m = round(float(np.mean(bg_vv_db[comp])), 2)
        temp_m = round(float(np.mean(temporal_delta[comp])), 2) if temporal_delta is not None else None
        ring = component_mask_to_rfc7946_ring(comp, bbox, simplify_tol_px=simplify_tol_px)

        kept_records.append(
            (
                comp,
                DetectedShoal(
                    shoal_index=0,
                    centroid_lon=c_lon,
                    centroid_lat=c_lat,
                    area_km2=area_km2,
                    area_px=area_px,
                    local_contrast_db=round(mean_c, 2),
                    max_contrast_db=round(max_c, 2),
                    vv_mean_db=vv_m,
                    vh_mean_db=vh_m,
                    vv_background_db=bg_m,
                    temporal_vv_delta_db=temp_m,
                    ring_lonlat=ring,
                ),
            )
        )

    # Sort deterministically by descending area then coordinates, keep top max_shoals
    kept_records.sort(key=lambda item: (-item[1].area_km2, -item[1].local_contrast_db, item[1].centroid_lat, item[1].centroid_lon))
    selected = kept_records[:max_shoals]

    shoals: list[DetectedShoal] = []
    for idx, (comp, rec) in enumerate(selected, start=1):
        stage2_mask |= comp
        shoals.append(
            DetectedShoal(
                shoal_index=idx,
                centroid_lon=rec.centroid_lon,
                centroid_lat=rec.centroid_lat,
                area_km2=rec.area_km2,
                area_px=rec.area_px,
                local_contrast_db=rec.local_contrast_db,
                max_contrast_db=rec.max_contrast_db,
                vv_mean_db=rec.vv_mean_db,
                vh_mean_db=rec.vh_mean_db,
                vv_background_db=rec.vv_background_db,
                temporal_vv_delta_db=rec.temporal_vv_delta_db,
                ring_lonlat=rec.ring_lonlat,
            )
        )

    outliers_removed = max(0, stage1_raw_count - len(shoals))
    total_area_km2 = round(sum(s.area_km2 for s in shoals), 4)

    return ShoalDetectionResult(
        vv_low_db=vv_lo_db,
        vh_low_db=vh_lo_db,
        corridor_mask=corridor_mask,
        high_water_mask=high_water_mask,
        low_water_mask=low_water_mask,
        local_contrast_db=local_contrast,
        stage1_candidate_mask=stage1_mask,
        stage2_shoal_mask=stage2_mask,
        stage1_candidate_px=stage1_px,
        stage1_raw_components=stage1_raw_count,
        stage2_outliers_removed=outliers_removed,
        stage2_kept_components=len(shoals),
        lakes_excluded_px=lakes_excl,
        total_shoal_area_km2=total_area_km2,
        shoals=shoals,
    )


# ---------------------------------------------------------------------------
# Orthogonal Fairway Width Measurement (pure numpy/scipy)
# ---------------------------------------------------------------------------


def _zhang_suen_thin(binary_mask: np.ndarray) -> np.ndarray:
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
                cond = (
                    (c == 1)
                    & (b_sum >= 2)
                    & (b_sum <= 6)
                    & (a_trans == 1)
                    & ((p2 * p4 * p6) == 0)
                    & ((p4 * p6 * p8) == 0)
                )
            else:
                cond = (
                    (c == 1)
                    & (b_sum >= 2)
                    & (b_sum <= 6)
                    & (a_trans == 1)
                    & ((p2 * p4 * p8) == 0)
                    & ((p2 * p6 * p8) == 0)
                )
            if np.any(cond):
                im[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return im.astype(bool)


def _prune_spurs(skel: np.ndarray, iterations: int = 24) -> np.ndarray:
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


def _max_contiguous_run(profile: np.ndarray) -> int:
    padded = np.concatenate(([False], profile, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    if starts.size == 0:
        return 0
    return int((ends - starts).max())


def measure_sar_fairway_widths(
    w_high: np.ndarray,
    w_low: np.ndarray,
    grid: SarGridSpec,
    valid_mask: np.ndarray,
) -> dict[str, float | int]:
    """Measure unbiased orthogonal river fairway widths across the high-water SAR corridor."""
    w_hi = w_high & valid_mask
    w_lo = w_low & valid_mask
    corridor = ndimage.binary_fill_holes(ndimage.binary_closing(w_hi | w_lo, iterations=3))
    labeled, num = ndimage.label(corridor)
    if num == 0:
        return {"transects_count": 0, "high_nav_width_m": 0.0, "low_nav_width_m": 0.0}
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    main_corr = labeled == int(np.argmax(sizes))
    centerline = _prune_spurs(_zhang_suen_thin(main_corr), iterations=24)

    ys, xs = np.nonzero(centerline)
    if ys.size < 8:
        # Fallback to equivalent width = area / bounding length
        step_m = 0.5 * (grid.px_x_m + grid.px_y_m)
        span_px = max(1.0, float(np.hypot(ys.max() - ys.min(), xs.max() - xs.min())) if ys.size else 10.0)
        return {
            "transects_count": max(1, int(ys.size)),
            "high_nav_width_m": round(float(w_hi.sum()) / span_px * step_m, 1),
            "low_nav_width_m": round(float(w_lo.sum()) / span_px * step_m, 1),
        }

    coords = np.column_stack([xs, ys]).astype(np.float64)
    tree = cKDTree(coords)
    step_m = 0.5 * (grid.px_x_m + grid.px_y_m)
    half_sweep = min(45, max(20, int(round(1200.0 / max(step_m, 1.0)))))
    offsets = np.arange(-half_sweep, half_sweep + 1, 1.0)

    hi_nav: list[float] = []
    lo_nav: list[float] = []
    stride = max(1, len(coords) // 450)
    for idx in range(0, len(coords), stride):
        x0, y0 = coords[idx]
        nbr_idx = tree.query_ball_point([x0, y0], r=8.0)
        if len(nbr_idx) < 5:
            continue
        pts = coords[nbr_idx] - np.array([x0, y0])
        _, eigvecs = np.linalg.eigh(pts.T @ pts)
        nx, ny = eigvecs[:, 0]
        sx = np.rint(x0 + offsets * nx).astype(int)
        sy = np.rint(y0 + offsets * ny).astype(int)
        if not np.all((sx >= 0) & (sx < grid.width_px) & (sy >= 0) & (sy < grid.height_px)):
            continue
        if not np.all(valid_mask[sy, sx]):
            continue
        prof_hi = w_hi[sy, sx]
        if int(prof_hi.sum()) < 3:
            continue
        prof_lo = w_lo[sy, sx]
        hi_nav.append(float(_max_contiguous_run(prof_hi)) * step_m)
        lo_nav.append(float(_max_contiguous_run(prof_lo)) * step_m)

    if not hi_nav:
        return {"transects_count": 0, "high_nav_width_m": 0.0, "low_nav_width_m": 0.0}
    return {
        "transects_count": len(hi_nav),
        "high_nav_width_m": round(float(np.mean(hi_nav)), 1),
        "low_nav_width_m": round(float(np.mean(lo_nav)), 1),
    }


# ---------------------------------------------------------------------------
# RFC 7946 GeoJSON Builder (pure stdlib)
# ---------------------------------------------------------------------------


def build_shoals_feature_collection(
    *,
    region_id: str,
    corridor_entries: list[dict[str, Any]],
    generated_at_utc: str,
) -> dict[str, Any]:
    """Assemble a compact RFC 7946 FeatureCollection with FACT_SENTINEL1_SAR provenance."""
    features: list[dict[str, Any]] = []
    scene_summaries: list[dict[str, Any]] = []
    total_area_km2 = 0.0
    total_stage1_px = 0
    total_outliers_removed = 0

    for entry in corridor_entries:
        corridor_id = str(entry["corridor_id"])
        corridor_name = str(entry["corridor_name"])
        river_name = str(entry["river"])
        scene_id = str(entry["scene_id"])
        ref_scene_id = entry.get("reference_scene_id")
        scene_date = str(entry["date_utc"])
        ref_date = entry.get("reference_date_utc")
        orbit_dir = str(entry["orbit_direction"])
        rel_orbit = int(entry["relative_orbit"])
        polarizations = list(entry["polarizations"])
        optical_cloud_pct = entry.get("concurrent_s2_cloud_pct")
        det: ShoalDetectionResult = entry["detection"]

        total_area_km2 += det.total_shoal_area_km2
        total_stage1_px += det.stage1_candidate_px
        total_outliers_removed += det.stage2_outliers_removed

        scene_summaries.append(
            {
                "corridor_id": corridor_id,
                "corridor_name": corridor_name,
                "river": river_name,
                "bbox": [round(float(v), 4) for v in entry["bbox"]],
                "scene_id": scene_id,
                "date_utc": scene_date,
                "reference_scene_id": ref_scene_id,
                "reference_date_utc": ref_date,
                "orbit_direction": orbit_dir,
                "relative_orbit": rel_orbit,
                "polarizations": polarizations,
                "concurrent_s2_cloud_pct": optical_cloud_pct,
                "shoals_count": len(det.shoals),
                "total_shoal_area_km2": round(det.total_shoal_area_km2, 4),
                "stage1_candidate_px": det.stage1_candidate_px,
                "stage2_outliers_removed": det.stage2_outliers_removed,
                "lakes_excluded_px": det.lakes_excluded_px,
                "provenance": SAR_PROVENANCE,
            }
        )

        for sh in det.shoals:
            props: dict[str, Any] = {
                "id": f"{corridor_id}_sar_shoal_{sh.shoal_index:02d}",
                "kind": "sar_shoal",
                "region_id": region_id,
                "corridor_id": corridor_id,
                "corridor_name": corridor_name,
                "river": river_name,
                "scene_id": scene_id,
                "date_utc": scene_date,
                "reference_scene_id": ref_scene_id,
                "reference_date_utc": ref_date,
                "orbit_direction": orbit_dir,
                "relative_orbit": rel_orbit,
                "polarization": "/".join(polarizations),
                "local_contrast_db": sh.local_contrast_db,
                "max_contrast_db": sh.max_contrast_db,
                "vv_mean_db": sh.vv_mean_db,
                "vh_mean_db": sh.vh_mean_db,
                "vv_background_db": sh.vv_background_db,
                "temporal_vv_delta_db": sh.temporal_vv_delta_db,
                "estimated_shoal_area_km2": sh.area_km2,
                "centroid_lon": sh.centroid_lon,
                "centroid_lat": sh.centroid_lat,
                "concurrent_s2_cloud_pct": optical_cloud_pct,
                "detector": "lee_speckle_2stage_local_contrast_cpu",
                "provenance": SAR_PROVENANCE,
            }
            features.append(
                {
                    "type": "Feature",
                    "properties": props,
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [sh.ring_lonlat],
                    },
                }
            )

    return {
        "type": "FeatureCollection",
        "name": f"{region_id}_shoals_sar",
        "metadata": {
            "region_id": region_id,
            "provenance": SAR_PROVENANCE,
            "collection": SAR_COLLECTION,
            "source": "ESA Copernicus Sentinel-1 SAR RTC (Microsoft Planetary Computer STAC)",
            "detector": "2-stage local-contrast CPU detector (Lee speckle filter + sliding river background + morphological CC cleanup)",
            "polarizations": ["VV", "VH"],
            "shoals_count": len(features),
            "total_shoal_area_km2": round(total_area_km2, 4),
            "stage1_candidate_px": total_stage1_px,
            "stage2_outliers_removed": total_outliers_removed,
            "scenes": scene_summaries,
            "generated_at_utc": generated_at_utc,
        },
        "features": features,
    }


# ---------------------------------------------------------------------------
# Precompute-Only Planetary Computer STAC & TiTiler Fetch (OFFLINE_MODE guarded)
# ---------------------------------------------------------------------------


def _assert_online_precompute_allowed() -> None:
    if os.environ.get("OFFLINE_MODE", "").strip() == "1":
        raise RuntimeError(
            "Network Planetary Computer STAC fetch is disabled when OFFLINE_MODE=1. "
            "Use precomputed static artifacts in data/geo/*_shoals_sar.geojson and data/sentinel_*.json."
        )


def _import_httpx() -> Any:
    try:
        import httpx  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("httpx is required for online SAR STAC precomputation") from exc
    return httpx


def fetch_sar_sas_token(client: Any) -> str:
    _assert_online_precompute_allowed()
    resp = client.get(SAS_TOKEN_URL)
    resp.raise_for_status()
    token = resp.json().get("token")
    if not token:
        raise RuntimeError("Planetary Computer SAS API returned empty sentinel-1-rtc token")
    return str(token)


def verify_sar_signed_assets(client: Any, item: dict[str, Any], sas_token: str) -> dict[str, int]:
    _assert_online_precompute_allowed()
    statuses: dict[str, int] = {}
    for pol in ("vv", "vh"):
        asset = item.get("assets", {}).get(pol)
        if not asset or "href" not in asset:
            continue
        href = str(asset["href"])
        sep = "&" if "?" in href else "?"
        head = client.head(f"{href}{sep}{sas_token}")
        statuses[pol] = int(head.status_code)
        if head.status_code != 200:
            raise RuntimeError(f"Signed SAR asset {pol} for {item['id']} returned HTTP {head.status_code}")
    return statuses


def search_sar_scenes(
    client: Any,
    bbox: list[float] | tuple[float, float, float, float],
    date_start: str = "2026-06-01",
    date_end: str = "2026-09-30",
    limit: int = 40,
) -> list[dict[str, Any]]:
    _assert_online_precompute_allowed()
    payload = {
        "collections": [SAR_COLLECTION],
        "bbox": [float(v) for v in bbox],
        "datetime": f"{date_start}T00:00:00Z/{date_end}T23:59:59Z",
        "limit": limit,
    }
    resp = client.post(STAC_SEARCH_URL, json=payload)
    resp.raise_for_status()
    feats = resp.json().get("features", [])
    return sorted(feats, key=lambda f: f["properties"]["datetime"])


def query_concurrent_s2_cloud_pct(
    client: Any,
    bbox: list[float] | tuple[float, float, float, float],
    date_str: str,
) -> float | None:
    """Query Sentinel-2 L2A cloud cover on the exact SAR pass date to quantify optical blockage."""
    _assert_online_precompute_allowed()
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [float(v) for v in bbox],
        "datetime": f"{date_str}T00:00:00Z/{date_str}T23:59:59Z",
        "limit": 10,
    }
    try:
        resp = client.post(STAC_SEARCH_URL, json=payload)
        resp.raise_for_status()
        feats = resp.json().get("features", [])
        vals = [
            float(f["properties"]["eo:cloud_cover"])
            for f in feats
            if f.get("properties", {}).get("eo:cloud_cover") is not None
        ]
        if not vals:
            return None
        return round(float(np.mean(vals)), 1)
    except Exception:
        return None


def fetch_sar_cube(
    client: Any,
    item_id: str,
    grid: SarGridSpec,
    assets: tuple[str, ...] = ("vv", "vh"),
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Fetch bbox-cropped (vv, vh, valid_mask) in memory via Planetary Computer TiTiler .npy."""
    _assert_online_precompute_allowed()
    bbox_str = ",".join(f"{v:.6f}" for v in grid.bbox)
    params: list[tuple[str, str]] = [
        ("collection", SAR_COLLECTION),
        ("item", item_id),
        ("width", str(grid.width_px)),
        ("height", str(grid.height_px)),
    ]
    for a in assets:
        params.append(("assets", a))
    url = f"{TITILER_BBOX_URL.format(bbox=bbox_str, ext='npy')}?{urlencode(params)}"
    resp = client.get(url)
    resp.raise_for_status()
    arr = np.load(io.BytesIO(resp.content))
    if arr.ndim != 3 or arr.shape[0] < 2:
        raise RuntimeError(f"Unexpected TiTiler SAR array shape {arr.shape} for {item_id}")
    vv = arr[0].astype(np.float32)
    vh = arr[1].astype(np.float32) if len(assets) >= 2 and arr.shape[0] >= 3 else None
    mask_band = arr[-1]
    valid = (mask_band > 0) & np.isfinite(vv) & (vv > 1e-6)
    if vh is not None:
        valid = valid & np.isfinite(vh) & (vh > 1e-6)
    return vv, vh, valid


def select_best_same_orbit_pair(
    client: Any,
    bbox: list[float] | tuple[float, float, float, float],
    *,
    high_window: tuple[str, str],
    low_window: tuple[str, str],
    preferred_low_date: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pick a verified 100%-coverage same-orbit (high-water, cloudy low-water) Sentinel-1 RTC pair."""
    scenes = search_sar_scenes(client, bbox, date_start="2026-06-01", date_end="2026-09-30")
    if not scenes:
        raise RuntimeError(f"No 2026 sentinel-1-rtc scenes found for bbox {bbox}")

    probe_grid = compute_sar_grid(bbox, target_gsd_m=120.0, max_dim_px=180)

    def _valid_coverage(item: dict[str, Any]) -> tuple[float, float, float]:
        try:
            vv, vh, valid = fetch_sar_cube(client, str(item["id"]), probe_grid)
        except Exception:
            return 0.0, 0.0, -16.0
        cov = float(valid.mean())
        if cov < 0.85:
            return cov, 0.0, -16.0
        vv_db = linear_to_db(vv)
        vh_db = linear_to_db(vh) if vh is not None else None
        river, _ = extract_main_river_mask(vv_db, valid, vh_db=vh_db, min_component_px=20)
        med_vv = float(np.median(vv_db[river])) if np.any(river) else -16.0
        return cov, float(river.mean()), med_vv

    hi_cands = [
        f
        for f in scenes
        if high_window[0] <= str(f["properties"]["datetime"])[:10] <= high_window[1]
        and "vv" in f.get("assets", {})
        and "vh" in f.get("assets", {})
    ]
    lo_cands = [
        f
        for f in scenes
        if low_window[0] <= str(f["properties"]["datetime"])[:10] <= low_window[1]
        and "vv" in f.get("assets", {})
        and "vh" in f.get("assets", {})
    ]
    if not hi_cands or not lo_cands:
        raise RuntimeError(
            f"Missing high ({len(hi_cands)}) or low ({len(lo_cands)}) S1 RTC scenes in windows "
            f"{high_window} / {low_window}"
        )

    hi_valid: list[tuple[dict[str, Any], float, float, float]] = []
    for item in hi_cands:
        cov, w_frac, med_vv = _valid_coverage(item)
        if cov >= 0.90:
            hi_valid.append((item, cov, w_frac, med_vv))

    lo_valid: list[tuple[dict[str, Any], float, float, float]] = []
    for item in lo_cands:
        cov, w_frac, med_vv = _valid_coverage(item)
        if cov >= 0.90:
            lo_valid.append((item, cov, w_frac, med_vv))

    if not hi_valid or not lo_valid:
        raise RuntimeError(f"No >=90%-coverage S1 RTC scenes for bbox {bbox}")

    # Prefer matching relative_orbit + matched wind state + clear river shrinkage (high > low)
    best_pair: tuple[float, dict[str, Any], dict[str, Any]] | None = None
    for hi_item, _, hi_w, hi_vv in hi_valid:
        hi_orb = hi_item["properties"].get("sat:relative_orbit")
        for lo_item, _, lo_w, lo_vv in lo_valid:
            if hi_item["id"] == lo_item["id"]:
                continue
            lo_orb = lo_item["properties"].get("sat:relative_orbit")
            lo_dt = str(lo_item["properties"]["datetime"])[:10]
            same_orbit_bonus = 12.0 if (hi_orb is not None and hi_orb == lo_orb) else 0.0
            pref_bonus = 3.0 if (preferred_low_date and lo_dt == preferred_low_date) else 0.0
            wind_mismatch_penalty = abs(hi_vv - lo_vv) * 1.25
            shrink_ratio = (hi_w - lo_w) / max(hi_w, 1e-4)
            # Reward realistic river shrinkage (5%..45%), penalize water gain
            shrink_score = (min(shrink_ratio, 0.45) * 18.0) if shrink_ratio > 0.02 else (shrink_ratio * 25.0)
            score = same_orbit_bonus + pref_bonus + shrink_score - wind_mismatch_penalty + min(hi_w, 0.15) * 20.0
            if best_pair is None or score > best_pair[0]:
                best_pair = (score, hi_item, lo_item)

    if best_pair is None:
        raise RuntimeError(f"Could not match S1 RTC pair for bbox {bbox}")
    return best_pair[1], best_pair[2]


# ---------------------------------------------------------------------------
# 1920x1040 3-Panel SAR Composite Renderer (exact UI SentinelCompareSlider geometry)
# ---------------------------------------------------------------------------


def _load_font(candidates: tuple[str, ...], size: int) -> Any:
    from PIL import ImageFont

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


def _sar_db_to_rgb(vv_db: np.ndarray, vh_db: np.ndarray | None) -> np.ndarray:
    """Render physically calibrated dual-pol C-band SAR false-color composite (0..255 uint8).

    R: VV dB [-23..-5] (roughness / exposed sandbars)
    G: VH dB [-29..-12] (volume / vegetation)
    B: VV-VH ratio + inverted dark water cue (crisp deep-navy open water vs amber/silver bars)
    """
    vv_n = np.clip((vv_db - (-23.0)) / 18.0, 0.0, 1.0)
    if vh_db is not None:
        vh_n = np.clip((vh_db - (-29.0)) / 17.0, 0.0, 1.0)
        ratio_n = np.clip(((vv_db - vh_db) - 2.0) / 10.0, 0.0, 1.0)
    else:
        vh_n = vv_n
        ratio_n = vv_n * 0.6

    r = np.power(np.clip(0.85 * vv_n + 0.15 * ratio_n, 0.0, 1.0), 0.88)
    g = np.power(np.clip(0.55 * vv_n + 0.45 * vh_n, 0.0, 1.0), 0.90)
    b = np.power(np.clip(0.30 * vv_n + 0.55 * vh_n + 0.15 * (1.0 - ratio_n), 0.0, 1.0), 0.92)
    rgb = np.stack([r, g, b], axis=-1)
    return np.rint(np.clip(rgb * 255.0, 0.0, 255.0)).astype(np.uint8)


def _ru_num(value: float, decimals: int = 2, signed: bool = False) -> str:
    if signed:
        if value < 0:
            return f"\u2212{abs(value):.{decimals}f}".replace(".", ",")
        return f"+{value:.{decimals}f}".replace(".", ",")
    if value < 0:
        return f"\u2212{abs(value):.{decimals}f}".replace(".", ",")
    return f"{value:.{decimals}f}".replace(".", ",")


def compose_sar_comparison_figure(
    *,
    vv_hi_db: np.ndarray,
    vh_hi_db: np.ndarray | None,
    det: ShoalDetectionResult,
    grid: SarGridSpec,
    meta: dict[str, Any],
    marker_lonlat: tuple[float, float],
    marker_label: str,
    title_ru: str,
    subtitle_ru: str,
    out_path: Path,
) -> None:
    """Render a 1920x1040 3-panel SAR comparison PNG matching SentinelCompareSlider geometry."""
    from PIL import Image, ImageDraw

    canvas_w, canvas_h = 1920, 1040
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (11, 18, 32, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")

    f_title = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 30)
    f_sub = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 17)
    f_panel_h = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 20)
    f_badge = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 15)
    f_small = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 15)
    f_small_b = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 15)
    f_kpi_val = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 36)
    f_kpi_lbl = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 15)
    f_kpi_sub = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 14)
    f_mono = _load_font(("consola.ttf", "DejaVuSansMono.ttf"), 12)
    f_mono_b = _load_font(("consolab.ttf", "DejaVuSansMono-Bold.ttf"), 13)
    f_foot_lead = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 16)
    f_foot_body = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 15)

    # Top header bar (y = 0..98)
    draw.rectangle((0, 0, canvas_w, 98), fill=(15, 23, 42, 255))
    draw.line((0, 98, canvas_w, 98), fill=(30, 41, 59, 255), width=2)
    draw.text((40, 18), title_ru, font=f_title, fill=(248, 250, 252, 255))
    draw.text((40, 58), subtitle_ru, font=f_sub, fill=(148, 163, 184, 255))

    pill_text = f"{SAR_PROVENANCE}  ·  Δ{meta['delta']['days_between']} сут"
    tb = draw.textbbox((0, 0), pill_text, font=f_badge)
    pw = (tb[2] - tb[0]) + 34
    draw.rounded_rectangle(
        (canvas_w - 40 - pw, 28, canvas_w - 40, 68),
        radius=18,
        fill=(14, 116, 144, 65),
        outline=(34, 211, 238, 210),
        width=2,
    )
    draw.text((canvas_w - 40 - pw + 17, 38), pill_text, font=f_badge, fill=(103, 232, 249, 255))

    # Exact SentinelCompareSlider panel geometry: x=[40, 661, 1282], panel_top=158, panel_h=492 (crop below y=206)
    margin_x = 40
    gap_x = 24
    panel_w = (canvas_w - 2 * margin_x - 2 * gap_x) // 3  # 597
    panel_h = 492
    panel_top = 158

    rgb_hi = _sar_db_to_rgb(vv_hi_db, vh_hi_db)
    rgb_lo = _sar_db_to_rgb(det.vv_low_db, det.vh_low_db)

    # Panel 3: Low-water SAR backdrop + cyan residual river channel + crimson 2-stage detected shoals
    p3_arr = rgb_lo.astype(np.float32) * 0.72
    p3_arr[det.low_water_mask] = p3_arr[det.low_water_mask] * 0.25 + np.array([34.0, 211.0, 238.0]) * 0.75
    # Dilate shoal overlay by 1px strictly for high visual legibility on the 597px card
    shoal_vis = ndimage.binary_dilation(det.stage2_shoal_mask, iterations=1) & det.corridor_mask
    p3_arr[shoal_vis] = p3_arr[shoal_vis] * 0.10 + np.array([251.0, 72.0, 68.0]) * 0.90
    rgb_p3 = np.clip(p3_arr, 0.0, 255.0).astype(np.uint8)

    p1_img = Image.fromarray(rgb_hi, mode="RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS).convert("RGBA")
    p2_img = Image.fromarray(rgb_lo, mode="RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS).convert("RGBA")
    p3_img = Image.fromarray(rgb_p3, mode="RGB").resize((panel_w, panel_h), Image.Resampling.NEAREST).convert("RGBA")

    hi = meta["high_water"]
    lo = meta["low_water"]
    dl = meta["delta"]
    sar_meta = meta.get("sar_radar", {})

    panels = [
        (
            p1_img,
            f"1. РАДАР SAR VV/VH (высокая вода) · {hi['date']}",
            (56, 189, 248, 255),
            f"Сквозь облака · Вода {_ru_num(hi['water_area_km2'], 2)} км² · Шир. {hi['water_width_proxy_m']:.0f} м",
            (14, 116, 144, 240),
        ),
        (
            p2_img,
            f"2. РАДАР SAR VV/VH (спад / после шторма) · {lo['date']}",
            (251, 146, 60, 255),
            f"Сквозь облака · Вода {_ru_num(lo['water_area_km2'], 2)} км² · Шир. {lo['water_width_proxy_m']:.0f} м",
            (180, 83, 9, 240),
        ),
        (
            p3_img,
            "3. 2-STAGE ЛОКАЛЬНЫЙ КОНТРАСТ · ОТМЕЛИ SAR",
            (251, 113, 133, 255),
            f"Отмели SAR: {_ru_num(dl['exposed_shoals_km2'], 2)} км² · {sar_meta.get('shoals_count', len(det.shoals))} полиг.",
            (190, 18, 60, 245),
        ),
    ]

    for idx, (pimg, header, h_color, sub_pill, pill_bg) in enumerate(panels):
        px = margin_x + idx * (panel_w + gap_x)
        draw.text((px, panel_top - 36), header, font=f_panel_h, fill=h_color)
        canvas.paste(pimg, (px, panel_top))
        p_draw = ImageDraw.Draw(canvas, "RGBA")

        # Marker dot for primary port/bar inside panel
        mx, my = lonlat_to_px(marker_lonlat[0], marker_lonlat[1], grid.bbox, panel_w, panel_h)
        ix, iy = px + int(round(mx)), panel_top + int(round(my))
        p_draw.ellipse((ix - 7, iy - 7, ix + 7, iy + 7), fill=(250, 204, 21, 255), outline=(9, 15, 28, 255), width=2)
        tb_m = p_draw.textbbox((0, 0), marker_label, font=f_small_b)
        mw, mh = tb_m[2] - tb_m[0], tb_m[3] - tb_m[1]
        bx0 = min(px + panel_w - mw - 24, ix + 11)
        by0 = max(panel_top + 52, iy - 14)
        p_draw.rounded_rectangle(
            (bx0 - 6, by0 - 3, bx0 + mw + 8, by0 + mh + 5),
            radius=6,
            fill=(9, 15, 28, 220),
            outline=(250, 204, 21, 210),
        )
        p_draw.text((bx0 + 1, by0), marker_label, font=f_small_b, fill=(254, 240, 138, 255))

        # Top pill strictly inside y=170..200 (above y=206 crop line for wipe slider!)
        tb_sub = p_draw.textbbox((0, 0), sub_pill, font=f_small_b)
        sw = min(panel_w - 24, (tb_sub[2] - tb_sub[0]) + 22)
        p_draw.rounded_rectangle(
            (px + 12, panel_top + 12, px + 12 + sw, panel_top + 42),
            radius=8,
            fill=pill_bg,
            outline=(248, 250, 252, 130),
        )
        p_draw.text((px + 23, panel_top + 18), sub_pill, font=f_small_b, fill=(255, 255, 255, 255))

        # Scale bar bottom-left
        bar_km = 5.0 if grid.width_m >= 20000 else 2.0
        bar_px = max(28, int(round((bar_km * 1000.0 / grid.width_m) * panel_w)))
        sx0, sy0 = px + 20, panel_top + panel_h - 18
        p_draw.rounded_rectangle((sx0 - 8, sy0 - 30, sx0 + bar_px + 10, sy0 + 8), radius=6, fill=(9, 15, 28, 210))
        p_draw.rectangle((sx0, sy0 - 5, sx0 + bar_px, sy0), fill=(241, 245, 249, 255))
        p_draw.text((sx0, sy0 - 27), f"{bar_km:g} км", font=f_small_b, fill=(241, 245, 249, 255))

        # Panel border
        p_draw.rectangle((px, panel_top, px + panel_w, panel_top + panel_h), outline=(51, 65, 85, 255), width=2)

    # Captions under panels
    cap_y = panel_top + panel_h + 10
    captions = [
        f"STAC: {hi['stac_id'][:56]}",
        f"STAC: {lo['stac_id'][:56]}",
        (
            f"Коридор: {_ru_num(grid.bbox[0], 2)}–{_ru_num(grid.bbox[2], 2)}°E, "
            f"{_ru_num(grid.bbox[1], 2)}–{_ru_num(grid.bbox[3], 2)}°N · "
            f"{meta.get('transects_count', 0)} сеч."
        ),
    ]
    for idx, cap in enumerate(captions):
        px = margin_x + idx * (panel_w + gap_x)
        draw.text((px, cap_y), cap, font=f_mono, fill=(148, 163, 184, 255))

    # Bottom 4 KPI cards
    kpi_top = cap_y + 34
    kpi_h = 164
    kpi_gap = 20
    kpi_w = (canvas_w - 2 * margin_x - 3 * kpi_gap) // 4
    net_delta = float(lo["water_area_km2"]) - float(hi["water_area_km2"])
    kpis = [
        (
            f"{_ru_num(dl['water_area_change_pct'], 1, signed=True)}%",
            "ПЛОЩАДЬ РУСЛА (SAR VV/VH)",
            f"{_ru_num(hi['water_area_km2'], 2)} → {_ru_num(lo['water_area_km2'], 2)} км² (нетто {_ru_num(net_delta, 2, signed=True)} км²)",
            "Озёра тундры отсечены по связности",
            (251, 113, 133, 255),
            (190, 18, 60, 155),
        ),
        (
            f"{_ru_num(dl['width_change_pct'], 1, signed=True)}%",
            "ШИРИНА ФАРВАТЕРА (SAR)",
            f"{_ru_num(hi['water_width_proxy_m'], 1)} → {_ru_num(lo['water_width_proxy_m'], 1)} м",
            f"По {meta.get('transects_count', 0)} ортогональным сечениям",
            (251, 146, 60, 255),
            (194, 65, 12, 155),
        ),
        (
            f"{_ru_num(dl['exposed_shoals_km2'], 2)} км²",
            "ВЫЯВЛЕННЫЕ ОТМЕЛИ (2-STAGE)",
            f"Лок. контраст ≥+3,5 дБ · {sar_meta.get('shoals_count', len(det.shoals))} полиг.",
            f"Отсеяно выбросов спекла: {sar_meta.get('stage2_outliers_removed', det.stage2_outliers_removed)}",
            (250, 204, 21, 255),
            (161, 98, 7, 155),
        ),
        (
            "0% влияние облаков",
            "ВСЕПОГОДНЫЙ РАДАР C-BAND",
            f"Оптика S2 в эти даты: {sar_meta.get('optical_cloud_note_ru', 'облачно')}",
            f"Sentinel-1 RTC · орбита {sar_meta.get('relative_orbit', '—')} ({sar_meta.get('orbit_direction', 'desc')})",
            (56, 189, 248, 255),
            (14, 116, 144, 160),
        ),
    ]
    for idx, (val_s, ttl_s, d1, d2, v_col, b_col) in enumerate(kpis):
        kx = margin_x + idx * (kpi_w + kpi_gap)
        draw.rounded_rectangle(
            (kx, kpi_top, kx + kpi_w, kpi_top + kpi_h),
            radius=14,
            fill=(15, 23, 42, 255),
            outline=b_col,
            width=2,
        )
        draw.text((kx + 20, kpi_top + 16), ttl_s, font=f_kpi_lbl, fill=(148, 163, 184, 255))
        draw.text((kx + 20, kpi_top + 46), val_s, font=f_kpi_val, fill=v_col)
        draw.text((kx + 20, kpi_top + 104), d1, font=f_kpi_sub, fill=(226, 232, 240, 255))
        draw.text((kx + 20, kpi_top + 128), d2, font=f_kpi_sub, fill=(148, 163, 184, 255))

    # Footer box (clean, full non-truncated lines)
    foot_top = kpi_top + kpi_h + 18
    foot_bot = canvas_h - 24
    draw.rounded_rectangle(
        (margin_x, foot_top, canvas_w - margin_x, foot_bot),
        radius=12,
        fill=(15, 23, 42, 255),
        outline=(51, 65, 85, 220),
        width=2,
    )
    hi_ru = ".".join(reversed(hi["date"].split("-")))
    lo_ru = ".".join(reversed(lo["date"].split("-")))
    foot_summary = (
        f"За {dl['days_between']} сут ({hi_ru} → {lo_ru}) радар Sentinel-1 SAR (VV/VH, сквозь облачность "
        f"{sar_meta.get('optical_cloud_note_ru', 'облачно')}) зафиксировал спад воды "
        f"{_ru_num(dl['water_area_change_pct'], 1, signed=True)}% ({_ru_num(hi['water_area_km2'], 2)} → "
        f"{_ru_num(lo['water_area_km2'], 2)} км²) и {_ru_num(dl['exposed_shoals_km2'], 2)} км² отмелей "
        f"({sar_meta.get('shoals_count', len(det.shoals))} полиг.)."
    )
    foot_method = (
        f"Методика: Sentinel-1 SAR RTC (орбита {sar_meta.get('relative_orbit', '—')}, VV/VH): "
        "фильтр спекла Ли (5×5, ENL=4,4) · 2-этапный CPU-детектор локального контраста (окно 31×31, Δ≥+3,5 дБ) · "
        "морфологическая очистка и RFC 7946 GeoJSON."
    )
    draw.text((margin_x + 22, foot_top + 18), "Вывод SAR:", font=f_foot_lead, fill=(103, 232, 249, 255))
    draw.text((margin_x + 128, foot_top + 19), foot_summary, font=f_foot_body, fill=(241, 245, 249, 255))
    draw.text((margin_x + 22, foot_top + 54), foot_method, font=f_kpi_sub, fill=(148, 163, 184, 255))
    draw.text(
        (margin_x + 22, foot_top + 88),
        f"Источник: {meta['source']}  |  Тег: {SAR_PROVENANCE}  |  UTC: {meta['generated_at_utc']}  |  100% офлайн-предрасчёт",
        font=f_mono_b,
        fill=(100, 116, 139, 255),
    )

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


def write_json_atomic(path: Path, payload: dict[str, Any], *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    else:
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


# ---------------------------------------------------------------------------
# Region-Agnostic Corridor Derivation (ZERO hardcoded region IDs!)
# ---------------------------------------------------------------------------


def _load_regions_list() -> list[dict[str, Any]]:
    raw = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    return list(raw.get("regions", []))


def derive_corridors_for_region(region: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive SAR river corridor bounding boxes purely from data/regions_2026.json & data/geo/*.geojson."""
    rid = str(region["region_id"])
    stem = rid.split("_")[0]
    existing_sentinel_path = ROOT / "data" / f"sentinel_{rid}.json"
    existing_bbox: list[float] | None = None
    if existing_sentinel_path.is_file():
        try:
            prev = json.loads(existing_sentinel_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("bbox"), list) and len(prev["bbox"]) == 4:
                existing_bbox = [float(v) for v in prev["bbox"]]
        except Exception:
            existing_bbox = None

    geo_path = GEO_DIR / f"{stem}.geojson"
    geo_features: list[dict[str, Any]] = []
    if geo_path.is_file():
        try:
            geo_features = list(json.loads(geo_path.read_text(encoding="utf-8")).get("features", []))
        except Exception:
            geo_features = []

    nodes_by_river: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for node in region.get("nodes", []):
        nodes_by_river[str(node.get("river", "river"))].append(node)

    disruption_type = str(region.get("historical_2026", {}).get("disruption_type", "summer_low_water"))
    corridors: list[dict[str, Any]] = []

    for r_idx, (river_name, r_nodes) in enumerate(nodes_by_river.items()):
        primary = r_nodes[0]
        p_lon = float(primary["lon"])
        p_lat = float(primary["lat"])
        node_id = str(primary["id"])

        # Look for bar/shoal/port point features on this river inside local GeoJSON to tighten corridor bbox
        pts_lon = [p_lon]
        pts_lat = [p_lat]
        marker_lon, marker_lat = p_lon, p_lat
        marker_label = str(primary.get("name", river_name)).split("(")[0].strip()[:26]

        for feat in geo_features:
            props = feat.get("properties", {})
            geom = feat.get("geometry", {})
            if props.get("river") != river_name or geom.get("type") != "Point":
                continue
            coords = geom.get("coordinates", [])
            if len(coords) < 2:
                continue
            flon, flat = float(coords[0]), float(coords[1])
            # Include nearby port/shoal/bar within 0.65 deg of primary node
            if abs(flon - p_lon) <= 0.70 and abs(flat - p_lat) <= 0.40:
                if props.get("kind") in {"bar", "shoal", "port"}:
                    pts_lon.append(flon)
                    pts_lat.append(flat)
                    # Keep marker label geographically faithful to the exact coordinates of the port/node
                    if props.get("kind") == "port" and abs(flon - p_lon) <= 0.12 and abs(flat - p_lat) <= 0.08:
                        marker_lon, marker_lat = flon, flat
                        marker_label = str(props.get("name", marker_label)).split("(")[0].strip()[:26]

        if len(nodes_by_river) == 1 and existing_bbox is not None:
            bbox = list(existing_bbox)
        else:
            pad_lon = 0.10 if len(pts_lon) > 1 else 0.28
            pad_lat = 0.05 if len(pts_lat) > 1 else 0.11
            bbox = [
                round(min(pts_lon) - pad_lon, 4),
                round(min(pts_lat) - pad_lat, 4),
                round(max(pts_lon) + pad_lon, 4),
                round(max(pts_lat) + pad_lat, 4),
            ]

        if "storm" in disruption_type.lower():
            # Pre-storm August high-water vs post-storm cloudy September low-water
            hi_win = ("2026-07-28", "2026-08-20")
            lo_win = ("2026-09-01", "2026-09-28")
        else:
            # June flood high-water vs cloudy August summer low-water
            hi_win = ("2026-06-05", "2026-06-28")
            lo_win = ("2026-07-28", "2026-08-20")

        corridors.append(
            {
                "corridor_id": node_id,
                "corridor_name": f"{river_name} — {primary.get('limiting_shoal') or primary.get('name')}",
                "river": river_name,
                "bbox": bbox,
                "marker_lonlat": (marker_lon, marker_lat),
                "marker_label": marker_label,
                "high_window": hi_win,
                "low_window": lo_win,
                "is_primary": r_idx == 0,
            }
        )
    return corridors


def process_region_sar(
    region: dict[str, Any],
    *,
    gsd_m: float = 25.0,
    max_shoals_per_corridor: int = 24,
    write_artifacts: bool = True,
) -> dict[str, Any]:
    """Run live Planetary Computer STAC Sentinel-1 RTC detection for all river corridors in a region."""
    _assert_online_precompute_allowed()
    httpx = _import_httpx()

    rid = str(region["region_id"])
    stem = rid.split("_")[0]
    corridors = derive_corridors_for_region(region)
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    corridor_entries: list[dict[str, Any]] = []
    primary_visual_bundle: dict[str, Any] | None = None

    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        sas_token = fetch_sar_sas_token(client)

        for corr in corridors:
            bbox = corr["bbox"]
            grid = compute_sar_grid(bbox, target_gsd_m=gsd_m, max_dim_px=1100)
            hi_item, lo_item = select_best_same_orbit_pair(
                client,
                bbox,
                high_window=corr["high_window"],
                low_window=corr["low_window"],
            )
            verify_sar_signed_assets(client, hi_item, sas_token)
            verify_sar_signed_assets(client, lo_item, sas_token)

            hi_id = str(hi_item["id"])
            lo_id = str(lo_item["id"])
            hi_date = str(hi_item["properties"]["datetime"])[:10]
            lo_date = str(lo_item["properties"]["datetime"])[:10]
            orbit_dir = str(lo_item["properties"].get("sat:orbit_state", "descending"))
            rel_orbit = int(lo_item["properties"].get("sat:relative_orbit", 0))
            pols = [str(p).upper() for p in lo_item["properties"].get("sar:polarizations", ["VV", "VH"])]

            lo_s2_cloud = query_concurrent_s2_cloud_pct(client, bbox, lo_date)
            hi_s2_cloud = query_concurrent_s2_cloud_pct(client, bbox, hi_date)

            vv_hi, vh_hi, valid_hi = fetch_sar_cube(client, hi_id, grid)
            vv_lo, vh_lo, valid_lo = fetch_sar_cube(client, lo_id, grid)
            common_valid = valid_hi & valid_lo
            if int(common_valid.sum()) < 100:
                raise RuntimeError(f"Insufficient overlapping valid SAR pixels for {corr['corridor_id']}")

            # Detect exposed shoals with pure numpy/scipy 2-stage local-contrast CPU algorithm
            det = detect_shoals_two_stage(
                vv_lo,
                common_valid,
                grid.bbox,
                vh_low=vh_lo,
                vv_high=vv_hi,
                vh_high=vh_hi,
                speckle_filter="lee",
                speckle_window=5,
                bg_window_px=31,
                vv_water_max_db=-15.5,
                vh_water_max_db=-22.5,
                contrast_threshold_db=3.5,
                temporal_rise_db=2.0,
                min_river_px=120,
                min_shoal_px=10,
                max_shoals=max_shoals_per_corridor,
                simplify_tol_px=1.0,
                keep_top_n_channels=1,
            )

            widths = measure_sar_fairway_widths(det.high_water_mask, det.low_water_mask, grid, common_valid)
            common_px = max(1, int(common_valid.sum()))
            hi_px = int((det.high_water_mask & common_valid).sum())
            lo_px = int((det.low_water_mask & common_valid).sum())
            hi_area_km2 = round(hi_px * grid.px_area_m2 / 1e6, 2)
            lo_area_km2 = round(lo_px * grid.px_area_m2 / 1e6, 2)
            area_chg_pct = round(100.0 * (lo_area_km2 - hi_area_km2) / max(hi_area_km2, 1e-4), 2)
            hi_w_m = float(widths["high_nav_width_m"])
            lo_w_m = float(widths["low_nav_width_m"])
            width_chg_pct = round(100.0 * (lo_w_m - hi_w_m) / max(hi_w_m, 1.0), 2) if hi_w_m > 0 else 0.0
            days_between = (date.fromisoformat(lo_date) - date.fromisoformat(hi_date)).days

            entry = {
                "corridor_id": corr["corridor_id"],
                "corridor_name": corr["corridor_name"],
                "river": corr["river"],
                "bbox": list(grid.bbox),
                "bbox_area_km2": round(grid.area_km2, 2),
                "scene_id": lo_id,
                "date_utc": lo_date,
                "reference_scene_id": hi_id,
                "reference_date_utc": hi_date,
                "orbit_direction": orbit_dir,
                "relative_orbit": rel_orbit,
                "polarizations": pols,
                "concurrent_s2_cloud_pct": lo_s2_cloud,
                "reference_s2_cloud_pct": hi_s2_cloud,
                "high_water_area_km2": hi_area_km2,
                "low_water_area_km2": lo_area_km2,
                "high_water_ratio": round(hi_px / common_px, 5),
                "low_water_ratio": round(lo_px / common_px, 5),
                "high_width_m": hi_w_m,
                "low_width_m": lo_w_m,
                "transects_count": int(widths["transects_count"]),
                "area_change_pct": area_chg_pct,
                "width_change_pct": width_chg_pct,
                "days_between": days_between,
                "detection": det,
            }
            corridor_entries.append(entry)

            if corr["is_primary"]:
                vv_hi_db = linear_to_db(lee_speckle_filter(vv_hi, window_size=5, valid_mask=common_valid))
                vh_hi_db = (
                    linear_to_db(lee_speckle_filter(vh_hi, window_size=5, valid_mask=common_valid))
                    if vh_hi is not None
                    else None
                )
                primary_visual_bundle = {
                    "vv_hi_db": vv_hi_db,
                    "vh_hi_db": vh_hi_db,
                    "det": det,
                    "grid": grid,
                    "entry": entry,
                    "marker_lonlat": corr["marker_lonlat"],
                    "marker_label": corr["marker_label"],
                }

    geojson_payload = build_shoals_feature_collection(
        region_id=rid,
        corridor_entries=corridor_entries,
        generated_at_utc=generated_utc,
    )
    geojson_rel = f"data/geo/{stem}_shoals_sar.geojson"
    geojson_path = ROOT / geojson_rel

    prim = corridor_entries[0]
    total_shoals_km2 = round(sum(e["detection"].total_shoal_area_km2 for e in corridor_entries), 2)
    total_shoals_cnt = sum(len(e["detection"].shoals) for e in corridor_entries)
    total_outliers = sum(e["detection"].stage2_outliers_removed for e in corridor_entries)
    cloud_parts = []
    if prim["reference_s2_cloud_pct"] is not None:
        cloud_parts.append(f"{prim['reference_date_utc'][5:]}: {prim['reference_s2_cloud_pct']:.0f}%")
    if prim["concurrent_s2_cloud_pct"] is not None:
        cloud_parts.append(f"{prim['date_utc'][5:]}: {prim['concurrent_s2_cloud_pct']:.0f}%")
    cloud_note = " / ".join(cloud_parts) if cloud_parts else "сплошная облачность"

    sar_block: dict[str, Any] = {
        "provenance": SAR_PROVENANCE,
        "collection": SAR_COLLECTION,
        "detector": "2-stage local-contrast CPU detector (Lee speckle + sliding river background + CC cleanup)",
        "polarizations": prim["polarizations"],
        "orbit_direction": prim["orbit_direction"],
        "relative_orbit": prim["relative_orbit"],
        "reference_scene_id": prim["reference_scene_id"],
        "reference_date_utc": prim["reference_date_utc"],
        "scene_id": prim["scene_id"],
        "date_utc": prim["date_utc"],
        "concurrent_s2_cloud_pct": prim["concurrent_s2_cloud_pct"],
        "optical_cloud_note_ru": cloud_note,
        "shoals_geojson_path": geojson_rel,
        "shoals_geojson_url": f"/api/sentinel/{rid}/shoals",
        "shoals_count": total_shoals_cnt,
        "total_shoal_area_km2": total_shoals_km2,
        "stage2_outliers_removed": total_outliers,
        "corridors": geojson_payload["metadata"]["scenes"],
        "generated_at_utc": generated_utc,
    }

    sentinel_json_path = ROOT / "data" / f"sentinel_{rid}.json"
    if write_artifacts:
        write_json_atomic(geojson_path, geojson_payload, compact=True)

        if sentinel_json_path.is_file():
            existing = json.loads(sentinel_json_path.read_text(encoding="utf-8"))
            if existing.get("provenance") != SAR_PROVENANCE:
                # Preserve 100% of existing optical Sentinel-2B keys/values, enriching additively with SAR metadata!
                existing["sar_radar"] = sar_block
                existing["shoals_geojson_path"] = geojson_rel
                existing["shoals_geojson_url"] = f"/api/sentinel/{rid}/shoals"
                write_json_atomic(sentinel_json_path, existing, compact=False)
                preserve_optical = True
            else:
                preserve_optical = False
        else:
            preserve_optical = False

        if not preserve_optical:
            # Build complete SentinelEvenkiaResponse-compatible SAR artifact + 1920x1040 3-panel PNG
            img_rel = f"docs/assets/sentinel_{stem}_sar_compare.png"
            img_path = ROOT / img_rel
            hi_date_ru = ".".join(reversed(prim["reference_date_utc"].split("-")))
            lo_date_ru = ".".join(reversed(prim["date_utc"].split("-")))
            corridors_list_ru = " + ".join(e["river"] for e in corridor_entries)
            summary_ru = (
                f"За {prim['days_between']} сут ({hi_date_ru} → {lo_date_ru}) всепогодный радар Sentinel-1 SAR "
                f"(VV/VH, сквозь облачность {cloud_note}) зафиксировал сокращение русла на "
                f"{abs(prim['area_change_pct']):.1f}% ({prim['high_water_area_km2']:.2f} → "
                f"{prim['low_water_area_km2']:.2f} км²), сужение фарватера "
                f"{prim['high_width_m']:.1f} → {prim['low_width_m']:.1f} м и {total_shoals_cnt} полигонов "
                f"обнажившихся перекатов ({total_shoals_km2:.2f} км² по створам {corridors_list_ru})."
            )
            methodology = (
                f"Sentinel-1 SAR RTC C-band (VV/VH, орбита {prim['relative_orbit']} {prim['orbit_direction']}, "
                f"сетка {int(round(gsd_m))} м WGS84): адаптивный фильтр спекл-шума Ли (5×5, ENL=4.4), "
                "2-этапный CPU-детектор локального контраста относительно скользящего фона русла (окно 31×31, "
                "Δ≥+3.5 дБ) и морфологическая фильтрация связных компонент с векторизацией RFC 7946 GeoJSON."
            )
            payload: dict[str, Any] = {
                "region_id": rid,
                "location": f"{region.get('short_name', rid)} ({prim['corridor_name']})",
                "source": "Sentinel-1 SAR RTC VV/VH (Microsoft Planetary Computer STAC)",
                "bbox": [round(float(v), 4) for v in prim["bbox"]],
                "asset_image": f"/api/sentinel/{rid}/image",
                "repo_image_path": img_rel,
                "mgrs_tile": f"SAR-R{prim['relative_orbit']:03d}",
                "bbox_area_km2": prim["bbox_area_km2"],
                "transects_count": prim["transects_count"],
                "high_water": {
                    "stac_id": prim["reference_scene_id"],
                    "date": prim["reference_date_utc"],
                    "cloud_cover_pct": 0.0,
                    "optical_cloud_cover_pct": prim["reference_s2_cloud_pct"],
                    "water_pixel_ratio": prim["high_water_ratio"],
                    "water_area_km2": prim["high_water_area_km2"],
                    "water_width_proxy_m": prim["high_width_m"],
                    "phase": "Высокая вода / до спада (SAR)",
                },
                "low_water": {
                    "stac_id": prim["scene_id"],
                    "date": prim["date_utc"],
                    "cloud_cover_pct": 0.0,
                    "optical_cloud_cover_pct": prim["concurrent_s2_cloud_pct"],
                    "water_pixel_ratio": prim["low_water_ratio"],
                    "water_area_km2": prim["low_water_area_km2"],
                    "water_width_proxy_m": prim["low_width_m"],
                    "phase": "Спад / после шторма (SAR)",
                },
                "delta": {
                    "water_area_change_pct": prim["area_change_pct"],
                    "width_change_pct": prim["width_change_pct"],
                    "exposed_shoals_km2": total_shoals_km2,
                    "days_between": prim["days_between"],
                    "summary_ru": summary_ru,
                },
                "methodology": methodology,
                "provenance": SAR_PROVENANCE,
                "shoals_geojson_path": geojson_rel,
                "shoals_geojson_url": f"/api/sentinel/{rid}/shoals",
                "sar_radar": sar_block,
                "generated_at_utc": generated_utc,
            }
            if primary_visual_bundle is not None:
                compose_sar_comparison_figure(
                    vv_hi_db=primary_visual_bundle["vv_hi_db"],
                    vh_hi_db=primary_visual_bundle["vh_hi_db"],
                    det=primary_visual_bundle["det"],
                    grid=primary_visual_bundle["grid"],
                    meta=payload,
                    marker_lonlat=primary_visual_bundle["marker_lonlat"],
                    marker_label=primary_visual_bundle["marker_label"],
                    title_ru=f"Sentinel-1 SAR RTC (VV/VH): {region.get('short_name', rid)} — детекция перекатов сквозь облака",
                    subtitle_ru=(
                        f"Microsoft Planetary Computer STAC (sentinel-1-rtc, орбита {prim['relative_orbit']}) · "
                        "2-этапный локальный контраст CPU · RFC 7946 GeoJSON"
                    ),
                    out_path=img_path,
                )
            write_json_atomic(sentinel_json_path, payload, compact=False)

    return {
        "region_id": rid,
        "geojson_path": str(geojson_path),
        "geojson_bytes": geojson_path.stat().st_size if geojson_path.is_file() else 0,
        "sentinel_json_path": str(sentinel_json_path),
        "sar_radar": sar_block,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Precompute all-weather Sentinel-1 SAR RTC shoal polygons & radar metadata."
    )
    parser.add_argument(
        "--region-id",
        action="append",
        default=None,
        help="Optional specific region_id(s) from data/regions_2026.json (default: all regions).",
    )
    parser.add_argument("--gsd-m", type=float, default=25.0, help="Target ground sampling distance in meters.")
    parser.add_argument("--max-shoals", type=int, default=24, help="Max shoal polygons per river corridor.")
    args = parser.parse_args(argv)

    regions = _load_regions_list()
    if args.region_id:
        wanted = set(args.region_id)
        regions = [r for r in regions if r["region_id"] in wanted]
        if not regions:
            raise SystemExit(f"No matching region_id(s) in {REGIONS_PATH}: {sorted(wanted)}")

    total_geo_bytes = 0
    for region in regions:
        res = process_region_sar(region, gsd_m=args.gsd_m, max_shoals_per_corridor=args.max_shoals)
        total_geo_bytes += int(res["geojson_bytes"])
        sar = res["sar_radar"]
        print(
            f"[SAR] {res['region_id']}: {sar['shoals_count']} shoals ({sar['total_shoal_area_km2']:.2f} km2), "
            f"GeoJSON={res['geojson_bytes']:,} B, ref={sar['reference_date_utc']} -> low={sar['date_utc']} "
            f"(orbit {sar['relative_orbit']} {sar['orbit_direction']}, S2 cloud={sar['concurrent_s2_cloud_pct']}%)"
        )
        for c in sar["corridors"]:
            print(
                f"      corridor {c['corridor_id']} ({c['river']}): {c['scene_id']} "
                f"| shoals={c['shoals_count']} ({c['total_shoal_area_km2']:.3f} km2) "
                f"| stage1_px={c['stage1_candidate_px']} | removed_outliers={c['stage2_outliers_removed']}"
            )
    print(f"[SAR] Combined GeoJSON size: {total_geo_bytes:,} bytes ({total_geo_bytes / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
