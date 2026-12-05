from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.main import SentinelEvenkiaResponse, app
from ml.fetch_sentinel1_sar import (
    SAR_PROVENANCE,
    _ring_signed_area_lonlat,
    component_mask_to_rfc7946_ring,
    compute_local_river_background,
    detect_shoals_two_stage,
    fetch_sar_sas_token,
    lee_speckle_filter,
    linear_to_db,
    median_speckle_filter,
    otsu_threshold,
    search_sar_scenes,
)
from solver.optimizer import compare_2026_retrospective

ROOT = Path(__file__).resolve().parent.parent
GEO_DIR = ROOT / "data" / "geo"
REGIONS_PATH = ROOT / "data" / "regions_2026.json"
EVENKIA_SHOALS_PATH = GEO_DIR / "evenkia_shoals_sar.geojson"
YAKUTIA_SHOALS_PATH = GEO_DIR / "yakutia_shoals_sar.geojson"
SENTINEL_EVENKIA_PATH = ROOT / "data" / "sentinel_evenkia_2026.json"
SENTINEL_YAKUTIA_PATH = ROOT / "data" / "sentinel_yakutia_2026.json"

MAX_COMBINED_GEOJSON_BYTES = 300 * 1024
S1_SCENE_RE = re.compile(r"^S1[A-D]_IW_GRDH_1SDV_2026\d{4}T\d{6}_.*_rtc$")
ISO_DATE_2026_RE = re.compile(r"^2026-\d{2}-\d{2}$")


def _db_to_lin(db: np.ndarray) -> np.ndarray:
    return np.power(10.0, db / 10.0)


def _build_synthetic_gradient_river(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a 140x240 river raster with a +4.5 dB wind/incidence gradient and 2 true shoals.

    Left half of river: calm water (-20.5 dB VV, -26.0 dB VH) with Shoal A (-13.5 dB VV, -17.0 dB VH).
    Right half of river: wind-roughened water (-16.0 dB VV, -24.5 dB VH) with Shoal B (-9.5 dB VV, -16.0 dB VH).
    Upland banks: -9.0 dB VV, -15.5 dB VH.
    """
    rng = np.random.default_rng(seed)
    h, w = 140, 240
    rr, cc = np.mgrid[0:h, 0:w]

    # Gentle meandering horizontal river channel across full width
    center_r = 70.0 + 8.0 * np.sin(2.0 * math.pi * cc / float(w))
    river_hi = np.abs(rr - center_r) <= 22.0

    # Spatial gradient across swath (+4.5 dB VV left -> right)
    grad_vv = 4.5 * (cc / float(w - 1))
    grad_vh = 1.5 * (cc / float(w - 1))

    # High-water reference: entire channel is open water
    vv_hi_db = np.where(river_hi, -20.5 + grad_vv, -9.0)
    vh_hi_db = np.where(river_hi, -26.0 + grad_vh, -15.5)

    # Low-water pass: same open water gradient PLUS two exposed sandbars inside channel
    shoal_a = ((rr - 72) ** 2 / 36.0 + (cc - 62) ** 2 / 64.0) <= 1.0  # ~12x16 px on calm left
    shoal_b = ((rr - 66) ** 2 / 36.0 + (cc - 182) ** 2 / 64.0) <= 1.0  # ~12x16 px on windy right
    true_shoals = river_hi & (shoal_a | shoal_b)

    vv_lo_db = vv_hi_db.copy()
    vh_lo_db = vh_hi_db.copy()
    vv_lo_db[true_shoals] = vv_hi_db[true_shoals] + 6.5
    vh_lo_db[true_shoals] = vh_hi_db[true_shoals] + 8.5

    # Add realistic mild multiplicative speckle (ENL ~ 12 after multilooking)
    speckle_hi = rng.gamma(shape=16.0, scale=1.0 / 16.0, size=(h, w))
    speckle_lo = rng.gamma(shape=16.0, scale=1.0 / 16.0, size=(h, w))

    vv_hi = _db_to_lin(vv_hi_db) * speckle_hi
    vh_hi = _db_to_lin(vh_hi_db) * speckle_hi
    vv_lo = _db_to_lin(vv_lo_db) * speckle_lo
    vh_lo = _db_to_lin(vh_lo_db) * speckle_lo
    valid = np.ones((h, w), dtype=bool)
    return vv_hi, vh_hi, vv_lo, vh_lo, valid, river_hi, true_shoals


# ---------------------------------------------------------------------------
# 1. Pure NumPy/SciPy 2-Stage Local-Contrast CPU Algorithm Tests
# ---------------------------------------------------------------------------


def test_lee_and_median_speckle_filters_reduce_noise_and_never_emit_nan():
    rng = np.random.default_rng(123)
    base = np.full((80, 80), 0.05, dtype=np.float64)
    base[:, 40:] = 0.25  # sharp step edge
    noisy = base * rng.gamma(shape=4.4, scale=1.0 / 4.4, size=base.shape)

    # Inject hostile values (NaN, +Inf, -Inf, negative)
    hostile = noisy.copy()
    hostile[5, 5] = np.nan
    hostile[6, 6] = np.inf
    hostile[7, 7] = -np.inf
    hostile[8, 8] = -1.5

    lee = lee_speckle_filter(hostile, window_size=5, enl=4.4)
    med = median_speckle_filter(hostile, window_size=3)
    db = linear_to_db(lee)

    assert lee.shape == base.shape
    assert med.shape == base.shape
    assert np.all(np.isfinite(lee)) and np.all(lee >= 0.0)
    assert np.all(np.isfinite(med)) and np.all(med >= 0.0)
    assert np.all(np.isfinite(db))

    # Homogeneous dark-region standard deviation must drop sharply under Lee filtering
    raw_std = float(np.std(noisy[15:65, 10:30]))
    lee_std = float(np.std(lee[15:65, 10:30]))
    assert lee_std < raw_std * 0.65, f"Lee filter did not sufficiently suppress speckle: {lee_std:.4f} vs {raw_std:.4f}"

    # Step edge contrast preserved cleanly
    assert float(np.mean(lee[20:60, 50:70])) > float(np.mean(lee[20:60, 10:30])) * 3.0


def test_stage1_local_contrast_beats_global_otsu_under_swath_gradient():
    vv_hi, vh_hi, vv_lo, vh_lo, valid, river_hi, true_shoals = _build_synthetic_gradient_river(seed=42)
    bbox = [100.0, 64.2, 100.4, 64.35]

    det = detect_shoals_two_stage(
        vv_lo,
        valid,
        bbox,
        vh_low=vh_lo,
        vv_high=vv_hi,
        vh_high=vh_hi,
        speckle_filter="lee",
        speckle_window=5,
        bg_window_px=31,
        contrast_threshold_db=3.5,
        temporal_rise_db=2.0,
        min_river_px=100,
        min_shoal_px=12,
    )

    # 2-stage local-contrast detector must recover BOTH shoals cleanly with tiny open-water FP
    assert det.stage2_kept_components == 2, f"Expected 2 true shoals, found {det.stage2_kept_components}"
    tp = int((det.stage2_shoal_mask & true_shoals).sum())
    recall = tp / max(1, int(true_shoals.sum()))
    open_water_true = river_hi & (~true_shoals)
    fp_rate_local = int((det.stage2_shoal_mask & open_water_true).sum()) / max(1, int(open_water_true.sum()))

    assert recall >= 0.80, f"Local-contrast recall too low: {recall:.3f}"
    assert fp_rate_local <= 0.02, f"Local-contrast open-water FP too high: {fp_rate_local:.3f}"

    # Naive global Otsu threshold on the river VV dB values suffers heavily from the +4.5 dB swath ramp
    vv_lo_db = linear_to_db(lee_speckle_filter(vv_lo, window_size=5, valid_mask=valid))
    global_thr = otsu_threshold(vv_lo_db[river_hi])
    otsu_pred = river_hi & (vv_lo_db > global_thr)
    otsu_fp_rate = int((otsu_pred & open_water_true).sum()) / max(1, int(open_water_true.sum()))
    otsu_tp_left = int((otsu_pred & true_shoals & (np.arange(240)[None, :] < 120)).sum())
    left_shoal_total = int((true_shoals & (np.arange(240)[None, :] < 120)).sum())
    otsu_left_recall = otsu_tp_left / max(1, left_shoal_total)

    # Either global Otsu floods the windy half with false positives OR misses the calm-reach shoal
    assert (otsu_fp_rate > 0.15) or (otsu_left_recall < 0.50), (
        f"Expected global Otsu to degrade under gradient: fp={otsu_fp_rate:.3f}, left_recall={otsu_left_recall:.3f}"
    )
    assert fp_rate_local < otsu_fp_rate or recall > otsu_left_recall


def test_stage2_spatial_cleanup_rejects_isolated_speckle_outliers():
    vv_hi, vh_hi, vv_lo, vh_lo, valid, river_hi, true_shoals = _build_synthetic_gradient_river(seed=7)
    bbox = [136.0, 71.38, 136.6, 71.56]

    # Inject 35 isolated 1-pixel bright speckle bursts inside open river water
    rng = np.random.default_rng(99)
    open_r, open_c = np.nonzero(river_hi & (~true_shoals))
    chosen = rng.choice(len(open_r), size=35, replace=False)
    vv_spiked = vv_lo.copy()
    vh_spiked = vh_lo.copy()
    for idx in chosen:
        r, c = int(open_r[idx]), int(open_c[idx])
        vv_spiked[r, c] = _db_to_lin(np.array(-5.0))
        vh_spiked[r, c] = _db_to_lin(np.array(-10.0))

    # Median filter size=3 still leaves tiny clusters if any, or use window=3 + check Stage 1 vs Stage 2
    det = detect_shoals_two_stage(
        vv_spiked,
        valid,
        bbox,
        vh_low=vh_spiked,
        vv_high=vv_hi,
        vh_high=vh_hi,
        speckle_filter="lee",
        speckle_window=3,
        bg_window_px=31,
        contrast_threshold_db=3.5,
        temporal_rise_db=2.0,
        min_river_px=100,
        min_shoal_px=12,
    )

    assert det.stage1_raw_components > det.stage2_kept_components
    assert det.stage2_outliers_removed >= 5
    assert det.stage2_kept_components == 2
    assert len(det.shoals) == 2


def test_two_stage_detector_deterministic_and_zero_nan_with_hostile_pixels():
    vv_hi, vh_hi, vv_lo, vh_lo, valid, _, _ = _build_synthetic_gradient_river(seed=17)
    bbox = [99.8, 64.15, 100.5, 64.40]

    # Inject NaN/Inf in masked-out border pixels and inside valid frame
    vv_lo_dirty = vv_lo.copy()
    vh_lo_dirty = vh_lo.copy()
    valid_dirty = valid.copy()
    valid_dirty[:4, :] = False
    vv_lo_dirty[:4, :] = np.nan
    vh_lo_dirty[:4, :] = np.inf
    vv_lo_dirty[10, 10] = np.nan

    res1 = detect_shoals_two_stage(
        vv_lo_dirty, valid_dirty, bbox, vh_low=vh_lo_dirty, vv_high=vv_hi, vh_high=vh_hi, min_shoal_px=10
    )
    res2 = detect_shoals_two_stage(
        vv_lo_dirty, valid_dirty, bbox, vh_low=vh_lo_dirty, vv_high=vv_hi, vh_high=vh_hi, min_shoal_px=10
    )

    assert np.array_equal(res1.stage1_candidate_mask, res2.stage1_candidate_mask)
    assert np.array_equal(res1.stage2_shoal_mask, res2.stage2_shoal_mask)
    assert np.array_equal(res1.local_contrast_db, res2.local_contrast_db)
    assert res1.shoals == res2.shoals

    assert np.all(np.isfinite(res1.vv_low_db))
    assert res1.vh_low_db is not None and np.all(np.isfinite(res1.vh_low_db))
    assert np.all(np.isfinite(res1.local_contrast_db))
    for sh in res1.shoals:
        assert math.isfinite(sh.local_contrast_db) and sh.local_contrast_db >= 3.5
        assert math.isfinite(sh.area_km2) and sh.area_km2 > 0.0
        assert math.isfinite(sh.vv_mean_db)


def test_bitemporal_mode_ignores_permanent_island_and_flags_emerged_shoal():
    h, w = 120, 180
    rr, cc = np.mgrid[0:h, 0:w]
    river = np.abs(rr - 60) <= 24
    perm_island = ((rr - 60) ** 2 + (cc - 55) ** 2) <= 49  # present in BOTH high and low water
    emerged_bar = ((rr - 60) ** 2 + (cc - 125) ** 2) <= 49  # water at high, exposed bar at low

    vv_hi_db = np.where(river & (~perm_island), -19.5, -8.5)
    vh_hi_db = np.where(river & (~perm_island), -25.5, -15.0)
    vv_lo_db = np.where(river & (~perm_island) & (~emerged_bar), -19.5, -8.5)
    vh_lo_db = np.where(river & (~perm_island) & (~emerged_bar), -25.5, -15.0)

    valid = np.ones((h, w), dtype=bool)
    det = detect_shoals_two_stage(
        _db_to_lin(vv_lo_db),
        valid,
        [100.0, 64.2, 100.3, 64.32],
        vh_low=_db_to_lin(vh_lo_db),
        vv_high=_db_to_lin(vv_hi_db),
        vh_high=_db_to_lin(vh_hi_db),
        min_river_px=100,
        min_shoal_px=10,
    )

    assert det.stage2_kept_components == 1
    assert int((det.stage2_shoal_mask & perm_island).sum()) == 0
    assert int((det.stage2_shoal_mask & emerged_bar).sum()) >= int(emerged_bar.sum() * 0.75)


def test_dual_pol_wind_roughened_water_immunity():
    h, w = 120, 180
    rr, cc = np.mgrid[0:h, 0:w]
    river = np.abs(rr - 60) <= 24
    bar = ((rr - 60) ** 2 + (cc - 90) ** 2) <= 49

    # Wind-roughened open river: VV=-12.0 dB (brighter than calm -15.5 dB!) but cross-pol VH=-25.0 dB (VV-VH=13 dB)
    vv_lo_db = np.where(river, -12.0, -8.5)
    vh_lo_db = np.where(river, -25.0, -15.5)
    # Exposed sandbar: both VV and VH jump sharply (VV=-8.0, VH=-15.0)
    vv_lo_db[bar] = -8.0
    vh_lo_db[bar] = -15.0

    # Single-pass cloudy SAR detection (vv_high=None)
    det = detect_shoals_two_stage(
        _db_to_lin(vv_lo_db),
        np.ones((h, w), dtype=bool),
        [136.0, 71.38, 136.5, 71.54],
        vh_low=_db_to_lin(vh_lo_db),
        min_river_px=100,
        min_shoal_px=10,
    )
    assert det.low_water_mask.sum() > 4000, "Dual-pol VH failed to keep wind-roughened open river water classified as water"
    assert det.stage2_kept_components == 1
    assert int((det.stage2_shoal_mask & bar).sum()) >= int(bar.sum() * 0.75)


def test_local_background_handles_sparse_water_without_nan():
    band_db = np.full((60, 60), -18.0, dtype=np.float64)
    water = np.zeros((60, 60), dtype=bool)
    water[25:35, 25:35] = True
    corridor = np.ones((60, 60), dtype=bool)
    bg = compute_local_river_background(band_db, water, corridor, window_size=15)
    assert bg.shape == band_db.shape
    assert np.all(np.isfinite(bg))


def test_rfc7946_ring_tracer_closed_and_ccw_exterior():
    mask = np.zeros((40, 40), dtype=bool)
    # L-shaped concave shoal polygon
    mask[10:25, 10:18] = True
    mask[18:25, 10:28] = True
    ring = component_mask_to_rfc7946_ring(mask, [100.0, 64.2, 100.4, 64.4], simplify_tol_px=0.8)
    assert len(ring) >= 5
    assert ring[0] == ring[-1], "RFC 7946 LinearRing must be explicitly closed"
    assert _ring_signed_area_lonlat(ring) > 0.0, "RFC 7946 §3.1.6 exterior ring must be counter-clockwise"
    for lon, lat in ring:
        assert 100.0 <= lon <= 100.4
        assert 64.2 <= lat <= 64.4


def test_offline_mode_blocks_network_sar_stac_fetch(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OFFLINE_MODE", "1")
    with pytest.raises(RuntimeError, match="OFFLINE_MODE=1"):
        search_sar_scenes(None, [99.8, 64.15, 100.5, 64.40])
    with pytest.raises(RuntimeError, match="OFFLINE_MODE=1"):
        fetch_sar_sas_token(None)


# ---------------------------------------------------------------------------
# 2. Precomputed GeoJSON Artifacts, Size Budget & Provenance Validation
# ---------------------------------------------------------------------------


def test_precomputed_sar_geojson_combined_size_under_300kb():
    assert EVENKIA_SHOALS_PATH.is_file(), f"Missing {EVENKIA_SHOALS_PATH}"
    assert YAKUTIA_SHOALS_PATH.is_file(), f"Missing {YAKUTIA_SHOALS_PATH}"
    evk_bytes = EVENKIA_SHOALS_PATH.stat().st_size
    yak_bytes = YAKUTIA_SHOALS_PATH.stat().st_size
    combined = evk_bytes + yak_bytes
    assert evk_bytes > 500
    assert yak_bytes > 500
    assert combined <= MAX_COMBINED_GEOJSON_BYTES, (
        f"Combined SAR GeoJSON size {combined:,} B exceeds 300 KB ({MAX_COMBINED_GEOJSON_BYTES:,} B)"
    )


@pytest.mark.parametrize(
    ("path", "expected_region_id", "expected_rivers"),
    [
        (EVENKIA_SHOALS_PATH, "evenkia_2026", {"Нижняя Тунгуска"}),
        (YAKUTIA_SHOALS_PATH, "yakutia_2026", {"Яна", "Индигирка"}),
    ],
)
def test_precomputed_sar_geojson_rfc7946_schema_and_provenance(
    path: Path,
    expected_region_id: str,
    expected_rivers: set[str],
):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["type"] == "FeatureCollection"
    meta = data["metadata"]
    assert meta["region_id"] == expected_region_id
    assert meta["provenance"] == SAR_PROVENANCE
    assert meta["collection"] == "sentinel-1-rtc"
    assert isinstance(meta["scenes"], list) and len(meta["scenes"]) >= len(expected_rivers)
    for sc in meta["scenes"]:
        assert sc["provenance"] == SAR_PROVENANCE
        assert S1_SCENE_RE.fullmatch(sc["scene_id"]), f"Unexpected scene_id: {sc['scene_id']}"
        assert ISO_DATE_2026_RE.fullmatch(sc["date_utc"])
        assert sc["orbit_direction"] in {"ascending", "descending"}
        assert "VV" in sc["polarizations"] and "VH" in sc["polarizations"]

    features = data["features"]
    assert isinstance(features, list) and len(features) >= 4
    seen_rivers: set[str] = set()
    for feat in features:
        assert feat["type"] == "Feature"
        props = feat["properties"]
        assert props["provenance"] == SAR_PROVENANCE
        assert props["region_id"] == expected_region_id
        assert S1_SCENE_RE.fullmatch(props["scene_id"]), f"Invalid scene_id: {props['scene_id']}"
        assert ISO_DATE_2026_RE.fullmatch(props["date_utc"])
        assert props["orbit_direction"] in {"ascending", "descending"}
        assert "VV" in props["polarization"]
        assert math.isfinite(props["local_contrast_db"]) and props["local_contrast_db"] >= 3.0
        assert math.isfinite(props["estimated_shoal_area_km2"]) and props["estimated_shoal_area_km2"] > 0.0
        seen_rivers.add(props["river"])

        geom = feat["geometry"]
        assert geom["type"] == "Polygon"
        coords = geom["coordinates"]
        assert isinstance(coords, list) and len(coords) >= 1
        ring = coords[0]
        assert len(ring) >= 4
        assert ring[0] == ring[-1], "Polygon exterior ring must be closed"
        assert _ring_signed_area_lonlat(ring) > 0.0, "Polygon exterior ring must be CCW per RFC 7946 §3.1.6"
        for lon, lat in ring:
            assert math.isfinite(lon) and math.isfinite(lat)
            assert 80.0 <= lon <= 170.0
            assert 58.0 <= lat <= 76.0

    assert expected_rivers.issubset(seen_rivers), f"Expected rivers {expected_rivers}, got {seen_rivers}"


# ---------------------------------------------------------------------------
# 3. Regions Config, Sentinel Artifacts, Offline API & Zero MILP Drift
# ---------------------------------------------------------------------------


def test_yakutia_sentinel_available_and_artifacts_valid():
    raw_regions = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    by_id = {r["region_id"]: r for r in raw_regions["regions"]}
    yak = by_id["yakutia_2026"]
    evk = by_id["evenkia_2026"]

    assert yak["sentinel_available"] is True
    assert yak.get("sentinel_optical_narrowing") is False
    assert evk["sentinel_available"] is True

    # Yakutia Sentinel-1 SAR JSON + 1920x1040 PNG
    assert SENTINEL_YAKUTIA_PATH.is_file()
    yak_meta = json.loads(SENTINEL_YAKUTIA_PATH.read_text(encoding="utf-8"))
    parsed_yak = SentinelEvenkiaResponse.model_validate(yak_meta)
    assert parsed_yak.region_id == "yakutia_2026"
    assert parsed_yak.provenance == SAR_PROVENANCE
    assert S1_SCENE_RE.fullmatch(parsed_yak.high_water.stac_id)
    assert S1_SCENE_RE.fullmatch(parsed_yak.low_water.stac_id)
    assert parsed_yak.high_water.stac_id != parsed_yak.low_water.stac_id
    assert yak_meta["shoals_geojson_path"] == "data/geo/yakutia_shoals_sar.geojson"

    yak_png = ROOT / parsed_yak.repo_image_path
    assert yak_png.is_file()
    head = yak_png.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", head[16:24])
    assert (w, h) == (1920, 1040), f"Yakutia SAR PNG must be 1920x1040 for UI wipe slider, got {w}x{h}"

    # Evenkia Sentinel-2B optical preserved + additive SAR enrichment
    evk_meta = json.loads(SENTINEL_EVENKIA_PATH.read_text(encoding="utf-8"))
    parsed_evk = SentinelEvenkiaResponse.model_validate(evk_meta)
    assert parsed_evk.provenance == "FACT_SENTINEL2_STAC"
    assert evk_meta["mgrs_tile"] == "47WNM"
    assert evk_meta["delta"]["exposed_shoals_km2"] == 6.1
    assert evk_meta["sar_radar"]["provenance"] == SAR_PROVENANCE
    assert S1_SCENE_RE.fullmatch(evk_meta["sar_radar"]["scene_id"])
    assert evk_meta["shoals_geojson_path"] == "data/geo/evenkia_shoals_sar.geojson"


def test_offline_api_serves_yakutia_and_evenkia_sentinel_and_shoals(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OFFLINE_MODE", "1")
    with TestClient(app) as client:
        r_regs = client.get("/api/regions")
        assert r_regs.status_code == 200
        regs_by_id = {r["region_id"]: r for r in r_regs.json()}
        assert regs_by_id["yakutia_2026"]["sentinel_available"] is True
        assert regs_by_id["evenkia_2026"]["sentinel_available"] is True

        for rid, expected_prov in (("yakutia_2026", SAR_PROVENANCE), ("evenkia_2026", "FACT_SENTINEL2_STAC")):
            r_meta = client.get(f"/api/sentinel/{rid}")
            assert r_meta.status_code == 200
            body = r_meta.json()
            assert body["region_id"] == rid
            assert body["provenance"] == expected_prov
            assert body["sar_radar"]["provenance"] == SAR_PROVENANCE

            r_img = client.get(f"/api/sentinel/{rid}/image")
            assert r_img.status_code == 200
            assert "image/png" in r_img.headers["content-type"]
            assert r_img.content.startswith(b"\x89PNG\r\n\x1a\n")

            r_shoals = client.get(f"/api/sentinel/{rid}/shoals")
            assert r_shoals.status_code == 200
            assert "application/geo+json" in r_shoals.headers["content-type"]
            fc = r_shoals.json()
            assert fc["type"] == "FeatureCollection"
            assert fc["metadata"]["provenance"] == SAR_PROVENANCE
            assert len(fc["features"]) >= 4
            assert all(f["properties"]["provenance"] == SAR_PROVENANCE for f in fc["features"])

        assert client.get("/api/sentinel/nonexistent_basin/shoals").status_code == 404


def test_baseline_milp_numbers_preserved_with_yakutia_sentinel_enabled():
    raw_regions = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    by_id = {r["region_id"]: r for r in raw_regions["regions"]}

    yak_on = by_id["yakutia_2026"]
    yak_off = {**yak_on, "sentinel_available": False}
    yak_cmp_on = compare_2026_retrospective(yak_on)
    yak_cmp_off = compare_2026_retrospective(yak_off)
    evk_cmp = compare_2026_retrospective(by_id["evenkia_2026"])

    assert yak_cmp_on["deltas"]["baseline_cost_saving_mln_rub"] == yak_cmp_off["deltas"]["baseline_cost_saving_mln_rub"]
    assert yak_cmp_on["deltas"]["optimistic_cost_saving_mln_rub"] == yak_cmp_off["deltas"]["optimistic_cost_saving_mln_rub"]
    assert yak_cmp_on["deltas"]["carrier_k1_saving_baseline_mln_rub"] == yak_cmp_off["deltas"]["carrier_k1_saving_baseline_mln_rub"]
    assert yak_cmp_on["deltas"]["carrier_k1_saving_optimistic_mln_rub"] == yak_cmp_off["deltas"]["carrier_k1_saving_optimistic_mln_rub"]
    assert evk_cmp["as_was_2026"]["emergency_aviation_flights"] == 57
