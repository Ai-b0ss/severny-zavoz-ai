"""Comprehensive tests for ml/dzz_assimilation.py (Sentinel-1 SAR + Sentinel-2 MNDWI assimilation)."""

from __future__ import annotations

import copy
import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.main import ForecastResponse
from ml.dzz_assimilation import (
    ASSIMILATION_HORIZON_DAYS,
    PROVENANCE_SENTINEL1_SAR,
    PROVENANCE_SENTINEL2_STAC,
    SENTINEL_ASSIMILATED_FEATURES,
    VALID_SENTINEL_PROVENANCES,
    assimilate_dzz_observations,
    load_sentinel_observations,
    run_dzz_ablation_benchmark,
)
from ml.forecast_model import build_region_forecast

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REGIONS_PATH = DATA_DIR / "regions_2026.json"
EVENKIA_JSON_PATH = DATA_DIR / "sentinel_evenkia_2026.json"
YAKUTIA_JSON_PATH = DATA_DIR / "sentinel_yakutia_2026.json"
EVENKIA_GEO_PATH = DATA_DIR / "geo" / "evenkia_shoals_sar.geojson"
YAKUTIA_GEO_PATH = DATA_DIR / "geo" / "yakutia_shoals_sar.geojson"


def _load_region(region_id: str) -> dict[str, Any]:
    raw = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    for reg in raw["regions"]:
        if reg["region_id"] == region_id:
            return reg
    raise KeyError(region_id)


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


# ---------------------------------------------------------------------------
# 1. Real Artifact Parsing, Zero Fabrication & Strict Provenance
# ---------------------------------------------------------------------------


def test_sentinel_assimilated_features_non_empty_and_dual_sensor():
    assert isinstance(SENTINEL_ASSIMILATED_FEATURES, tuple)
    assert len(SENTINEL_ASSIMILATED_FEATURES) >= 10
    assert any(f.startswith("s2_mndwi_") for f in SENTINEL_ASSIMILATED_FEATURES)
    assert any(f.startswith("s1_sar_") for f in SENTINEL_ASSIMILATED_FEATURES)
    assert len(set(SENTINEL_ASSIMILATED_FEATURES)) == len(SENTINEL_ASSIMILATED_FEATURES)


def test_load_evenkia_real_sentinel_observations_zero_fabrication():
    raw_json = json.loads(EVENKIA_JSON_PATH.read_text(encoding="utf-8"))
    raw_geo = json.loads(EVENKIA_GEO_PATH.read_text(encoding="utf-8"))

    obs = load_sentinel_observations("evenkia_2026", as_of_date="2026-09-01")
    assert obs["available"] is True
    assert obs["region_id"] == "evenkia_2026"
    assert obs["temporal_causality_enforced"] is True
    assert obs["excluded_future_scenes_count"] == 0
    assert obs["provenance_tags"] == [PROVENANCE_SENTINEL1_SAR, PROVENANCE_SENTINEL2_STAC]
    assert obs["sentinel_features_in_ml"] == list(SENTINEL_ASSIMILATED_FEATURES)

    expected_scene_ids = {
        raw_json["high_water"]["stac_id"],
        raw_json["low_water"]["stac_id"],
        raw_json["sar_radar"]["reference_scene_id"],
        raw_json["sar_radar"]["scene_id"],
    }
    assert set(obs["scene_ids"]) == expected_scene_ids
    assert obs["n_scenes"] == len(expected_scene_ids)

    for sc in obs["scenes"]:
        assert sc["provenance"] in VALID_SENTINEL_PROVENANCES
        assert sc["scene_id"] in expected_scene_ids
        assert sc["acquisition_date"] <= "2026-09-01"

    # Cross-check exact numeric values directly against JSON & GeoJSON on disk
    feats = obs["assimilated_features"]
    assert feats["s2_mndwi_water_width_proxy_m"] == raw_json["low_water"]["water_width_proxy_m"]
    assert feats["s2_mndwi_water_area_km2"] == raw_json["low_water"]["water_area_km2"]
    assert feats["s2_mndwi_water_pixel_ratio"] == raw_json["low_water"]["water_pixel_ratio"]
    assert feats["s2_mndwi_exposed_shoals_km2"] == raw_json["delta"]["exposed_shoals_km2"]
    assert feats["s2_mndwi_width_change_pct"] == pytest.approx(raw_json["delta"]["width_change_pct"], abs=0.05)
    assert feats["s2_mndwi_water_area_change_pct"] == pytest.approx(raw_json["delta"]["water_area_change_pct"], abs=0.05)

    geo_props = [f["properties"] for f in raw_geo["features"]]
    assert feats["s1_sar_shoals_count"] == len(geo_props) == 13
    assert feats["s1_sar_total_shoal_area_km2"] == pytest.approx(
        sum(p["estimated_shoal_area_km2"] for p in geo_props), abs=1e-3
    )
    assert feats["s1_sar_mean_local_contrast_db"] == pytest.approx(
        float(np.mean([p["local_contrast_db"] for p in geo_props])), abs=1e-2
    )
    assert feats["s1_sar_max_contrast_db"] == pytest.approx(
        max(p["max_contrast_db"] for p in geo_props), abs=1e-2
    )
    assert feats["s1_sar_mean_temporal_vv_delta_db"] == pytest.approx(
        float(np.mean([p["temporal_vv_delta_db"] for p in geo_props])), abs=1e-2
    )
    assert feats["s1_sar_concurrent_s2_cloud_pct"] == raw_json["sar_radar"]["concurrent_s2_cloud_pct"]


def test_load_yakutia_real_sentinel_observations_zero_fabrication():
    raw_json = json.loads(YAKUTIA_JSON_PATH.read_text(encoding="utf-8"))
    raw_geo = json.loads(YAKUTIA_GEO_PATH.read_text(encoding="utf-8"))

    obs = load_sentinel_observations("yakutia_2026", as_of_date="2026-09-15")
    assert obs["available"] is True
    assert obs["provenance_tags"] == [PROVENANCE_SENTINEL1_SAR]
    assert obs["excluded_future_scenes_count"] == 0

    expected_ids = {
        raw_json["high_water"]["stac_id"],
        raw_json["low_water"]["stac_id"],
    }
    for corr in raw_json["sar_radar"]["corridors"]:
        expected_ids.add(corr["scene_id"])
        expected_ids.add(corr["reference_scene_id"])

    assert set(obs["scene_ids"]) == expected_ids
    assert obs["assimilated_features"]["s1_sar_shoals_count"] == len(raw_geo["features"]) == 25
    assert obs["assimilated_features"]["s1_sar_total_shoal_area_km2"] == pytest.approx(
        sum(f["properties"]["estimated_shoal_area_km2"] for f in raw_geo["features"]), abs=1e-3
    )


def test_load_unknown_region_returns_clean_unavailable():
    obs = load_sentinel_observations("nonexistent_arctic_basin_2026", as_of_date="2026-08-20")
    assert obs["available"] is False
    assert obs["n_scenes"] == 0
    assert obs["scenes"] == []
    assert obs["provenance_tags"] == []
    assert obs["sentinel_features_in_ml"] == list(SENTINEL_ASSIMILATED_FEATURES)


# ---------------------------------------------------------------------------
# 2. Temporal Causality & Zero Future Leakage
# ---------------------------------------------------------------------------


def test_temporal_causality_strictly_excludes_future_evenkia_scenes():
    # Evenkia real scene dates: 2026-06-11 (S2 hi), 2026-06-21 (S1 ref), 2026-07-28 (S2 lo), 2026-08-14 (S1 shoals)
    d_pre = load_sentinel_observations("evenkia_2026", as_of_date="2026-06-10")
    assert d_pre["available"] is False
    assert d_pre["n_scenes"] == 0
    assert d_pre["excluded_future_scenes_count"] == 4
    assert all(v is None for v in d_pre["assimilated_features"].values())

    d_hi = load_sentinel_observations("evenkia_2026", as_of_date=date(2026, 6, 11))
    assert d_hi["available"] is True
    assert d_hi["n_scenes"] == 1
    assert d_hi["excluded_future_scenes_count"] == 3
    assert d_hi["provenance_tags"] == [PROVENANCE_SENTINEL2_STAC]
    # Zero leakage: pairwise low-water delta must remain None before 2026-07-28!
    assert d_hi["assimilated_features"]["s2_mndwi_width_change_pct"] is None
    assert d_hi["assimilated_features"]["s2_mndwi_exposed_shoals_km2"] is None
    assert d_hi["assimilated_features"]["s1_sar_shoals_count"] is None

    d_day_before_lo = load_sentinel_observations("evenkia_2026", as_of_date="2026-07-27")
    assert d_day_before_lo["n_scenes"] == 2
    assert d_day_before_lo["excluded_future_scenes_count"] == 2
    assert d_day_before_lo["assimilated_features"]["s2_mndwi_width_change_pct"] is None
    assert d_day_before_lo["assimilated_features"]["s1_sar_shoals_count"] is None

    d_lo = load_sentinel_observations("evenkia_2026", as_of_date="2026-07-28")
    assert d_lo["n_scenes"] == 3
    assert d_lo["excluded_future_scenes_count"] == 1
    assert d_lo["assimilated_features"]["s2_mndwi_width_change_pct"] is not None
    assert d_lo["assimilated_features"]["s2_mndwi_exposed_shoals_km2"] == 6.1
    assert d_lo["assimilated_features"]["s1_sar_shoals_count"] is None

    d_sar = load_sentinel_observations("evenkia_2026", as_of_date="2026-08-14")
    assert d_sar["n_scenes"] == 4
    assert d_sar["excluded_future_scenes_count"] == 0
    assert d_sar["assimilated_features"]["s1_sar_shoals_count"] == 13
    assert all(s["acquisition_date"] <= "2026-08-14" for s in d_sar["scenes"])


def test_temporal_causality_strictly_excludes_future_yakutia_scenes():
    # Yakutia scene dates: 2026-08-04, 2026-08-12, 2026-09-05 (Indigirka 1 shoal), 2026-09-09 (Yana 24 shoals)
    y_pre = load_sentinel_observations("yakutia_2026", as_of_date="2026-08-03")
    assert y_pre["n_scenes"] == 0
    assert y_pre["excluded_future_scenes_count"] == 4

    y_mid = load_sentinel_observations("yakutia_2026", as_of_date="2026-09-06")
    assert y_mid["n_scenes"] == 3
    assert y_mid["excluded_future_scenes_count"] == 1
    assert y_mid["assimilated_features"]["s1_sar_shoals_count"] == 1  # Only Indigirka 2026-09-05, NOT Yana 2026-09-09!
    assert all(s["acquisition_date"] <= "2026-09-06" for s in y_mid["scenes"])

    y_all = load_sentinel_observations("yakutia_2026", as_of_date="2026-09-09")
    assert y_all["n_scenes"] == 4
    assert y_all["excluded_future_scenes_count"] == 0
    assert y_all["assimilated_features"]["s1_sar_shoals_count"] == 25


# ---------------------------------------------------------------------------
# 3. Strict Gating (Horizon != 14 or Live-Monitored -> Untouched)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horizon_days", [1, 3, 7, 10, 21, 30])
def test_gating_non_14d_horizon_never_modifies_forecast(horizon_days: int):
    evenkia = _load_region("evenkia_2026")
    fc = build_region_forecast(evenkia, water_drop_cm=0, as_of_date="2026-08-20")
    fc_snapshot = copy.deepcopy(fc)

    res = assimilate_dzz_observations(fc, "evenkia_2026", horizon_days=horizon_days, as_of_date="2026-08-20")
    assert fc == fc_snapshot, "Input forecast payload must never be mutated"
    assert res["dzz_assimilation"]["applied"] is False
    assert str(horizon_days) in res["dzz_assimilation"]["reason"]
    assert res["nodes"] == fc["nodes"]


def test_gating_live_monitored_yakutia_never_modified():
    yakutia = _load_region("yakutia_2026")
    fc = build_region_forecast(yakutia, water_drop_cm=0, as_of_date="2026-09-10")
    fc_snapshot = copy.deepcopy(fc)

    res = assimilate_dzz_observations(fc, "yakutia_2026", horizon_days=14, as_of_date="2026-09-10")
    assert fc == fc_snapshot
    assert res["dzz_assimilation"]["applied"] is False
    assert "live_monitored" in res["dzz_assimilation"]["reason"]
    assert res["nodes"] == fc["nodes"]

    # Flat payload with LIVE_ALLRIVERS status also stays untouched
    flat_live = {
        "hydropost_status": "LIVE_ALLRIVERS",
        "normal_depth_cm": 315.0,
        "expected_depth_cm": 230.0,
        "depth_p10_cm": 195.0,
        "depth_p05_cm": 175.0,
        "depth_p02_cm": 150.0,
    }
    flat_res = assimilate_dzz_observations(flat_live, "evenkia_2026", horizon_days=14, as_of_date="2026-08-20")
    assert flat_res["dzz_assimilation"]["applied"] is False
    for key in ("expected_depth_cm", "depth_p10_cm", "depth_p05_cm", "depth_p02_cm"):
        assert flat_res[key] == flat_live[key]


def test_gating_pre_sentinel_date_not_applied():
    evenkia = _load_region("evenkia_2026")
    fc = build_region_forecast(evenkia, water_drop_cm=0, as_of_date="2026-06-05")
    res = assimilate_dzz_observations(fc, "evenkia_2026", horizon_days=14, as_of_date="2026-06-05")
    assert res["dzz_assimilation"]["applied"] is False
    assert res["nodes"] == fc["nodes"]


def test_gating_mixed_region_assimilates_only_archived_nodes():
    evenkia = _load_region("evenkia_2026")
    fc = build_region_forecast(evenkia, water_drop_cm=0, as_of_date="2026-08-20")
    # Simulate a mixed basin where node 1 has a live hydropost and node 0 is archived
    fc["nodes"][1]["hydropost_status"] = "LIVE_ALLRIVERS"
    fc["nodes"][1]["sensor_health"]["status"] = "LIVE_HYDROPOST"
    live_before = copy.deepcopy(fc["nodes"][1])

    res = assimilate_dzz_observations(fc, "evenkia_2026", horizon_days=14, as_of_date="2026-08-20")
    assert res["dzz_assimilation"]["applied"] is True
    assert res["dzz_assimilation"]["assimilated_node_ids"] == [fc["nodes"][0]["node_id"]]
    assert res["nodes"][1] == live_before
    assert res["nodes"][0]["dzz_assimilation"]["applied"] is True


# ---------------------------------------------------------------------------
# 4. Physical Invariants, Kalman Physics, Determinism & Pydantic Compatibility
# ---------------------------------------------------------------------------


def test_assimilate_evenkia_region_forecast_preserves_invariants_and_pydantic_schema():
    evenkia = _load_region("evenkia_2026")
    fc = build_region_forecast(evenkia, water_drop_cm=0, as_of_date="2026-08-20")
    fc_orig = copy.deepcopy(fc)

    res1 = assimilate_dzz_observations(fc, "evenkia_2026", horizon_days=ASSIMILATION_HORIZON_DAYS, as_of_date="2026-08-20")
    res2 = assimilate_dzz_observations(fc, "evenkia_2026", horizon_days=ASSIMILATION_HORIZON_DAYS, as_of_date="2026-08-20")

    assert fc == fc_orig, "Caller input must not be mutated"
    assert res1 == res2, "Assimilation must be 100% deterministic"
    _assert_all_finite(res1)

    # Must stay 100% compatible with backend/main.py ForecastResponse schema
    validated = ForecastResponse.model_validate(res1)
    assert validated.region_id == "evenkia_2026"

    meta = res1["dzz_assimilation"]
    assert meta["applied"] is True
    assert 0.0 < meta["kalman_gain"] < 1.0
    assert meta["provenance_tags"] == [PROVENANCE_SENTINEL1_SAR, PROVENANCE_SENTINEL2_STAC]
    assert len(meta["scene_ids"]) == 4
    assert meta["sentinel_features_in_ml"] == list(SENTINEL_ASSIMILATED_FEATURES)

    for node in res1["nodes"]:
        n_meta = node["dzz_assimilation"]
        assert n_meta["applied"] is True
        assert 0.0 < n_meta["kalman_gain"] < 1.0
        assert set(n_meta["provenance_tags"]).issubset(set(VALID_SENTINEL_PROVENANCES))
        h = node["forecast_min_depth_cm"]
        p10 = node["forecast_depth_p10_cm"]
        p05 = node["forecast_depth_p05_cm"]
        p02 = node["forecast_depth_p02_cm"]
        p90 = node["forecast_depth_p90_cm"]
        assert 0 <= p02 <= p05 <= p10 <= h
        if p90 is not None:
            assert h <= p90
        assert node["depth_p05_cm"] == p05
        assert node["depth_p02_cm"] == p02
        for day_pt in node.get("days") or []:
            assert (
                0.0
                <= day_pt["depth_p01_cm"]
                <= day_pt["depth_p02_cm"]
                <= day_pt["depth_p05_cm"]
                <= day_pt["depth_p10_cm"]
                <= day_pt["depth_p50_cm"]
            )
        # Synchronized 14d timeline point
        last_pt = node["timeline"][-1]
        assert last_pt["depth_cm"] == h
        assert last_pt["depth_p02_cm"] <= last_pt["depth_p05_cm"] <= last_pt["depth_p10_cm"] <= last_pt["depth_cm"]


@pytest.mark.parametrize(
    ("expected_depth_cm", "p10", "p05", "p02", "p90"),
    [
        (0.0, 0.0, 0.0, 0.0, 20.0),
        (5.0, 2.0, 1.0, 0.0, 35.0),
        (140.0, 110.0, 90.0, 70.0, 185.0),
        (240.0, 195.0, 170.0, 140.0, 310.0),
        (420.0, 340.0, 290.0, 230.0, 520.0),
    ],
)
def test_flat_payload_physical_invariants_across_depth_regime(
    expected_depth_cm: float, p10: float, p05: float, p02: float, p90: float
):
    payload = {
        "node_id": "evenkia_tura",
        "hydropost_status": "ARCHIVED_USE_SENTINEL_AND_OPENMETEO",
        "normal_depth_cm": 240.0,
        "expected_depth_cm": expected_depth_cm,
        "depth_p10_cm": p10,
        "depth_p05_cm": p05,
        "depth_p02_cm": p02,
        "depth_p90_cm": p90,
    }
    res = assimilate_dzz_observations(payload, "evenkia_2026", horizon_days=14, as_of_date="2026-08-20")
    _assert_all_finite(res)
    assert res["dzz_assimilation"]["applied"] is True
    assert 0.0 <= res["depth_p02_cm"] <= res["depth_p05_cm"] <= res["depth_p10_cm"] <= res["expected_depth_cm"]
    assert res["expected_depth_cm"] <= res["depth_p90_cm"]


def test_kalman_gain_decays_monotonically_with_scene_age():
    payload = {
        "node_id": "evenkia_tura",
        "hydropost_status": "ARCHIVED_USE_SENTINEL_AND_OPENMETEO",
        "normal_depth_cm": 240.0,
        "expected_depth_cm": 210.0,
        "depth_p10_cm": 170.0,
        "depth_p05_cm": 150.0,
        "depth_p02_cm": 125.0,
        "depth_p90_cm": 255.0,
    }
    fresh = assimilate_dzz_observations(payload, "evenkia_2026", horizon_days=14, as_of_date="2026-08-14")
    mid = assimilate_dzz_observations(payload, "evenkia_2026", horizon_days=14, as_of_date="2026-08-28")
    stale = assimilate_dzz_observations(payload, "evenkia_2026", horizon_days=14, as_of_date="2026-09-25")

    assert fresh["dzz_assimilation"]["obs_variance_cm2"] < mid["dzz_assimilation"]["obs_variance_cm2"]
    assert mid["dzz_assimilation"]["obs_variance_cm2"] < stale["dzz_assimilation"]["obs_variance_cm2"]
    assert fresh["dzz_assimilation"]["kalman_gain"] > mid["dzz_assimilation"]["kalman_gain"]
    assert mid["dzz_assimilation"]["kalman_gain"] > stale["dzz_assimilation"]["kalman_gain"]


# ---------------------------------------------------------------------------
# 5. Reproducible Honest Ablation Benchmark
# ---------------------------------------------------------------------------


def test_run_dzz_ablation_benchmark_schema_honesty_and_determinism():
    res1 = run_dzz_ablation_benchmark()
    res2 = run_dzz_ablation_benchmark()

    _assert_all_finite(res1)
    assert res1["region_id"] == "evenkia_2026"
    assert res1["station_id"] == "evenkia_tura"
    assert res1["horizon_days"] == 14
    assert res1["temporal_causality_enforced"] is True
    assert res1["n_eval_points"] == 122
    assert 0 < res1["n_assimilated_points"] < res1["n_eval_points"]
    assert res1["n_scenes_used"] == len(res1["scene_ids_used"]) == len(res1["scenes_used"]) == 4
    assert res1["provenance_tags"] == [PROVENANCE_SENTINEL1_SAR, PROVENANCE_SENTINEL2_STAC]
    assert res1["sentinel_features_in_ml"] == list(SENTINEL_ASSIMILATED_FEATURES)
    assert len(res1["sentinel_features_in_ml"]) > 0

    required_metric_keys = {
        "mae_depth_cm",
        "rmse_depth_cm",
        "nse_depth",
        "p05_coverage",
        "p02_coverage",
        "mean_p05_width_cm",
        "depth_bias_cm",
    }
    assert required_metric_keys.issubset(set(res1["without_dzz"].keys()))
    assert required_metric_keys.issubset(set(res1["with_dzz"].keys()))
    assert required_metric_keys.issubset(set(res1["delta"].keys()))

    # Verify delta arithmetic matches with_dzz - without_dzz exactly
    for key in required_metric_keys:
        expected_delta = res1["with_dzz"][key] - res1["without_dzz"][key]
        assert res1["delta"][key] == pytest.approx(expected_delta, abs=1e-3), f"Mismatch in delta[{key}]"

    # Zero-leakage pre-Sentinel subwindow must have exact 0.0 delta
    pre = res1["subwindows"]["pre_sentinel_causal_zero_leakage"]
    assert pre["n_eval_points"] == 10
    assert pre["delta"]["mae_depth_cm"] == 0.0
    assert pre["delta"]["rmse_depth_cm"] == 0.0
    assert pre["delta"]["depth_bias_cm"] == 0.0

    # Gating checks must confirm live Yakutia 14d and archived Evenkia 7d are untouched
    gate = res1["gating_verification"]
    assert gate["yakutia_live_monitored_14d_applied"] is False
    assert gate["evenkia_archived_7d_applied"] is False
    assert gate["pre_sentinel_zero_leakage_delta_cm"] == 0.0

    # Determinism (ignore wall-clock latency_ms)
    r1_cmp = {k: v for k, v in res1.items() if k != "latency_ms"}
    r2_cmp = {k: v for k, v in res2.items() if k != "latency_ms"}
    assert r1_cmp == r2_cmp
