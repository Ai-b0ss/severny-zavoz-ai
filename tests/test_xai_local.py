"""Comprehensive unit tests for ml/xai_local.py (local 0-100 XAI & applicability boundary)."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest

from ml.features import FEATURE_NAMES, extract_feature_vector, load_station_series
from ml.forecast_model import build_region_forecast
from ml.xai_local import (
    DEFAULT_BUNDLE_PATH,
    FACTOR_ORDER,
    FACTOR_SPECS,
    decompose_node_risk,
    explain_node_risk,
    explain_region_forecast,
    extract_drivers_from_features,
    get_applicability_boundary,
    get_model_bundle_metadata,
    inspect_bundle_metadata,
)

ROOT = Path(__file__).resolve().parent.parent
XAI_MODULE_PATH = ROOT / "ml" / "xai_local.py"
REGIONS_PATH = ROOT / "data" / "regions_2026.json"
RAW_CACHE_DIR = ROOT / "data" / "raw_cache"


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    """Recursively verify zero NaN / Inf values and strict RFC-8259 JSON serializability."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float, np.integer, np.floating)):
        fval = float(obj)
        assert math.isfinite(fval), f"Non-finite numeric value at {path}: {obj!r}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"Non-string dict key at {path}: {k!r}"
            _assert_all_finite_json(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_all_finite_json(item, f"{path}[{idx}]")
        return
    raise AssertionError(f"Unexpected non-JSON type at {path}: {type(obj).__name__}")


def _assert_sum_and_bounds(res: dict[str, Any]) -> None:
    """Verify exact float/int sum consistency and [0, 100] bounds on any XAI result."""
    _assert_all_finite_json(res)
    encoded = json.dumps(res, ensure_ascii=False, allow_nan=False)
    assert encoded

    total = res["risk_score_0_100"]
    total_int = res["risk_score_int"]
    factors = res["factors"]

    assert 0.0 <= total <= 100.0
    assert isinstance(total_int, int) and 0 <= total_int <= 100
    assert [f["id"] for f in factors] == list(FACTOR_ORDER)

    pts_sum = sum(float(f["points"]) for f in factors)
    int_sum = sum(int(f["display_points_int"]) for f in factors)

    assert abs(pts_sum - total) <= 1e-6, f"Float sum mismatch: {pts_sum} vs {total}"
    assert int_sum == total_int, f"Int display sum mismatch: {int_sum} vs {total_int}"
    assert res["sum_check"]["consistent"] is True
    assert res["sum_check"]["abs_diff"] <= 1e-6
    assert res["sum_check"]["int_abs_diff"] == 0

    for f in factors:
        assert 0.0 <= f["points"] <= f["max_points"]
        assert 0.0 <= f["normalized_intensity"] <= 1.0
        assert 0 <= f["display_points_int"] <= int(round(f["max_points"]))
        assert res["factors_by_id"][f["id"]] == f["points"]
        if f["points"] == 0.0:
            assert f["display_points_int"] == 0
        assert f["label_ru"].strip()
        assert f["label_en"].strip()

    assert res["fgis_write_back"] is False
    assert res["pdn_152fz_processed"] is False


# ---------------------------------------------------------------------------
# 1. Monotonicity across individual factors, combined ramps, features, forecast
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("swept_factor", FACTOR_ORDER)
@pytest.mark.parametrize(
    "baseline",
    [
        {"glofas_discharge_drop": 0.0, "era5_precip_deficit": 0.0, "temperature_anomaly": 0.0, "seasonal_shallowing": 0.0},
        {"glofas_discharge_drop": 0.45, "era5_precip_deficit": 0.35, "temperature_anomaly": 2.5, "seasonal_shallowing": 0.40},
    ],
)
def test_individual_factor_monotonicity_fine_grid(swept_factor: str, baseline: dict[str, float]):
    """Increasing any single adverse driver monotonically increases its contribution and total score."""
    grid = [-5.0, -1.0, -0.1, 0.0] + [round(0.05 * i, 4) for i in range(1, 61)] + [5.0, 10.0, 25.0, 100.0]
    prev_factor_pts = -1.0
    prev_total = -1.0
    prev_total_int = -1
    other_baseline_pts: dict[str, float] | None = None

    active_strict_increases = 0
    for val in grid:
        kwargs = dict(baseline)
        kwargs[swept_factor] = val
        res = decompose_node_risk(**kwargs)
        _assert_sum_and_bounds(res)

        cur_pts = res["factors_by_id"][swept_factor]
        cur_total = res["risk_score_0_100"]
        cur_int = res["risk_score_int"]

        assert cur_pts >= prev_factor_pts - 1e-12, (
            f"{swept_factor} decreased at {val}: {prev_factor_pts} -> {cur_pts}"
        )
        assert cur_total >= prev_total - 1e-12, (
            f"Total score decreased for {swept_factor}={val}: {prev_total} -> {cur_total}"
        )
        assert cur_int >= prev_total_int, (
            f"Total int score decreased for {swept_factor}={val}: {prev_total_int} -> {cur_int}"
        )
        if val > 0.0 and cur_pts > prev_factor_pts:
            active_strict_increases += 1

        # Other factors must stay strictly invariant (zero cross-contamination).
        others = {fid: res["factors_by_id"][fid] for fid in FACTOR_ORDER if fid != swept_factor}
        if other_baseline_pts is None:
            other_baseline_pts = others
        else:
            assert others == other_baseline_pts, f"Other factors changed when sweeping {swept_factor}"

        prev_factor_pts = cur_pts
        prev_total = cur_total
        prev_total_int = cur_int

    assert active_strict_increases >= 40, f"Expected smooth positive sensitivity for {swept_factor}"


def test_combined_stress_ramp_monotonicity():
    """Simultaneous ramp across all 4 drivers increases every factor and total risk monotonically."""
    prev_total = -1.0
    prev_by_id = {fid: -1.0 for fid in FACTOR_ORDER}

    for step in range(51):
        alpha = step / 25.0  # 0.0 .. 2.0
        res = decompose_node_risk(
            glofas_discharge_drop=alpha,
            era5_precip_deficit=alpha * 0.9,
            temperature_anomaly=alpha * 4.5,
            seasonal_shallowing=alpha * 0.85,
        )
        _assert_sum_and_bounds(res)

        assert res["risk_score_0_100"] >= prev_total
        if step > 0:
            assert res["risk_score_0_100"] > prev_total
        for fid in FACTOR_ORDER:
            assert res["factors_by_id"][fid] >= prev_by_id[fid]
            if step > 0:
                assert res["factors_by_id"][fid] > prev_by_id[fid]
            prev_by_id[fid] = res["factors_by_id"][fid]
        prev_total = res["risk_score_0_100"]

    assert prev_total > 90.0


def test_raw_feature_row_and_forecast_row_monotonicity():
    """Monotonicity holds through raw ml/features.py mappings and ml/forecast_model.py rows."""
    base_features = {
        "log_q_rel_0": 0.2,
        "z_q_doy": 0.3,
        "log_q_margin_to_crit": 0.8,
        "log_q_delta_14d": 0.1,
        "days_below_p30_14d": 0.0,
        "precip_sum_7d": 12.0,
        "precip_sum_14d": 25.0,
        "precip_sum_30d": 50.0,
        "temp_mean_7d": 10.0,
        "temp_mean_14d": 10.0,
        "temp_delta_7d": 0.0,
        "pdd_cum_k": 0.7,
        "doy_disruption_prior": 0.1,
        "doy_fut14_med_rel": 0.1,
        "fdd_cum_h": 0.0,
    }

    # Lower discharge -> higher glofas_discharge_drop & higher total score
    prev = -1.0
    for lq in [0.5, 0.0, -0.4, -0.9, -1.6, -2.5]:
        f = dict(base_features, log_q_rel_0=lq)
        res = explain_node_risk(feature_row=f)
        _assert_sum_and_bounds(res)
        assert res["factors_by_id"]["glofas_discharge_drop"] >= prev
        prev = res["factors_by_id"]["glofas_discharge_drop"]
    assert prev > 0.0

    # Lower 14d precipitation -> higher era5_precip_deficit
    prev = -1.0
    for p14 in [30.0, 22.0, 15.0, 8.0, 2.0, 0.0]:
        f = dict(base_features, precip_sum_14d=p14)
        res = explain_node_risk(feature_row=f)
        _assert_sum_and_bounds(res)
        assert res["factors_by_id"]["era5_precip_deficit"] >= prev
        prev = res["factors_by_id"]["era5_precip_deficit"]
    assert prev > 0.0

    # Higher temperature -> higher temperature_anomaly
    prev = -1.0
    for t7 in [5.0, 10.5, 13.0, 16.5, 21.0, 26.0]:
        f = dict(base_features, temp_mean_7d=t7)
        res = explain_node_risk(feature_row=f)
        _assert_sum_and_bounds(res)
        assert res["factors_by_id"]["temperature_anomaly"] >= prev
        prev = res["factors_by_id"]["temperature_anomaly"]
    assert prev > 0.0

    # Higher seasonal disruption prior -> higher seasonal_shallowing
    prev = -1.0
    for prior in [0.0, 0.2, 0.45, 0.7, 0.95, 1.0]:
        f = dict(base_features, doy_disruption_prior=prior)
        res = explain_node_risk(feature_row=f)
        _assert_sum_and_bounds(res)
        assert res["factors_by_id"]["seasonal_shallowing"] >= prev
        prev = res["factors_by_id"]["seasonal_shallowing"]
    assert prev > 0.0

    # Forecast row: increasing water_drop_cm monotonically increases total risk
    fc_row = {
        "node_id": "synthetic_gauge_01",
        "normal_depth_cm": 260,
        "forecast_min_depth_cm": 220,
        "navigable_window_days": 70,
        "as_of_date": "2026-08-25",
        "sensor_health": {"cusum_drop_stat": 0.42},
    }
    prev_fc = -1.0
    for wd in range(0, 101, 10):
        res = explain_node_risk(forecast_row=fc_row, water_drop_cm=wd)
        _assert_sum_and_bounds(res)
        assert res["risk_score_0_100"] >= prev_fc
        prev_fc = res["risk_score_0_100"]
    assert prev_fc > 25.0


# ---------------------------------------------------------------------------
# 2. Sum consistency across 300+ deterministic randomized & boundary scenarios
# ---------------------------------------------------------------------------


def test_sum_consistency_randomized_and_boundary_grid():
    """Exact float & int sum consistency across zero, boundary, and 300 seeded random inputs."""
    assert sum(spec.max_points for spec in FACTOR_SPECS) == 100.0

    boundary_cases = [
        (0.0, 0.0, 0.0, 0.0),
        (1e-9, 0.0, 0.0, 0.0),
        (0.0, 1e-9, 0.0, 0.0),
        (0.0, 0.0, 1e-9, 0.0),
        (0.0, 0.0, 0.0, 1e-9),
        (1e9, 0.0, 0.0, 0.0),
        (0.0, 1e9, 0.0, 0.0),
        (0.0, 0.0, 1e9, 0.0),
        (0.0, 0.0, 0.0, 1e9),
        (1e9, 1e9, 1e9, 1e9),
        (-1e9, -1e9, -1e9, -1e9),
    ]
    for g, p, t, s in boundary_cases:
        res = decompose_node_risk(
            glofas_discharge_drop=g,
            era5_precip_deficit=p,
            temperature_anomaly=t,
            seasonal_shallowing=s,
        )
        _assert_sum_and_bounds(res)

    zero_res = decompose_node_risk()
    assert zero_res["risk_score_0_100"] == 0.0
    assert zero_res["risk_score_int"] == 0
    assert zero_res["dominant_factor_id"] is None

    max_res = decompose_node_risk(
        glofas_discharge_drop=1e9,
        era5_precip_deficit=1e9,
        temperature_anomaly=1e9,
        seasonal_shallowing=1e9,
    )
    assert max_res["risk_score_0_100"] == 100.0
    assert max_res["risk_score_int"] == 100
    assert max_res["factors_by_id"] == {
        "glofas_discharge_drop": 40.0,
        "era5_precip_deficit": 25.0,
        "temperature_anomaly": 15.0,
        "seasonal_shallowing": 20.0,
    }

    rng = random.Random(20261205)
    for _ in range(300):
        res = decompose_node_risk(
            glofas_discharge_drop=rng.uniform(-0.5, 4.0),
            era5_precip_deficit=rng.uniform(-0.5, 4.0),
            temperature_anomaly=rng.uniform(-5.0, 18.0),
            seasonal_shallowing=rng.uniform(-0.5, 4.0),
        )
        _assert_sum_and_bounds(res)


# ---------------------------------------------------------------------------
# 3. Strict determinism & dict key insertion order independence
# ---------------------------------------------------------------------------


def test_strict_determinism_and_key_order_independence():
    """Identical inputs produce bit-identical outputs regardless of dict key insertion order."""
    drivers_a = {
        "glofas_discharge_drop": 0.72,
        "era5_precip_deficit": 0.58,
        "temperature_anomaly": 3.4,
        "seasonal_shallowing": 0.61,
    }
    drivers_b = {
        "seasonal_shallowing": 0.61,
        "temperature_anomaly": 3.4,
        "era5_precip_deficit": 0.58,
        "glofas_discharge_drop": 0.72,
    }

    res_1 = explain_node_risk(drivers=drivers_a, node_id="node_alpha", as_of_date="2026-09-01")
    res_2 = explain_node_risk(drivers=drivers_a, node_id="node_alpha", as_of_date="2026-09-01")
    res_3 = explain_node_risk(drivers=drivers_b, node_id="node_alpha", as_of_date="2026-09-01")

    j1 = json.dumps(res_1, ensure_ascii=False, allow_nan=False)
    j2 = json.dumps(res_2, ensure_ascii=False, allow_nan=False)
    j3 = json.dumps(res_3, ensure_ascii=False, allow_nan=False)
    assert res_1 == res_2 == res_3
    assert j1 == j2 == j3

    # Feature dict with 34 keys in forward, reversed, and shuffled order
    rng = random.Random(42)
    base_vals = {name: round(rng.uniform(-2.0, 20.0), 4) for name in FEATURE_NAMES}
    rev_vals = {k: base_vals[k] for k in reversed(list(base_vals.keys()))}
    shuf_keys = list(base_vals.keys())
    rng.shuffle(shuf_keys)
    shuf_vals = {k: base_vals[k] for k in shuf_keys}

    f_fwd = explain_node_risk(feature_row=base_vals)
    f_rev = explain_node_risk(feature_row=rev_vals)
    f_shuf = explain_node_risk(feature_row=shuf_vals)
    f_vec = explain_node_risk(feature_row=[base_vals[name] for name in FEATURE_NAMES])

    assert f_fwd == f_rev == f_shuf == f_vec
    assert (
        json.dumps(f_fwd, ensure_ascii=False, allow_nan=False)
        == json.dumps(f_rev, ensure_ascii=False, allow_nan=False)
        == json.dumps(f_shuf, ensure_ascii=False, allow_nan=False)
        == json.dumps(f_vec, ensure_ascii=False, allow_nan=False)
    )


# ---------------------------------------------------------------------------
# 4. Zero NaN / Inf across normal, zero, extreme (+-1e9), None, NaN, Inf inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_val",
    [
        None,
        float("nan"),
        np.nan,
        float("inf"),
        float("-inf"),
        np.inf,
        -np.inf,
        1e9,
        -1e9,
        1e308,
        -1e308,
        True,
        False,
        "invalid_number",
    ],
)
def test_zero_nan_inf_across_all_adversarial_inputs(bad_val: Any):
    """Sanitize None, NaN, +-Inf, extreme (+-1e9/1e308), bool, and invalid strings safely."""
    res_direct = decompose_node_risk(
        glofas_discharge_drop=bad_val,
        era5_precip_deficit=bad_val,
        temperature_anomaly=bad_val,
        seasonal_shallowing=bad_val,
    )
    _assert_sum_and_bounds(res_direct)

    # Feature dict with every feature set to bad_val
    feat_dict = {name: bad_val for name in FEATURE_NAMES}
    res_feat_dict = explain_node_risk(feature_row=feat_dict)
    _assert_sum_and_bounds(res_feat_dict)

    # Numpy / sequence feature vector with bad_val
    if isinstance(bad_val, (int, float, np.floating)) and not isinstance(bad_val, bool):
        vec = np.full(len(FEATURE_NAMES), bad_val, dtype=np.float64)
        res_feat_vec = explain_node_risk(feature_row=vec)
        _assert_sum_and_bounds(res_feat_vec)

    # Forecast row with corrupt fields
    fc_row = {
        "node_id": "corrupt_node",
        "normal_depth_cm": bad_val,
        "forecast_min_depth_cm": bad_val,
        "navigable_window_days": bad_val,
        "as_of_date": "not-a-valid-date",
        "sensor_health": {"cusum_drop_stat": bad_val},
    }
    res_fc = explain_node_risk(forecast_row=fc_row, water_drop_cm=bad_val)
    _assert_sum_and_bounds(res_fc)


def test_inf_monotonic_direction_and_hygiene_flags():
    """+Inf maps to max risk, -Inf and NaN/None map to zero risk, all flagged in input_hygiene."""
    pos_inf = decompose_node_risk(glofas_discharge_drop=float("inf"))
    neg_inf = decompose_node_risk(glofas_discharge_drop=float("-inf"))
    nan_res = decompose_node_risk(glofas_discharge_drop=float("nan"))
    none_res = decompose_node_risk(glofas_discharge_drop=None)

    assert pos_inf["factors_by_id"]["glofas_discharge_drop"] == 40.0
    assert neg_inf["factors_by_id"]["glofas_discharge_drop"] == 0.0
    assert nan_res["factors_by_id"]["glofas_discharge_drop"] == 0.0
    assert none_res["factors_by_id"]["glofas_discharge_drop"] == 0.0

    for r in (pos_inf, neg_inf, nan_res, none_res):
        assert r["input_hygiene"]["all_inputs_finite"] is False
        assert "glofas_discharge_drop" in r["input_hygiene"]["sanitized_fields"]

    clean = decompose_node_risk(glofas_discharge_drop=0.4, era5_precip_deficit=0.2)
    assert clean["input_hygiene"]["all_inputs_finite"] is True
    assert clean["input_hygiene"]["sanitized_fields"] == []


# ---------------------------------------------------------------------------
# 5. Latency budget: < 3 ms per node (median & p95 over >= 200 calls)
# ---------------------------------------------------------------------------


def test_latency_under_3ms_per_node_median_and_p95():
    """Per-node decomposition must finish well under 3 ms (median and p95 over 300 calls)."""
    sample_features = {
        "log_q_rel_0": -0.95,
        "z_q_doy": -1.45,
        "log_q_margin_to_crit": -0.35,
        "log_q_delta_14d": -0.82,
        "days_below_p30_14d": 0.64,
        "precip_sum_7d": 2.1,
        "precip_sum_14d": 6.4,
        "precip_sum_30d": 18.0,
        "temp_mean_7d": 16.2,
        "temp_mean_14d": 15.1,
        "temp_delta_7d": 2.8,
        "pdd_cum_k": 1.25,
        "doy_disruption_prior": 0.68,
        "doy_fut14_med_rel": -0.85,
        "fdd_cum_h": 0.01,
    }

    # Warm up bundle SHA-256 cache once
    warm = explain_node_risk(feature_row=sample_features, node_id="bench_node", as_of_date="2026-09-03")
    _assert_sum_and_bounds(warm)

    # Benchmark 300 direct calls
    direct_times_ms: list[float] = []
    for i in range(300):
        t0 = time.perf_counter()
        _ = decompose_node_risk(
            glofas_discharge_drop=0.65 + (i % 5) * 0.05,
            era5_precip_deficit=0.55,
            temperature_anomaly=3.2,
            seasonal_shallowing=0.60,
            node_id="bench_direct",
        )
        direct_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Benchmark 250 feature-row calls
    feat_times_ms: list[float] = []
    for _ in range(250):
        t0 = time.perf_counter()
        _ = explain_node_risk(feature_row=sample_features, node_id="bench_feat", as_of_date="2026-09-03")
        feat_times_ms.append((time.perf_counter() - t0) * 1000.0)

    direct_med = float(np.median(direct_times_ms))
    direct_p95 = float(np.percentile(direct_times_ms, 95))
    feat_med = float(np.median(feat_times_ms))
    feat_p95 = float(np.percentile(feat_times_ms, 95))

    assert direct_med < 3.0, f"Direct median latency {direct_med:.3f} ms >= 3.0 ms"
    assert direct_p95 < 3.0, f"Direct p95 latency {direct_p95:.3f} ms >= 3.0 ms"
    assert feat_med < 3.0, f"Feature-row median latency {feat_med:.3f} ms >= 3.0 ms"
    assert feat_p95 < 3.0, f"Feature-row p95 latency {feat_p95:.3f} ms >= 3.0 ms"


# ---------------------------------------------------------------------------
# 6. Model Bundle SHA-256 verification, cache invalidation & missing path
# ---------------------------------------------------------------------------


def test_real_model_bundle_sha256_and_missing_path_handling(tmp_path: Path):
    """Verify exact SHA-256 against ml/artifacts/hydro_forecast_bundle.joblib and graceful fallback."""
    assert DEFAULT_BUNDLE_PATH.exists(), f"Missing trained bundle at {DEFAULT_BUNDLE_PATH}"
    raw_bytes = DEFAULT_BUNDLE_PATH.read_bytes()
    expected_digest = hashlib.sha256(raw_bytes).hexdigest()

    meta = get_model_bundle_metadata()
    assert meta["artifact_filename"] == "hydro_forecast_bundle.joblib"
    assert meta["exists"] is True
    assert meta["bytes_size"] == len(raw_bytes)
    assert meta["sha256"] == expected_digest
    assert meta["sha256_short"] == expected_digest[:16]
    assert meta["verified"] is True
    assert meta["verification_status"] == "hashed_ok"

    # Expected SHA-256 match vs mismatch
    meta_match = get_model_bundle_metadata(expected_sha256=expected_digest.upper())
    assert meta_match["verified"] is True
    assert meta_match["verification_status"] == "matched_expected"

    meta_bad = get_model_bundle_metadata(expected_sha256="0" * 64)
    assert meta_bad["verified"] is False
    assert meta_bad["verification_status"] == "sha256_mismatch"

    # Copy safety: mutating returned dict must not corrupt subsequent calls
    meta["sha256"] = "MUTATED"
    assert get_model_bundle_metadata()["sha256"] == expected_digest

    # Graceful handling of missing custom bundle path
    missing_path = tmp_path / "nonexistent_bundle.joblib"
    miss_meta = get_model_bundle_metadata(missing_path)
    assert miss_meta["artifact_filename"] == "nonexistent_bundle.joblib"
    assert miss_meta["exists"] is False
    assert miss_meta["sha256"] is None
    assert miss_meta["bytes_size"] == 0
    assert miss_meta["verified"] is False
    assert miss_meta["verification_status"] == "missing_artifact"

    res_missing = decompose_node_risk(glofas_discharge_drop=0.5, bundle_path=missing_path)
    _assert_sum_and_bounds(res_missing)
    assert res_missing["model_bundle"]["verified"] is False
    assert res_missing["model_bundle"]["sha256"] is None

    # Empty artifact file -> verified=False
    empty_path = tmp_path / "empty_bundle.joblib"
    empty_path.write_bytes(b"")
    empty_meta = get_model_bundle_metadata(empty_path)
    assert empty_meta["exists"] is True
    assert empty_meta["bytes_size"] == 0
    assert empty_meta["verified"] is False
    assert empty_meta["verification_status"] == "empty_artifact"

    # Cache invalidation when file content & size change
    custom_path = tmp_path / "custom_bundle.bin"
    custom_path.write_bytes(b"version-1-artifact-bytes")
    m1 = get_model_bundle_metadata(custom_path)
    assert m1["sha256"] == hashlib.sha256(b"version-1-artifact-bytes").hexdigest()
    assert m1["verified"] is True

    custom_path.write_bytes(b"version-2-artifact-bytes-updated-payload")
    m2 = get_model_bundle_metadata(custom_path)
    assert m2["sha256"] == hashlib.sha256(b"version-2-artifact-bytes-updated-payload").hexdigest()
    assert m2["sha256"] != m1["sha256"]
    assert m2["bytes_size"] != m1["bytes_size"]


# ---------------------------------------------------------------------------
# 7. Applicability Boundary (4 items), zero hardcoded regions & zero heavy deps
# ---------------------------------------------------------------------------


def test_applicability_boundary_exactly_4_items_and_zero_hardcoded_regions():
    """Verify exactly 4 structured applicability boundary items and strict zero-hardcode hygiene."""
    items = get_applicability_boundary()
    assert len(items) == 4

    required_keys = {"id", "title_ru", "statement_ru", "statement_en", "mitigation_ru"}
    seen_ids: set[str] = set()
    for item in items:
        assert set(item.keys()) == required_keys
        for k in required_keys:
            assert isinstance(item[k], str) and item[k].strip()
        assert item["id"].isascii() and " " not in item["id"]
        seen_ids.add(item["id"])
    assert len(seen_ids) == 4

    # Copy safety
    items[0]["title_ru"] = "MUTATED"
    fresh = get_applicability_boundary()
    assert fresh[0]["title_ru"] != "MUTATED"

    # Domain coverage across the 4 items
    joined_en = " ".join(i["statement_en"].lower() for i in fresh)
    joined_ru = " ".join(i["statement_ru"].lower() for i in fresh)
    assert "roshydromet" in joined_en and "bathymetric" in joined_en
    assert "ice jams" in joined_en and "siltation" in joined_en and "storm surge" in joined_en
    assert "fgis" in joined_en and "shadow mode" in joined_en and "fgis_write_back=false" in joined_en
    assert "2015-2026" in joined_en and "reservoir" in joined_en and "dredging" in joined_en
    assert "росгидромет" in joined_ru and "фгис" in joined_ru

    res = decompose_node_risk(glofas_discharge_drop=0.6)
    ab = res["applicability_boundary"]
    assert len(ab["items"]) == 4
    assert ab["fgis_write_back"] is False
    assert ab["pdn_152fz_processed"] is False

    # Zero hardcoded region IDs or region/river names anywhere in ml/xai_local.py
    src = XAI_MODULE_PATH.read_text(encoding="utf-8")
    src_lower = src.lower()
    forbidden_region_terms = (
        "yakutia",
        "evenkia",
        "якут",
        "эвенк",
        "индигирк",
        "тунгуск",
        "нижнеянск",
        "белая гора",
        "kolyma",
        "колым",
    )
    for term in forbidden_region_terms:
        assert term not in src_lower, f"Hardcoded region/river term {term!r} found in ml/xai_local.py"


def test_zero_heavy_ml_top_level_imports_in_xai_local():
    """ml/xai_local.py must only import stdlib + numpy + ml.features at module top-level."""
    tree = ast.parse(XAI_MODULE_PATH.read_text(encoding="utf-8"), filename="ml/xai_local.py")
    forbidden_top_imports = {"sklearn", "scipy", "pandas", "torch", "tensorflow", "lightgbm", "xgboost", "joblib"}

    top_imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imported.add(node.module.split(".")[0])

    leaked = top_imported & forbidden_top_imports
    assert not leaked, f"Heavy ML dependency imported at top-level of ml/xai_local.py: {sorted(leaked)}"


# ---------------------------------------------------------------------------
# 8. Real integration with cached station features, forecast rows & joblib bundle
# ---------------------------------------------------------------------------


def test_real_station_features_bundle_and_region_forecast_integration():
    """End-to-end read-only integration with cached station series, bundle, and build_region_forecast."""
    bundle = joblib.load(DEFAULT_BUNDLE_PATH)
    csv_files = sorted(RAW_CACHE_DIR.glob("*_2015_2026.csv"))
    assert len(csv_files) >= 1

    series = load_station_series(csv_files[0])
    clim = bundle["station_climatologies"][series.station_id]
    idx = len(series.dates) - 30
    feat_vec = extract_feature_vector(series, idx, clim)
    feat_dict = dict(zip(FEATURE_NAMES, feat_vec))
    feat_dict_before = copy.deepcopy(feat_dict)

    # Direct feature extraction + bundle reference
    drivers, san = extract_drivers_from_features(feat_dict)
    assert san == []
    assert set(drivers.keys()) == set(FACTOR_ORDER)

    exp = explain_node_risk(
        feature_row=feat_dict,
        node_id=series.station_id,
        as_of_date=series.dates[idx].isoformat(),
        bundle=bundle,
    )
    _assert_sum_and_bounds(exp)
    assert feat_dict == feat_dict_before, "Input feature dict must never be mutated"
    assert exp["model_bundle"]["verified"] is True
    assert exp["model_bundle"]["bundle_summary"]["selected_cls_name"] == bundle["selected_cls_name"]
    assert "bundle_linear_reference" in exp
    assert 0.0 <= exp["bundle_linear_reference"]["probability"] <= 1.0

    # inspect_bundle_metadata with lazy joblib load
    inspected = inspect_bundle_metadata(load_bundle=True)
    assert inspected["verified"] is True
    assert inspected["bundle_summary"]["feature_count"] == len(FEATURE_NAMES)

    # Region forecast read-only integration across loaded regions
    regions = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))["regions"]
    fc_0 = build_region_forecast(regions[0], water_drop_cm=0)
    fc_0_snapshot = copy.deepcopy(fc_0)

    reg_xai_0 = explain_region_forecast(fc_0, water_drop_cm=0, bundle=bundle)
    reg_xai_30 = explain_region_forecast(fc_0, water_drop_cm=30, bundle=bundle)

    assert fc_0 == fc_0_snapshot, "Region forecast dict must never be mutated"
    assert len(reg_xai_0["nodes"]) == len(fc_0["nodes"])
    assert len(reg_xai_0["applicability_boundary"]["items"]) == 4
    assert reg_xai_0["model_bundle"]["verified"] is True

    for n0, n30 in zip(reg_xai_0["nodes"], reg_xai_30["nodes"]):
        _assert_sum_and_bounds(n0)
        _assert_sum_and_bounds(n30)
        assert n30["risk_score_0_100"] >= n0["risk_score_0_100"]
