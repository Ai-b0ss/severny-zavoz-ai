"""Comprehensive tests for Probabilistic Ice Closure Model, GPR Benchmark, and Forecast Integration."""

from __future__ import annotations

import copy
import json
import math
import sys
import types
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.main import ForecastResponse
from ml.features import StationSeries, load_station_series
from ml.forecast_model import build_region_forecast
from ml.gpr_benchmark import run_gpr_benchmark
from ml.ice_model import (
    DEFAULT_HORIZONS,
    ICE_MODEL_METHOD,
    predict_probabilistic_ice_closure,
    run_ice_model_benchmark,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_CACHE_DIR = ROOT / "data" / "raw_cache"
REGIONS_PATH = ROOT / "data" / "regions_2026.json"


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    if obj is None or isinstance(obj, (bool, str)):
        return
    if isinstance(obj, (int, float, np.integer, np.floating)):
        assert math.isfinite(float(obj)), f"Non-finite value at {path}: {obj!r}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"Non-string key at {path}: {k!r}"
            _assert_all_finite_json(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_all_finite_json(v, f"{path}[{i}]")
        return
    raise AssertionError(f"Unsupported JSON type at {path}: {type(obj).__name__}")


def _load_regions_by_id() -> dict[str, dict[str, Any]]:
    raw = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    return {r["region_id"]: r for r in raw["regions"]}


def _clone_series_with_temp(series: StationSeries, new_temp: np.ndarray) -> StationSeries:
    """Clone a StationSeries with modified temperature and causally recomputed PDD/FDD."""
    n = len(series.dates)
    pdd = np.zeros(n, dtype=np.float64)
    fdd = np.zeros(n, dtype=np.float64)
    cp = 0.0
    cf = 0.0
    for i in range(n):
        if i == 0 or series.years[i] != series.years[i - 1]:
            cp = 0.0
            cf = 0.0
        if series.months[i] >= 4:
            cp += max(0.0, float(new_temp[i]))
        if series.months[i] >= 9:
            cf += max(0.0, float(-new_temp[i]))
        pdd[i] = cp
        fdd[i] = cf
    return replace(series, temp=new_temp, pdd=pdd, fdd=fdd)


# ---------------------------------------------------------------------------
# 1. Probabilistic Ice Closure Model (ml/ice_model.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "csv_name",
    [
        "yana_nizhneyansk_2015_2026.csv",
        "indigirka_belaya_gora_2015_2026.csv",
        "evenkia_tura_2015_2026.csv",
    ],
)
def test_ice_model_zero_leakage_future_temperature_perturbation(csv_name: str):
    """Perturbing ERA5 temperatures strictly AFTER as_of_date must produce bit-for-bit identical predictions."""
    series = load_station_series(RAW_CACHE_DIR / csv_name)
    as_of = date(2026, 9, 20)

    pred_base = predict_probabilistic_ice_closure(series, as_of, horizons=DEFAULT_HORIZONS)

    # Extreme future cold shock (+50 C drop) and extreme warming (+40 C jump) strictly after as_of
    future_mask = np.asarray([d > as_of for d in series.dates], dtype=bool)
    assert np.any(future_mask), "Expected future dates after 2026-09-20 in cached CSV"

    temp_cold_future = series.temp.copy()
    temp_cold_future[future_mask] -= 45.0
    series_cold_future = _clone_series_with_temp(series, temp_cold_future)

    temp_warm_future = series.temp.copy()
    temp_warm_future[future_mask] += 40.0
    series_warm_future = _clone_series_with_temp(series, temp_warm_future)

    pred_cold_fut = predict_probabilistic_ice_closure(series_cold_future, as_of, horizons=DEFAULT_HORIZONS)
    pred_warm_fut = predict_probabilistic_ice_closure(series_warm_future, as_of, horizons=DEFAULT_HORIZONS)

    assert pred_cold_fut == pred_base, "Future cold perturbation leaked into causal ice prediction!"
    assert pred_warm_fut == pred_base, "Future warm perturbation leaked into causal ice prediction!"


def test_ice_model_probability_bounds_and_horizon_monotonicity():
    """Probabilities stay strictly within [0, 1] and are non-decreasing in horizon t1 < t2."""
    horizons = (3, 7, 10, 14, 21, 30, 45)
    for csv_path in sorted(RAW_CACHE_DIR.glob("*_2015_2026.csv")):
        series = load_station_series(csv_path)
        for check_dt in (date(2026, 8, 25), date(2026, 9, 10), date(2026, 9, 25), date(2026, 10, 10)):
            res = predict_probabilistic_ice_closure(series, check_dt, horizons=horizons)
            _assert_all_finite_json(res)
            assert res["provenance"] == "MODEL"
            assert res["model_method"] == ICE_MODEL_METHOD

            probs = [item["prob_ice_closure"] for item in res["ice_closure_curve"]]
            assert len(probs) == len(horizons)
            for p in probs:
                assert 0.0 <= p <= 1.0
            for p1, p2 in zip(probs, probs[1:]):
                assert p1 <= p2 + 1e-12, f"Non-monotone ice curve for {series.station_id} @ {check_dt}: {probs}"


def test_ice_model_colder_fdd_increases_closure_probability():
    """Higher cumulative FDD and colder temperatures on/before as_of_date must increase P(ice_closure <= t)."""
    series = load_station_series(RAW_CACHE_DIR / "evenkia_tura_2015_2026.csv")
    as_of = date(2026, 9, 25)

    # Case A: warmer pre-cutoff autumn vs colder pre-cutoff autumn (still pre-freeze, T7 > -2 C)
    window_mask = np.asarray([(date(2026, 9, 1) <= d <= as_of) for d in series.dates], dtype=bool)
    temp_warm = series.temp.copy()
    temp_warm[window_mask] += 4.0
    temp_cold = series.temp.copy()
    temp_cold[window_mask] -= 4.0

    s_warm = _clone_series_with_temp(series, temp_warm)
    s_cold = _clone_series_with_temp(series, temp_cold)

    p_warm = predict_probabilistic_ice_closure(s_warm, as_of, horizons=DEFAULT_HORIZONS)
    p_cold = predict_probabilistic_ice_closure(s_cold, as_of, horizons=DEFAULT_HORIZONS)

    assert p_cold["thermal_drivers"]["fdd_cum_h"] >= p_warm["thermal_drivers"]["fdd_cum_h"]
    assert p_cold["thermal_drivers"]["temp_mean_14d_c"] < p_warm["thermal_drivers"]["temp_mean_14d_c"]
    for h in DEFAULT_HORIZONS:
        k = f"{h}d"
        assert p_cold["ice_closure_prob"][k] >= p_warm["ice_closure_prob"][k]
    assert any(
        p_cold["ice_closure_prob"][f"{h}d"] > p_warm["ice_closure_prob"][f"{h}d"]
        for h in DEFAULT_HORIZONS
    ), f"Colder autumn failed to strictly increase closure probability: warm={p_warm['ice_closure_prob']}, cold={p_cold['ice_closure_prob']}"

    # Case B: increasing FDD alone (holding temp fixed) must strictly increase P(closure <= t)
    fdd_boosted = series.fdd.copy()
    idx_as_of = max(i for i, d in enumerate(series.dates) if d <= as_of)
    fdd_boosted[idx_as_of] += 150.0  # +150 C*days cumulative FDD
    s_fdd_hi = replace(series, fdd=fdd_boosted)
    p_base = predict_probabilistic_ice_closure(series, as_of, horizons=DEFAULT_HORIZONS)
    p_fdd_hi = predict_probabilistic_ice_closure(s_fdd_hi, as_of, horizons=DEFAULT_HORIZONS)
    assert p_fdd_hi["ice_closure_prob"]["14d"] > p_base["ice_closure_prob"]["14d"]


def test_ice_model_already_frozen_returns_unity():
    """Once ERA5 autumn freeze-up has already occurred <= as_of_date, P(closure <= t) must be 1.0."""
    series = load_station_series(RAW_CACHE_DIR / "indigirka_belaya_gora_2015_2026.csv")
    # Indigirka freeze-up in 2026 occurs on 2026-10-05 in ERA5 cache
    res = predict_probabilistic_ice_closure(series, date(2026, 10, 12), horizons=DEFAULT_HORIZONS)
    assert res["already_frozen"] is True
    assert res["observed_freeze_up_date"] is not None
    assert all(res["ice_closure_prob"][f"{h}d"] == 1.0 for h in DEFAULT_HORIZONS)


def test_ice_model_benchmark_calibration_brier_and_skill():
    """run_ice_model_benchmark() returns finite calibrated Brier, ECE, ROC-AUC & positive skill vs baselines."""
    bm = run_ice_model_benchmark()
    _assert_all_finite_json(bm)
    assert json.dumps(bm, allow_nan=False)
    assert bm["provenance"] == "MODEL"
    assert bm["latency_ms"] > 0.0

    for split_key in ("walk_forward_cv_2021_2025", "val_2025_train_le_2024", "holdout_2026_train_le_2025"):
        sp = bm[split_key]
        assert sp["n_samples"] > 100
        assert 0.0 <= sp["brier_score"] <= 0.25
        assert 0.0 <= sp["ece"] <= 0.25
        assert sp["roc_auc"] is not None and sp["roc_auc"] > 0.90
        assert len(sp["calibration_bins"]) == 10
        # Beats or matches strong probabilistic DOY climatology and strictly beats legacy static calendar
        assert sp["brier_score"] <= sp["climatology_brier_score"] + 1e-6
        assert sp["bss_vs_climatology"] >= 0.0
        assert sp["bss_vs_static_calendar"] > 0.0

    # Per-region & per-horizon keys present on holdout 2026
    h26 = bm["holdout_2026_train_le_2025"]
    assert "yakutia_2026" in h26["per_region"]
    assert "evenkia_2026" in h26["per_region"]
    for h in DEFAULT_HORIZONS:
        assert f"{h}d" in h26["per_horizon"]


# ---------------------------------------------------------------------------
# 2. Gaussian Process Regressor Benchmark (ml/gpr_benchmark.py)
# ---------------------------------------------------------------------------


def test_gpr_benchmark_rbf_white_kernel_sigma_and_region_metrics():
    """run_gpr_benchmark() fits ConstantKernel*RBF+WhiteKernel with positive sigma and finite metrics."""
    bm = run_gpr_benchmark()
    _assert_all_finite_json(bm)
    assert json.dumps(bm, allow_nan=False)

    assert bm["provenance"] == "MODEL"
    assert "RBF" in bm["fitted_kernel_str"]
    assert "WhiteKernel" in bm["fitted_kernel_str"]
    assert bm["n_train_used"] <= 1200
    assert bm["n_train_used"] > 0
    assert math.isfinite(bm["log_marginal_likelihood"])
    assert bm["fit_ms"] > 0.0
    assert bm["predict_ms"] > 0.0
    assert bm["latency_ms_per_sample"] > 0.0

    for split_block in (bm["primary_split_train_le_2024"], bm["expanding_split_train_le_2025"]):
        for reg_key in ("yakutia_2026", "evenkia_2026", "overall"):
            m = split_block["regions"][reg_key]
            assert m["n_samples"] >= 100
            assert m["min_sigma"] > 0.0, f"GPR produced non-positive sigma on {reg_key}: {m}"
            assert m["mean_sigma"] > 0.0
            assert m["max_sigma"] >= m["mean_sigma"] >= m["min_sigma"]
            assert m["mae_depth_cm"] > 0.0
            assert m["rmse_depth_cm"] >= m["mae_depth_cm"]
            assert -1.0 < m["nse_depth"] <= 1.0
            assert 0.5 <= m["p05_coverage"] <= 1.0
            assert 0.5 <= m["pi95_coverage"] <= 1.0
            assert m["mean_pi95_width_depth_cm"] > 0.0

    # Primary split must also include Val-2025 split-conformalized p05 coverage
    assert bm["conformal_p05_shift_log_q"] is not None
    assert bm["evenkia_2026"]["conformalized_p05_coverage"] >= 0.90
    assert bm["yakutia_2026"]["conformalized_p05_coverage"] >= 0.90

    # Direct production ensemble reference is present and finite
    prod = bm["production_ensemble_reference_2026"]
    assert "yakutia_2026" in prod["regions"]
    assert "evenkia_2026" in prod["regions"]
    assert "overall" in prod["regions"]


# ---------------------------------------------------------------------------
# 3. Backward-Compatible Integration in ml/forecast_model.py
# ---------------------------------------------------------------------------


def test_build_region_forecast_probabilistic_ice_and_backward_compat(monkeypatch: pytest.MonkeyPatch):
    """build_region_forecast() preserves all existing schemas while exposing probabilistic ice & opt-in DZZ."""
    regions = _load_regions_by_id()

    for rid in ("yakutia_2026", "evenkia_2026"):
        reg = regions[rid]
        fc = build_region_forecast(reg, water_drop_cm=0)
        _assert_all_finite_json(fc)

        # Must pass strict backend Pydantic schema validation
        parsed = ForecastResponse.model_validate(fc)
        assert parsed.region_id == rid

        # Legacy keys preserved
        assert fc["freeze_up_date"]
        assert fc["winter_road_open_date"]
        assert isinstance(fc["dead_gap_days"], int) and fc["dead_gap_days"] > 0
        assert fc["predicted_freeze_up_date"]
        assert fc["freeze_up_forecast"]["p10"] <= fc["freeze_up_forecast"]["p50"] <= fc["freeze_up_forecast"]["p90"]
        assert fc["ice_forecast_provenance"] == "MODEL"

        # New additive probabilistic ice closure keys populated and valid
        assert fc["ice_calendar_method"] == "PROBABILISTIC_ERA5_FDD_THERMAL_STEFAN"
        probs = fc["ice_closure_prob"]
        assert set(probs.keys()) == {"7d", "14d", "21d", "30d"}
        vals = [probs["7d"], probs["14d"], probs["21d"], probs["30d"]]
        assert all(0.0 <= v <= 1.0 for v in vals)
        assert vals == sorted(vals), f"Non-monotone forecast ice_closure_prob: {probs}"
        assert len(fc["ice_closure_curve"]) == 4
        assert fc["ice_closure_calibration"]["provenance"] == "MODEL"
        assert fc["ice_closure_thermal_drivers"] is not None
        assert fc["probabilistic_freeze_up_date"]

    # Opt-in apply_dzz_assimilation=False must NOT alter depths; True lazily delegates to ml.dzz_assimilation
    evk = regions["evenkia_2026"]
    fc_default = build_region_forecast(evk, water_drop_cm=0, apply_dzz_assimilation=False)

    called_args: list[dict[str, Any]] = []
    fake_mod = types.ModuleType("ml.dzz_assimilation")

    def _fake_assimilate(
        forecast_payload: dict[str, Any],
        region_id: str,
        horizon_days: int = 14,
        as_of_date: Any = None,
    ) -> dict[str, Any]:
        called_args.append(
            {
                "region_id": region_id,
                "horizon_days": horizon_days,
                "as_of_date": as_of_date,
            }
        )
        out = copy.deepcopy(forecast_payload)
        out["dzz_assimilation"] = {"applied": True, "stub": True}
        return out

    fake_mod.assimilate_dzz_observations = _fake_assimilate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ml.dzz_assimilation", fake_mod)

    fc_dzz = build_region_forecast(evk, water_drop_cm=0, apply_dzz_assimilation=True)
    assert len(called_args) == 1
    assert called_args[0]["region_id"] == "evenkia_2026"
    assert called_args[0]["horizon_days"] == 14
    assert fc_dzz["dzz_assimilation"]["applied"] is True
    assert "dzz_assimilation" not in fc_default

    # Unseen synthetic basin without local cached CSV / v3 route points still works cleanly with fallback ice curve
    unseen = copy.deepcopy(evk)
    unseen["region_id"] = "chukotka_synthetic_2026"
    for node in unseen["nodes"]:
        node["lat"] = 66.5
        node["lon"] = 175.0
        node.pop("route", None)
    fc_unseen = build_region_forecast(unseen, water_drop_cm=0)
    _assert_all_finite_json(fc_unseen)
    ForecastResponse.model_validate(fc_unseen)
    assert set(fc_unseen["ice_closure_prob"].keys()) == {"7d", "14d", "21d", "30d"}
