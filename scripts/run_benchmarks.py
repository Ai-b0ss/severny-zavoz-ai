"""Comprehensive reproducible ML, Ice, DZZ, Physics Stress, HiGHS MILP Solver, and Live API Benchmark Runner.

Runs six deterministic, real-measurement benchmark suites for ``severny-zavoz-ai``:
1. ML Benchmark (strict leak-free Walk-Forward Test 2026 + CV 2021-2025):
   - Compares production ensemble against Gaussian Process Regressor (GPR,
     ConstantKernel * RBF + WhiteKernel, mu +/- 1.96*sigma) and 6 honest
     baselines (Persistence, Seasonal Climatology, Ridge/LogReg, HistGBDT,
     GBR/GBC, RandomForest) separately on Yakutia and Evenkia with MAE, RMSE,
     NSE, ROC-AUC, Brier, p05 coverage, and fit/predict latency.
   - Evaluates leak-free hydrological modeling candidates (designed strictly on
     2015-2025 walk-forward CV) for Evenkia NSE and cross-basin CQR calibration.
2. Probabilistic Ice Closure Model Benchmark (``ml.ice_model``):
   - Strict chronological walk-forward CV 2021-2025 + Val 2025 + Holdout 2026
     evaluation of ``P(ice_closure <= t)`` with Brier score, BSS vs climatology
     & static calendar, ECE, 10-bin calibration curve, and ROC-AUC.
3. Sentinel DZZ Analytical Assimilation Ablation (``ml.dzz_assimilation``):
   - Strict causal ablation (WITH DZZ vs WITHOUT DZZ) at 14-day horizon on
     archived/unmonitored corridors (Evenkia), tagged with real provenance
     ``FACT_SENTINEL1_SAR`` / ``FACT_SENTINEL2_STAC`` and non-empty
     ``sentinel_features_in_ml``.
4. Estuarine Wind Setdown & Non-Hydrological Disruption Stress Sweep:
   - Yana/Indigirka offshore wind setdown + ``fuel_shortage_pct`` +
     ``vessel_breakdown_count`` stress sweep via ``backend.stress_test``,
     verifying 0 groundings, 411-FZ mass conservation, and HiGHS MILP latency.
5. Solver Benchmark (HiGHS MILP):
   - 100 real HiGHS MILP runs per region (200 total) measuring latency
     (min/p50/p95/p99/max ms), optimality, determinism, and 411-FZ invariants.
   - 2D Stress Grid: depth shift -50..+30 cm (step 10 cm) x tariff shift
     -30%..+40% (step 10%), verifying feasibility, cost monotonicity, zero NaNs,
     zero groundings, and extreme-stress refusal/warning handling.
   - Unseen 3rd region ``kolyma_2026`` generalization + multi-node scalability
     benchmark (2, 10, 25, 50 nodes).
6. Live API Load Benchmark:
   - Spawns a temporary local ``uvicorn backend.main:app`` on an OS-assigned
     free port (never 8000; clean shutdown in ``finally``).
   - Executes concurrent HTTP requests across all 18 key endpoints, measuring
     p50/p95/p99 latency (ms), throughput (req/s), and asserting 0 HTTP 5xx / 0 errors.

Usage:
    python scripts/run_benchmarks.py
    python scripts/run_benchmarks.py --json-out path/to/results.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.stress_test import StressTestRequest, compute_wind_setdown_cm, run_stress_test
from ml.dzz_assimilation import (
    PROVENANCE_SENTINEL1_SAR,
    PROVENANCE_SENTINEL2_STAC,
    run_dzz_ablation_benchmark,
)
from ml.features import (
    FEATURE_NAMES,
    HORIZON_DAYS,
    LOW_WATER_QUANTILE,
    RATING_CURVE_EXPONENT,
    StationSeries,
    compute_future_min_discharge,
    extract_feature_vector,
    fit_station_climatology,
    resolve_station_for_node,
)
from ml.forecast_model import build_region_forecast
from ml.gpr_benchmark import run_gpr_benchmark
from ml.ice_model import run_ice_model_benchmark
from ml.train_forecast import (
    OPEN_WATER_MONTHS,
    TEST_YEAR,
    TRAIN_MAX_YEAR,
    TRAIN_MIN_YEAR,
    VAL_YEAR,
    WALK_FORWARD_VAL_YEARS,
    _baseline_predictions,
    _build_split_matrices,
    _calibrate_split_conformal_lower,
    _discover_stations_and_regions,
    _eval_classification,
    _eval_regression,
    _make_cls_candidates,
    _make_reg_candidates,
    _predict_cls_bundle,
    _predict_reg_bundle,
)
from solver.models import WATER_VESSEL_MEASURES, RerouteRequest, to_dict
from solver.optimizer import (
    _compute_plan_core,
    compare_2026_retrospective,
    compute_counterfactuals,
    solve_reroute,
)

REGIONS_PATH = ROOT / "data" / "regions_2026.json"
METRICS_ARTIFACT_PATH = ROOT / "ml" / "artifacts" / "metrics_walkforward.json"

DEPTH_SHIFT_VALUES: list[int] = [-50, -40, -30, -20, -10, 0, 10, 20, 30]
TARIFF_SHIFT_VALUES: list[int] = [-30, -20, -10, 0, 10, 20, 30, 40]

EXT_FEATURE_NAMES: list[str] = [
    "log_q_delta_1d",
    "log_q_delta_2d",
    "recession_slope_1d",
    "recession_slope_3d",
    "falling_streak_norm",
    "drop_from_max_14d",
    "log_q_vol_7d",
    "days_since_breakup",
    "doy_drop14_med",
    "basin_log_q_std",
    "basin_drop14_med",
    "basin_daily_vol",
    "api_precip_21d",
    "precip_sum_3d",
]

# Feature index masks into EXT_FEATURE_NAMES (selected strictly on WF CV 2021-2025)
_EXT_IDX_ACD = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13]
_EXT_IDX_ACD_PHENO = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13]


def _pct_stats(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        return {"min_ms": 0.0, "p50_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    return {
        "min_ms": round(float(np.min(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _has_non_finite(obj: Any) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_non_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_non_finite(v) for v in obj)
    return False


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


# =============================================================================
# SUITE 1: ML BENCHMARK (STRICT LEAK-FREE WALK-FORWARD TEST 2026 + CV 2021-2025)
# =============================================================================


def _fit_extended_station_clim(series: StationSeries, max_train_year: int) -> dict[str, Any]:
    """Fit base + causal basin flashiness/drawdown stats STRICTLY on <= max_train_year."""
    clim = fit_station_climatology(
        series,
        max_train_year=max_train_year,
        min_train_year=TRAIN_MIN_YEAR,
        horizon_days=HORIZON_DAYS,
        low_water_quantile=LOW_WATER_QUANTILE,
    )
    fut_min_q = compute_future_min_discharge(series.q, horizon_days=HORIZON_DAYS)
    fut_min_lq = np.log1p(np.maximum(np.nan_to_num(fut_min_q, nan=0.0), 0.0))

    end_years = np.full(len(series.dates), 9999, dtype=np.int32)
    if len(series.dates) > HORIZON_DAYS:
        end_years[:-HORIZON_DAYS] = series.years[HORIZON_DAYS:]

    tr_summer = (
        (series.years >= TRAIN_MIN_YEAR)
        & (series.years <= max_train_year)
        & (series.months >= 6)
        & (series.months <= 9)
    )
    tr_valid = tr_summer & (end_years <= max_train_year) & ~np.isnan(fut_min_q)

    clim["basin_log_q_std"] = float(np.std(series.log_q[tr_summer]))
    drops = fut_min_lq[tr_valid] - series.log_q[tr_valid]
    clim["basin_drop14_med"] = float(np.median(drops)) if drops.size else -0.3
    diffs = np.diff(series.log_q)
    clim["basin_daily_vol"] = float(np.std(diffs[tr_summer[1:]]))

    doy_drop14_med: dict[int, float] = {}
    for d in range(1, 367):
        m = (
            (series.years >= TRAIN_MIN_YEAR)
            & (series.years <= max_train_year)
            & (end_years <= max_train_year)
            & ~np.isnan(fut_min_q)
            & (np.abs(series.doys - d) <= 7)
        )
        if np.any(m):
            doy_drop14_med[d] = float(np.median(fut_min_lq[m] - series.log_q[m]))
        else:
            doy_drop14_med[d] = clim["basin_drop14_med"]
    clim["doy_drop14_med"] = doy_drop14_med
    return clim


def _extract_extended_vector(series: StationSeries, idx: int, clim: dict[str, Any]) -> list[float]:
    """34 base features + 14 strictly causal hydro-recession/basin/API/phenology features."""
    base = extract_feature_vector(series, idx, clim)
    d = int(series.doys[idx])
    lq = series.log_q
    precip = series.precip

    d1 = float(lq[idx] - lq[idx - 1])
    d2 = float(lq[idx] - lq[idx - 2])
    rec_1d = min(0.0, d1)
    rec_3d = min(0.0, float(lq[idx] - lq[idx - 3]) / 3.0)

    fall_streak = 0
    for k in range(idx, max(0, idx - 21), -1):
        if lq[k] <= lq[k - 1]:
            fall_streak += 1
        else:
            break

    drop_from_max14 = float(lq[idx] - np.max(lq[idx - 13 : idx + 1]))
    vol_7d = float(np.std(np.diff(lq[idx - 7 : idx + 1])))
    days_since_breakup = (d - float(clim["breakup_doy_median"])) / 100.0
    doy_drop14_med = float(clim["doy_drop14_med"].get(d, clim["basin_drop14_med"]))
    basin_std = float(clim["basin_log_q_std"])
    basin_drop_med = float(clim["basin_drop14_med"])
    basin_daily_vol = float(clim["basin_daily_vol"])

    p_win = precip[idx - 20 : idx + 1]
    weights = 0.88 ** np.arange(20, -1, -1, dtype=np.float64)
    api_21d = float(np.sum(p_win * weights))
    p3 = float(np.sum(precip[idx - 2 : idx + 1]))

    return base + [
        d1,
        d2,
        rec_1d,
        rec_3d,
        fall_streak / 14.0,
        drop_from_max14,
        vol_7d,
        days_since_breakup,
        doy_drop14_med,
        basin_std,
        basin_drop_med,
        basin_daily_vol,
        api_21d,
        p3,
    ]


def _build_extended_splits(
    stations: dict[str, StationSeries],
    station_normal_depth: dict[str, float],
    max_train_year: int,
    eval_years: list[int],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[dict[str, Any]],
    dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]],
]:
    X_tr: list[list[float]] = []
    yr_tr: list[float] = []
    yc_tr: list[int] = []
    m_tr: list[dict[str, Any]] = []
    ev_raw: dict[int, tuple[list[list[float]], list[float], list[int], list[dict[str, Any]]]] = {
        y: ([], [], [], []) for y in eval_years
    }

    for sid, series in sorted(stations.items()):
        clim = _fit_extended_station_clim(series, max_train_year=max_train_year)
        fut_min_q = compute_future_min_discharge(series.q, horizon_days=HORIZON_DAYS)
        lqp = float(clim["log_q_p50_train"])
        qp = float(clim["q_p50_train"])
        qcrit = float(clim["q_crit_train"])
        nd = float(station_normal_depth[sid])
        bstd = float(clim["basin_log_q_std"])

        for i in range(30, len(series.dates) - HORIZON_DAYS):
            if int(series.months[i]) not in OPEN_WATER_MONTHS or np.isnan(fut_min_q[i]):
                continue
            yr = int(series.years[i])
            is_tr = TRAIN_MIN_YEAR <= yr <= max_train_year and int(series.years[i + HORIZON_DAYS]) <= max_train_year
            is_ev = yr in ev_raw
            if not (is_tr or is_ev):
                continue
            feats = _extract_extended_vector(series, i, clim)
            yreg = math.log1p(float(fut_min_q[i])) - lqp
            ycls = 1 if float(fut_min_q[i]) < qcrit else 0
            meta = {
                "station_id": sid,
                "date": series.dates[i].isoformat(),
                "year": yr,
                "q_current": float(series.q[i]),
                "q_future_min_14d": float(fut_min_q[i]),
                "q_p50_train": qp,
                "q_crit_train": qcrit,
                "normal_depth_cm": nd,
                "basin_log_q_std": bstd,
            }
            if is_tr:
                X_tr.append(feats)
                yr_tr.append(yreg)
                yc_tr.append(ycls)
                m_tr.append(meta)
            else:
                bx, byr, byc, bm = ev_raw[yr]
                bx.append(feats)
                byr.append(yreg)
                byc.append(ycls)
                bm.append(meta)

    ev_out = {
        yr: (
            np.asarray(bx, dtype=np.float64),
            np.asarray(byr, dtype=np.float64),
            np.asarray(byc, dtype=np.int32),
            bm,
        )
        for yr, (bx, byr, byc, bm) in ev_raw.items()
    }
    return (
        np.asarray(X_tr, dtype=np.float64),
        np.asarray(yr_tr, dtype=np.float64),
        np.asarray(yc_tr, dtype=np.int32),
        m_tr,
        ev_out,
    )


def _calibrate_basin_scaled_conformal_lower(
    q_lo_val: np.ndarray,
    y_val: np.ndarray,
    scales_val: np.ndarray,
    alpha: float,
) -> float:
    """Basin-volatility normalized split-conformal lower quantile (strictly on Val 2025)."""
    sc = np.maximum(0.25, np.asarray(scales_val, dtype=np.float64))
    scores = (np.asarray(q_lo_val, dtype=np.float64) - np.asarray(y_val, dtype=np.float64)) / sc
    n = int(scores.size)
    if n == 0:
        return 0.0
    k = min(n, max(1, int(math.ceil((n + 1) * (1.0 - alpha)))))
    return float(np.sort(scores)[k - 1])


def _region_slice_metrics(
    pred_rel: np.ndarray,
    yreg: np.ndarray,
    prob: np.ndarray,
    ycls: np.ndarray,
    metas: list[dict[str, Any]],
    p05_rel: np.ndarray,
    region_groups: dict[str, list[str]],
    q10_rel: np.ndarray | None = None,
    q90_rel: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    groups = {**region_groups, "overall": sorted({m["station_id"] for m in metas})}
    for gname, sids in groups.items():
        sid_set = set(sids)
        idxs = [i for i, m in enumerate(metas) if m["station_id"] in sid_set]
        sub_m = [metas[i] for i in idxs]
        reg = _eval_regression(
            pred_rel[idxs],
            yreg[idxs],
            sub_m,
            q10_rel=q10_rel[idxs] if q10_rel is not None else None,
            q90_rel=q90_rel[idxs] if q90_rel is not None else None,
            p05_rel=p05_rel[idxs],
        )
        cls = _eval_classification(prob[idxs], ycls[idxs])
        out[gname] = {
            "n_samples": reg["n_samples"],
            "mae_depth_cm": reg["mae_depth_cm"],
            "rmse_depth_cm": reg["rmse_depth_cm"],
            "mae_log_q": reg["mae_log_q"],
            "rmse_log_q": reg["rmse_log_q"],
            "nse_depth": reg["nse_depth"],
            "roc_auc": cls["roc_auc"],
            "brier_score": cls["brier_score"],
            "ece_disruption": cls["ece_disruption"],
            "p05_coverage": reg["coverage_p05_lower"],
        }
    return out


def run_ml_benchmark() -> dict[str, Any]:
    """Run leak-free Walk-Forward Test 2026 baseline benchmark & Evenkia NSE investigation."""
    t0 = time.perf_counter()
    stations, cached_coords, station_normal_depth, regions = _discover_stations_and_regions()

    region_groups: dict[str, list[str]] = {}
    for reg in regions:
        rid = str(reg["region_id"])
        sids: list[str] = []
        for node in reg.get("nodes", []):
            sid, _, _ = resolve_station_for_node(node, cached_coords)
            if sid is not None and sid not in sids:
                sids.append(sid)
        if sids:
            region_groups[rid] = sids

    # ------------------------------------------------------------------
    # Part 1A: Exact Production Pipeline vs Honest Baselines (Test 2026)
    # Train: 2015-2024 | Val/Calibrate: 2025 | Test Holdout: 2026
    # ------------------------------------------------------------------
    _, X_tr, yr_tr, yc_tr, _, eval_splits = _build_split_matrices(
        stations,
        station_normal_depth,
        max_train_year=TRAIN_MAX_YEAR,
        eval_years=[VAL_YEAR, TEST_YEAR],
    )
    X_val, yr_val, yc_val, meta_val = eval_splits[VAL_YEAR]
    X_test, yr_test, yc_test, meta_test = eval_splits[TEST_YEAR]

    reg_models: dict[str, Any] = {}
    reg_fit_ms: dict[str, float] = {}
    for k, m in _make_reg_candidates().items():
        t_fit0 = time.perf_counter()
        reg_models[k] = m.fit(X_tr, yr_tr)
        reg_fit_ms[k] = round((time.perf_counter() - t_fit0) * 1000.0, 2)

    cls_models: dict[str, Any] = {}
    for k, m in _make_cls_candidates().items():
        cls_models[k] = m.fit(X_tr, yc_tr)

    # Extra strong non-boosting baseline: RandomForest (strictly fit on <= 2024)
    t_fit0 = time.perf_counter()
    rf_reg = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=1,
    ).fit(X_tr, yr_tr)
    reg_fit_ms["random_forest"] = round((time.perf_counter() - t_fit0) * 1000.0, 2)
    rf_cls = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=1,
    ).fit(X_tr, yc_tr)

    # Production Quantile GBDT + Split-Conformal p05 calibrated strictly on Val 2025
    t_q0 = time.perf_counter()
    q10_model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.10,
        max_depth=4,
        learning_rate=0.04,
        max_iter=150,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=42,
    ).fit(X_tr, yr_tr)
    q90_model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.90,
        max_depth=4,
        learning_rate=0.04,
        max_iter=150,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=42,
    ).fit(X_tr, yr_tr)
    cqr_fit_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)

    val_q10 = q10_model.predict(X_val)
    val_q90 = q90_model.predict(X_val)
    val_lo = np.minimum(val_q10, val_q90)
    cqr_shift_p05 = _calibrate_split_conformal_lower(val_lo, yr_val, alpha=0.05)

    t_qp0 = time.perf_counter()
    test_q10 = q10_model.predict(X_test)
    test_q90 = q90_model.predict(X_test)
    cqr_predict_ms = round((time.perf_counter() - t_qp0) * 1000.0, 3)
    test_lo = np.minimum(test_q10, test_q90)
    test_cqr_p05 = test_lo - cqr_shift_p05

    val_reg_base, val_cls_base = _baseline_predictions(X_val)
    val_reg_all = {**val_reg_base, **_predict_reg_bundle(reg_models, X_val), "random_forest": rf_reg.predict(X_val)}
    val_cls_all = {**val_cls_base, **_predict_cls_bundle(cls_models, X_val), "random_forest": rf_cls.predict_proba(X_val)[:, 1]}

    t_bp0 = time.perf_counter()
    test_reg_base, test_cls_base = _baseline_predictions(X_test)
    base_pred_ms = round((time.perf_counter() - t_bp0) * 1000.0, 3)

    reg_pred_ms: dict[str, float] = {
        "naive_persistence": base_pred_ms,
        "seasonal_climatology": base_pred_ms,
    }
    test_reg_bundle: dict[str, np.ndarray] = {}
    for k, m in reg_models.items():
        tp0 = time.perf_counter()
        test_reg_bundle[k] = m.predict(X_test)
        reg_pred_ms[k] = round((time.perf_counter() - tp0) * 1000.0, 3)
    test_reg_bundle["ensemble_ridge_hist_gbr"] = 0.5 * test_reg_bundle["ridge"] + 0.5 * test_reg_bundle["hist_gbr"]
    reg_pred_ms["ensemble_ridge_hist_gbr"] = round(reg_pred_ms["ridge"] + reg_pred_ms["hist_gbr"], 3)

    tp0 = time.perf_counter()
    rf_test_pred = rf_reg.predict(X_test)
    reg_pred_ms["random_forest"] = round((time.perf_counter() - tp0) * 1000.0, 3)

    test_reg_all = {**test_reg_base, **test_reg_bundle, "random_forest": rf_test_pred}
    test_cls_all = {**test_cls_base, **_predict_cls_bundle(cls_models, X_test), "random_forest": rf_cls.predict_proba(X_test)[:, 1]}

    model_specs: list[tuple[str, str, str, str, bool]] = [
        ("persistence", "Persistence (last known level)", "naive_persistence", "naive_persistence", False),
        ("seasonal_climatology", "Seasonal Climatology (train <=2024 DOY)", "seasonal_climatology", "seasonal_climatology", False),
        ("ridge_logreg", "Ridge + LogReg (34 causal features)", "ridge", "logistic_regression", False),
        ("hist_gbdt", "HistGBDT (Quantile CQR p05)", "hist_gbr", "hist_gbc", True),
        ("gbr_gbc", "GradientBoosting (GBR + GBC)", "gbr", "gbc", False),
        ("random_forest", "RandomForest (200 trees, depth 8)", "random_forest", "random_forest", False),
        ("production_ensemble", "Production Ensemble (Ridge+HGBR + CQR)", "ensemble_ridge_hist_gbr", "ensemble_logreg_hist_gbc", True),
    ]

    model_fit_ms_map: dict[str, float] = {
        "persistence": 0.0,
        "seasonal_climatology": 0.0,
        "ridge_logreg": reg_fit_ms["ridge"],
        "hist_gbdt": round(reg_fit_ms["hist_gbr"] + cqr_fit_ms, 2),
        "gbr_gbc": reg_fit_ms["gbr"],
        "random_forest": reg_fit_ms["random_forest"],
        "production_ensemble": round(reg_fit_ms["ridge"] + reg_fit_ms["hist_gbr"] + cqr_fit_ms, 2),
    }
    model_pred_ms_map: dict[str, float] = {
        "persistence": reg_pred_ms["naive_persistence"],
        "seasonal_climatology": reg_pred_ms["seasonal_climatology"],
        "ridge_logreg": reg_pred_ms["ridge"],
        "hist_gbdt": round(reg_pred_ms["hist_gbr"] + cqr_predict_ms, 3),
        "gbr_gbc": reg_pred_ms["gbr"],
        "random_forest": reg_pred_ms["random_forest"],
        "production_ensemble": round(reg_pred_ms["ensemble_ridge_hist_gbr"] + cqr_predict_ms, 3),
    }

    baselines_test_2026: dict[str, Any] = {}
    for key, label, r_key, c_key, use_cqr in model_specs:
        if use_cqr:
            p05_test = test_cqr_p05
            q10_use, q90_use = test_q10, test_q90
        else:
            # Honest residual split-conformal lower bound calibrated strictly on Val 2025
            shift_pt = _calibrate_split_conformal_lower(val_reg_all[r_key], yr_val, alpha=0.05)
            p05_test = test_reg_all[r_key] - shift_pt
            q10_use, q90_use = None, None
        baselines_test_2026[key] = {
            "label": label,
            "conformal_method": "split_cqr_q10" if use_cqr else "split_conformal_point_residual",
            "fit_ms": model_fit_ms_map[key],
            "predict_ms": model_pred_ms_map[key],
            "latency_ms_per_sample": round(model_pred_ms_map[key] / max(1, len(meta_test)), 4),
            "regions": _region_slice_metrics(
                pred_rel=test_reg_all[r_key],
                yreg=yr_test,
                prob=test_cls_all[c_key],
                ycls=yc_test,
                metas=meta_test,
                p05_rel=p05_test,
                region_groups=region_groups,
                q10_rel=q10_use,
                q90_rel=q90_use,
            ),
        }

    # Gaussian Process Regressor (ConstantKernel * RBF + WhiteKernel) side-by-side benchmark
    gpr_res = run_gpr_benchmark()
    gpr_regions_entry: dict[str, Any] = {}
    for gname in ("yakutia_2026", "evenkia_2026", "overall"):
        gr = gpr_res["regions"][gname]
        gpr_regions_entry[gname] = {
            "n_samples": gr["n_samples"],
            "mae_depth_cm": gr["mae_depth_cm"],
            "rmse_depth_cm": gr["rmse_depth_cm"],
            "mae_log_q": gr["mae_log_q"],
            "rmse_log_q": gr["rmse_log_q"],
            "nse_depth": gr["nse_depth"],
            "roc_auc": None,
            "brier_score": None,
            "ece_disruption": None,
            "p05_coverage": gr["p05_coverage"],
            "conformalized_p05_coverage": gr.get("conformalized_p05_coverage"),
            "pi95_coverage": gr["pi95_coverage"],
            "mean_sigma": gr["mean_sigma"],
            "mean_pi95_width_depth_cm": gr["mean_pi95_width_depth_cm"],
        }
    baselines_test_2026["gpr_rbf_white"] = {
        "label": "GPR (Constant*RBF + WhiteKernel, mu+-1.96s)",
        "conformal_method": "gaussian_mu_minus_1.645_sigma",
        "fit_ms": gpr_res["fit_ms"],
        "predict_ms": gpr_res["predict_ms"],
        "latency_ms_per_sample": gpr_res["latency_ms_per_sample"],
        "fitted_kernel_str": gpr_res["fitted_kernel_str"],
        "n_train_used": gpr_res["n_train_used"],
        "n_train_total": gpr_res["n_train_total"],
        "regions": gpr_regions_entry,
    }

    # Verify exact match with committed ml/artifacts/metrics_walkforward.json
    artifact_match: dict[str, Any] = {"checked": False}
    if METRICS_ARTIFACT_PATH.is_file():
        art = json.loads(METRICS_ARTIFACT_PATH.read_text(encoding="utf-8"))
        art_evk = art["test_2026"]["per_region"]["evenkia_2026"]["regression"]["nse_depth"]
        art_yak = art["test_2026"]["per_region"]["yakutia_2026"]["regression"]["nse_depth"]
        live_evk = baselines_test_2026["production_ensemble"]["regions"]["evenkia_2026"]["nse_depth"]
        live_yak = baselines_test_2026["production_ensemble"]["regions"]["yakutia_2026"]["nse_depth"]
        artifact_match = {
            "checked": True,
            "exact_match": abs(art_evk - live_evk) < 1e-4 and abs(art_yak - live_yak) < 1e-4,
            "artifact_yakutia_nse": art_yak,
            "reproduced_yakutia_nse": live_yak,
            "artifact_evenkia_nse": art_evk,
            "reproduced_evenkia_nse": live_evk,
        }

    # ------------------------------------------------------------------
    # Part 1B: Evenkia NSE Investigation (Strictly CV 2021-2025 -> Honest Test 2026)
    # ------------------------------------------------------------------
    idx_lq0 = FEATURE_NAMES.index("log_q_rel_0")
    base_cols = list(range(len(FEATURE_NAMES)))
    cols_acd = base_cols + [len(FEATURE_NAMES) + i for i in _EXT_IDX_ACD]
    cols_acd_pheno = base_cols + [len(FEATURE_NAMES) + i for i in _EXT_IDX_ACD_PHENO]

    def _fit_predict_candidate(
        X_train_full: np.ndarray,
        yreg_train: np.ndarray,
        ycls_train: np.ndarray,
        meta_train: list[dict[str, Any]],
        X_eval_full: np.ndarray,
        meta_eval: list[dict[str, Any]],
        *,
        cols: list[int],
        target_mode: str,
        ridge_alpha: float,
        hgbr_depth: int,
        hgbr_l2: float,
        q_cols: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Xt = X_train_full[:, cols]
        Xe = X_eval_full[:, cols]
        q_sel = cols if q_cols is None else q_cols
        Xqt = X_train_full[:, q_sel]
        Xqe = X_eval_full[:, q_sel]
        lq0_t = X_train_full[:, idx_lq0]
        lq0_e = X_eval_full[:, idx_lq0]

        if target_mode == "level":
            tgt = yreg_train
        elif target_mode == "delta_log_q":
            tgt = yreg_train - lq0_t
        elif target_mode == "depth_ratio_delta":
            r0_t = np.asarray([(m["q_current"] / m["q_p50_train"]) ** RATING_CURVE_EXPONENT for m in meta_train])
            rt_t = np.asarray([(m["q_future_min_14d"] / m["q_p50_train"]) ** RATING_CURVE_EXPONENT for m in meta_train])
            tgt = rt_t - r0_t
        else:
            raise ValueError(f"Unknown target_mode: {target_mode}")

        m_ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=ridge_alpha))]).fit(Xt, tgt)
        m_hgbr = HistGradientBoostingRegressor(
            max_depth=hgbr_depth,
            learning_rate=0.04,
            max_iter=150,
            min_samples_leaf=20,
            l2_regularization=hgbr_l2,
            random_state=42,
        ).fit(Xt, tgt)

        raw = 0.5 * m_ridge.predict(Xe) + 0.5 * m_hgbr.predict(Xe)
        if target_mode == "level":
            pred_rel = raw
        elif target_mode == "delta_log_q":
            pred_rel = lq0_e + raw
        else:
            r0_e = np.asarray([(m["q_current"] / m["q_p50_train"]) ** RATING_CURVE_EXPONENT for m in meta_eval])
            r_hat = np.maximum(0.05, r0_e + raw)
            pred_rel = np.empty(len(meta_eval), dtype=np.float64)
            for i, m in enumerate(meta_eval):
                qp = m["q_p50_train"]
                q_hat = qp * (float(r_hat[i]) ** (1.0 / RATING_CURVE_EXPONENT))
                pred_rel[i] = math.log1p(max(0.0, q_hat)) - math.log1p(qp)

        # Delta-space quantiles for CQR (or level-space for prod baseline)
        q_tgt = yreg_train if target_mode == "level" else (yreg_train - lq0_t)
        mq10 = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.10,
            max_depth=hgbr_depth,
            learning_rate=0.04,
            max_iter=150,
            min_samples_leaf=20,
            l2_regularization=hgbr_l2,
            random_state=42,
        ).fit(Xqt, q_tgt)
        mq90 = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.90,
            max_depth=hgbr_depth,
            learning_rate=0.04,
            max_iter=150,
            min_samples_leaf=20,
            l2_regularization=hgbr_l2,
            random_state=42,
        ).fit(Xqt, q_tgt)
        q10_e = mq10.predict(Xqe) if target_mode == "level" else (lq0_e + mq10.predict(Xqe))
        q90_e = mq90.predict(Xqe) if target_mode == "level" else (lq0_e + mq90.predict(Xqe))

        # Classification ensemble on same feature set
        c_lr = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(C=0.3, max_iter=1000))]).fit(Xt, ycls_train)
        c_hg = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.04,
            max_iter=120,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=42,
        ).fit(Xt, ycls_train)
        prob_e = 0.5 * c_lr.predict_proba(Xe)[:, 1] + 0.5 * c_hg.predict_proba(Xe)[:, 1]
        return pred_rel, prob_e, q10_e, q90_e

    candidate_specs: list[dict[str, Any]] = [
        {
            "id": "prod_level_34f",
            "label": "Production (34f, level target, additive CQR)",
            "cols": base_cols,
            "target_mode": "level",
            "ridge_alpha": 25.0,
            "hgbr_depth": 4,
            "hgbr_l2": 2.0,
            "cqr_mode": "additive",
        },
        {
            "id": "cand_a_delta_34f",
            "label": "Cand A: Delta-target y-lq0 (34f, same features)",
            "cols": base_cols,
            "target_mode": "delta_log_q",
            "ridge_alpha": 25.0,
            "hgbr_depth": 4,
            "hgbr_l2": 2.0,
            "cqr_mode": "additive",
        },
        {
            "id": "cand_b_delta_acd_46f",
            "label": "Cand B: Delta-target + 12 causal hydro/basin/API feats (46f)",
            "cols": cols_acd,
            "target_mode": "delta_log_q",
            "ridge_alpha": 50.0,
            "hgbr_depth": 3,
            "hgbr_l2": 5.0,
            "cqr_mode": "basin_std_scaled",
        },
        {
            "id": "cand_c_depth_ratio_delta_acd_46f",
            "label": "Cand C: Depth-Ratio Delta + 12 hydro/basin/API feats (46f, CV-best Val25)",
            "cols": cols_acd,
            "target_mode": "depth_ratio_delta",
            "ridge_alpha": 50.0,
            "hgbr_depth": 3,
            "hgbr_l2": 5.0,
            "cqr_mode": "basin_std_scaled",
        },
        {
            "id": "cand_c_plus_depth_ratio_pheno_cqr",
            "label": "Cand C+: Cand C point + Pheno q10/q90 + basin-std CQR (46f)",
            "cols": cols_acd,
            "q_cols": cols_acd_pheno,
            "target_mode": "depth_ratio_delta",
            "ridge_alpha": 50.0,
            "hgbr_depth": 3,
            "hgbr_l2": 5.0,
            "cqr_mode": "basin_std_scaled",
        },
        {
            "id": "cand_d_delta_acd_pheno_46f",
            "label": "Cand D: Delta-target + hydro/basin/API + breakup phenology (46f, CV-best 5f)",
            "cols": cols_acd_pheno,
            "target_mode": "delta_log_q",
            "ridge_alpha": 50.0,
            "hgbr_depth": 3,
            "hgbr_l2": 5.0,
            "cqr_mode": "basin_std_scaled",
        },
    ]

    # Pre-build extended splits for 5-fold WF CV (2021..2025) and primary (Train<=2024, Val 2025, Test 2026)
    wf_cache = {
        vy: _build_extended_splits(stations, station_normal_depth, max_train_year=vy - 1, eval_years=[vy])
        for vy in WALK_FORWARD_VAL_YEARS
    }
    X_tr_ext, yr_tr_ext, yc_tr_ext, m_tr_ext, ev_ext = _build_extended_splits(
        stations,
        station_normal_depth,
        max_train_year=TRAIN_MAX_YEAR,
        eval_years=[VAL_YEAR, TEST_YEAR],
    )
    X_val_ext, yr_val_ext, yc_val_ext, m_val_ext = ev_ext[VAL_YEAR]
    X_tst_ext, yr_tst_ext, yc_tst_ext, m_tst_ext = ev_ext[TEST_YEAR]
    X_vt_ext = np.vstack([X_val_ext, X_tst_ext])
    m_vt_ext = m_val_ext + m_tst_ext
    n_val = len(m_val_ext)

    evenkia_candidates: dict[str, Any] = {}
    for spec in candidate_specs:
        # 5-fold expanding-window WF CV (2021..2025, ZERO 2026)
        cv_yak_nse: list[float] = []
        cv_evk_nse: list[float] = []
        cv_all_nse: list[float] = []
        cv_evk_mae: list[float] = []
        cv_yak_mae: list[float] = []

        for vy in WALK_FORWARD_VAL_YEARS:
            Xtr_f, yrtr_f, yctr_f, mtr_f, ev_f = wf_cache[vy]
            Xva_f, yrva_f, ycva_f, mva_f = ev_f[vy]
            p_va, _, _, _ = _fit_predict_candidate(
                Xtr_f, yrtr_f, yctr_f, mtr_f, Xva_f, mva_f,
                cols=spec["cols"],
                q_cols=spec.get("q_cols"),
                target_mode=spec["target_mode"],
                ridge_alpha=spec["ridge_alpha"],
                hgbr_depth=spec["hgbr_depth"],
                hgbr_l2=spec["hgbr_l2"],
            )
            r_all = _eval_regression(p_va, yrva_f, mva_f)
            iy = [i for i, m in enumerate(mva_f) if m["station_id"] in set(region_groups["yakutia_2026"])]
            ie = [i for i, m in enumerate(mva_f) if m["station_id"] in set(region_groups["evenkia_2026"])]
            r_yak = _eval_regression(p_va[iy], yrva_f[iy], [mva_f[i] for i in iy])
            r_evk = _eval_regression(p_va[ie], yrva_f[ie], [mva_f[i] for i in ie])
            cv_all_nse.append(r_all["nse_depth"])
            cv_yak_nse.append(r_yak["nse_depth"])
            cv_evk_nse.append(r_evk["nse_depth"])
            cv_yak_mae.append(r_yak["mae_depth_cm"])
            cv_evk_mae.append(r_evk["mae_depth_cm"])

        # Primary Train 2015-2024 -> Val 2025 conformal calibration -> Untouched Test 2026
        pred_vt, prob_vt, q10_vt, q90_vt = _fit_predict_candidate(
            X_tr_ext, yr_tr_ext, yc_tr_ext, m_tr_ext, X_vt_ext, m_vt_ext,
            cols=spec["cols"],
            q_cols=spec.get("q_cols"),
            target_mode=spec["target_mode"],
            ridge_alpha=spec["ridge_alpha"],
            hgbr_depth=spec["hgbr_depth"],
            hgbr_l2=spec["hgbr_l2"],
        )
        p_val, p_tst = pred_vt[:n_val], pred_vt[n_val:]
        pr_val, pr_tst = prob_vt[:n_val], prob_vt[n_val:]
        q10_val, q10_tst = q10_vt[:n_val], q10_vt[n_val:]
        q90_val, q90_tst = q90_vt[:n_val], q90_vt[n_val:]
        lo_val, lo_tst = np.minimum(q10_val, q90_val), np.minimum(q10_tst, q90_tst)

        if spec["cqr_mode"] == "basin_std_scaled":
            sc_val = np.asarray([m["basin_log_q_std"] for m in m_val_ext], dtype=np.float64)
            sc_tst = np.asarray([m["basin_log_q_std"] for m in m_tst_ext], dtype=np.float64)
            q_scale = _calibrate_basin_scaled_conformal_lower(lo_val, yr_val_ext, sc_val, alpha=0.05)
            p05_val = lo_val - q_scale * np.maximum(0.25, sc_val)
            p05_tst = lo_tst - q_scale * np.maximum(0.25, sc_tst)
        else:
            sh = _calibrate_split_conformal_lower(lo_val, yr_val_ext, alpha=0.05)
            p05_val = lo_val - sh
            p05_tst = lo_tst - sh

        val_metrics = _region_slice_metrics(p_val, yr_val_ext, pr_val, yc_val_ext, m_val_ext, p05_val, region_groups, q10_val, q90_val)
        tst_metrics = _region_slice_metrics(p_tst, yr_tst_ext, pr_tst, yc_tst_ext, m_tst_ext, p05_tst, region_groups, q10_tst, q90_tst)

        evenkia_candidates[spec["id"]] = {
            "label": spec["label"],
            "n_features": len(spec["cols"]),
            "target_mode": spec["target_mode"],
            "cqr_mode": spec["cqr_mode"],
            "wf_cv_2021_2025": {
                "overall_nse_mean": round(float(np.mean(cv_all_nse)), 4),
                "yakutia_nse_mean": round(float(np.mean(cv_yak_nse)), 4),
                "yakutia_mae_cm_mean": round(float(np.mean(cv_yak_mae)), 2),
                "evenkia_nse_mean": round(float(np.mean(cv_evk_nse)), 4),
                "evenkia_mae_cm_mean": round(float(np.mean(cv_evk_mae)), 2),
                "evenkia_nse_by_year": {str(yr): round(v, 4) for yr, v in zip(WALK_FORWARD_VAL_YEARS, cv_evk_nse)},
            },
            "val_2025": val_metrics,
            "test_2026": tst_metrics,
        }

    # Basin hydrology diagnostics (strictly on train 2015-2024, explaining root cause)
    hydro_diagnostics: dict[str, Any] = {}
    for sid, s in sorted(stations.items()):
        m_tr = (s.years >= TRAIN_MIN_YEAR) & (s.years <= TRAIN_MAX_YEAR) & (s.months >= 6) & (s.months <= 9)
        q_tr = s.q[m_tr]
        monthly_med = {
            f"month_{mo:02d}_median_q": round(float(np.median(s.q[(s.years <= TRAIN_MAX_YEAR) & (s.months == mo)])), 1)
            for mo in (5, 6, 7, 8, 9)
        }
        hydro_diagnostics[sid] = {
            "train_q_p10": round(float(np.percentile(q_tr, 10)), 1),
            "train_q_p50": round(float(np.median(q_tr)), 1),
            "train_q_p90": round(float(np.percentile(q_tr, 90)), 1),
            "train_p90_to_p10_ratio": round(float(np.percentile(q_tr, 90) / max(1.0, np.percentile(q_tr, 10))), 2),
            "train_log_q_std": round(float(np.std(s.log_q[m_tr])), 4),
            "train_summer_mean_precip_mm": round(float(np.mean(s.precip[m_tr])), 2),
            **monthly_med,
        }

    return {
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "split_protocol": {
            "train_years": f"{TRAIN_MIN_YEAR}-{TRAIN_MAX_YEAR}",
            "val_year": VAL_YEAR,
            "test_year": TEST_YEAR,
            "walk_forward_cv_years": WALK_FORWARD_VAL_YEARS,
            "lightgbm_installed": False,
            "zero_leakage_note": "All climatologies, scalers, regressors, classifiers, and conformal shifts fit strictly on <= 2025 (train <= 2024, conformal cal on Val 2025); Test 2026 evaluated once.",
        },
        "artifact_reproduction": artifact_match,
        "basin_hydrology_train_diagnostics": hydro_diagnostics,
        "baselines_test_2026": baselines_test_2026,
        "gpr_benchmark": gpr_res,
        "evenkia_nse_candidates": evenkia_candidates,
    }


# =============================================================================
# SUITE 1B: PROBABILISTIC ICE CLOSURE MODEL BENCHMARK (ml.ice_model)
# =============================================================================


def run_ice_closure_benchmark() -> dict[str, Any]:
    """Run chronological walk-forward probabilistic ice closure P(ice_closure <= t) benchmark."""
    res = run_ice_model_benchmark()
    if _has_non_finite(res):
        raise AssertionError("Non-finite value detected in run_ice_model_benchmark() output")
    for split_key in ("walk_forward_cv_2021_2025", "val_2025_train_le_2024", "holdout_2026_train_le_2025"):
        blk = res[split_key]
        assert 0.0 <= float(blk["brier_score"]) <= 1.0
        assert 0.0 <= float(blk["ece"]) <= 1.0
        assert 0.0 <= float(blk["roc_auc"]) <= 1.0
    return res


# =============================================================================
# SUITE 1C: SENTINEL DZZ ANALYTICAL ASSIMILATION ABLATION (ml.dzz_assimilation)
# =============================================================================


def run_dzz_assimilation_benchmark() -> dict[str, Any]:
    """Run strictly causal Sentinel-1 SAR + Sentinel-2 MNDWI DZZ 14-day ablation study."""
    res = run_dzz_ablation_benchmark()
    if _has_non_finite(res):
        raise AssertionError("Non-finite value detected in run_dzz_ablation_benchmark() output")
    assert res["temporal_causality_enforced"] is True
    assert len(res["sentinel_features_in_ml"]) > 0, "sentinel_features_in_ml must be non-empty"
    prov_set = set(res["provenance_tags"])
    assert PROVENANCE_SENTINEL1_SAR in prov_set or PROVENANCE_SENTINEL2_STAC in prov_set
    assert res["gating_verification"]["yakutia_live_monitored_14d_applied"] is False
    assert res["gating_verification"]["evenkia_archived_7d_applied"] is False
    return res


# =============================================================================
# SUITE 1D: ESTUARINE WIND SETDOWN & NON-HYDROLOGICAL DISRUPTION STRESS SWEEP
# =============================================================================


def run_wind_nonhydro_stress_benchmark() -> dict[str, Any]:
    """Run estuarine wind-setdown physics sweep + non-hydrological disruption MILP stress sweep."""
    t_start = time.perf_counter()
    raw = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    regions_by_id = {str(r["region_id"]): r for r in raw["regions"]}

    # Part A: Shallow-water estuarine wind-setdown response curve
    wind_speeds_ms = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    bar_profiles = [
        ("yana_bar", "Яна", "yakutia_2026"),
        ("indigirka_bar", "Индигирка", "yakutia_2026"),
        ("evenkia_tura", "Нижняя Тунгуска", "evenkia_2026"),
    ]
    wind_physics_table: list[dict[str, Any]] = []
    for node_id, river, rid in bar_profiles:
        offshore_curve: dict[str, int] = {}
        prev = -1
        for u in wind_speeds_ms:
            ws = int(compute_wind_setdown_cm(river=river, node_id=node_id, wind_speed_ms=u, wind_direction_deg=180.0))
            assert 0 <= ws <= 120, f"Unexpected setdown {ws} cm for {node_id} at {u} m/s"
            assert ws >= prev, f"Non-monotone wind setdown for {node_id}: {ws} < {prev}"
            prev = ws
            offshore_curve[f"{int(u)}ms"] = ws
        onshore_20 = int(compute_wind_setdown_cm(river=river, node_id=node_id, wind_speed_ms=20.0, wind_direction_deg=0.0))
        assert onshore_20 == 0, f"Onshore wind must yield 0 cm setdown, got {onshore_20}"
        if rid == "evenkia_2026":
            assert all(v == 0 for v in offshore_curve.values()), "Inland Evenkia river must have 0 cm estuarine setdown"
        wind_physics_table.append(
            {
                "region_id": rid,
                "node_id": node_id,
                "river": river,
                "offshore_180deg_cm": offshore_curve,
                "onshore_0deg_20ms_cm": onshore_20,
            }
        )

    # Part B: Compact HiGHS MILP stress sweep across Yakutia & Evenkia
    scenario_defs: list[tuple[str, str, dict[str, Any]]] = [
        ("baseline_0", "Baseline (0 stress)", {"wind_speed_ms": 0.0, "wind_direction_deg": 180.0, "fuel_shortage_pct": 0.0, "vessel_breakdown_count": 0}),
        ("offshore_wind_10ms", "Offshore wind 10 m/s (180 deg)", {"wind_speed_ms": 10.0, "wind_direction_deg": 180.0, "fuel_shortage_pct": 0.0, "vessel_breakdown_count": 0}),
        ("offshore_wind_15ms", "Offshore wind 15 m/s (180 deg)", {"wind_speed_ms": 15.0, "wind_direction_deg": 180.0, "fuel_shortage_pct": 0.0, "vessel_breakdown_count": 0}),
        ("offshore_wind_20ms", "Offshore wind 20 m/s (180 deg)", {"wind_speed_ms": 20.0, "wind_direction_deg": 180.0, "fuel_shortage_pct": 0.0, "vessel_breakdown_count": 0}),
        ("onshore_wind_20ms", "Onshore wind 20 m/s (0 deg, 0 setdown)", {"wind_speed_ms": 20.0, "wind_direction_deg": 0.0, "fuel_shortage_pct": 0.0, "vessel_breakdown_count": 0}),
        ("fuel_shortage_30pct", "Fuel shortage 30%", {"wind_speed_ms": 0.0, "wind_direction_deg": 180.0, "fuel_shortage_pct": 30.0, "vessel_breakdown_count": 0}),
        ("fuel_shortage_60pct", "Fuel shortage 60%", {"wind_speed_ms": 0.0, "wind_direction_deg": 180.0, "fuel_shortage_pct": 60.0, "vessel_breakdown_count": 0}),
        ("vessel_breakdown_5", "Vessel breakdown (5 vessels)", {"wind_speed_ms": 0.0, "wind_direction_deg": 180.0, "fuel_shortage_pct": 0.0, "vessel_breakdown_count": 5}),
        ("vessel_breakdown_10", "Vessel breakdown (10 vessels)", {"wind_speed_ms": 0.0, "wind_direction_deg": 180.0, "fuel_shortage_pct": 0.0, "vessel_breakdown_count": 10}),
        ("combined_15ms_fuel30_bd5", "Combined: 15 m/s + 30% fuel + 5 vessels", {"wind_speed_ms": 15.0, "wind_direction_deg": 180.0, "fuel_shortage_pct": 30.0, "vessel_breakdown_count": 5}),
        ("combined_20ms_fuel60_bd10", "Combined extreme: 20 m/s + 60% fuel + 10 vessels", {"wind_speed_ms": 20.0, "wind_direction_deg": 180.0, "fuel_shortage_pct": 60.0, "vessel_breakdown_count": 10}),
    ]

    scenarios_by_region: dict[str, list[dict[str, Any]]] = {}
    all_solve_ms: list[float] = []
    max_mass_err_tons = 0.0
    total_cases = 0

    for rid in ("yakutia_2026", "evenkia_2026"):
        region = regions_by_id[rid]
        planned_tons = float(region["planned_tons"])
        rows: list[dict[str, Any]] = []
        for sid, label, kwargs in scenario_defs:
            req = StressTestRequest(region_id=rid, scenario="baseline", **kwargs)
            res = run_stress_test(region, req)
            total_cases += 1
            all_solve_ms.append(float(res.solve_time_ms))

            # Hard physical & 411-FZ invariants on EVERY stress case
            assert res.solver_status == "OPTIMAL", f"{rid}/{sid}: solver_status={res.solver_status}"
            assert res.groundings_count == 0, f"{rid}/{sid}: groundings={res.groundings_count}"
            assert res.stressed.cat1_completion_pct == 100.0, (
                f"{rid}/{sid}: cat1_completion_pct={res.stressed.cat1_completion_pct}"
            )
            for v in res.voyages:
                if v.measure_type in WATER_VESSEL_MEASURES:
                    assert v.physical_depth_cm >= v.required_draft_cm, (
                        f"{rid}/{sid}: draft breach on {v.node_id} ({v.physical_depth_cm} < {v.required_draft_cm})"
                    )
            accounted_tons = res.river_tons + res.winter_road_tons + res.aviation_tons + res.deficit_tons
            mass_err = abs(accounted_tons - planned_tons)
            max_mass_err_tons = max(max_mass_err_tons, mass_err)
            assert mass_err <= 0.5, f"{rid}/{sid}: mass balance error {mass_err:.3f} t > 0.5 t"

            rows.append(
                {
                    "scenario_id": sid,
                    "label": label,
                    "wind_speed_ms": kwargs["wind_speed_ms"],
                    "wind_direction_deg": kwargs["wind_direction_deg"],
                    "fuel_shortage_pct": kwargs["fuel_shortage_pct"],
                    "vessel_breakdown_count": kwargs["vessel_breakdown_count"],
                    "max_wind_setdown_cm": int(res.max_wind_setdown_cm),
                    "water_fleet_capacity_factor": float(res.water_fleet_capacity_factor),
                    "motorized_fuel_capacity_factor": float(res.motorized_fuel_capacity_factor),
                    "total_cost_mln_rub": round(float(res.total_cost_mln_rub), 1),
                    "delta_cost_mln_rub": round(float(res.delta_cost_mln_rub), 1),
                    "river_tons": round(float(res.river_tons), 1),
                    "lighterage_tons": round(float(res.lighterage_tons), 1),
                    "winter_road_tons": round(float(res.winter_road_tons), 1),
                    "aviation_tons": round(float(res.aviation_tons), 1),
                    "aviation_flights": int(res.aviation_flights),
                    "deficit_tons": round(float(res.deficit_tons), 1),
                    "cat1_completion_pct": round(float(res.stressed.cat1_completion_pct), 1),
                    "groundings": int(res.groundings_count),
                    "mass_balance_error_tons": round(mass_err, 3),
                    "solver_status": res.solver_status,
                    "status_badge": res.status_badge,
                    "solve_time_ms": float(res.solve_time_ms),
                    "total_time_ms": float(res.total_time_ms),
                }
            )
        scenarios_by_region[rid] = rows

    return {
        "runtime_sec": round(time.perf_counter() - t_start, 3),
        "total_scenarios_verified": total_cases,
        "all_optimal": True,
        "zero_groundings": True,
        "all_cat1_100pct": True,
        "max_mass_balance_error_tons": round(max_mass_err_tons, 3),
        "solve_latency": _pct_stats(all_solve_ms),
        "wind_setdown_physics": wind_physics_table,
        "by_region": scenarios_by_region,
        "provenance": "MODEL",
    }


# =============================================================================
# SUITE 2: SOLVER BENCHMARK (HiGHS MILP 100-RUN, STRESS GRID, KOLYMA SCALING)
# =============================================================================


def _build_kolyma_region(num_nodes: int = 2) -> dict[str, Any]:
    """Construct synthetic unseen 3rd Arctic river basin (kolyma_2026), optionally scaled to N nodes."""
    base_nodes = [
        {
            "id": "kolyma_zyryanka",
            "name": "п. Зырянка (верхняя Колыма)",
            "river": "Колыма",
            "lat": 65.74,
            "lon": 150.89,
            "hydropost_status": "LIVE_ALLRIVERS",
            "normal_depth_cm": 280,
            "fact_2026_min_depth_cm": 178,
            "limiting_shoal": "Перекат Зырянский",
            "population": 2600,
            "demand_cat1_tons": 24000,
            "demand_cat2_tons": 11000,
            "delivered_fact_tons": 25200,
            "delivered_fact_cat1_tons": 18400,
            "delivered_fact_cat2_tons": 6800,
            "dead_gap_days": 88,
            "logistics_cutoff_gap_days": 147,
            "river_transit_days": 10,
            "lighterage_transit_days": 14,
            "provenance": "ASSUMPTION",
        },
        {
            "id": "kolyma_srednekolymsk",
            "name": "г. Среднеколымск (средняя Колыма)",
            "river": "Колыма",
            "lat": 67.46,
            "lon": 153.71,
            "hydropost_status": "LIVE_ALLRIVERS",
            "normal_depth_cm": 265,
            "fact_2026_min_depth_cm": 168,
            "limiting_shoal": "Перекат Среднеколымский",
            "population": 3100,
            "demand_cat1_tons": 16000,
            "demand_cat2_tons": 9000,
            "delivered_fact_tons": 17800,
            "delivered_fact_cat1_tons": 12100,
            "delivered_fact_cat2_tons": 5700,
            "dead_gap_days": 88,
            "logistics_cutoff_gap_days": 147,
            "river_transit_days": 11,
            "lighterage_transit_days": 15,
            "provenance": "ASSUMPTION",
        },
    ]

    if num_nodes <= 2:
        nodes = base_nodes[:num_nodes]
        scale_factor = 1.0
    else:
        nodes = []
        scale_factor = num_nodes / 2.0
        for idx in range(num_nodes):
            tmpl = copy.deepcopy(base_nodes[idx % 2])
            tmpl["id"] = f"kolyma_node_{idx + 1:02d}"
            tmpl["name"] = f"Узел Колымы #{idx + 1:02d}"
            tmpl["lat"] = round(65.5 + 0.08 * idx, 3)
            tmpl["lon"] = round(150.5 + 0.09 * idx, 3)
            # Keep total regional demand comparable while stressing MILP constraint dimensions
            tmpl["demand_cat1_tons"] = round(float(tmpl["demand_cat1_tons"]) / scale_factor, 1)
            tmpl["demand_cat2_tons"] = round(float(tmpl["demand_cat2_tons"]) / scale_factor, 1)
            tmpl["delivered_fact_tons"] = round(float(tmpl["delivered_fact_tons"]) / scale_factor, 1)
            tmpl["delivered_fact_cat1_tons"] = round(float(tmpl["delivered_fact_cat1_tons"]) / scale_factor, 1)
            tmpl["delivered_fact_cat2_tons"] = round(float(tmpl["delivered_fact_cat2_tons"]) / scale_factor, 1)
            nodes.append(tmpl)

    planned = round(sum(float(n["demand_cat1_tons"]) + float(n["demand_cat2_tons"]) for n in nodes), 1)
    delivered = round(sum(float(n["delivered_fact_tons"]) for n in nodes), 1)
    return {
        "region_id": "kolyma_2026" if num_nodes == 2 else f"kolyma_2026_{num_nodes}n",
        "name": f"Магаданская обл. / Якутия — р. Колыма ({num_nodes} узл.)",
        "short_name": "Колыма (Зырянка / Среднеколымск)",
        "year": 2026,
        "rivers": ["Колыма"],
        "center": {"lat": 66.6, "lon": 152.3, "zoom": 5},
        "planned_tons": planned,
        "delivered_fact_tons": delivered,
        "fact_completion_pct": round(100.0 * delivered / max(1.0, planned), 1),
        "sentinel_available": False,
        "provenance": "ASSUMPTION",
        "carrier": {
            "name": "АО «Колымское речное пароходство» (синтетический профиль)",
            "daily_operating_cost_rub": 225000,
            "demurrage_rate_rub_per_day": 225000,
            "affected_vessels_count": 16,
            "base_load_factor_pct": 83.0,
            "lighterage_load_factor_pct": 62.0,
            "notes_ru": "Синтетический тестовый регион для проверки обобщения и масштабирования MILP.",
            "provenance": "ASSUMPTION",
        },
        "navigation_constraints": {
            "under_keel_clearance_cm": 15,
            "accelerate_cost_premium_pct": 14.0,
            "cat1_perishable_aviation_share": 0.025,
            "calm_navigation_recovery_share": 0.65,
            "unmet_cat2_penalty_rub_per_ton": 120000,
            "provenance": "ASSUMPTION",
        },
        "historical_2026": {
            "summary": "Синтетический тест 3-го арктического бассейна (р. Колыма).",
            "navigation_start_date": "2026-06-08",
            "disruption_type": "summer_low_water",
            "disruption_date": "2026-08-12",
            "disruption_label_ru": "Летняя межень на Колымских перекатах",
            "storm_date": None,
            "freeze_up_date": "2026-10-10",
            "winter_road_open_date": "2027-01-06",
            "dead_gap_days": 88,
            "climate_dead_gap_days": 88,
            "logistics_cutoff_gap_days": 147,
            "fact_shortfall_tons": round(planned - delivered, 1),
            "fact_emergency_aviation_tons": 260,
            "fact_emergency_aviation_flights": 65,
            "fact_emergency_winter_road_tons": round(max(0.0, planned - delivered - 260.0), 1),
            "provenance_notes": "Синтетический 3-й регион (ASSUMPTION).",
        },
        "nodes": nodes,
        "fleet": [
            {
                "type": "RIVER_STANDARD",
                "name": "Речной сухогруз Колымы (255 см вкл. УКЦ 15 см)",
                "capacity_tons": 1500,
                "draft_empty_cm": 115,
                "draft_hull_cm": 240,
                "draft_loaded_cm": 255,
                "tariff_rub_per_ton": 19500,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "LIGHTERAGE_BARGE",
                "name": "Мелкосидящая баржа Колымы (155 см вкл. УКЦ 15 см)",
                "capacity_tons": 620,
                "draft_empty_cm": 80,
                "draft_hull_cm": 140,
                "draft_loaded_cm": 155,
                "tariff_rub_per_ton": 37500,
                "max_seasonal_capacity_tons": 12000,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "WINTER_ROAD",
                "name": "Колымский автозимник",
                "capacity_tons": 25,
                "draft_empty_cm": 0,
                "draft_loaded_cm": 0,
                "tariff_rub_per_ton": 48000,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "AVIATION_AN26",
                "name": "Авиамост Ан-26 (4 т/рейс, 1,75 млн ₽/рейс)",
                "capacity_tons": 4.0,
                "cost_per_flight_rub": 1750000,
                "max_daily_flights": 4,
                "draft_empty_cm": 0,
                "draft_loaded_cm": 0,
                "tariff_rub_per_ton": 437500,
                "provenance": "ASSUMPTION",
            },
        ],
    }


def _scale_region_tariffs(region: dict[str, Any], tariff_shift_pct: int) -> dict[str, Any]:
    """Scale all fleet tariffs and unmet Cat 2 penalty uniformly by (1 + tariff_shift_pct/100)."""
    factor = 1.0 + float(tariff_shift_pct) / 100.0
    reg = copy.deepcopy(region)
    for f in reg.get("fleet", []):
        if "tariff_rub_per_ton" in f:
            f["tariff_rub_per_ton"] = round(float(f["tariff_rub_per_ton"]) * factor, 2)
        if "cost_per_flight_rub" in f:
            f["cost_per_flight_rub"] = round(float(f["cost_per_flight_rub"]) * factor, 2)
    nc = reg.get("navigation_constraints")
    if isinstance(nc, dict) and "unmet_cat2_penalty_rub_per_ton" in nc:
        nc["unmet_cat2_penalty_rub_per_ton"] = round(float(nc["unmet_cat2_penalty_rub_per_ton"]) * factor, 2)
    return reg


def _shift_forecast_depth(fc_base: dict[str, Any], depth_shift_cm: int) -> dict[str, Any]:
    """Shift forecast depth quantiles by depth_shift_cm (negative = shallower, positive = deeper)."""
    fc = copy.deepcopy(fc_base)
    if depth_shift_cm == 0:
        return fc
    for node in fc.get("nodes", []):
        for key in (
            "forecast_min_depth_cm",
            "forecast_depth_p10_cm",
            "forecast_depth_p90_cm",
            "forecast_depth_p05_cm",
            "forecast_depth_p02_cm",
            "depth_p05_cm",
            "depth_p02_cm",
        ):
            if node.get(key) is not None:
                node[key] = max(0, int(node[key]) + depth_shift_cm)
        if node.get("navigable_window_days") is not None:
            node["navigable_window_days"] = max(0, int(node["navigable_window_days"]) + int(round(depth_shift_cm * 0.45)))
    return fc


def _verify_plan_invariants(plan: Any, *, allow_airlift_warning: bool = False) -> None:
    payload = to_dict(plan)
    if _has_non_finite(payload):
        raise AssertionError(f"{plan.region_id}: non-finite (NaN/Inf) detected in solver plan")
    assert plan.solver_backend == "scipy_highs_milp", f"Unexpected backend: {plan.solver_backend}"
    assert plan.solver_status == "OPTIMAL", f"Unexpected solver status: {plan.solver_status}"
    assert plan.summary.groundings_count == 0, f"groundings_count={plan.summary.groundings_count}"
    assert plan.summary.cat1_completion_pct == 100.0, f"cat1_completion_pct={plan.summary.cat1_completion_pct}"
    diag = plan.solver_diagnostics
    assert diag is not None
    assert diag.mip_gap <= 1e-6, f"mip_gap={diag.mip_gap} > 1e-6"
    assert diag.mass_balance_error_tons <= 0.1, f"mass_balance_error={diag.mass_balance_error_tons}"
    assert diag.mandate_guard_passed is True, f"mandate_guard_breaches={diag.mandate_guard_breaches}"
    if not allow_airlift_warning:
        assert diag.dead_gap_cat1_protected is True, f"dead_gap_cat1_protected=False unexpectedly"
    for act in plan.actions:
        if act.measure_type in WATER_VESSEL_MEASURES:
            assert act.required_draft_cm > 0
            assert act.physical_depth_cm >= act.required_draft_cm
            assert act.required_empty_draft_cm > 0
            assert act.return_depth_cm >= act.required_empty_draft_cm


def run_solver_benchmark(n_runs_per_region: int = 100) -> dict[str, Any]:
    """Run HiGHS MILP 100-run latency/optimality, 2D stress grid, and kolyma_2026 scalability."""
    t_start = time.perf_counter()
    raw = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    regions = list(raw["regions"])
    req_base = RerouteRequest(
        water_drop_cm=0,
        early_warning_days=14,
        storm_disruption=True,
        allow_lighterage=True,
        allow_winter_road=True,
        scenario="baseline",
    )

    # Warm up HiGHS binary load once
    fc_warm = build_region_forecast(regions[0], water_drop_cm=0)
    _compute_plan_core(regions[0], req_base, forecast=fc_warm, include_explain=False)

    # ------------------------------------------------------------------
    # Part 2A: 100 real HiGHS MILP runs per region (latency + optimality + determinism)
    # ------------------------------------------------------------------
    latency_by_region: dict[str, Any] = {}
    all_core_ms: list[float] = []
    all_full_ms: list[float] = []

    for region in regions:
        rid = str(region["region_id"])
        fc = build_region_forecast(region, water_drop_cm=0)
        core_times: list[float] = []
        full_times: list[float] = []
        optimal_cnt = 0
        ref_dict: dict[str, Any] | None = None
        deterministic_ok = True
        milp_dims: dict[str, int] = {}

        for run_idx in range(n_runs_per_region):
            t0 = time.perf_counter()
            plan = _compute_plan_core(region, req_base, forecast=fc, include_explain=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            core_times.append(dt_ms)
            all_core_ms.append(dt_ms)
            _verify_plan_invariants(plan)
            if plan.solver_status == "OPTIMAL" and plan.solver_diagnostics is not None:
                optimal_cnt += 1
                if not milp_dims:
                    milp_dims = {
                        "variables": plan.solver_diagnostics.milp_variables_count,
                        "integer_variables": plan.solver_diagnostics.milp_integer_variables_count,
                        "constraints": plan.solver_diagnostics.milp_constraints_count,
                    }
            if run_idx == 0:
                ref_dict = to_dict(plan)
            elif run_idx in (1, n_runs_per_region // 2, n_runs_per_region - 1):
                if to_dict(plan) != ref_dict:
                    deterministic_ok = False

        # Also measure 20 full explainable solves (MILP + LP duals + 4 counterfactuals + robustness)
        for _ in range(20):
            t0 = time.perf_counter()
            plan_full = solve_reroute(region, req_base, forecast=fc, with_counterfactuals=True)
            dt_full = (time.perf_counter() - t0) * 1000.0
            full_times.append(dt_full)
            all_full_ms.append(dt_full)
            _verify_plan_invariants(plan_full)

        assert deterministic_ok, f"{rid}: solver non-determinism detected across repeated runs"
        latency_by_region[rid] = {
            "runs": n_runs_per_region,
            "optimal_runs": optimal_cnt,
            "deterministic_exact": deterministic_ok,
            "milp_dimensions": milp_dims,
            "core_milp_latency": _pct_stats(core_times),
            "full_with_explain_and_4cf_latency": _pct_stats(full_times),
        }

    # ------------------------------------------------------------------
    # Part 2B: 2D Stress Grid (depth -50..+30 cm x tariff -30%..+40%)
    # ------------------------------------------------------------------
    stress_by_region: dict[str, Any] = {}
    for region in regions:
        rid = str(region["region_id"])
        fc_zero = build_region_forecast(region, water_drop_cm=0)
        fc_by_depth: dict[int, tuple[dict[str, Any], int]] = {}
        for d_shift in DEPTH_SHIFT_VALUES:
            if d_shift <= 0:
                wd = -d_shift
                fc_by_depth[d_shift] = (build_region_forecast(region, water_drop_cm=wd), wd)
            else:
                fc_by_depth[d_shift] = (_shift_forecast_depth(fc_zero, d_shift), 0)

        reg_by_tariff: dict[int, dict[str, Any]] = {
            t_shift: _scale_region_tariffs(region, t_shift) for t_shift in TARIFF_SHIFT_VALUES
        }

        grid_costs: dict[tuple[int, int], float] = {}
        grid_cells: list[dict[str, Any]] = []
        grid_ms: list[float] = []
        zero_nan_ok = True
        all_optimal = True
        zero_groundings = True

        for d_shift in DEPTH_SHIFT_VALUES:
            fc_d, wd_req = fc_by_depth[d_shift]
            req_d = req_base.model_copy(update={"water_drop_cm": wd_req})
            for t_shift in TARIFF_SHIFT_VALUES:
                reg_t = reg_by_tariff[t_shift]
                t0 = time.perf_counter()
                plan = _compute_plan_core(reg_t, req_d, forecast=fc_d, include_explain=False)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                grid_ms.append(dt_ms)
                _verify_plan_invariants(plan)
                cost = float(plan.summary.total_cost_mln_rub)
                if not math.isfinite(cost):
                    zero_nan_ok = False
                if plan.solver_status != "OPTIMAL":
                    all_optimal = False
                if plan.summary.groundings_count != 0:
                    zero_groundings = False
                grid_costs[(d_shift, t_shift)] = cost
                grid_cells.append(
                    {
                        "depth_shift_cm": d_shift,
                        "tariff_shift_pct": t_shift,
                        "total_cost_mln_rub": round(cost, 2),
                        "aviation_flights": int(plan.summary.aviation_flights_count),
                        "lighterage_tons": round(float(plan.summary.lighterage_tons), 1),
                        "groundings": int(plan.summary.groundings_count),
                        "solver_status": plan.solver_status,
                        "solve_ms": round(dt_ms, 2),
                    }
                )

        # Determinism check on 3 representative stress cells
        det_cells_ok = True
        for d_s, t_s in [(-50, 40), (0, 0), (30, -30)]:
            fc_d, wd_req = fc_by_depth[d_s]
            req_d = req_base.model_copy(update={"water_drop_cm": wd_req})
            p1 = _compute_plan_core(reg_by_tariff[t_s], req_d, forecast=fc_d, include_explain=False)
            p2 = _compute_plan_core(reg_by_tariff[t_s], req_d, forecast=fc_d, include_explain=False)
            if to_dict(p1) != to_dict(p2):
                det_cells_ok = False

        # Monotonicity checks:
        # 1) Higher tariff => non-decreasing total cost for every depth_shift_cm
        tariff_mono_violations: list[str] = []
        for d_s in DEPTH_SHIFT_VALUES:
            for t_a, t_b in zip(TARIFF_SHIFT_VALUES, TARIFF_SHIFT_VALUES[1:]):
                ca, cb = grid_costs[(d_s, t_a)], grid_costs[(d_s, t_b)]
                if cb < ca - 0.15:
                    tariff_mono_violations.append(f"d={d_s}: t={t_a}%({ca:.2f}) > t={t_b}%({cb:.2f})")

        # 2) Shallower water (smaller depth_shift_cm) => non-decreasing total cost for every tariff_shift_pct
        depth_mono_violations: list[str] = []
        for t_s in TARIFF_SHIFT_VALUES:
            # Traverse from deepest (+30) down to shallowest (-50)
            desc_depths = list(reversed(DEPTH_SHIFT_VALUES))
            for d_hi, d_lo in zip(desc_depths, desc_depths[1:]):
                c_hi, c_lo = grid_costs[(d_hi, t_s)], grid_costs[(d_lo, t_s)]
                if c_lo < c_hi - 0.15:
                    depth_mono_violations.append(f"t={t_s}%: d={d_hi}({c_hi:.2f}) > d={d_lo}({c_lo:.2f})")

        # Extreme / infeasibility-boundary probes (zero crashes, graceful dead-gap warning / water block)
        req_extreme = RerouteRequest(
            water_drop_cm=120,
            early_warning_days=3,
            storm_disruption=True,
            allow_lighterage=False,
            allow_winter_road=False,
            scenario="baseline",
        )
        p_extreme = _compute_plan_core(region, req_extreme, forecast=build_region_forecast(region, water_drop_cm=120), include_explain=False)
        _verify_plan_invariants(p_extreme, allow_airlift_warning=True)
        extreme_airlift_warn = any(
            "AIRLIFT_EXCEEDS_DEAD_GAP_WINDOW" in w
            for w in (p_extreme.solver_diagnostics.mandate_guard_warnings if p_extreme.solver_diagnostics else [])
        )

        fc_dry_zero = _shift_forecast_depth(fc_zero, -1000)
        p_dry = _compute_plan_core(region, req_base.model_copy(update={"water_drop_cm": 120}), forecast=fc_dry_zero, include_explain=False)
        _verify_plan_invariants(p_dry, allow_airlift_warning=True)
        assert p_dry.summary.lighterage_tons == 0.0 and p_dry.summary.reallocated_vessel_tons == 0.0

        assert zero_nan_ok and all_optimal and zero_groundings and det_cells_ok
        assert not tariff_mono_violations, f"{rid} tariff monotonicity violations: {tariff_mono_violations}"
        assert not depth_mono_violations, f"{rid} depth monotonicity violations: {depth_mono_violations}"

        stress_by_region[rid] = {
            "grid_cells_total": len(grid_cells),
            "depth_shift_values_cm": DEPTH_SHIFT_VALUES,
            "tariff_shift_values_pct": TARIFF_SHIFT_VALUES,
            "all_optimal": all_optimal,
            "zero_groundings": zero_groundings,
            "zero_nans": zero_nan_ok,
            "deterministic_exact": det_cells_ok,
            "tariff_monotonicity_passed": len(tariff_mono_violations) == 0,
            "depth_monotonicity_passed": len(depth_mono_violations) == 0,
            "cost_min_mln_rub": round(min(grid_costs.values()), 2),
            "cost_base_0_0_mln_rub": round(grid_costs[(0, 0)], 2),
            "cost_max_mln_rub": round(max(grid_costs.values()), 2),
            "solve_latency": _pct_stats(grid_ms),
            "extreme_stress_probes": {
                "wd120_ew3_no_lgt_no_win": {
                    "solver_status": p_extreme.solver_status,
                    "groundings": p_extreme.summary.groundings_count,
                    "cat1_completion_pct": p_extreme.summary.cat1_completion_pct,
                    "dead_gap_cat1_protected": p_extreme.solver_diagnostics.dead_gap_cat1_protected if p_extreme.solver_diagnostics else None,
                    "airlift_window_warning_emitted": extreme_airlift_warn,
                    "unmet_cat2_tons": p_extreme.summary.unmet_cat2_tons,
                },
                "zero_cm_channel_all_water_blocked": {
                    "solver_status": p_dry.solver_status,
                    "groundings": p_dry.summary.groundings_count,
                    "lighterage_tons": p_dry.summary.lighterage_tons,
                    "cat1_completion_pct": p_dry.summary.cat1_completion_pct,
                },
            },
            "sample_grid_corners": {
                "d-50_t+40": round(grid_costs[(-50, 40)], 2),
                "d-50_t0": round(grid_costs[(-50, 0)], 2),
                "d0_t-30": round(grid_costs[(0, -30)], 2),
                "d0_t0": round(grid_costs[(0, 0)], 2),
                "d0_t+40": round(grid_costs[(0, 40)], 2),
                "d+30_t-30": round(grid_costs[(30, -30)], 2),
                "d+30_t0": round(grid_costs[(30, 0)], 2),
            },
        }

    # ------------------------------------------------------------------
    # Part 2C: Synthetic Unseen 3rd Region kolyma_2026 + Multi-Node Scaling
    # ------------------------------------------------------------------
    kolyma_2 = _build_kolyma_region(num_nodes=2)
    fc_kol = build_region_forecast(kolyma_2, water_drop_cm=0)
    kol_times: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        p_kol = _compute_plan_core(kolyma_2, req_base, forecast=fc_kol, include_explain=False)
        kol_times.append((time.perf_counter() - t0) * 1000.0)
        _verify_plan_invariants(p_kol)

    plan_kol_full = solve_reroute(kolyma_2, req_base, forecast=fc_kol, with_counterfactuals=True)
    _verify_plan_invariants(plan_kol_full)
    cf_kol = compute_counterfactuals(kolyma_2, req_base, forecast=fc_kol)
    cmp_kol = compare_2026_retrospective(kolyma_2)
    assert len(cf_kol.levers) == 4
    assert cmp_kol["deltas"]["baseline_cost_saving_mln_rub"] > 0.0

    # Scalability curve: 2 -> 10 -> 25 -> 50 nodes synthetic Kolyma
    scalability_rows: list[dict[str, Any]] = []
    for n_nodes in (2, 10, 25, 50):
        reg_n = _build_kolyma_region(num_nodes=n_nodes)
        fc_n = build_region_forecast(reg_n, water_drop_cm=0)
        ms_runs: list[float] = []
        last_plan = None
        for _ in range(10):
            t0 = time.perf_counter()
            last_plan = _compute_plan_core(reg_n, req_base, forecast=fc_n, include_explain=False)
            ms_runs.append((time.perf_counter() - t0) * 1000.0)
            _verify_plan_invariants(last_plan)
        assert last_plan is not None and last_plan.solver_diagnostics is not None
        scalability_rows.append(
            {
                "nodes": n_nodes,
                "milp_variables": last_plan.solver_diagnostics.milp_variables_count,
                "milp_integer_vars": last_plan.solver_diagnostics.milp_integer_variables_count,
                "milp_constraints": last_plan.solver_diagnostics.milp_constraints_count,
                "solver_status": last_plan.solver_status,
                "groundings": last_plan.summary.groundings_count,
                "cat1_completion_pct": last_plan.summary.cat1_completion_pct,
                "latency": _pct_stats(ms_runs),
            }
        )

    return {
        "runtime_sec": round(time.perf_counter() - t_start, 3),
        "runs_per_region": n_runs_per_region,
        "total_timed_core_runs": len(all_core_ms),
        "overall_core_milp_latency": _pct_stats(all_core_ms),
        "overall_full_solve_latency": _pct_stats(all_full_ms),
        "by_region_100run": latency_by_region,
        "stress_grid_2d": stress_by_region,
        "kolyma_2026": {
            "region_id": kolyma_2["region_id"],
            "nodes": len(kolyma_2["nodes"]),
            "forecast_overall_risk": fc_kol["overall_risk_level"],
            "forecast_disruption_prob": fc_kol["overall_disruption_probability"],
            "forecast_provenance": fc_kol["nodes"][0]["provenance"],
            "solver_status": plan_kol_full.solver_status,
            "groundings": plan_kol_full.summary.groundings_count,
            "cat1_completion_pct": plan_kol_full.summary.cat1_completion_pct,
            "total_cost_mln_rub": plan_kol_full.summary.total_cost_mln_rub,
            "lighterage_tons": plan_kol_full.summary.lighterage_tons,
            "aviation_flights": plan_kol_full.summary.aviation_flights_count,
            "baseline_saving_mln_rub": cmp_kol["deltas"]["baseline_cost_saving_mln_rub"],
            "optimistic_saving_mln_rub": cmp_kol["deltas"]["optimistic_cost_saving_mln_rub"],
            "counterfactual_levers": len(cf_kol.levers),
            "core_milp_latency_30runs": _pct_stats(kol_times),
            "scalability_curve": scalability_rows,
        },
    }


# =============================================================================
# SUITE 3: LIVE API CONCURRENT LOAD BENCHMARK
# =============================================================================


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    assert port != 8000, "Refusing to bind port 8000"
    return port


def _wait_for_health(base_url: str, timeout_sec: float = 25.0) -> None:
    deadline = time.perf_counter() + timeout_sec
    with httpx.Client(timeout=2.0) as client:
        while time.perf_counter() < deadline:
            try:
                r = client.get(f"{base_url}/api/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.15)
    raise RuntimeError(f"Live uvicorn server at {base_url} failed to become healthy within {timeout_sec}s")


def run_api_load_benchmark(concurrency: int = 8, rounds: int = 15) -> dict[str, Any]:
    """Spawn temporary uvicorn on a free port and load-test all key API endpoints concurrently."""
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        _wait_for_health(base_url, timeout_sec=25.0)

        # Fetch a valid export contract once for /api/validate-contract workload + warm caches
        with httpx.Client(base_url=base_url, timeout=15.0) as setup_client:
            r_exp = setup_client.get("/api/regions/yakutia_2026/export-contract")
            assert r_exp.status_code == 200
            valid_contract = r_exp.json()

        kolyma_payload = {
            "region": _build_kolyma_region(num_nodes=2),
            "request": {
                "water_drop_cm": 0,
                "early_warning_days": 14,
                "storm_disruption": True,
                "allow_lighterage": True,
                "allow_winter_road": True,
                "scenario": "baseline",
            },
            "with_counterfactuals": False,
        }
        reroute_body = {
            "water_drop_cm": 15,
            "early_warning_days": 14,
            "storm_disruption": True,
            "allow_lighterage": True,
            "allow_winter_road": True,
            "scenario": "baseline",
        }

        endpoints: list[tuple[str, str, str, dict[str, Any] | None]] = [
            ("GET /api/health", "GET", "/api/health", None),
            ("GET /api/regions", "GET", "/api/regions", None),
            ("GET /api/regions/yakutia/geo", "GET", "/api/regions/yakutia_2026/geo", None),
            ("GET /api/regions/evenkia/geo", "GET", "/api/regions/evenkia_2026/geo", None),
            ("GET /api/regions/yakutia/forecast", "GET", "/api/regions/yakutia_2026/forecast?water_drop_cm=0", None),
            ("GET /api/regions/evenkia/forecast", "GET", "/api/regions/evenkia_2026/forecast?water_drop_cm=15", None),
            ("POST /api/regions/yakutia/reroute", "POST", "/api/regions/yakutia_2026/reroute", reroute_body),
            ("POST /api/regions/evenkia/reroute", "POST", "/api/regions/evenkia_2026/reroute", reroute_body),
            ("POST /api/regions/yakutia/counterfactuals", "POST", "/api/regions/yakutia_2026/counterfactuals", reroute_body),
            ("GET /api/regions/yakutia/compare-2026", "GET", "/api/regions/yakutia_2026/compare-2026", None),
            ("GET /api/regions/evenkia/compare-2026", "GET", "/api/regions/evenkia_2026/compare-2026", None),
            ("GET /api/regions/yakutia/sensitivity", "GET", "/api/regions/yakutia_2026/sensitivity", None),
            ("GET /api/sentinel/evenkia_2026", "GET", "/api/sentinel/evenkia_2026", None),
            ("GET /api/sentinel/evenkia_2026/image", "GET", "/api/sentinel/evenkia_2026/image", None),
            ("GET /api/regions/yakutia/export-contract", "GET", "/api/regions/yakutia_2026/export-contract", None),
            ("GET /api/regions/evenkia/export-csv", "GET", "/api/regions/evenkia_2026/export-csv", None),
            ("POST /api/validate-contract", "POST", "/api/validate-contract", valid_contract),
            ("POST /api/simulate-region (kolyma)", "POST", "/api/simulate-region", kolyma_payload),
        ]

        # Build deterministic interleaved request schedule
        tasks = [endpoints[i % len(endpoints)] for i in range(rounds * len(endpoints))]

        def _worker(chunk: list[tuple[str, str, str, dict[str, Any] | None]]) -> list[tuple[str, int, float, str | None]]:
            results: list[tuple[str, int, float, str | None]] = []
            with httpx.Client(base_url=base_url, timeout=30.0) as client:
                for label, method, path, body in chunk:
                    t0 = time.perf_counter()
                    try:
                        if method == "GET":
                            resp = client.get(path)
                        else:
                            resp = client.post(path, json=body)
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        err = None if resp.status_code == 200 else f"HTTP {resp.status_code}"
                        results.append((label, resp.status_code, dt_ms, err))
                    except Exception as exc:
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        results.append((label, 0, dt_ms, str(exc)))
            return results

        # Split tasks across concurrency worker threads (each with its own keep-alive httpx.Client)
        chunks: list[list[tuple[str, str, str, dict[str, Any] | None]]] = [[] for _ in range(concurrency)]
        for idx, item in enumerate(tasks):
            chunks[idx % concurrency].append(item)

        t_wall0 = time.perf_counter()
        all_records: list[tuple[str, int, float, str | None]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_worker, ch) for ch in chunks if ch]
            for fut in concurrent.futures.as_completed(futs):
                all_records.extend(fut.result())
        wall_sec = time.perf_counter() - t_wall0

        per_ep_ms: dict[str, list[float]] = {ep[0]: [] for ep in endpoints}
        per_ep_err: dict[str, int] = {ep[0]: 0 for ep in endpoints}
        per_ep_5xx: dict[str, int] = {ep[0]: 0 for ep in endpoints}
        all_ms: list[float] = []
        total_errors = 0
        total_5xx = 0
        error_samples: list[str] = []

        for label, status, dt_ms, err in all_records:
            per_ep_ms[label].append(dt_ms)
            all_ms.append(dt_ms)
            if status >= 500:
                per_ep_5xx[label] += 1
                total_5xx += 1
            if err is not None:
                per_ep_err[label] += 1
                total_errors += 1
                if len(error_samples) < 10:
                    error_samples.append(f"{label}: {err}")

        endpoint_summary = {
            ep[0]: {
                "requests": len(per_ep_ms[ep[0]]),
                "errors": per_ep_err[ep[0]],
                "http_5xx": per_ep_5xx[ep[0]],
                **_pct_stats(per_ep_ms[ep[0]]),
            }
            for ep in endpoints
        }

        assert total_5xx == 0, f"HTTP 5xx errors detected: {error_samples}"
        assert total_errors == 0, f"API load benchmark errors detected: {error_samples}"

        return {
            "port_used": port,
            "concurrency": concurrency,
            "rounds_per_endpoint": rounds,
            "endpoints_tested": len(endpoints),
            "total_requests": len(all_records),
            "total_errors": total_errors,
            "total_http_5xx": total_5xx,
            "wall_time_sec": round(wall_sec, 3),
            "throughput_req_per_sec": round(len(all_records) / max(1e-6, wall_sec), 2),
            "aggregate_latency": _pct_stats(all_ms),
            "per_endpoint": endpoint_summary,
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


# =============================================================================
# PRETTY STDOUT REPORTING & CLI
# =============================================================================


def _print_summary(report: dict[str, Any]) -> None:
    print("=" * 108)
    print("SEVERNY-ZAVOZ-AI — REPRODUCIBLE ML, ICE, DZZ, PHYSICS STRESS, HiGHS MILP SOLVER & LIVE API BENCHMARK")
    print("=" * 108)

    if "ml_benchmark" in report:
        ml = report["ml_benchmark"]
        art = ml["artifact_reproduction"]
        print(f"\n[1] ML BENCHMARK (Strict Leak-Free Walk-Forward Test 2026 | runtime={ml['runtime_sec']}s)")
        print(
            f"    Artifact match: {art.get('exact_match')} "
            f"(Yakutia NSE={art.get('reproduced_yakutia_nse')}, Evenkia NSE={art.get('reproduced_evenkia_nse')})"
        )
        for rid, title in (("yakutia_2026", "YAKUTIA (Test 2026)"), ("evenkia_2026", "EVENKIA (Test 2026)")):
            print(f"\n    --- {title} ---")
            print(
                f"    {'Model':42s} | {'MAE(cm)':>7s} | {'RMSE(cm)':>8s} | {'NSE':>8s} | "
                f"{'ROC-AUC':>7s} | {'Brier':>6s} | {'p05 cov':>7s} | {'fit(ms)':>8s} | {'pred(ms)':>8s}"
            )
            print("    " + "-" * 118)
            for item in ml["baselines_test_2026"].values():
                r = item["regions"][rid]
                roc_s = f"{r['roc_auc']:7.4f}" if r.get("roc_auc") is not None else f"{'n/a':>7s}"
                br_s = f"{r['brier_score']:6.4f}" if r.get("brier_score") is not None else f"{'n/a':>6s}"
                fit_s = f"{item.get('fit_ms', 0.0):8.1f}"
                pred_s = f"{item.get('predict_ms', 0.0):8.2f}"
                print(
                    f"    {item['label'][:42]:42s} | {r['mae_depth_cm']:7.2f} | {r['rmse_depth_cm']:8.2f} | "
                    f"{r['nse_depth']:+8.4f} | {roc_s} | {br_s} | {r['p05_coverage']:7.4f} | {fit_s} | {pred_s}"
                )

        if "gpr_benchmark" in ml:
            gpr = ml["gpr_benchmark"]
            print(
                f"\n    --- GPR (Constant*RBF + WhiteKernel) Details ---\n"
                f"    Kernel fitted: {gpr['fitted_kernel_str']} | LML={gpr['log_marginal_likelihood']} | "
                f"n_train={gpr['n_train_used']}/{gpr['n_train_total']} | "
                f"fit={gpr['fit_ms']}ms | predict={gpr['predict_ms']}ms ({gpr['latency_ms_per_sample']} ms/sample)"
            )
            for gname in ("yakutia_2026", "evenkia_2026", "overall"):
                gr = gpr["regions"][gname]
                print(
                    f"    - {gname:14s}: MAE={gr['mae_depth_cm']:.2f}cm | RMSE={gr['rmse_depth_cm']:.2f}cm | "
                    f"NSE={gr['nse_depth']:+.4f} | p05_cov={gr['p05_coverage']:.4f} "
                    f"(conformal={gr.get('conformalized_p05_coverage')}) | "
                    f"PI95_cov={gr['pi95_coverage']:.4f} | mean_sigma={gr['mean_sigma']:.4f}"
                )

        print("\n    --- EVENKIA NSE INVESTIGATION (CV 2021-2025 -> Val 2025 -> Honest Test 2026) ---")
        print(
            f"    {'Candidate':48s} | {'CV5 Evk':>7s} | {'CV5 Yak':>7s} | "
            f"{'T26 Evk NSE':>11s} | {'T26 Evk MAE':>11s} | {'T26 Yak NSE':>11s} | {'T26 Evk p05':>11s}"
        )
        print("    " + "-" * 116)
        for cand in ml["evenkia_nse_candidates"].values():
            cv = cand["wf_cv_2021_2025"]
            te = cand["test_2026"]["evenkia_2026"]
            ty = cand["test_2026"]["yakutia_2026"]
            print(
                f"    {cand['label'][:48]:48s} | {cv['evenkia_nse_mean']:+7.4f} | {cv['yakutia_nse_mean']:+7.4f} | "
                f"{te['nse_depth']:+11.4f} | {te['mae_depth_cm']:9.2f}cm | {ty['nse_depth']:+11.4f} | {te['p05_coverage']:11.4f}"
            )

    if "ice_closure_benchmark" in report:
        ice = report["ice_closure_benchmark"]
        print(f"\n[2] PROBABILISTIC ICE CLOSURE MODEL P(ice_closure <= t) (latency={ice['latency_ms']}ms)")
        print(
            f"    {'Split':30s} | {'N':>5s} | {'Brier':>7s} | {'Clim Br':>7s} | {'BSS Clim':>8s} | "
            f"{'Stat Br':>7s} | {'BSS Stat':>8s} | {'ECE':>7s} | {'ROC-AUC':>7s}"
        )
        print("    " + "-" * 108)
        for key, lbl in (
            ("walk_forward_cv_2021_2025", "Walk-Forward CV 2021-2025"),
            ("val_2025_train_le_2024", "Val 2025 (train <= 2024)"),
            ("holdout_2026_train_le_2024", "Holdout 2026 (train <= 2024)"),
            ("holdout_2026_train_le_2025", "Holdout 2026 (train <= 2025)"),
        ):
            s = ice[key]
            print(
                f"    {lbl:30s} | {s['n_samples']:5d} | {s['brier_score']:7.4f} | {s['climatology_brier_score']:7.4f} | "
                f"{s['bss_vs_climatology']:+8.4f} | {s['static_calendar_brier_score']:7.4f} | "
                f"{s['bss_vs_static_calendar']:+8.4f} | {s['ece']:7.4f} | {s['roc_auc']:7.4f}"
            )

    if "dzz_assimilation_benchmark" in report:
        dzz = report["dzz_assimilation_benchmark"]
        wo = dzz["without_dzz"]
        wi = dzz["with_dzz"]
        dl = dzz["delta"]
        print(
            f"\n[3] SENTINEL DZZ ANALYTICAL ASSIMILATION ABLATION ({dzz['region_id']}, {dzz['horizon_days']}d horizon | "
            f"latency={dzz['latency_ms']}ms)"
        )
        print(
            f"    Provenance: {dzz['provenance_tags']} | Scenes used: {dzz['n_scenes_used']} | "
            f"Eval points: {dzz['n_eval_points']} ({dzz['n_assimilated_points']} assimilated) | "
            f"Features in ML: {len(dzz['sentinel_features_in_ml'])}"
        )
        print(
            f"    - WITHOUT DZZ: MAE={wo['mae_depth_cm']:.3f}cm | RMSE={wo['rmse_depth_cm']:.3f}cm | "
            f"NSE={wo['nse_depth']:+.4f} | p05_cov={wo['p05_coverage']:.4f} | bias={wo['depth_bias_cm']:+.3f}cm"
        )
        print(
            f"    - WITH DZZ:    MAE={wi['mae_depth_cm']:.3f}cm | RMSE={wi['rmse_depth_cm']:.3f}cm | "
            f"NSE={wi['nse_depth']:+.4f} | p05_cov={wi['p05_coverage']:.4f} | bias={wi['depth_bias_cm']:+.3f}cm"
        )
        print(
            f"    - DELTA:       MAE={dl['mae_depth_cm']:+.3f}cm | RMSE={dl['rmse_depth_cm']:+.3f}cm | "
            f"NSE={dl['nse_depth']:+.4f} | p05_cov={dl['p05_coverage']:+.4f}"
        )

    if "wind_nonhydro_stress_benchmark" in report:
        wn = report["wind_nonhydro_stress_benchmark"]
        sl = wn["solve_latency"]
        print(
            f"\n[4] ESTUARINE WIND SETDOWN & NON-HYDROLOGICAL STRESS SWEEP "
            f"({wn['total_scenarios_verified']} scenarios | runtime={wn['runtime_sec']}s)"
        )
        print(
            f"    Invariants: OPTIMAL={wn['all_optimal']} | 0-groundings={wn['zero_groundings']} | "
            f"Cat1=100%={wn['all_cat1_100pct']} | max_mass_err={wn['max_mass_balance_error_tons']}t | "
            f"solve p50={sl['p50_ms']}ms p95={sl['p95_ms']}ms max={sl['max_ms']}ms"
        )
        for rid, rows in wn["by_region"].items():
            print(f"    --- {rid} ---")
            print(
                f"    {'Scenario':38s} | {'WS(cm)':>6s} | {'Cost(M)':>8s} | {'Delta(M)':>8s} | "
                f"{'River(t)':>9s} | {'Win(t)':>8s} | {'AvFl':>4s} | {'Unmet(t)':>8s} | {'Gnd':>3s} | {'ms':>5s}"
            )
            print("    " + "-" * 116)
            for row in rows:
                print(
                    f"    {row['label'][:38]:38s} | {row['max_wind_setdown_cm']:6d} | "
                    f"{row['total_cost_mln_rub']:8.1f} | {row['delta_cost_mln_rub']:+8.1f} | "
                    f"{row['river_tons']:9.1f} | {row['winter_road_tons']:8.1f} | "
                    f"{row['aviation_flights']:4d} | {row['deficit_tons']:8.1f} | "
                    f"{row['groundings']:3d} | {row['solve_time_ms']:5.2f}"
                )

    if "solver_benchmark" in report:
        sb = report["solver_benchmark"]
        print(f"\n[5] SOLVER BENCHMARK (HiGHS MILP | runtime={sb['runtime_sec']}s)")
        ov = sb["overall_core_milp_latency"]
        print(
            f"    Core MILP ({sb['total_timed_core_runs']} runs): "
            f"min={ov['min_ms']}ms | p50={ov['p50_ms']}ms | p95={ov['p95_ms']}ms | p99={ov['p99_ms']}ms | max={ov['max_ms']}ms"
        )
        for rid, r in sb["by_region_100run"].items():
            c = r["core_milp_latency"]
            f = r["full_with_explain_and_4cf_latency"]
            print(
                f"    - {rid:14s} ({r['optimal_runs']}/{r['runs']} OPTIMAL, det={r['deterministic_exact']}): "
                f"core p50={c['p50_ms']}ms p95={c['p95_ms']}ms p99={c['p99_ms']}ms max={c['max_ms']}ms | "
                f"full(+4CF) p50={f['p50_ms']}ms p95={f['p95_ms']}ms"
            )
        print("    2D Stress Grid (depth -50..+30cm x tariff -30%..+40% = 72 cells/region):")
        for rid, sg in sb["stress_grid_2d"].items():
            print(
                f"    - {rid:14s}: {sg['grid_cells_total']} cells | OPTIMAL={sg['all_optimal']} | 0-groundings={sg['zero_groundings']} | "
                f"0-NaN={sg['zero_nans']} | mono(depth={sg['depth_monotonicity_passed']}, tariff={sg['tariff_monotonicity_passed']}) | "
                f"cost=[{sg['cost_min_mln_rub']}..{sg['cost_max_mln_rub']}]M (base {sg['cost_base_0_0_mln_rub']}M)"
            )
        kol = sb["kolyma_2026"]
        kl = kol["core_milp_latency_30runs"]
        print(
            f"    Unseen 3rd Region kolyma_2026: status={kol['solver_status']} | groundings={kol['groundings']} | "
            f"Cat1={kol['cat1_completion_pct']}% | cost={kol['total_cost_mln_rub']}M (saving +{kol['baseline_saving_mln_rub']}M) | "
            f"p50={kl['p50_ms']}ms p95={kl['p95_ms']}ms"
        )
        scale_str = " | ".join(
            f"{row['nodes']}n({row['milp_variables']}v/{row['milp_integer_vars']}i): p50={row['latency']['p50_ms']}ms"
            for row in kol["scalability_curve"]
        )
        print(f"    Scalability curve: {scale_str}")

    if "api_load_benchmark" in report:
        ab = report["api_load_benchmark"]
        ag = ab["aggregate_latency"]
        print(
            f"\n[6] LIVE API LOAD BENCHMARK (127.0.0.1:{ab['port_used']} | concurrency={ab['concurrency']} | "
            f"requests={ab['total_requests']} | errors={ab['total_errors']} | 5xx={ab['total_http_5xx']})"
        )
        print(
            f"    Aggregate: throughput={ab['throughput_req_per_sec']} req/s | wall={ab['wall_time_sec']}s | "
            f"p50={ag['p50_ms']}ms | p95={ag['p95_ms']}ms | p99={ag['p99_ms']}ms | max={ag['max_ms']}ms"
        )
        print(f"    {'Endpoint':42s} | {'Req':>3s} | {'Err':>3s} | {'p50(ms)':>7s} | {'p95(ms)':>7s} | {'p99(ms)':>7s} | {'max(ms)':>7s}")
        print("    " + "-" * 92)
        for ep, st in ab["per_endpoint"].items():
            print(
                f"    {ep[:42]:42s} | {st['requests']:3d} | {st['errors']:3d} | "
                f"{st['p50_ms']:7.2f} | {st['p95_ms']:7.2f} | {st['p99_ms']:7.2f} | {st['max_ms']:7.2f}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ML, Ice, DZZ, Physics Stress, HiGHS MILP Solver, and Live API benchmarks.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON benchmark report.")
    parser.add_argument("--solver-runs", type=int, default=100, help="Number of timed HiGHS MILP runs per region (default: 100).")
    parser.add_argument("--api-concurrency", type=int, default=8, help="Concurrent HTTP workers for API load test (default: 8).")
    parser.add_argument("--api-rounds", type=int, default=15, help="Rounds across all 18 endpoints (default: 15 -> 270 requests).")
    parser.add_argument("--skip-ml", action="store_true", help="Skip Suite 1 (ML + GPR benchmark).")
    parser.add_argument("--skip-ice", action="store_true", help="Skip Suite 2 (Probabilistic Ice Closure benchmark).")
    parser.add_argument("--skip-dzz", action="store_true", help="Skip Suite 3 (Sentinel DZZ Assimilation ablation).")
    parser.add_argument("--skip-physics", action="store_true", help="Skip Suite 4 (Estuarine Wind Setdown & Non-Hydro stress sweep).")
    parser.add_argument("--skip-solver", action="store_true", help="Skip Suite 5 (HiGHS MILP solver benchmark).")
    parser.add_argument("--skip-api", action="store_true", help="Skip Suite 6 (Live API load benchmark).")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": "2.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
    }

    if not args.skip_ml:
        report["ml_benchmark"] = run_ml_benchmark()
    if not args.skip_ice:
        report["ice_closure_benchmark"] = run_ice_closure_benchmark()
    if not args.skip_dzz:
        report["dzz_assimilation_benchmark"] = run_dzz_assimilation_benchmark()
    if not args.skip_physics:
        report["wind_nonhydro_stress_benchmark"] = run_wind_nonhydro_stress_benchmark()
    if not args.skip_solver:
        report["solver_benchmark"] = run_solver_benchmark(n_runs_per_region=max(1, args.solver_runs))
    if not args.skip_api:
        report["api_load_benchmark"] = run_api_load_benchmark(
            concurrency=max(1, args.api_concurrency),
            rounds=max(1, args.api_rounds),
        )

    report["total_runtime_sec"] = round(time.perf_counter() - t_all, 3)
    _print_summary(report)

    if args.json_out is not None:
        _atomic_write_json(args.json_out, report)
        print(f"\n[OK] Wrote JSON benchmark report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
