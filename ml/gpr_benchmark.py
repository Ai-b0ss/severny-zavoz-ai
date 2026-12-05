"""Gaussian Process Regressor (GPR) walk-forward hydrological benchmark.

Implements a real scikit-learn ``GaussianProcessRegressor`` with a composite
``ConstantKernel * RBF + WhiteKernel`` kernel on the exact 34 causal
hydro-meteorological features, stations, target (14-day future minimum relative
log-discharge), Manning/Leopold-Maddock depth mapping, and Yakutia vs Evenkia
regional splits used by ``ml/train_forecast.py`` and ``scripts/run_benchmarks.py``.

Evaluates both:
1. Primary walk-forward split (Train 2015-2024, Val 2025, Holdout Test 2026) —
   100% apples-to-apples with the production Ridge+HistGBR+CQR ensemble, including
   both Gaussian predictive uncertainty (``mu +/- 1.96*sigma``, one-sided
   ``p05 = mu - 1.64485*sigma``) and Val-2025 split-conformalized ``p05``.
2. Expanding walk-forward split (Train 2015-2025, Holdout Test 2026) — strictly
   causal without peeking at 2026.

Because exact GPR scales as ``O(N^3)``, when ``N_train > max_train_samples``
(default ``900 <= 1200``), deterministic uniform chronological subsampling
(``np.linspace`` across sorted station-chronological rows, zero randomness and
zero future leakage) is applied and explicitly documented via ``n_train_used``,
``n_train_total``, ``fitted_kernel_str``, ``log_marginal_likelihood``, ``fit_ms``,
and ``predict_ms``.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.features import (
    FEATURE_NAMES,
    HORIZON_DAYS,
    LOW_WATER_QUANTILE,
    StationSeries,
    compute_future_min_discharge,
    discharge_to_depth_cm,
    extract_feature_vector,
    fit_station_climatology,
    load_station_series,
    resolve_station_for_node,
)
from ml.fetch_open_data import STATIONS

RAW_CACHE_DIR = ROOT_DIR / "data" / "raw_cache"
REGIONS_PATH = ROOT_DIR / "data" / "regions_2026.json"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"

TRAIN_MIN_YEAR = 2015
TRAIN_MAX_YEAR = 2024
VAL_YEAR = 2025
TEST_YEAR = 2026
WALK_FORWARD_VAL_YEARS = [2021, 2022, 2023, 2024, 2025]
OPEN_WATER_MONTHS = (6, 7, 8, 9)

Z_95_TWO_SIDED = 1.959963984540054
Z_05_ONE_SIDED = 1.6448536269514722
DEFAULT_MAX_TRAIN_SAMPLES = 900
RANDOM_SEED = 42


def _discover_stations_and_regions() -> tuple[
    dict[str, StationSeries],
    dict[str, tuple[float, float]],
    dict[str, float],
    list[dict[str, Any]],
]:
    """Dynamically load cached 2015-2026 station series and region registry."""
    csv_files = sorted(RAW_CACHE_DIR.glob("*_2015_2026.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *_2015_2026.csv caches found in {RAW_CACHE_DIR}")

    regions_payload = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    regions = regions_payload.get("regions", [])

    station_coords: dict[str, tuple[float, float]] = {}
    for sid, cfg in STATIONS.items():
        station_coords[sid] = tuple(cfg["weather_coords"])  # type: ignore[assignment]
    for reg in regions:
        for node in reg.get("nodes", []):
            nid = node["id"]
            if nid not in station_coords:
                station_coords[nid] = (float(node["lat"]), float(node["lon"]))

    stations: dict[str, StationSeries] = {}
    for csv_path in csv_files:
        series = load_station_series(csv_path)
        stations[series.station_id] = series

    cached_coords = {sid: station_coords[sid] for sid in stations if sid in station_coords}

    station_normal_depth: dict[str, float] = {}
    station_best_dist: dict[str, float] = {}
    for reg in regions:
        for node in reg.get("nodes", []):
            sid, _, dist = resolve_station_for_node(node, cached_coords)
            if sid is not None and dist is not None:
                if sid not in station_best_dist or dist < station_best_dist[sid]:
                    station_best_dist[sid] = dist
                    station_normal_depth[sid] = float(node["normal_depth_cm"])
    for sid in stations:
        station_normal_depth.setdefault(sid, 250.0)

    return stations, cached_coords, station_normal_depth, regions


def _build_split_matrices(
    stations: dict[str, StationSeries],
    station_normal_depth: dict[str, float],
    max_train_year: int,
    eval_years: list[int],
) -> tuple[
    dict[str, dict[str, Any]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[dict[str, Any]],
    dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]],
]:
    """Construct strictly causal feature matrices for train (<= max_train_year) and eval years."""
    clims: dict[str, dict[str, Any]] = {}
    X_tr: list[list[float]] = []
    yreg_tr: list[float] = []
    ycls_tr: list[int] = []
    meta_tr: list[dict[str, Any]] = []

    eval_buckets: dict[int, tuple[list[list[float]], list[float], list[int], list[dict[str, Any]]]] = {
        yr: ([], [], [], []) for yr in eval_years
    }

    for sid, series in sorted(stations.items()):
        clim = fit_station_climatology(
            series,
            max_train_year=max_train_year,
            min_train_year=TRAIN_MIN_YEAR,
            horizon_days=HORIZON_DAYS,
            low_water_quantile=LOW_WATER_QUANTILE,
        )
        clims[sid] = clim
        fut_min_q = compute_future_min_discharge(series.q, horizon_days=HORIZON_DAYS)
        log_q_p50 = float(clim["log_q_p50_train"])
        q_p50 = float(clim["q_p50_train"])
        q_crit = float(clim["q_crit_train"])
        norm_depth = float(station_normal_depth[sid])

        n = len(series.dates)
        for i in range(30, n - HORIZON_DAYS):
            if int(series.months[i]) not in OPEN_WATER_MONTHS:
                continue
            yr = int(series.years[i])
            if np.isnan(fut_min_q[i]):
                continue
            is_train = TRAIN_MIN_YEAR <= yr <= max_train_year and int(series.years[i + HORIZON_DAYS]) <= max_train_year
            is_eval = yr in eval_buckets
            if not (is_train or is_eval):
                continue

            feats = extract_feature_vector(series, i, clim)
            yreg = math.log1p(float(fut_min_q[i])) - log_q_p50
            ycls = 1 if float(fut_min_q[i]) < q_crit else 0
            meta = {
                "station_id": sid,
                "date": series.dates[i].isoformat(),
                "year": yr,
                "q_current": float(series.q[i]),
                "q_future_min_14d": float(fut_min_q[i]),
                "q_p50_train": q_p50,
                "q_crit_train": q_crit,
                "normal_depth_cm": norm_depth,
            }
            if is_train:
                X_tr.append(feats)
                yreg_tr.append(yreg)
                ycls_tr.append(ycls)
                meta_tr.append(meta)
            elif is_eval:
                bx, byr, byc, bm = eval_buckets[yr]
                bx.append(feats)
                byr.append(yreg)
                byc.append(ycls)
                bm.append(meta)

    eval_out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]] = {
        yr: (
            np.asarray(bx, dtype=np.float64),
            np.asarray(byr, dtype=np.float64),
            np.asarray(byc, dtype=np.int32),
            bm,
        )
        for yr, (bx, byr, byc, bm) in eval_buckets.items()
    }
    return (
        clims,
        np.asarray(X_tr, dtype=np.float64),
        np.asarray(yreg_tr, dtype=np.float64),
        np.asarray(ycls_tr, dtype=np.int32),
        meta_tr,
        eval_out,
    )


def _make_reg_candidates() -> dict[str, Any]:
    return {
        "ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=25.0))]),
        "gbr": GradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.04,
            n_estimators=150,
            subsample=0.8,
            min_samples_leaf=20,
            random_state=RANDOM_SEED,
        ),
        "hist_gbr": HistGradientBoostingRegressor(
            max_depth=4,
            learning_rate=0.04,
            max_iter=150,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=RANDOM_SEED,
        ),
    }


def _make_cls_candidates() -> dict[str, Any]:
    return {
        "logistic_regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(C=0.3, max_iter=1000))]
        ),
        "gbc": GradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.04,
            n_estimators=120,
            subsample=0.8,
            min_samples_leaf=20,
            random_state=RANDOM_SEED,
        ),
        "hist_gbc": HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.04,
            max_iter=120,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=RANDOM_SEED,
        ),
    }


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def _expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (prob >= edges[b]) & (prob < edges[b + 1])
        else:
            mask = (prob >= edges[b]) & (prob <= edges[b + 1])
        if np.any(mask):
            total += float(np.mean(mask)) * abs(float(np.mean(y_true[mask])) - float(np.mean(prob[mask])))
    return float(total)


def _calibrate_split_conformal_lower(
    q_lo_val: np.ndarray,
    y_val: np.ndarray,
    alpha: float,
) -> float:
    """Finite-sample split-conformal one-sided lower-bound shift calibrated STRICTLY on Val 2025."""
    scores = np.asarray(q_lo_val, dtype=np.float64) - np.asarray(y_val, dtype=np.float64)
    n = int(scores.size)
    if n == 0:
        return 0.0
    k = min(n, max(1, int(math.ceil((n + 1) * (1.0 - alpha)))))
    return float(np.sort(scores)[k - 1])


def _eval_regression(
    pred_rel: np.ndarray,
    y_true_rel: np.ndarray,
    metas: list[dict[str, Any]],
    q10_rel: np.ndarray | None = None,
    q90_rel: np.ndarray | None = None,
    p05_rel: np.ndarray | None = None,
    p02_rel: np.ndarray | None = None,
) -> dict[str, Any]:
    mae_log = float(mean_absolute_error(y_true_rel, pred_rel))
    rmse_log = float(root_mean_squared_error(y_true_rel, pred_rel))

    pred_q = np.empty(len(metas), dtype=np.float64)
    true_q = np.empty(len(metas), dtype=np.float64)
    pred_h = np.empty(len(metas), dtype=np.float64)
    true_h = np.empty(len(metas), dtype=np.float64)

    for idx, (pr, m) in enumerate(zip(pred_rel, metas)):
        q_p50 = m["q_p50_train"]
        lq_p50 = math.log1p(q_p50)
        pq = max(0.0, math.expm1(float(pr) + lq_p50))
        tq = float(m["q_future_min_14d"])
        pred_q[idx] = pq
        true_q[idx] = tq
        pred_h[idx] = discharge_to_depth_cm(pq, m["normal_depth_cm"], q_p50)
        true_h[idx] = discharge_to_depth_cm(tq, m["normal_depth_cm"], q_p50)

    denom_nse = float(np.sum((true_h - float(np.mean(true_h))) ** 2))
    nse_depth = (
        1.0 - float(np.sum((true_h - pred_h) ** 2)) / denom_nse
        if denom_nse > 1e-9
        else 0.0
    )

    out: dict[str, Any] = {
        "n_samples": len(metas),
        "mae_log_q": round(mae_log, 4),
        "rmse_log_q": round(rmse_log, 4),
        "mae_discharge_m3s": round(float(mean_absolute_error(true_q, pred_q)), 2),
        "rmse_discharge_m3s": round(float(root_mean_squared_error(true_q, pred_q)), 2),
        "mae_depth_cm": round(float(mean_absolute_error(true_h, pred_h)), 2),
        "rmse_depth_cm": round(float(root_mean_squared_error(true_h, pred_h)), 2),
        "nse_depth": round(nse_depth, 4),
        "pinball_p50": round(_pinball_loss(true_h, pred_h, 0.50), 2),
    }
    if q10_rel is not None and q90_rel is not None:
        lo = np.minimum(q10_rel, q90_rel)
        hi = np.maximum(q10_rel, q90_rel)
        cov = float(np.mean((y_true_rel >= lo) & (y_true_rel <= hi)))
        out["coverage_p10_p90"] = round(cov, 4)

        h_lo = np.empty(len(metas), dtype=np.float64)
        h_hi = np.empty(len(metas), dtype=np.float64)
        for idx, (lr, hr, m) in enumerate(zip(lo, hi, metas)):
            q_p50 = m["q_p50_train"]
            lq_p50 = math.log1p(q_p50)
            q_l = max(0.0, math.expm1(float(lr) + lq_p50))
            q_u = max(0.0, math.expm1(float(hr) + lq_p50))
            h_lo[idx] = discharge_to_depth_cm(q_l, m["normal_depth_cm"], q_p50)
            h_hi[idx] = discharge_to_depth_cm(q_u, m["normal_depth_cm"], q_p50)
        out["pinball_p10"] = round(_pinball_loss(true_h, h_lo, 0.10), 2)
        out["pinball_p90"] = round(_pinball_loss(true_h, h_hi, 0.90), 2)

    if p05_rel is not None:
        out["coverage_p05_lower"] = round(float(np.mean(y_true_rel >= p05_rel)), 4)
    if p02_rel is not None:
        out["coverage_p02_lower"] = round(float(np.mean(y_true_rel >= p02_rel)), 4)
    return out


def _eval_classification(prob: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    prob_clipped = np.clip(prob, 1e-6, 1.0 - 1e-6)
    pos_rate = float(np.mean(y_true))
    has_both = len(np.unique(y_true)) == 2
    return {
        "n_samples": int(len(y_true)),
        "positive_rate": round(pos_rate, 4),
        "roc_auc": round(float(roc_auc_score(y_true, prob_clipped)), 4) if has_both else None,
        "pr_auc": round(float(average_precision_score(y_true, prob_clipped)), 4) if has_both else None,
        "brier_score": round(float(brier_score_loss(y_true, prob_clipped)), 4),
        "ece_disruption": round(_expected_calibration_error(y_true, prob_clipped), 4),
    }


def _baseline_predictions(X: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute naive persistence & seasonal climatology predictions from causal features."""
    idx_lq0 = FEATURE_NAMES.index("log_q_rel_0")
    idx_doy_med = FEATURE_NAMES.index("doy_fut14_med_rel")
    idx_margin = FEATURE_NAMES.index("log_q_margin_to_crit")
    idx_doy_prior = FEATURE_NAMES.index("doy_disruption_prior")

    reg_base = {
        "naive_persistence": X[:, idx_lq0],
        "seasonal_climatology": X[:, idx_doy_med],
    }
    cls_base = {
        "naive_persistence": 1.0 / (1.0 + np.exp(2.0 * np.clip(X[:, idx_margin], -10.0, 10.0))),
        "seasonal_climatology": np.clip(X[:, idx_doy_prior], 0.01, 0.99),
    }
    return reg_base, cls_base


def _predict_reg_bundle(models: dict[str, Any], X: np.ndarray) -> dict[str, np.ndarray]:
    preds = {name: m.predict(X) for name, m in models.items()}
    preds["ensemble_ridge_hist_gbr"] = 0.5 * preds["ridge"] + 0.5 * preds["hist_gbr"]
    return preds


def _predict_cls_bundle(models: dict[str, Any], X: np.ndarray) -> dict[str, np.ndarray]:
    preds = {name: m.predict_proba(X)[:, 1] for name, m in models.items()}
    preds["ensemble_logreg_hist_gbc"] = 0.5 * preds["logistic_regression"] + 0.5 * preds["hist_gbc"]
    return preds


def _load_ml_v3_reference_summary() -> dict[str, Any] | None:
    """Load compact ML v3 serving & GloFAS 2026 metrics for side-by-side comparison."""
    metrics_path = ARTIFACTS_DIR / "metrics_report.json"
    serving_path = ARTIFACTS_DIR / "serving_eval_2026.json"
    if not metrics_path.is_file():
        return None
    rep = json.loads(metrics_path.read_text(encoding="utf-8"))
    daily = (rep.get("layers") or {}).get("daily") or {}
    t26 = daily.get("test_2026_glofas") or {}
    out: dict[str, Any] = {
        "model_name": "ML v3 (pure-sklearn HistGBR by_river + causal per-segment quantile calibration)",
        "test_2026_glofas_n": t26.get("n"),
        "test_2026_glofas_pinball_mean_log_q": round(float(t26["pinball_mean"]), 4) if "pinball_mean" in t26 else None,
        "test_2026_glofas_mae_p50_log_q": round(float(t26["mae_p50"]), 4) if "mae_p50" in t26 else None,
        "test_2026_glofas_coverage_p05": round(float(t26["coverage"]["0.05"]), 4) if "coverage" in t26 else None,
        "test_2026_glofas_coverage_p10": round(float(t26["coverage"]["0.1"]), 4) if "coverage" in t26 else None,
    }
    if serving_path.is_file():
        srv = json.loads(serving_path.read_text(encoding="utf-8"))
        aug = srv.get("aug_sep") or {}
        if aug:
            out["serving_aug_sep_n"] = aug.get("n")
            out["serving_aug_sep_mae_p50_cm"] = aug.get("mae_p50_cm")
            out["serving_aug_sep_bias_p50_cm"] = aug.get("bias_p50_cm")
            out["serving_aug_sep_coverage_p05"] = (aug.get("coverage") or {}).get("p05")
            out["serving_aug_sep_coverage_p10"] = (aug.get("coverage") or {}).get("p10")
            out["serving_aug_sep_pinball_p10_cm"] = (aug.get("pinball_cm") or {}).get("p10")
    return out


def _subsample_chronological_deterministic(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic, leakage-free uniform subsampling over training rows."""
    n = int(len(y))
    cap = max(1, int(max_samples))
    if n <= cap:
        idx = np.arange(n, dtype=np.int64)
    else:
        idx = np.linspace(0, n - 1, cap, dtype=np.int64)
    return X[idx], y[idx], idx


def _build_gpr_kernel() -> Any:
    return (
        ConstantKernel(1.0, (1e-2, 1e2))
        * RBF(length_scale=10.0, length_scale_bounds=(0.1, 1e3))
        + WhiteKernel(noise_level=0.2, noise_level_bounds=(1e-4, 5.0))
    )


def _compute_depth_intervals(
    mu_rel: np.ndarray,
    std_rel: np.ndarray,
    metas: list[dict[str, Any]],
) -> tuple[float, float]:
    """Compute mean depth-space 95% PI width and one-sided p05 safety margin in cm."""
    widths_cm: list[float] = []
    margins_cm: list[float] = []
    for mu_i, sd_i, m in zip(mu_rel, std_rel, metas):
        q_p50 = float(m["q_p50_train"])
        lq_p50 = math.log1p(q_p50)
        nrm = float(m["normal_depth_cm"])

        q_mid = max(0.0, math.expm1(float(mu_i) + lq_p50))
        q_lo95 = max(0.0, math.expm1(float(mu_i - Z_95_TWO_SIDED * sd_i) + lq_p50))
        q_hi95 = max(0.0, math.expm1(float(mu_i + Z_95_TWO_SIDED * sd_i) + lq_p50))
        q_p05 = max(0.0, math.expm1(float(mu_i - Z_05_ONE_SIDED * sd_i) + lq_p50))

        h_mid = discharge_to_depth_cm(q_mid, nrm, q_p50)
        h_lo95 = discharge_to_depth_cm(q_lo95, nrm, q_p50)
        h_hi95 = discharge_to_depth_cm(q_hi95, nrm, q_p50)
        h_p05 = discharge_to_depth_cm(q_p05, nrm, q_p50)

        widths_cm.append(max(0.0, h_hi95 - h_lo95))
        margins_cm.append(max(0.0, h_mid - h_p05))

    mean_w = float(np.mean(widths_cm)) if widths_cm else 0.0
    mean_m = float(np.mean(margins_cm)) if margins_cm else 0.0
    return mean_w, mean_m


def _evaluate_gpr_regions(
    mu_rel: np.ndarray,
    std_rel: np.ndarray,
    y_true_rel: np.ndarray,
    metas: list[dict[str, Any]],
    region_groups: dict[str, list[str]],
    conformal_shift: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate GPR point & uncertainty metrics per region (Yakutia, Evenkia) and overall."""
    p05_raw = mu_rel - Z_05_ONE_SIDED * std_rel
    p05_conf = (p05_raw - float(conformal_shift)) if conformal_shift is not None else None
    lo95 = mu_rel - Z_95_TWO_SIDED * std_rel
    hi95 = mu_rel + Z_95_TWO_SIDED * std_rel

    groups = {**region_groups, "overall": sorted({m["station_id"] for m in metas})}
    out: dict[str, dict[str, Any]] = {}

    for gname, sids in groups.items():
        sid_set = set(sids)
        idxs = [i for i, m in enumerate(metas) if m["station_id"] in sid_set]
        if not idxs:
            continue
        sub_m = [metas[i] for i in idxs]
        mu_g = mu_rel[idxs]
        sd_g = std_rel[idxs]
        y_g = y_true_rel[idxs]

        reg = _eval_regression(
            mu_g,
            y_g,
            sub_m,
            q10_rel=mu_g - 1.2815515655446004 * sd_g,
            q90_rel=mu_g + 1.2815515655446004 * sd_g,
            p05_rel=p05_raw[idxs],
        )
        pi95_cov = float(np.mean((y_g >= lo95[idxs]) & (y_g <= hi95[idxs])))
        pi95_w_log_q = float(np.mean(2.0 * Z_95_TWO_SIDED * sd_g))
        pi95_w_cm, p05_margin_cm = _compute_depth_intervals(mu_g, sd_g, sub_m)

        entry: dict[str, Any] = {
            "n_samples": int(reg["n_samples"]),
            "stations": sorted(sid_set),
            "mae_depth_cm": reg["mae_depth_cm"],
            "rmse_depth_cm": reg["rmse_depth_cm"],
            "mae_log_q": reg["mae_log_q"],
            "rmse_log_q": reg["rmse_log_q"],
            "mae_discharge_m3s": reg["mae_discharge_m3s"],
            "nse_depth": reg["nse_depth"],
            "p05_coverage": reg["coverage_p05_lower"],
            "pi95_coverage": round(pi95_cov, 4),
            "coverage_p10_p90": reg.get("coverage_p10_p90"),
            "mean_sigma": round(float(np.mean(sd_g)), 4),
            "min_sigma": round(float(np.min(sd_g)), 4),
            "max_sigma": round(float(np.max(sd_g)), 4),
            "mean_pi95_width_log_q": round(pi95_w_log_q, 4),
            "mean_pi95_width_depth_cm": round(pi95_w_cm, 2),
            "mean_p05_margin_depth_cm": round(p05_margin_cm, 2),
        }
        if p05_conf is not None:
            entry["conformalized_p05_coverage"] = round(float(np.mean(y_g >= p05_conf[idxs])), 4)
        out[gname] = entry
    return out


def _fit_and_eval_gpr_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    meta_test: list[dict[str, Any]],
    region_groups: dict[str, list[str]],
    max_train_samples: int,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit scaled GPR (ConstantKernel * RBF + WhiteKernel) and evaluate cleanly."""
    X_sub, y_sub, _ = _subsample_chronological_deterministic(X_train, y_train, max_samples=max_train_samples)

    t_fit0 = time.perf_counter()
    scaler = StandardScaler().fit(X_sub)
    X_sub_s = scaler.transform(X_sub)
    gpr = GaussianProcessRegressor(
        kernel=_build_gpr_kernel(),
        normalize_y=True,
        n_restarts_optimizer=0,
        random_state=RANDOM_SEED,
    )
    gpr.fit(X_sub_s, y_sub)
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    conformal_shift: float | None = None
    if X_val is not None and y_val is not None and len(y_val) > 0:
        mu_val, std_val = gpr.predict(scaler.transform(X_val), return_std=True)
        p05_val_raw = mu_val - Z_05_ONE_SIDED * std_val
        conformal_shift = _calibrate_split_conformal_lower(p05_val_raw, y_val, alpha=0.05)

    t_pred0 = time.perf_counter()
    mu_test, std_test = gpr.predict(scaler.transform(X_test), return_std=True)
    predict_ms = (time.perf_counter() - t_pred0) * 1000.0

    n_test = int(len(y_test))
    latency_per_sample = predict_ms / max(1, n_test)
    kernel_str = str(gpr.kernel_)
    lml = float(gpr.log_marginal_likelihood_value_)

    regions_metrics = _evaluate_gpr_regions(
        mu_rel=mu_test,
        std_rel=std_test,
        y_true_rel=y_test,
        metas=meta_test,
        region_groups=region_groups,
        conformal_shift=conformal_shift,
    )

    return {
        "n_train_total": int(len(y_train)),
        "n_train_used": int(len(y_sub)),
        "n_val": int(len(y_val)) if y_val is not None else 0,
        "n_test": n_test,
        "fitted_kernel_str": kernel_str,
        "kernel_fitted": kernel_str,
        "log_marginal_likelihood": round(lml, 4),
        "conformal_p05_shift_log_q": round(float(conformal_shift), 4) if conformal_shift is not None else None,
        "fit_ms": round(fit_ms, 2),
        "predict_ms": round(predict_ms, 3),
        "latency_ms_per_sample": round(latency_per_sample, 4),
        "regions": regions_metrics,
        **{rid: regions_metrics.get(rid) for rid in region_groups},
        "overall": regions_metrics.get("overall"),
    }


def _run_production_ensemble_reference(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    meta_test: list[dict[str, Any]],
    region_groups: dict[str, list[str]],
) -> dict[str, Any]:
    """Run exact production Ridge + HistGBR + CQR p05 reference with wall-clock timing."""
    t_fit0 = time.perf_counter()
    m_ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=25.0))]).fit(X_tr, y_tr)
    m_hgbr = HistGradientBoostingRegressor(
        max_depth=4,
        learning_rate=0.04,
        max_iter=150,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=RANDOM_SEED,
    ).fit(X_tr, y_tr)
    m_q10 = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.10,
        max_depth=4,
        learning_rate=0.04,
        max_iter=150,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=RANDOM_SEED,
    ).fit(X_tr, y_tr)
    m_q90 = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.90,
        max_depth=4,
        learning_rate=0.04,
        max_iter=150,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=RANDOM_SEED,
    ).fit(X_tr, y_tr)
    val_lo = np.minimum(m_q10.predict(X_val), m_q90.predict(X_val))
    cqr_shift = _calibrate_split_conformal_lower(val_lo, y_val, alpha=0.05)
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    t_pred0 = time.perf_counter()
    pred_t = 0.5 * m_ridge.predict(X_test) + 0.5 * m_hgbr.predict(X_test)
    q10_t = m_q10.predict(X_test)
    q90_t = m_q90.predict(X_test)
    p05_t = np.minimum(q10_t, q90_t) - cqr_shift
    predict_ms = (time.perf_counter() - t_pred0) * 1000.0

    groups = {**region_groups, "overall": sorted({m["station_id"] for m in meta_test})}
    regions_out: dict[str, Any] = {}
    for gname, sids in groups.items():
        sid_set = set(sids)
        idxs = [i for i, m in enumerate(meta_test) if m["station_id"] in sid_set]
        if not idxs:
            continue
        r = _eval_regression(
            pred_t[idxs],
            y_test[idxs],
            [meta_test[i] for i in idxs],
            q10_rel=q10_t[idxs],
            q90_rel=q90_t[idxs],
            p05_rel=p05_t[idxs],
        )
        regions_out[gname] = {
            "n_samples": r["n_samples"],
            "mae_depth_cm": r["mae_depth_cm"],
            "rmse_depth_cm": r["rmse_depth_cm"],
            "mae_log_q": r["mae_log_q"],
            "rmse_log_q": r["rmse_log_q"],
            "nse_depth": r["nse_depth"],
            "p05_coverage": r["coverage_p05_lower"],
            "coverage_p10_p90": r["coverage_p10_p90"],
        }

    return {
        "model_name": "Production Ensemble (Ridge + HistGBR + Split-Conformal CQR p05)",
        "n_train_used": int(len(y_tr)),
        "fit_ms": round(fit_ms, 2),
        "predict_ms": round(predict_ms, 3),
        "latency_ms_per_sample": round(predict_ms / max(1, len(y_test)), 4),
        "regions": regions_out,
    }


def run_gpr_benchmark(max_train_samples: int = DEFAULT_MAX_TRAIN_SAMPLES) -> dict[str, Any]:
    """Run leak-free walk-forward GPR (ConstantKernel * RBF + WhiteKernel) benchmark on 2026 holdout."""
    t_total0 = time.perf_counter()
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

    # 1. Primary split: Train <= 2024, Val 2025, Holdout Test 2026 (matches ml/train_forecast.py)
    _, X_tr24, y_tr24, _, _, ev24 = _build_split_matrices(
        stations,
        station_normal_depth,
        max_train_year=TRAIN_MAX_YEAR,
        eval_years=[VAL_YEAR, TEST_YEAR],
    )
    X_val25, y_val25, _, _ = ev24[VAL_YEAR]
    X_tst26, y_tst26, _, m_tst26 = ev24[TEST_YEAR]

    primary = _fit_and_eval_gpr_split(
        X_train=X_tr24,
        y_train=y_tr24,
        X_test=X_tst26,
        y_test=y_tst26,
        meta_test=m_tst26,
        region_groups=region_groups,
        max_train_samples=max_train_samples,
        X_val=X_val25,
        y_val=y_val25,
    )

    # 2. Expanding split: Train <= 2025, Holdout Test 2026 (strict zero-leakage)
    _, X_tr25, y_tr25, _, _, ev25 = _build_split_matrices(
        stations,
        station_normal_depth,
        max_train_year=VAL_YEAR,
        eval_years=[TEST_YEAR],
    )
    X_tst26_exp, y_tst26_exp, _, m_tst26_exp = ev25[TEST_YEAR]

    expanding = _fit_and_eval_gpr_split(
        X_train=X_tr25,
        y_train=y_tr25,
        X_test=X_tst26_exp,
        y_test=y_tst26_exp,
        meta_test=m_tst26_exp,
        region_groups=region_groups,
        max_train_samples=max_train_samples,
        X_val=None,
        y_val=None,
    )

    # 3. Direct reference timing & accuracy for Production Ensemble on identical primary split
    prod_ref = _run_production_ensemble_reference(
        X_tr=X_tr24,
        y_tr=y_tr24,
        X_val=X_val25,
        y_val=y_val25,
        X_test=X_tst26,
        y_test=y_tst26,
        meta_test=m_tst26,
        region_groups=region_groups,
    )

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    return {
        "provenance": "MODEL",
        "model_name": "GaussianProcessRegressor (ConstantKernel * RBF + WhiteKernel)",
        "kernel_spec": "ConstantKernel(1.0) * RBF(length_scale=10.0) + WhiteKernel(noise_level=0.2)",
        "subsampling_method": "deterministic_uniform_chronological_stride",
        "random_seed": RANDOM_SEED,
        "max_train_samples": int(max_train_samples),
        "primary_split_name": "train_2015_2024_val_2025_test_2026",
        # Top-level primary split metrics for convenient direct access
        "n_train_total": primary["n_train_total"],
        "n_train_used": primary["n_train_used"],
        "n_val": primary["n_val"],
        "n_test": primary["n_test"],
        "fitted_kernel_str": primary["fitted_kernel_str"],
        "kernel_fitted": primary["kernel_fitted"],
        "log_marginal_likelihood": primary["log_marginal_likelihood"],
        "conformal_p05_shift_log_q": primary["conformal_p05_shift_log_q"],
        "fit_ms": primary["fit_ms"],
        "predict_ms": primary["predict_ms"],
        "latency_ms_per_sample": primary["latency_ms_per_sample"],
        "regions": primary["regions"],
        **{rid: primary["regions"].get(rid) for rid in region_groups},
        "overall": primary["overall"],
        # Full breakdown for both chronological splits + production ensemble reference + ML v3 summary
        "primary_split_train_le_2024": primary,
        "expanding_split_train_le_2025": expanding,
        "production_ensemble_reference_2026": prod_ref,
        "ml_v3_reference_2026": _load_ml_v3_reference_summary(),
        "zero_leakage_guarantees": [
            "All station climatologies (Q_p50, Q_crit, DOY stats) and StandardScaler fitted strictly on train years only.",
            "34 causal features use observations <= t; target is 14-day future minimum discharge over [t+1..t+14].",
            "Split-conformal p05 shift for GPR calibrated strictly on Val 2025 residuals (zero 2026 peeking).",
            "Deterministic uniform chronological subsampling (np.linspace) guarantees reproducibility and O(N^3) tractability.",
        ],
        "total_benchmark_ms": round(total_ms, 2),
    }


if __name__ == "__main__":
    res = run_gpr_benchmark()
    print(
        json.dumps(
            {
                "primary_split": {
                    "n_train_used": res["n_train_used"],
                    "fitted_kernel_str": res["fitted_kernel_str"],
                    "log_marginal_likelihood": res["log_marginal_likelihood"],
                    "fit_ms": res["fit_ms"],
                    "predict_ms": res["predict_ms"],
                    "latency_ms_per_sample": res["latency_ms_per_sample"],
                    "regions": res["regions"],
                },
                "expanding_train_le_2025": {
                    "n_train_used": res["expanding_split_train_le_2025"]["n_train_used"],
                    "fitted_kernel_str": res["expanding_split_train_le_2025"]["fitted_kernel_str"],
                    "fit_ms": res["expanding_split_train_le_2025"]["fit_ms"],
                    "predict_ms": res["expanding_split_train_le_2025"]["predict_ms"],
                    "regions": res["expanding_split_train_le_2025"]["regions"],
                },
                "production_ensemble_ref": res["production_ensemble_reference_2026"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
