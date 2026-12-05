"""Walk-forward ML training pipeline for multi-region Arctic river navigation forecasting.

Trains and evaluates real scikit-learn models on 2015-2026 Open-Meteo Flood (GloFAS v4) +
Open-Meteo Archive (ERA5) station caches under ``data/raw_cache/``:
- Strict chronological split with ZERO data leakage (open-water season Jun 1 - Sep 30, horizon = 14d):
  * Train: 2015-2024 (all climatologies, basin medians Q_p50, low-water thresholds Q_crit = Q_p20,
    scalers, and model weights fitted STRICTLY on 2015-2024).
  * Validation: 2025 (used for model comparison & selection between Ridge, GBR, HistGBR, and ensemble).
  * Test (Holdout): 2026 (evaluated ONCE after selection; zero tuning on 2026).
- Expanding-window walk-forward CV across 2021..2025 (5 annual folds) also computed and logged.
- Compares every ML candidate against Naive Persistence and Seasonal Climatology baselines.
- Saves compact trained artifact ``ml/artifacts/hydro_forecast_bundle.joblib`` and real computed
  metrics ``ml/artifacts/metrics_walkforward.json`` for 100% offline inference.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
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

from ml.data_health import (
    compute_cusum_at_climatology_checkpoint,
    evaluate_cusum_historical_seasons,
)
from ml.features import (
    ALERT_THRESHOLD,
    FEATURE_NAMES,
    HORIZON_DAYS,
    LOW_WATER_QUANTILE,
    RATING_CURVE_EXPONENT,
    StationSeries,
    compute_future_min_discharge,
    discharge_to_depth_cm,
    extract_feature_vector,
    fit_station_climatology,
    load_station_series,
    predict_ice_calendar_for_year,
    resolve_station_for_node,
)
from ml.fetch_open_data import STATIONS, validate_station_csv

RAW_CACHE_DIR = ROOT_DIR / "data" / "raw_cache"
REGIONS_PATH = ROOT_DIR / "data" / "regions_2026.json"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"

TRAIN_MIN_YEAR = 2015
TRAIN_MAX_YEAR = 2024
VAL_YEAR = 2025
TEST_YEAR = 2026
WALK_FORWARD_VAL_YEARS = [2021, 2022, 2023, 2024, 2025]
OPEN_WATER_MONTHS = (6, 7, 8, 9)


def _discover_stations_and_regions() -> tuple[
    dict[str, StationSeries],
    dict[str, tuple[float, float]],
    dict[str, float],
    list[dict[str, Any]],
]:
    """Dynamically load cached stations and region registry without hardcoding any single region."""
    csv_files = sorted(RAW_CACHE_DIR.glob("*_2015_2026.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *_2015_2026.csv caches found in {RAW_CACHE_DIR}")

    regions_payload = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    regions = regions_payload.get("regions", [])

    # Build station coordinate lookup from STATIONS + regions_2026.json nodes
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
        validate_station_csv(csv_path)
        series = load_station_series(csv_path)
        stations[series.station_id] = series

    # Keep only coordinates of actually cached stations
    cached_coords = {sid: station_coords[sid] for sid in stations if sid in station_coords}

    # Derive each station's reference passport normal_depth_cm dynamically from closest region node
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
    """Construct causal feature matrices for train (<= max_train_year) and each eval year."""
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
            random_state=42,
        ),
        "hist_gbr": HistGradientBoostingRegressor(
            max_depth=4,
            learning_rate=0.04,
            max_iter=150,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=42,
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
            random_state=42,
        ),
        "hist_gbc": HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.04,
            max_iter=120,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=42,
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


def _evaluate_by_group(
    pred_rel: np.ndarray,
    yreg: np.ndarray,
    prob: np.ndarray,
    ycls: np.ndarray,
    metas: list[dict[str, Any]],
    q10_rel: np.ndarray,
    q90_rel: np.ndarray,
    group_map: dict[str, list[str]],
    p05_rel: np.ndarray | None = None,
    p02_rel: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate regression + classification metrics for arbitrary groups of station_ids."""
    out: dict[str, dict[str, Any]] = {}
    for gname, sids in group_map.items():
        sid_set = set(sids)
        idxs = [i for i, m in enumerate(metas) if m["station_id"] in sid_set]
        if not idxs:
            continue
        sub_metas = [metas[i] for i in idxs]
        out[gname] = {
            "stations": sorted(sid_set),
            "regression": _eval_regression(
                pred_rel[idxs],
                yreg[idxs],
                sub_metas,
                q10_rel=q10_rel[idxs],
                q90_rel=q90_rel[idxs],
                p05_rel=p05_rel[idxs] if p05_rel is not None else None,
                p02_rel=p02_rel[idxs] if p02_rel is not None else None,
            ),
            "classification": _eval_classification(prob[idxs], ycls[idxs]),
        }
    return out


def _compute_region_lead_warning_2026(
    regions: list[dict[str, Any]],
    region_groups: dict[str, list[str]],
    stations: dict[str, StationSeries],
    clims: dict[str, dict[str, Any]],
    cls_models: dict[str, Any],
    selected_cls_name: str,
    alert_threshold: float = ALERT_THRESHOLD,
    eval_year: int = TEST_YEAR,
) -> dict[str, dict[str, Any]]:
    """Strict causal walk-forward daily scoring on summer ``eval_year`` to compute lead warning days.

    Uses ONLY models and basin climatologies fitted on train <= 2024 (zero data leakage).
    100% region-agnostic: iterates dynamically over ``regions`` from ``data/regions_2026.json``.
    """
    out: dict[str, dict[str, Any]] = {}
    for reg in regions:
        rid = str(reg["region_id"])
        sids = region_groups.get(rid, [])
        if not sids:
            continue

        hist = reg.get("historical_2026", {})
        hist_disruption_str = hist.get("disruption_date")
        hist_disruption_dt = date.fromisoformat(str(hist_disruption_str)) if hist_disruption_str else None
        disruption_type = str(hist.get("disruption_type", "summer_low_water"))
        freeze_str = hist.get("freeze_up_date")
        freeze_dt = date.fromisoformat(str(freeze_str)) if freeze_str else None

        station_details: dict[str, dict[str, Any]] = {}
        first_alerts: list[date] = []
        hydro_onsets: list[date] = []
        hydro_troughs: list[date] = []
        paired_leads_onset: list[int] = []
        paired_leads_trough: list[int] = []
        cusum_trigger_dates: list[date] = []
        cusum_hist_by_year: dict[int, dict[str, bool]] = {}
        total_fp = 0
        total_neg = 0
        total_tp = 0
        total_pos = 0

        for sid in sids:
            series = stations.get(sid)
            clim = clims.get(sid)
            if series is None or clim is None:
                continue
            fut_min_q = compute_future_min_discharge(series.q, horizon_days=HORIZON_DAYS)
            q_crit = float(clim["q_crit_train"])

            idxs = [
                i
                for i in range(30, len(series.dates))
                if int(series.years[i]) == eval_year and int(series.months[i]) in OPEN_WATER_MONTHS
            ]
            if not idxs:
                continue

            X_days = np.asarray([extract_feature_vector(series, i, clim) for i in idxs], dtype=np.float64)
            probs = _predict_cls_bundle(cls_models, X_days)[selected_cls_name]

            st_first_alert: date | None = None
            st_first_alert_prob: float | None = None
            st_hydro_onset: date | None = None
            st_min_q = float("inf")
            st_trough_dt: date | None = None
            st_fp = 0
            st_neg = 0
            st_tp = 0
            st_pos = 0

            for _pos_idx, (i, prob) in enumerate(zip(idxs, probs)):
                dt = series.dates[i]
                q_val = float(series.q[i])
                p_val = float(prob)
                if q_val < st_min_q:
                    st_min_q = q_val
                    st_trough_dt = dt
                if st_hydro_onset is None and q_val < q_crit:
                    st_hydro_onset = dt
                if st_first_alert is None and p_val >= alert_threshold:
                    st_first_alert = dt
                    st_first_alert_prob = round(p_val, 4)

                if not np.isnan(fut_min_q[i]):
                    y_true = 1 if float(fut_min_q[i]) < q_crit else 0
                    if y_true == 1:
                        st_pos += 1
                        if p_val >= alert_threshold:
                            st_tp += 1
                    else:
                        st_neg += 1
                        if p_val >= alert_threshold:
                            st_fp += 1

            # Causal two-sided Page CUSUM strictly anchored on train-climatology freeze-up - 30d
            # (ZERO 2026 fact-date anchoring!) + full 2015..2025 historical season backtest
            cusum_res = compute_cusum_at_climatology_checkpoint(
                series=series,
                clim=clim,
                year=eval_year,
                days_before_freeze=30,
            )
            st_cusum_str = cusum_res.get("cusum_trigger_date")
            if st_cusum_str:
                cusum_trigger_dates.append(date.fromisoformat(str(st_cusum_str)))

            st_cusum_hist = evaluate_cusum_historical_seasons(
                series=series,
                clim=clim,
                years=range(TRAIN_MIN_YEAR, eval_year),
                days_before_freeze=30,
            )
            for row in st_cusum_hist["per_year"]:
                yr = int(row["year"])
                slot = cusum_hist_by_year.setdefault(yr, {"triggered": False, "drought": False})
                if row["cusum_early_drop_signal"]:
                    slot["triggered"] = True
                if row["had_hydro_drought"]:
                    slot["drought"] = True

            st_lead_onset = (
                int((st_hydro_onset - st_first_alert).days)
                if (st_hydro_onset and st_first_alert)
                else None
            )
            st_lead_trough = (
                max(0, int((st_trough_dt - st_first_alert).days))
                if (st_trough_dt and st_first_alert)
                else None
            )

            if st_first_alert is not None:
                first_alerts.append(st_first_alert)
            if st_hydro_onset is not None:
                hydro_onsets.append(st_hydro_onset)
            if st_trough_dt is not None:
                hydro_troughs.append(st_trough_dt)
            if st_lead_onset is not None:
                paired_leads_onset.append(st_lead_onset)
            if st_lead_trough is not None:
                paired_leads_trough.append(st_lead_trough)

            total_fp += st_fp
            total_neg += st_neg
            total_tp += st_tp
            total_pos += st_pos

            station_details[sid] = {
                "first_alert_date": st_first_alert.isoformat() if st_first_alert else None,
                "first_alert_probability": st_first_alert_prob,
                "cusum_early_drop_date": st_cusum_str,
                "cusum_checkpoint_date": cusum_res.get("checkpoint_date"),
                "cusum_historical_trigger_rate_2015_2025": st_cusum_hist["trigger_rate"],
                "cusum_historical_triggered_2015_2025": st_cusum_hist["seasons_triggered"],
                "cusum_historical_seasons_2015_2025": st_cusum_hist["seasons_total"],
                "hydro_onset_date": st_hydro_onset.isoformat() if st_hydro_onset else None,
                "hydro_trough_date": st_trough_dt.isoformat() if st_trough_dt else None,
                "min_summer_discharge_m3s": round(st_min_q, 1) if math.isfinite(st_min_q) else None,
                "lead_days_to_hydro_onset": st_lead_onset,
                "lead_days_to_hydro_trough": st_lead_trough,
                "summer_false_alarm_rate": round(st_fp / max(1, st_neg), 4),
            }

        # Strict per-station pairing (median of within-station leads; zero cross-station min/max inflation)
        reg_first_alert = min(first_alerts) if first_alerts else None
        reg_hydro_onset = min(hydro_onsets) if hydro_onsets else None
        reg_hydro_trough = max(hydro_troughs) if hydro_troughs else None
        reg_cusum_dt = min(cusum_trigger_dates) if cusum_trigger_dates else None
        far = round(total_fp / max(1, total_neg), 4)
        tpr = round(total_tp / max(1, total_pos), 4)

        hist_years_sorted = sorted(cusum_hist_by_year.keys())
        cusum_hist_total = len(hist_years_sorted)
        cusum_hist_triggered = sum(1 for y in hist_years_sorted if cusum_hist_by_year[y]["triggered"])
        cusum_hist_rate = round(cusum_hist_triggered / max(1, cusum_hist_total), 4)
        cusum_non_drought_yrs = [y for y in hist_years_sorted if not cusum_hist_by_year[y]["drought"]]
        cusum_non_drought_fp = sum(1 for y in cusum_non_drought_yrs if cusum_hist_by_year[y]["triggered"])
        cusum_non_drought_far = (
            round(cusum_non_drought_fp / len(cusum_non_drought_yrs), 4)
            if cusum_non_drought_yrs
            else None
        )
        cusum_anchor_method = "train_climatology_freeze_minus_30d"

        lead_to_trough = (
            int(round(float(np.median(paired_leads_trough))))
            if paired_leads_trough
            else None
        )
        lead_to_onset = (
            int(round(float(np.median(paired_leads_onset))))
            if paired_leads_onset
            else None
        )
        lead_to_hist = (
            int((hist_disruption_dt - reg_first_alert).days)
            if (hist_disruption_dt and reg_first_alert)
            else None
        )
        cusum_lead_to_hist = (
            int((hist_disruption_dt - reg_cusum_dt).days)
            if (hist_disruption_dt and reg_cusum_dt)
            else None
        )
        lead_to_freeze = (
            int((freeze_dt - reg_first_alert).days)
            if (freeze_dt and reg_first_alert)
            else None
        )

        # Uniform hydrological peak definition across all regions: observed summer min-Q trough
        crisis_peak_dt = reg_hydro_trough or hist_disruption_dt
        computed_lead = lead_to_trough if lead_to_trough is not None else 0

        cusum_far_detail = (
            f" (в незасушливых сезонах: {cusum_non_drought_fp}/{len(cusum_non_drought_yrs)}, "
            f"FAR={cusum_non_drought_far * 100:.0f}%)"
            if cusum_non_drought_far is not None
            else ""
        )
        cusum_note_ru = (
            f"Page CUSUM (якорь — климатологический ледостав 2015–2024 минус 30 сут, без утечки факта 2026) "
            f"детектирует гидрологический спад стока, а НЕ синоптические штормы; "
            f"на истории 2015–2025 сработал в {cusum_hist_triggered} из {cusum_hist_total} летних сезонов "
            f"({cusum_hist_rate * 100:.1f}%){cusum_far_detail}"
            + (
                f"; в 2026 г. — {reg_cusum_dt.isoformat()} (вспомогательный сигнал спада стока)."
                if reg_cusum_dt
                else "; в 2026 г. порог не превышен."
            )
        )

        if reg_first_alert and crisis_peak_dt:
            if disruption_type == "storm_shoaling" and hist_disruption_dt and reg_first_alert > hist_disruption_dt:
                cusum_part = (
                    f"Вспомогательный гидродетектор CUSUM сработал на летнем спаде стока {reg_cusum_dt.isoformat()} "
                    f"(на истории 2015–2025 срабатывает в {cusum_hist_triggered}/{cusum_hist_total} сезонов, "
                    f"синоптические штормы не прогнозирует), а "
                    if reg_cusum_dt
                    else ""
                )
                note_ru = (
                    f"Шторм {hist_disruption_dt.isoformat()} — синоптический удар (предел прогноза циклонов 3–5 сут, "
                    f"гидромодель не предсказывает шторм за 14 сут); {cusum_part}"
                    f"ML-модель P≥{alert_threshold:.2f} выдала сигнал {reg_first_alert.isoformat()} — "
                    f"за {lead_to_onset} сут (медиана по станциям) до перехода Q<Q_p20 и за {computed_lead} сут "
                    f"до осеннего минимума глубин {crisis_peak_dt.isoformat()} (FAR={far * 100:.1f}%)."
                )
            else:
                cusum_part = (
                    f" Вспомогательный CUSUM подтвердил спад стока {reg_cusum_dt.isoformat()} "
                    f"(историческая частота 2015–2025: {cusum_hist_triggered}/{cusum_hist_total} сезонов)."
                    if reg_cusum_dt
                    else ""
                )
                note_ru = (
                    f"Первый устойчивый гидрологический сигнал P≥{alert_threshold:.2f} — {reg_first_alert.isoformat()}: "
                    f"за {lead_to_onset} сут до перехода Q<Q_p20 ({reg_hydro_onset.isoformat() if reg_hydro_onset else '—'}), "
                    f"за {computed_lead} сут до минимума стока ({crisis_peak_dt.isoformat()})"
                    + (
                        f" и за {lead_to_hist} сут до фактического срыва навигации ({hist_disruption_dt.isoformat()})"
                        if (lead_to_hist is not None and lead_to_hist >= 0 and hist_disruption_dt)
                        else ""
                    )
                    + f"; летний FAR={far * 100:.1f}%.{cusum_part}"
                )
        else:
            note_ru = "Порог тревоги не превышен в открытую навигацию."

        out[rid] = {
            "alert_threshold": alert_threshold,
            "pairing_method": "per_station_median",
            "first_alert_date": reg_first_alert.isoformat() if reg_first_alert else None,
            "cusum_early_drop_date": reg_cusum_dt.isoformat() if reg_cusum_dt else None,
            "cusum_lead_days_to_historical_disruption": cusum_lead_to_hist,
            "cusum_anchor_method": cusum_anchor_method,
            "cusum_historical_seasons_2015_2025": cusum_hist_total,
            "cusum_historical_triggered_2015_2025": cusum_hist_triggered,
            "cusum_historical_trigger_rate_2015_2025": cusum_hist_rate,
            "cusum_non_drought_seasons_2015_2025": len(cusum_non_drought_yrs),
            "cusum_non_drought_false_triggers_2015_2025": cusum_non_drought_fp,
            "cusum_non_drought_far_2015_2025": cusum_non_drought_far,
            "cusum_note_ru": cusum_note_ru,
            "crisis_peak_date": crisis_peak_dt.isoformat() if crisis_peak_dt else None,
            "hydro_onset_date": reg_hydro_onset.isoformat() if reg_hydro_onset else None,
            "hydro_trough_date": reg_hydro_trough.isoformat() if reg_hydro_trough else None,
            "historical_disruption_date": hist_disruption_dt.isoformat() if hist_disruption_dt else None,
            "computed_lead_warning_days": computed_lead,
            "lead_days_to_hydro_onset": lead_to_onset,
            "lead_days_to_hydro_trough": lead_to_trough,
            "lead_days_to_historical_disruption": lead_to_hist,
            "lead_days_to_freeze_up": lead_to_freeze,
            "summer_false_alarm_rate": far,
            "summer_recall_at_threshold": tpr,
            "lead_warning_note_ru": note_ru,
            "stations": station_details,
            "provenance": "MODEL",
        }
    return out


def _compute_region_ice_calendars(
    regions: list[dict[str, Any]],
    region_groups: dict[str, list[str]],
    clims: dict[str, dict[str, Any]],
    target_year: int = TEST_YEAR,
) -> dict[str, dict[str, Any]]:
    """Compute strictly train-calibrated ERA5/Stefan climatological ice calendar per region."""
    out: dict[str, dict[str, Any]] = {}
    for reg in regions:
        rid = str(reg["region_id"])
        sids = region_groups.get(rid, [])
        if not sids:
            continue
        hist = reg.get("historical_2026", {})
        cals = [
            predict_ice_calendar_for_year(clims[sid], target_year=target_year)
            for sid in sids
            if sid in clims
        ]
        if not cals:
            continue

        def _med_iso(key: str) -> str:
            ords = [date.fromisoformat(c[key]).toordinal() for c in cals]
            return date.fromordinal(int(round(float(np.median(ords))))).isoformat()

        pred_breakup = _med_iso("predicted_breakup_date")
        pred_freeze = _med_iso("predicted_freeze_up_date")
        pred_winter = _med_iso("predicted_winter_road_open_date")
        pred_gap = int((date.fromisoformat(pred_winter) - date.fromisoformat(pred_freeze)).days)

        fact_freeze = hist.get("freeze_up_date")
        fact_winter = hist.get("winter_road_open_date")
        freeze_err = (
            int((date.fromisoformat(pred_freeze) - date.fromisoformat(str(fact_freeze))).days)
            if fact_freeze
            else None
        )
        winter_err = (
            int((date.fromisoformat(pred_winter) - date.fromisoformat(str(fact_winter))).days)
            if fact_winter
            else None
        )

        if winter_err is not None and abs(winter_err) >= 14:
            if freeze_err is not None:
                cal_note_ru = (
                    f"Климатология ERA5/Стефан (2015–2024, речной лёд 40 см): ледостав {pred_freeze} "
                    f"(ошибка {freeze_err:+d} сут к факту {fact_freeze}), речная переправа 40 см — {pred_winter} "
                    f"(разница {winter_err:+d} сут к официальному магистральному тундровому автозимнику {fact_winter})."
                )
            else:
                cal_note_ru = (
                    f"Климатология ERA5/Стефан (2015–2024, речной лёд 40 см): ледостав {pred_freeze} "
                    f"(факт ледостава не задан), речная переправа 40 см — {pred_winter} "
                    f"(разница {winter_err:+d} сут к официальному автозимнику {fact_winter})."
                )
        else:
            cal_note_ru = (
                f"Климатология ERA5/Стефан (2015–2024, речной лёд 40 см): ледостав {pred_freeze} "
                f"(ошибка {freeze_err:+d} сут к факту {fact_freeze}), открытие автозимника — {pred_winter} "
                f"(ошибка {winter_err:+d} сут к факту {fact_winter})."
                if (freeze_err is not None and winter_err is not None)
                else f"Климатология ERA5/Стефан (2015–2024): ледостав {pred_freeze}, зимник {pred_winter}."
            )

        out[rid] = {
            "predicted_breakup_date": pred_breakup,
            "predicted_freeze_up_date": pred_freeze,
            "predicted_winter_road_open_date": pred_winter,
            "predicted_dead_gap_days": pred_gap,
            "fact_navigation_start_date": hist.get("navigation_start_date"),
            "fact_freeze_up_date": fact_freeze,
            "fact_winter_road_open_date": fact_winter,
            "fact_dead_gap_days": hist.get("dead_gap_days"),
            "freeze_up_error_days": freeze_err,
            "winter_road_error_days": winter_err,
            "ice_calendar_method": "CLIMATOLOGY_ERA5_STEFAN",
            "ice_calendar_note_ru": cal_note_ru,
            "ice_forecast_provenance": "MODEL",
            "fact_dates_provenance": "FACT_2026",
            "method": "CLIMATOLOGY_ERA5_STEFAN",
        }
    return out


def train_and_evaluate() -> dict[str, Any]:
    stations, cached_coords, station_normal_depth, regions = _discover_stations_and_regions()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Expanding-Window Walk-Forward CV (2021..2025, 5 annual folds)
    # ------------------------------------------------------------------
    wf_folds: list[dict[str, Any]] = []
    wf_reg_accum: dict[str, list[dict[str, Any]]] = {}
    wf_cls_accum: dict[str, list[dict[str, Any]]] = {}

    for vy in WALK_FORWARD_VAL_YEARS:
        _, X_tr_f, yreg_tr_f, ycls_tr_f, _, eval_f = _build_split_matrices(
            stations, station_normal_depth, max_train_year=vy - 1, eval_years=[vy]
        )
        X_va_f, yreg_va_f, ycls_va_f, m_va_f = eval_f[vy]

        reg_models_f = {k: m.fit(X_tr_f, yreg_tr_f) for k, m in _make_reg_candidates().items()}
        cls_models_f = {k: m.fit(X_tr_f, ycls_tr_f) for k, m in _make_cls_candidates().items()}

        reg_base_f, cls_base_f = _baseline_predictions(X_va_f)
        reg_preds_f = {**reg_base_f, **_predict_reg_bundle(reg_models_f, X_va_f)}
        cls_preds_f = {**cls_base_f, **_predict_cls_bundle(cls_models_f, X_va_f)}

        fold_reg = {k: _eval_regression(p, yreg_va_f, m_va_f) for k, p in reg_preds_f.items()}
        fold_cls = {k: _eval_classification(p, ycls_va_f) for k, p in cls_preds_f.items()}
        for k, v in fold_reg.items():
            wf_reg_accum.setdefault(k, []).append(v)
        for k, v in fold_cls.items():
            wf_cls_accum.setdefault(k, []).append(v)
        wf_folds.append(
            {
                "train_years": f"{TRAIN_MIN_YEAR}-{vy - 1}",
                "val_year": vy,
                "train_rows": int(len(X_tr_f)),
                "val_rows": int(len(X_va_f)),
                "regression": fold_reg,
                "classification": fold_cls,
            }
        )

    def _mean_metrics(items: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
        return {
            k: round(float(np.mean([it[k] for it in items if it.get(k) is not None])), 4)
            for k in keys
        }

    wf_summary = {
        "folds": len(wf_folds),
        "val_years": WALK_FORWARD_VAL_YEARS,
        "regression_mean": {
            k: _mean_metrics(v, ["mae_log_q", "rmse_log_q", "mae_discharge_m3s", "rmse_discharge_m3s", "mae_depth_cm", "rmse_depth_cm"])
            for k, v in wf_reg_accum.items()
        },
        "classification_mean": {
            k: _mean_metrics(v, ["roc_auc", "pr_auc", "brier_score"])
            for k, v in wf_cls_accum.items()
        },
    }

    # ------------------------------------------------------------------
    # 2. Primary Chronological Split: Train 2015-2024 | Val 2025 | Test 2026
    # ------------------------------------------------------------------
    clims, X_tr, yreg_tr, ycls_tr, meta_tr, eval_splits = _build_split_matrices(
        stations,
        station_normal_depth,
        max_train_year=TRAIN_MAX_YEAR,
        eval_years=[VAL_YEAR, TEST_YEAR],
    )
    X_val, yreg_val, ycls_val, meta_val = eval_splits[VAL_YEAR]
    X_test, yreg_test, ycls_test, meta_test = eval_splits[TEST_YEAR]

    reg_models = {k: m.fit(X_tr, yreg_tr) for k, m in _make_reg_candidates().items()}
    cls_models = {k: m.fit(X_tr, ycls_tr) for k, m in _make_cls_candidates().items()}

    # Quantile models for empirical 80% prediction interval [p10, p90] (fitted strictly on 2015-2024)
    q10_model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.10,
        max_depth=4,
        learning_rate=0.04,
        max_iter=150,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=42,
    ).fit(X_tr, yreg_tr)
    q90_model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.90,
        max_depth=4,
        learning_rate=0.04,
        max_iter=150,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=42,
    ).fit(X_tr, yreg_tr)

    # Evaluate on VAL 2025 (used for model selection & split-conformal lower-tail calibration)
    val_reg_base, val_cls_base = _baseline_predictions(X_val)
    val_reg_preds = {**val_reg_base, **_predict_reg_bundle(reg_models, X_val)}
    val_cls_preds = {**val_cls_base, **_predict_cls_bundle(cls_models, X_val)}
    val_q10 = q10_model.predict(X_val)
    val_q90 = q90_model.predict(X_val)

    # Non-parametric split-conformal one-sided lower quantiles (p05 = 95%, p02 = 98%)
    # Calibrated STRICTLY on Val 2025 residuals (ZERO peeking at Test 2026!)
    val_lo = np.minimum(val_q10, val_q90)
    conformal_shift_p05 = _calibrate_split_conformal_lower(val_lo, yreg_val, alpha=0.05)
    conformal_shift_p02 = _calibrate_split_conformal_lower(val_lo, yreg_val, alpha=0.02)
    val_p05 = val_lo - conformal_shift_p05
    val_p02 = val_lo - conformal_shift_p02

    val_reg_metrics = {
        k: _eval_regression(
            p,
            yreg_val,
            meta_val,
            q10_rel=val_q10 if k not in val_reg_base else None,
            q90_rel=val_q90 if k not in val_reg_base else None,
            p05_rel=val_p05 if k not in val_reg_base else None,
            p02_rel=val_p02 if k not in val_reg_base else None,
        )
        for k, p in val_reg_preds.items()
    }
    val_cls_metrics = {k: _eval_classification(p, ycls_val) for k, p in val_cls_preds.items()}

    # Model selection STRICTLY on VAL 2025 (ZERO peeking at TEST 2026)
    ml_reg_names = ["ridge", "gbr", "hist_gbr", "ensemble_ridge_hist_gbr"]
    selected_reg_name = min(ml_reg_names, key=lambda k: val_reg_metrics[k]["mae_log_q"])

    ml_cls_names = ["logistic_regression", "gbc", "hist_gbc", "ensemble_logreg_hist_gbc"]
    selected_cls_name = min(
        ml_cls_names,
        key=lambda k: (val_cls_metrics[k]["brier_score"], -(val_cls_metrics[k]["roc_auc"] or 0.0)),
    )

    # Evaluate ONCE on untouched HOLDOUT TEST 2026
    test_reg_base, test_cls_base = _baseline_predictions(X_test)
    test_reg_preds = {**test_reg_base, **_predict_reg_bundle(reg_models, X_test)}
    test_cls_preds = {**test_cls_base, **_predict_cls_bundle(cls_models, X_test)}
    test_q10 = q10_model.predict(X_test)
    test_q90 = q90_model.predict(X_test)
    test_lo = np.minimum(test_q10, test_q90)
    test_p05 = test_lo - conformal_shift_p05
    test_p02 = test_lo - conformal_shift_p02

    test_reg_metrics = {
        k: _eval_regression(
            p,
            yreg_test,
            meta_test,
            q10_rel=test_q10 if k not in test_reg_base else None,
            q90_rel=test_q90 if k not in test_reg_base else None,
            p05_rel=test_p05 if k not in test_reg_base else None,
            p02_rel=test_p02 if k not in test_reg_base else None,
        )
        for k, p in test_reg_preds.items()
    }
    test_cls_metrics = {k: _eval_classification(p, ycls_test) for k, p in test_cls_preds.items()}

    # Dynamic per-station & per-region breakdowns (region-agnostic)
    station_groups = {sid: [sid] for sid in sorted(stations)}
    region_groups: dict[str, list[str]] = {}
    for reg in regions:
        rid = reg["region_id"]
        matched_sids: list[str] = []
        for node in reg.get("nodes", []):
            sid, _, _ = resolve_station_for_node(node, cached_coords)
            if sid is not None and sid not in matched_sids:
                matched_sids.append(sid)
        if matched_sids:
            region_groups[rid] = matched_sids

    per_station_val = _evaluate_by_group(
        val_reg_preds[selected_reg_name],
        yreg_val,
        val_cls_preds[selected_cls_name],
        ycls_val,
        meta_val,
        val_q10,
        val_q90,
        station_groups,
        p05_rel=val_p05,
        p02_rel=val_p02,
    )
    per_station_test = _evaluate_by_group(
        test_reg_preds[selected_reg_name],
        yreg_test,
        test_cls_preds[selected_cls_name],
        ycls_test,
        meta_test,
        test_q10,
        test_q90,
        station_groups,
        p05_rel=test_p05,
        p02_rel=test_p02,
    )
    per_region_val = _evaluate_by_group(
        val_reg_preds[selected_reg_name],
        yreg_val,
        val_cls_preds[selected_cls_name],
        ycls_val,
        meta_val,
        val_q10,
        val_q90,
        region_groups,
        p05_rel=val_p05,
        p02_rel=val_p02,
    )
    per_region_test = _evaluate_by_group(
        test_reg_preds[selected_reg_name],
        yreg_test,
        test_cls_preds[selected_cls_name],
        ycls_test,
        meta_test,
        test_q10,
        test_q90,
        region_groups,
        p05_rel=test_p05,
        p02_rel=test_p02,
    )

    lead_warning_2026 = _compute_region_lead_warning_2026(
        regions=regions,
        region_groups=region_groups,
        stations=stations,
        clims=clims,
        cls_models=cls_models,
        selected_cls_name=selected_cls_name,
        alert_threshold=ALERT_THRESHOLD,
        eval_year=TEST_YEAR,
    )
    ice_calendar_2026 = _compute_region_ice_calendars(
        regions=regions,
        region_groups=region_groups,
        clims=clims,
        target_year=TEST_YEAR,
    )

    conformal_calibration = {
        "method": "split_conformal_cqr_one_sided_lower",
        "calibration_split": f"val_{VAL_YEAR}",
        "n_calibration_rows": int(len(yreg_val)),
        "alpha_p05": 0.05,
        "alpha_p02": 0.02,
        "q10_shift_p05_log_q": round(conformal_shift_p05, 6),
        "q10_shift_p02_log_q": round(conformal_shift_p02, 6),
        "test_2026_coverage_p05_lower": test_reg_metrics[selected_reg_name]["coverage_p05_lower"],
        "test_2026_coverage_p02_lower": test_reg_metrics[selected_reg_name]["coverage_p02_lower"],
        "provenance": "MODEL",
    }

    trained_at_utc = datetime.now(timezone.utc).isoformat()

    metrics_payload: dict[str, Any] = {
        "schema_version": "1.1.0",
        "trained_at_utc": trained_at_utc,
        "provenance": "MODEL",
        "model_architecture": f"Walk-Forward Multi-Basin Hydro-Meteo ML ({selected_reg_name} + {selected_cls_name} + Split-Conformal CQR p05/p02)",
        "horizon_days": HORIZON_DAYS,
        "alert_threshold": ALERT_THRESHOLD,
        "depth_conversion_method": "manning_leopold_maddock_rating_curve",
        "rating_curve_exponent": RATING_CURVE_EXPONENT,
        "low_water_quantile": LOW_WATER_QUANTILE,
        "target_provenance_note_ru": (
            "Таргет глубин (MAE_H, RMSE_H, NSE_H) оценивается на прокси-глубинах H(Q)=H_norm·(Q/Q_p50)^0.40 "
            "по стоку GloFAS v4 (ASSUMPTION), а не по прямым промерам гидропостов; "
            "прямая калибровка кривых H(Q) выполняется в Пилоте 2027 на реальных промерах."
        ),
        "data_sources": [
            "Open-Meteo Flood API (GloFAS v4 river_discharge, 2015-2026)",
            "Open-Meteo Archive API (ERA5 temperature/precipitation/wind, 2015-2026)",
            "Copernicus Sentinel-2 L2A STAC (Microsoft Planetary Computer, MNDWI 20 м — активный ДЗЗ-контур для архивных постов)",
        ],
        "planned_integrations": [
            "Гидропосты AllRivers / Росгидромет (прямая калибровка кривых расходов H(Q) в пилоте 2027)",
            "Sentinel-1 SAR RTC (всепогодный радарный ДЗЗ-контур при сплошной облачности)",
            "ААНИИ / NSIDC MASIE-NH (ледовые карты акватории СМП)",
        ],
        "split_metadata": {
            "scheme": "strict_chronological_walk_forward_no_leakage",
            "open_water_months": list(OPEN_WATER_MONTHS),
            "embargo_days_between_seasons": 225,
            "train_years": f"{TRAIN_MIN_YEAR}-{TRAIN_MAX_YEAR}",
            "train_rows": int(len(X_tr)),
            "val_year": VAL_YEAR,
            "val_rows": int(len(X_val)),
            "test_year": TEST_YEAR,
            "test_rows": int(len(X_test)),
            "selection_criterion_regression": "min(val_2025 mae_log_q)",
            "selection_criterion_classification": "min(val_2025 brier_score), tie-break max(roc_auc)",
            "zero_leakage_guarantees": [
                "All basin medians (Q_p50), low-water thresholds (Q_p20), DOY climatologies, ice calendars, and scalers fit strictly on train <= 2024.",
                "All 34 features use strictly causal observations <= t; target uses min(Q) over [t+1..t+14].",
                "Split-conformal p05/p02 one-sided shifts calibrated strictly on Val 2025 residuals (zero Test 2026 peeking).",
                "Open-water navigation months Jun-Sep only (winter frozen zero-flow months excluded).",
                "Holdout 2026 evaluated once after model selection and conformal calibration on Val 2025.",
                "Manning depth rating curve uses passport normal_depth_cm & train Q_p50 only (never fact_2026_min_depth_cm).",
            ],
        },
        "feature_names": FEATURE_NAMES,
        "selected_models": {
            "regression": selected_reg_name,
            "classification": selected_cls_name,
            "quantiles": ["hist_gbr_q10", "hist_gbr_q90", "split_conformal_p05", "split_conformal_p02"],
        },
        "conformal_calibration": conformal_calibration,
        "lead_warning_2026": lead_warning_2026,
        "ice_calendar_2026": ice_calendar_2026,
        "stations": {
            sid: {
                "csv_file": series.csv_path.name,
                "sha256": series.sha256,
                "wind_unit_source": series.wind_unit_source,
                "weather_coords": list(cached_coords[sid]),
                "reference_normal_depth_cm": station_normal_depth[sid],
                "q_p50_train_m3s": clims[sid]["q_p50_train"],
                "q_crit_p20_train_m3s": clims[sid]["q_crit_train"],
                "breakup_doy_median_train": clims[sid]["breakup_doy_median"],
                "freeze_up_doy_median_train": clims[sid]["freeze_up_doy_median"],
                "winter_road_open_offset_median_train": clims[sid]["winter_road_open_offset_median"],
                "stefan_dead_gap_days_median_train": clims[sid]["stefan_dead_gap_days_median"],
            }
            for sid, series in sorted(stations.items())
        },
        "val_2025": {
            "regression": val_reg_metrics,
            "classification": val_cls_metrics,
            "selected_summary": {
                "regression_model": selected_reg_name,
                "classification_model": selected_cls_name,
                **val_reg_metrics[selected_reg_name],
                "roc_auc_disruption": val_cls_metrics[selected_cls_name]["roc_auc"],
                "pr_auc_disruption": val_cls_metrics[selected_cls_name]["pr_auc"],
                "brier_score": val_cls_metrics[selected_cls_name]["brier_score"],
                "ece_disruption": val_cls_metrics[selected_cls_name]["ece_disruption"],
                "vs_naive_persistence_mae_log_gain_pct": round(
                    (1.0 - val_reg_metrics[selected_reg_name]["mae_log_q"] / val_reg_metrics["naive_persistence"]["mae_log_q"]) * 100.0,
                    2,
                ),
                "vs_naive_persistence_mae_depth_gain_pct": round(
                    (1.0 - val_reg_metrics[selected_reg_name]["mae_depth_cm"] / val_reg_metrics["naive_persistence"]["mae_depth_cm"]) * 100.0,
                    2,
                ),
                "vs_naive_persistence_roc_auc_delta": round(
                    (val_cls_metrics[selected_cls_name]["roc_auc"] or 0.0) - (val_cls_metrics["naive_persistence"]["roc_auc"] or 0.0),
                    4,
                ),
            },
            "per_station": per_station_val,
            "per_region": per_region_val,
        },
        "test_2026": {
            "regression": test_reg_metrics,
            "classification": test_cls_metrics,
            "selected_summary": {
                "regression_model": selected_reg_name,
                "classification_model": selected_cls_name,
                **test_reg_metrics[selected_reg_name],
                "roc_auc_disruption": test_cls_metrics[selected_cls_name]["roc_auc"],
                "pr_auc_disruption": test_cls_metrics[selected_cls_name]["pr_auc"],
                "brier_score": test_cls_metrics[selected_cls_name]["brier_score"],
                "ece_disruption": test_cls_metrics[selected_cls_name]["ece_disruption"],
                "vs_naive_persistence_mae_log_gain_pct": round(
                    (1.0 - test_reg_metrics[selected_reg_name]["mae_log_q"] / test_reg_metrics["naive_persistence"]["mae_log_q"]) * 100.0,
                    2,
                ),
                "vs_naive_persistence_mae_depth_gain_pct": round(
                    (1.0 - test_reg_metrics[selected_reg_name]["mae_depth_cm"] / test_reg_metrics["naive_persistence"]["mae_depth_cm"]) * 100.0,
                    2,
                ),
                "vs_naive_persistence_roc_auc_delta": round(
                    (test_cls_metrics[selected_cls_name]["roc_auc"] or 0.0) - (test_cls_metrics["naive_persistence"]["roc_auc"] or 0.0),
                    4,
                ),
            },
            "per_station": per_station_test,
            "per_region": per_region_test,
        },
        "walk_forward_cv_2021_2025": {
            "summary": wf_summary,
            "folds": wf_folds,
        },
    }

    # Save compact model bundle (trained strictly on 2015-2024 so 2025/2026 inference is 100% OOS)
    bundle = {
        "schema_version": "1.1.0",
        "trained_at_utc": trained_at_utc,
        "train_years": f"{TRAIN_MIN_YEAR}-{TRAIN_MAX_YEAR}",
        "horizon_days": HORIZON_DAYS,
        "alert_threshold": ALERT_THRESHOLD,
        "rating_curve_exponent": RATING_CURVE_EXPONENT,
        "low_water_quantile": LOW_WATER_QUANTILE,
        "feature_names": FEATURE_NAMES,
        "selected_reg_name": selected_reg_name,
        "selected_cls_name": selected_cls_name,
        "reg_models": reg_models,
        "cls_models": cls_models,
        "q10_model": q10_model,
        "q90_model": q90_model,
        "conformal_calibration": conformal_calibration,
        "lead_warning_2026": lead_warning_2026,
        "ice_calendar_2026": ice_calendar_2026,
        "station_climatologies": clims,
        "station_coords": cached_coords,
    }

    bundle_path = ARTIFACTS_DIR / "hydro_forecast_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)

    metrics_path = ARTIFACTS_DIR / "metrics_walkforward.json"
    metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "bundle_path": str(bundle_path),
        "bundle_size_kb": round(bundle_path.stat().st_size / 1024.0, 1),
        "metrics_path": str(metrics_path),
        "metrics": metrics_payload,
    }


def main() -> int:
    result = train_and_evaluate()
    m = result["metrics"]
    v = m["val_2025"]["selected_summary"]
    t = m["test_2026"]["selected_summary"]
    vp = m["val_2025"]["regression"]["naive_persistence"]
    tp = m["test_2026"]["regression"]["naive_persistence"]
    vc = m["val_2025"]["classification"]["naive_persistence"]
    tc = m["test_2026"]["classification"]["naive_persistence"]

    print(f"[OK] Saved model bundle: {result['bundle_path']} ({result['bundle_size_kb']} KB)")
    print(f"[OK] Saved real metrics: {result['metrics_path']}")
    print(
        f"[SELECT] reg={v['regression_model']} | cls={v['classification_model']} | "
        f"train={m['split_metadata']['train_years']} ({m['split_metadata']['train_rows']} rows)"
    )
    print(
        f"[VAL 2025]  MAE_log={v['mae_log_q']} (base {vp['mae_log_q']}) | "
        f"MAE_H={v['mae_depth_cm']} cm (base {vp['mae_depth_cm']} cm) | "
        f"RMSE_H={v['rmse_depth_cm']} cm (base {vp['rmse_depth_cm']} cm) | "
        f"ROC-AUC={v['roc_auc_disruption']} (base {vc['roc_auc']}) | "
        f"Brier={v['brier_score']} (base {vc['brier_score']}) | cov80={v['coverage_p10_p90']}"
    )
    print(
        f"[TEST 2026] MAE_log={t['mae_log_q']} (base {tp['mae_log_q']}) | "
        f"MAE_H={t['mae_depth_cm']} cm (base {tp['mae_depth_cm']} cm) | "
        f"RMSE_H={t['rmse_depth_cm']} cm (base {tp['rmse_depth_cm']} cm) | "
        f"ROC-AUC={t['roc_auc_disruption']} (base {tc['roc_auc']}) | "
        f"Brier={t['brier_score']} (base {tc['brier_score']}) | cov80={t['coverage_p10_p90']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
