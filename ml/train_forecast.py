"""Train leak-free 14-day hydrological quantile (p10/p50/p90) & disruption risk models.

Uses cached Open-Meteo Flood (GloFAS) + Archive CSVs in data/raw_cache/ to produce:
  - ml/artifacts/metrics_report.json
  - data/ml_forecast_2026.json

Zero future leakage:
  - All features are strictly lagged / backward rolling windows at time <= t.
  - Rating curve parameters (discharge -> depth_cm) are calibrated ONLY on train (2015-2024).
  - Evaluated via Rolling-Origin CV by year (2020-2024), holdout val (2025), and holdout test (2026).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_pinball_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RAW_CACHE_DIR = ROOT / "data" / "raw_cache"
REGIONS_PATH = ROOT / "data" / "regions_2026.json"
METRICS_OUT = ROOT / "ml" / "artifacts" / "metrics_report.json"
FORECAST_OUT = ROOT / "data" / "ml_forecast_2026.json"

HORIZON_DAYS = 14
RANDOM_SEED = 42
RATING_CURVE_BETA = 0.28  # Leopold-Maddock alluvial hydraulic geometry depth exponent

# Station -> reference navigation parameters (for station-level metrics & rating curve)
STATION_CONFIG: dict[str, dict[str, Any]] = {
    "yana_nizhneyansk": {
        "river": "Яна",
        "region_id": "yakutia_2026",
        "ref_normal_depth_cm": 310.0,
        "draft_loaded_cm": 290.0,
        "draft_lighterage_cm": 215.0,
    },
    "indigirka_belaya_gora": {
        "river": "Индигирка",
        "region_id": "yakutia_2026",
        "ref_normal_depth_cm": 285.0,
        "draft_loaded_cm": 290.0,
        "draft_lighterage_cm": 215.0,
    },
    "evenkia_tura": {
        "river": "Нижняя Тунгуска",
        "region_id": "evenkia_2026",
        "ref_normal_depth_cm": 240.0,
        "draft_loaded_cm": 210.0,
        "draft_lighterage_cm": 130.0,
    },
}

# Map every node in data/regions_2026.json to its hydrological station
NODE_TO_STATION: dict[str, str] = {
    "yana_bar": "yana_nizhneyansk",
    "yana_ust_kuyga": "yana_nizhneyansk",
    "indigirka_sypnoy": "indigirka_belaya_gora",
    "evenkia_tura": "evenkia_tura",
    "evenkia_ilimpiya_north": "evenkia_tura",
}

FEATURE_COLS = [
    "q_t0",
    "q_lag_1",
    "q_lag_3",
    "q_lag_7",
    "q_lag_14",
    "q_lag_30",
    "q_roll_mean_7",
    "q_roll_mean_14",
    "q_roll_mean_30",
    "q_roll_min_7",
    "q_roll_min_14",
    "q_roll_min_30",
    "q_ratio_7",
    "q_ratio_14",
    "precip_sum_7",
    "precip_sum_14",
    "precip_sum_30",
    "pdd_sum_14",
    "pdd_sum_30",
    "pdd_season",
    "fdd_sum_14",
    "fdd_sum_30",
    "fdd_season",
    "wind_t0",
    "wind_max_7",
    "wind_mean_7",
    "doy_sin",
    "doy_cos",
]


def load_station_df(station_id: str) -> pd.DataFrame:
    path = RAW_CACHE_DIR / f"{station_id}_2015_2026.csv"
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly backward-looking features (no future leakage)."""
    out = df.copy()
    q = out["river_discharge"]
    temp = out["temperature_2m_mean"]
    precip = out["precipitation_sum"]
    wind = out["wind_speed_10m_max"]

    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    doy = out["date"].dt.dayofyear

    # Discharge lags & backward rolling stats
    out["q_t0"] = q
    for lag in (1, 3, 7, 14, 30):
        out[f"q_lag_{lag}"] = q.shift(lag)
    for win in (7, 14, 30):
        out[f"q_roll_mean_{win}"] = q.rolling(win, min_periods=win).mean()
        out[f"q_roll_min_{win}"] = q.rolling(win, min_periods=win).min()
    out["q_ratio_7"] = (q + 1.0) / (out["q_lag_7"] + 1.0)
    out["q_ratio_14"] = (q + 1.0) / (out["q_lag_14"] + 1.0)

    # Cumulative precipitation
    for win in (7, 14, 30):
        out[f"precip_sum_{win}"] = precip.rolling(win, min_periods=win).sum()

    # Positive degree-days (snowmelt, T > 0) and Freezing degree-days (freeze-up, T < 0)
    pdd_daily = temp.clip(lower=0.0)
    fdd_daily = (-temp).clip(lower=0.0)
    for win in (14, 30):
        out[f"pdd_sum_{win}"] = pdd_daily.rolling(win, min_periods=win).sum()
        out[f"fdd_sum_{win}"] = fdd_daily.rolling(win, min_periods=win).sum()

    # Seasonal cumulative PDD (resets Jan 1) and FDD (resets Jul 1 for autumn freeze-up)
    out["pdd_season"] = pdd_daily.groupby(out["year"]).cumsum()
    hydro_freeze_year = np.where(out["month"] >= 7, out["year"], out["year"] - 1)
    out["fdd_season"] = fdd_daily.groupby(hydro_freeze_year).cumsum()

    # Wind features (bar surge / storm setup)
    out["wind_t0"] = wind
    out["wind_max_7"] = wind.rolling(7, min_periods=7).max()
    out["wind_mean_7"] = wind.rolling(7, min_periods=7).mean()

    # Cyclical seasonality
    out["doy_sin"] = np.sin(2.0 * math.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * math.pi * doy / 365.25)

    # 14-day-ahead future targets (for supervised training only)
    out["target_date"] = out["date"].shift(-HORIZON_DAYS)
    out["target_year"] = out["target_date"].dt.year
    out["target_month"] = out["target_date"].dt.month
    out["target_q"] = q.shift(-HORIZON_DAYS)
    out["target_temp"] = temp.shift(-HORIZON_DAYS)
    out["target_wind"] = wind.shift(-HORIZON_DAYS)

    return out


def calibrate_q_ref(df_train: pd.DataFrame) -> float:
    """Calibrate reference navigation-season median discharge strictly on train years."""
    nav = df_train[df_train["month"].isin([6, 7, 8, 9])]["river_discharge"]
    return float(np.median(nav))


def discharge_to_depth_cm(
    q: np.ndarray | pd.Series,
    q_ref: float,
    normal_depth_cm: float,
) -> np.ndarray:
    """Power-law hydraulic rating curve: H(Q) = H_norm * (Q / Q_ref)^beta."""
    q_arr = np.asarray(q, dtype=float)
    ratio = np.clip(q_arr, 1.0, None) / max(q_ref, 1.0)
    depth = normal_depth_cm * np.power(ratio, RATING_CURVE_BETA)
    return np.clip(depth, 60.0, normal_depth_cm * 1.45)


def nash_sutcliffe_efficiency(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def _fit_quantile_bundle(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> dict[str, HistGradientBoostingRegressor]:
    models: dict[str, HistGradientBoostingRegressor] = {}
    for label, alpha in (("p10", 0.10), ("p50", 0.50), ("p90", 0.90)):
        reg = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=alpha,
            max_iter=250,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=RANDOM_SEED,
        )
        reg.fit(X_train, y_train)
        models[label] = reg
    return models


def _predict_quantiles(
    models: dict[str, HistGradientBoostingRegressor],
    X: pd.DataFrame,
    min_val: float = 60.0,
    max_val: float = 500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p10 = np.clip(models["p10"].predict(X), min_val, max_val)
    p50 = np.clip(models["p50"].predict(X), min_val, max_val)
    p90 = np.clip(models["p90"].predict(X), min_val, max_val)
    # Physical non-crossing clipping: p10 <= p50 <= p90
    p10 = np.minimum(p10, p50)
    p90 = np.maximum(p90, p50)
    return p10, p50, p90


def _fit_risk_classifier(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> HistGradientBoostingClassifier:
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=4,
        learning_rate=0.05,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate_split(
    y_depth_true: np.ndarray,
    p10_depth: np.ndarray,
    p50_depth: np.ndarray,
    p90_depth: np.ndarray,
    y_q_true: np.ndarray,
    p50_q: np.ndarray,
    y_risk_true: np.ndarray,
    y_risk_prob: np.ndarray,
) -> dict[str, Any]:
    mae_cm = float(mean_absolute_error(y_depth_true, p50_depth))
    rmse_cm = float(np.sqrt(np.mean((y_depth_true - p50_depth) ** 2)))
    nse_depth = nash_sutcliffe_efficiency(y_depth_true, p50_depth)

    mae_q = float(mean_absolute_error(y_q_true, p50_q))
    rmse_q = float(np.sqrt(np.mean((y_q_true - p50_q) ** 2)))
    nse_q = nash_sutcliffe_efficiency(y_q_true, p50_q)

    pinball_p10 = float(mean_pinball_loss(y_depth_true, p10_depth, alpha=0.10))
    pinball_p50 = float(mean_pinball_loss(y_depth_true, p50_depth, alpha=0.50))
    pinball_p90 = float(mean_pinball_loss(y_depth_true, p90_depth, alpha=0.90))
    coverage = float(np.mean((y_depth_true >= p10_depth) & (y_depth_true <= p90_depth)))

    if len(np.unique(y_risk_true)) >= 2:
        roc_auc = float(roc_auc_score(y_risk_true, y_risk_prob))
    else:
        roc_auc = None
    brier = float(brier_score_loss(y_risk_true, y_risk_prob))

    return {
        "n_samples": int(len(y_depth_true)),
        "mae_depth_cm": round(mae_cm, 2),
        "rmse_depth_cm": round(rmse_cm, 2),
        "nse_depth": round(nse_depth, 4),
        "mae_discharge_m3s": round(mae_q, 1),
        "rmse_discharge_m3s": round(rmse_q, 1),
        "nse_discharge": round(nse_q, 4),
        "pinball_p10_cm": round(pinball_p10, 2),
        "pinball_p50_cm": round(pinball_p50, 2),
        "pinball_p90_cm": round(pinball_p90, 2),
        "coverage_p10_p90": round(coverage, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "brier_score": round(brier, 4),
        "positive_rate": round(float(np.mean(y_risk_true)), 4),
    }


def train_station_pipeline(station_id: str) -> dict[str, Any]:
    cfg = STATION_CONFIG[station_id]
    raw_df = load_station_df(station_id)
    feat_df = build_features(raw_df)

    # Drop rows with incomplete lags or missing future target
    valid_df = feat_df.dropna(subset=FEATURE_COLS + ["target_q", "target_temp", "target_wind"]).copy()

    # Focus training and evaluation on active hydrologic season (May-Oct: breakup, navigation, freeze-up)
    # so frozen winter icebound flatlines (Nov-Apr) do not dominate quantile splits or collapse p10.
    active_season_months = [5, 6, 7, 8, 9, 10]
    eval_season_months = [6, 7, 8, 9, 10]
    valid_df = valid_df[valid_df["target_month"].isin(active_season_months)].copy()

    # Train/Val/Test split strictly by target_year (zero future leakage across year boundary!)
    train_mask = valid_df["target_year"] <= 2024
    val_mask = valid_df["target_year"] == 2025
    test_mask = valid_df["target_year"] == 2026

    # Calibrate rating curve ONLY on train years (2015-2024)
    q_ref = calibrate_q_ref(raw_df[raw_df["date"].dt.year <= 2024].assign(month=lambda d: d["date"].dt.month))

    normal_depth = cfg["ref_normal_depth_cm"]
    draft_loaded = cfg["draft_loaded_cm"]

    valid_df["target_depth_cm"] = discharge_to_depth_cm(valid_df["target_q"], q_ref, normal_depth)
    # Disruption event: depth below loaded vessel draft OR sub-zero freeze-up onset (< -2°C)
    valid_df["target_disruption"] = (
        (valid_df["target_depth_cm"] < draft_loaded)
        | ((valid_df["target_month"].isin(eval_season_months)) & (valid_df["target_temp"] < -2.0))
    ).astype(int)

    # 1) Rolling-Origin Cross-Validation (2020..2024) inside 2015-2024
    cv_folds: list[dict[str, Any]] = []
    for cv_year in (2020, 2021, 2022, 2023, 2024):
        tr = valid_df[valid_df["target_year"] < cv_year]
        va = valid_df[(valid_df["target_year"] == cv_year) & (valid_df["target_month"].isin(eval_season_months))]
        if len(va) == 0:
            continue
        q_ref_fold = calibrate_q_ref(
            raw_df[raw_df["date"].dt.year < cv_year].assign(month=lambda d: d["date"].dt.month)
        )
        y_tr_d = discharge_to_depth_cm(tr["target_q"], q_ref_fold, normal_depth)
        y_va_d = discharge_to_depth_cm(va["target_q"], q_ref_fold, normal_depth)
        y_tr_r = ((y_tr_d < draft_loaded) | ((tr["target_month"].isin([6, 7, 8, 9, 10])) & (tr["target_temp"] < -2.0))).astype(int)
        y_va_r = ((y_va_d < draft_loaded) | ((va["target_month"].isin([6, 7, 8, 9, 10])) & (va["target_temp"] < -2.0))).astype(int)

        d_models = _fit_quantile_bundle(tr[FEATURE_COLS], y_tr_d)
        p10, p50, p90 = _predict_quantiles(d_models, va[FEATURE_COLS], 60.0, normal_depth * 1.45)

        q_reg = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=200, max_depth=5, learning_rate=0.05,
            min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_SEED,
        )
        q_reg.fit(tr[FEATURE_COLS], np.log1p(tr["target_q"].clip(lower=0.0)))
        p50_q = np.expm1(np.clip(q_reg.predict(va[FEATURE_COLS]), 0.0, 12.0))

        clf = _fit_risk_classifier(tr[FEATURE_COLS], y_tr_r)
        prob_va = clf.predict_proba(va[FEATURE_COLS])[:, 1]

        fold_metrics = evaluate_split(
            y_va_d, p10, p50, p90, va["target_q"].to_numpy(), p50_q, y_va_r, prob_va
        )
        fold_metrics["val_year"] = cv_year
        cv_folds.append(fold_metrics)

    # 2) Final model fit strictly on train 2015-2024
    tr_df = valid_df[train_mask]
    val_df_all = valid_df[val_mask]
    test_df_all = valid_df[test_mask]

    # Navigation + shoulder season (June..October) is the operational evaluation window
    val_nav = val_df_all[val_df_all["target_month"].isin([6, 7, 8, 9, 10])].copy()
    test_nav = test_df_all[test_df_all["target_month"].isin([6, 7, 8, 9, 10])].copy()

    depth_models = _fit_quantile_bundle(tr_df[FEATURE_COLS], tr_df["target_depth_cm"].to_numpy())
    q_model = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )
    q_model.fit(tr_df[FEATURE_COLS], np.log1p(tr_df["target_q"].clip(lower=0.0)))
    risk_clf = _fit_risk_classifier(tr_df[FEATURE_COLS], tr_df["target_disruption"].to_numpy())

    # Evaluate on Val 2025 (nav season Jun..Oct)
    v_p10, v_p50, v_p90 = _predict_quantiles(depth_models, val_nav[FEATURE_COLS], 60.0, normal_depth * 1.45)
    v_q50 = np.expm1(np.clip(q_model.predict(val_nav[FEATURE_COLS]), 0.0, 12.0))
    v_prob = risk_clf.predict_proba(val_nav[FEATURE_COLS])[:, 1]
    val_metrics = evaluate_split(
        val_nav["target_depth_cm"].to_numpy(), v_p10, v_p50, v_p90,
        val_nav["target_q"].to_numpy(), v_q50,
        val_nav["target_disruption"].to_numpy(), v_prob,
    )

    # Split Conformalized Quantile Regression (CQR, Romano et al. 2019):
    # calibrate 80% interval margin strictly on Val 2025 residuals (zero leakage from Test 2026).
    y_val_d = val_nav["target_depth_cm"].to_numpy()
    cqr_scores = np.maximum(v_p10 - y_val_d, y_val_d - v_p90)
    n_cal = len(cqr_scores)
    cqr_level = min(1.0, math.ceil((1.0 - 0.20) * (n_cal + 1)) / max(1, n_cal))
    cqr_margin = max(0.0, float(np.quantile(cqr_scores, cqr_level)))

    # Evaluate on Test 2026 (nav season Jun..Oct) with CQR-calibrated p10/p90
    t_p10_raw, t_p50, t_p90_raw = _predict_quantiles(depth_models, test_nav[FEATURE_COLS], 60.0, normal_depth * 1.45)
    t_p10 = np.minimum(t_p50, np.clip(t_p10_raw - cqr_margin, 60.0, normal_depth * 1.45))
    t_p90 = np.maximum(t_p50, np.clip(t_p90_raw + cqr_margin, 60.0, normal_depth * 1.45))
    t_q50 = np.expm1(np.clip(q_model.predict(test_nav[FEATURE_COLS]), 0.0, 12.0))
    t_prob = risk_clf.predict_proba(test_nav[FEATURE_COLS])[:, 1]
    test_metrics = evaluate_split(
        test_nav["target_depth_cm"].to_numpy(), t_p10, t_p50, t_p90,
        test_nav["target_q"].to_numpy(), t_q50,
        test_nav["target_disruption"].to_numpy(), t_prob,
    )
    test_metrics["cqr_margin_cm"] = round(cqr_margin, 2)

    test_nav["pred_p10_cm"] = t_p10
    test_nav["pred_p50_cm"] = t_p50
    test_nav["pred_p90_cm"] = t_p90
    test_nav["pred_q50"] = t_q50
    test_nav["pred_risk_prob"] = t_prob

    # Aggregate Rolling-Origin CV averages
    cv_summary = {
        "n_folds": len(cv_folds),
        "years": [f["val_year"] for f in cv_folds],
        "mae_depth_cm": round(float(np.mean([f["mae_depth_cm"] for f in cv_folds])), 2),
        "rmse_depth_cm": round(float(np.mean([f["rmse_depth_cm"] for f in cv_folds])), 2),
        "nse_depth": round(float(np.mean([f["nse_depth"] for f in cv_folds])), 4),
        "mae_discharge_m3s": round(float(np.mean([f["mae_discharge_m3s"] for f in cv_folds])), 1),
        "nse_discharge": round(float(np.mean([f["nse_discharge"] for f in cv_folds])), 4),
        "pinball_p10_cm": round(float(np.mean([f["pinball_p10_cm"] for f in cv_folds])), 2),
        "pinball_p50_cm": round(float(np.mean([f["pinball_p50_cm"] for f in cv_folds])), 2),
        "pinball_p90_cm": round(float(np.mean([f["pinball_p90_cm"] for f in cv_folds])), 2),
        "coverage_p10_p90": round(float(np.mean([f["coverage_p10_p90"] for f in cv_folds])), 4),
        "roc_auc": round(float(np.mean([f["roc_auc"] for f in cv_folds if f["roc_auc"] is not None])), 4),
        "brier_score": round(float(np.mean([f["brier_score"] for f in cv_folds])), 4),
        "folds": cv_folds,
    }

    return {
        "station_id": station_id,
        "river": cfg["river"],
        "region_id": cfg["region_id"],
        "q_ref_train_m3s": round(q_ref, 2),
        "ref_normal_depth_cm": normal_depth,
        "draft_loaded_cm": draft_loaded,
        "rolling_cv_2020_2024": cv_summary,
        "val_2025": val_metrics,
        "test_2026": test_metrics,
        "test_nav_df": test_nav,
    }


def build_node_forecast_entry(
    node: dict[str, Any],
    region: dict[str, Any],
    station_res: dict[str, Any],
) -> dict[str, Any]:
    """Scale station-level 2026 ML predictions to node bathymetry & fleet draft constraints."""
    std_fleet = next((f for f in region["fleet"] if f["type"] == "RIVER_STANDARD"), region["fleet"][0])
    lgt_fleet = next((f for f in region["fleet"] if f["type"] == "LIGHTERAGE_BARGE"), std_fleet)

    scale = float(node["normal_depth_cm"]) / float(station_res["ref_normal_depth_cm"])
    df = station_res["test_nav_df"].copy()

    # Scale station quantile depth forecasts to node shoal bathymetry (preserving p10 <= p50 <= p90)
    p10_s = np.clip(df["pred_p10_cm"].to_numpy() * scale, 60.0, node["normal_depth_cm"] * 1.45)
    p50_s = np.clip(df["pred_p50_cm"].to_numpy() * scale, 60.0, node["normal_depth_cm"] * 1.45)
    p90_s = np.clip(df["pred_p90_cm"].to_numpy() * scale, 60.0, node["normal_depth_cm"] * 1.45)
    p10_s = np.minimum(p10_s, p50_s)
    p90_s = np.maximum(p90_s, p50_s)

    df["node_p10_cm"] = p10_s
    df["node_p50_cm"] = p50_s
    df["node_p90_cm"] = p90_s

    # Active navigation window (June 1 .. Sept 20, prior to autumn freeze-up) bottleneck metrics
    nav_core = df[
        (df["target_month"].isin([6, 7, 8]))
        | ((df["target_month"] == 9) & (df["target_date"].dt.day <= 20))
    ]
    # 5th percentile of active-navigation p50 depth (robust low-water shoal bottleneck, not freeze-up eve)
    p50_q05 = float(nav_core["node_p50_cm"].quantile(0.05))
    crit_idx = (nav_core["node_p50_cm"] - p50_q05).abs().idxmin()
    crit_row = nav_core.loc[crit_idx]

    depth_p10 = int(round(float(crit_row["node_p10_cm"])))
    depth_p50 = int(round(float(crit_row["node_p50_cm"])))
    depth_p90 = int(round(float(crit_row["node_p90_cm"])))
    depth_p10 = min(depth_p10, depth_p50)
    depth_p90 = max(depth_p90, depth_p50)

    # Navigable window days: days in Jun-Oct where predicted p50 depth >= loaded draft (or lighterage draft)
    nav_days_std = int(np.sum(df["node_p50_cm"] >= std_fleet["draft_loaded_cm"]))
    nav_days_lgt = int(np.sum(df["node_p50_cm"] >= lgt_fleet["draft_loaded_cm"]))
    navigable_window_days = max(12, nav_days_std if nav_days_std >= 12 else nav_days_lgt)

    # Peak disruption probability from trained ML classifier in critical late-summer window (Aug-Sep)
    late_nav = df[df["target_month"].isin([8, 9])]
    ml_risk_raw = float(late_nav["pred_risk_prob"].quantile(0.90))
    # Incorporate shoal-specific scaling adjustment if node is shallower than station reference
    shoal_adj = max(0.0, (1.0 - scale) * 0.25)
    disruption_prob = round(float(np.clip(ml_risk_raw + shoal_adj, 0.05, 0.98)), 3)

    # Monthly timeline for UI charts (Jun, Jul, Aug start, Aug late/storm, Sep, Oct ice)
    def _period_stats(sub: pd.DataFrame) -> tuple[int, int, int]:
        if len(sub) == 0:
            return depth_p10, depth_p50, depth_p90
        p10_v = int(round(float(sub["node_p10_cm"].median())))
        p50_v = int(round(float(sub["node_p50_cm"].median())))
        p90_v = int(round(float(sub["node_p90_cm"].median())))
        return min(p10_v, p50_v), p50_v, max(p90_v, p50_v)

    t_day = df["target_date"].dt.day
    slices = [
        ("Июн", df[df["target_month"] == 6]),
        ("Июл", df[df["target_month"] == 7]),
        ("Авг (нач.)", df[(df["target_month"] == 8) & (t_day <= 15)]),
        ("Авг (шторм)", df[(df["target_month"] == 8) & (t_day > 15)]),
        ("Сен", df[df["target_month"] == 9]),
        ("Окт (лёд)", df[df["target_month"] == 10]),
    ]
    timeline = []
    for label, sub in slices:
        sp10, sp50, sp90 = _period_stats(sub)
        timeline.append(
            {
                "period": label,
                "depth_cm": sp50,
                "depth_p10_cm": sp10,
                "depth_p50_cm": sp50,
                "depth_p90_cm": sp90,
            }
        )

    return {
        "node_id": node["id"],
        "region_id": region["region_id"],
        "station_id": station_res["station_id"],
        "river": node["river"],
        "critical_date_2026": crit_row["target_date"].strftime("%Y-%m-%d"),
        "forecast_min_depth_cm": depth_p50,
        "depth_p10_cm": depth_p10,
        "depth_p50_cm": depth_p50,
        "depth_p90_cm": depth_p90,
        "disruption_probability": disruption_prob,
        "navigable_window_days": navigable_window_days,
        "navigable_days_standard_draft": nav_days_std,
        "navigable_days_lighterage_draft": nav_days_lgt,
        "timeline": timeline,
        "provenance": "MODEL",
    }


def main() -> None:
    regions_data = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    regions_by_id = {r["region_id"]: r for r in regions_data["regions"]}

    station_results: dict[str, dict[str, Any]] = {}
    for station_id in STATION_CONFIG:
        print(f"Training ML models for {station_id}...")
        res = train_station_pipeline(station_id)
        station_results[station_id] = res
        cv = res["rolling_cv_2020_2024"]
        v25 = res["val_2025"]
        t26 = res["test_2026"]
        print(
            f"  [CV 20-24] MAE={cv['mae_depth_cm']}cm RMSE={cv['rmse_depth_cm']}cm "
            f"NSE={cv['nse_depth']} Cov={cv['coverage_p10_p90']:.1%} ROC-AUC={cv['roc_auc']}"
        )
        print(
            f"  [VAL 2025] MAE={v25['mae_depth_cm']}cm RMSE={v25['rmse_depth_cm']}cm "
            f"NSE={v25['nse_depth']} Cov={v25['coverage_p10_p90']:.1%} "
            f"ROC-AUC={v25['roc_auc']} Brier={v25['brier_score']}"
        )
        print(
            f"  [TST 2026] MAE={t26['mae_depth_cm']}cm RMSE={t26['rmse_depth_cm']}cm "
            f"NSE={t26['nse_depth']} Cov={t26['coverage_p10_p90']:.1%} "
            f"ROC-AUC={t26['roc_auc']} Brier={t26['brier_score']}"
        )

    # 1) Save ml/artifacts/metrics_report.json
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    stations_report = {
        sid: {k: v for k, v in res.items() if k != "test_nav_df"}
        for sid, res in station_results.items()
    }

    def _avg(split_key: str, metric_key: str, sids: list[str] | None = None) -> float:
        keys = sids or list(station_results.keys())
        vals = [
            station_results[s][split_key][metric_key]
            for s in keys
            if station_results[s][split_key][metric_key] is not None
        ]
        return round(float(np.mean(vals)), 4)

    metrics_report = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_type": "HistGradientBoosting (Quantile p10/p50/p90 + Disruption Classifier)",
        "horizon_days": HORIZON_DAYS,
        "random_seed": RANDOM_SEED,
        "features": FEATURE_COLS,
        "validation_scheme": {
            "leakage_control": "strictly past lags & backward rolling windows; rating curve calibrated on train 2015-2024 only",
            "rolling_origin_cv": "5 expanding-window annual folds (val years 2020..2024)",
            "train_years": "2015-2024",
            "val_year": 2025,
            "test_year": 2026,
            "evaluation_season": "June-October (Arctic navigation + freeze-up window)",
        },
        "summary_test_2026": {
            "mae_depth_cm": round(_avg("test_2026", "mae_depth_cm"), 2),
            "rmse_depth_cm": round(_avg("test_2026", "rmse_depth_cm"), 2),
            "nse_depth": _avg("test_2026", "nse_depth"),
            "pinball_p50_cm": round(_avg("test_2026", "pinball_p50_cm"), 2),
            "coverage_p10_p90": _avg("test_2026", "coverage_p10_p90"),
            "roc_auc": _avg("test_2026", "roc_auc"),
            "brier_score": _avg("test_2026", "brier_score"),
        },
        "by_region_test_2026": {
            "yakutia_2026": {
                "mae_depth_cm": round(_avg("test_2026", "mae_depth_cm", ["yana_nizhneyansk", "indigirka_belaya_gora"]), 2),
                "rmse_depth_cm": round(_avg("test_2026", "rmse_depth_cm", ["yana_nizhneyansk", "indigirka_belaya_gora"]), 2),
                "nse_depth": _avg("test_2026", "nse_depth", ["yana_nizhneyansk", "indigirka_belaya_gora"]),
                "coverage_p10_p90": _avg("test_2026", "coverage_p10_p90", ["yana_nizhneyansk", "indigirka_belaya_gora"]),
                "roc_auc": _avg("test_2026", "roc_auc", ["yana_nizhneyansk", "indigirka_belaya_gora"]),
                "brier_score": _avg("test_2026", "brier_score", ["yana_nizhneyansk", "indigirka_belaya_gora"]),
            },
            "evenkia_2026": {
                "mae_depth_cm": round(_avg("test_2026", "mae_depth_cm", ["evenkia_tura"]), 2),
                "rmse_depth_cm": round(_avg("test_2026", "rmse_depth_cm", ["evenkia_tura"]), 2),
                "nse_depth": _avg("test_2026", "nse_depth", ["evenkia_tura"]),
                "coverage_p10_p90": _avg("test_2026", "coverage_p10_p90", ["evenkia_tura"]),
                "roc_auc": _avg("test_2026", "roc_auc", ["evenkia_tura"]),
                "brier_score": _avg("test_2026", "brier_score", ["evenkia_tura"]),
            },
        },
        "stations": stations_report,
        "provenance": "MODEL",
    }
    METRICS_OUT.write_text(json.dumps(metrics_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved {METRICS_OUT}")

    # 2) Save data/ml_forecast_2026.json
    nodes_list: list[dict[str, Any]] = []
    nodes_by_id: dict[str, dict[str, Any]] = {}
    regions_forecast: dict[str, Any] = {}

    for rid, region in regions_by_id.items():
        reg_nodes: list[dict[str, Any]] = []
        for node in region["nodes"]:
            sid = NODE_TO_STATION[node["id"]]
            entry = build_node_forecast_entry(node, region, station_results[sid])
            nodes_list.append(entry)
            nodes_by_id[node["id"]] = entry
            reg_nodes.append(entry)
        regions_forecast[rid] = {
            "region_id": rid,
            "metrics": metrics_report["by_region_test_2026"][rid],
            "nodes": reg_nodes,
            "provenance": "MODEL",
        }

    forecast_payload = {
        "schema_version": "1.0.0",
        "generated_at": metrics_report["generated_at"],
        "model_type": metrics_report["model_type"],
        "horizon_days": HORIZON_DAYS,
        "random_seed": RANDOM_SEED,
        "provenance": "MODEL",
        "nodes": nodes_list,
        "nodes_by_id": nodes_by_id,
        "regions": regions_forecast,
    }
    FORECAST_OUT.write_text(json.dumps(forecast_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved {FORECAST_OUT}")


if __name__ == "__main__":
    main()
