"""Probabilistic Arctic river ice-closure (freeze-up) forecasting model.

Replaces static climatology-only ice calendars with a strictly causal, calibrated
probabilistic freeze-up model ``P(ice_closure <= t_0 + h)`` for lead horizons
``h in {+7, +14, +21, +30}`` days, driven by ERA5 thermal and cumulative freezing
degree-day signals computed strictly from observations ``<= t_0`` (zero leakage):

- ``fdd_cum_h``: cumulative freezing degree-days since Sep 1 (``FDD / 100``).
- ``neg_temp_min_7d``: ``-min(T_2m[t_0-6..t_0])`` (recent extreme cold shock).
- ``neg_temp_mean_14d``: ``-mean(T_2m[t_0-13..t_0])`` (biweekly thermal deficit).
- ``cooling_trend_7d``: ``-(mean(T[t_0-6..t_0]) - mean(T[t_0-13..t_0-7]))``.
- ``target_doy_rel``: ``(doy(t_0) + h - mu_freeze_train) / sd_freeze_train``.
- ``horizon_norm``: ``h / 30.0``.
- ``clim_logit``: ``logit(P_clim(F <= doy(t_0) + h | F > doy(t_0)))`` fitted strictly on train years.

Objective ice-closure onset definition (consistent with ``ml/features.py``):
first autumn day (Sep-Nov) where the 7-day rolling mean ERA5 2m temperature
drops to or below ``FREEZE_UP_TEMP_C`` (``-2.0 C``).

Model architecture:
Monotone-constrained L2-regularized logistic regression fitted via convex L-BFGS-B
on strictly chronological training years (``w_j > 0`` for all physics-aligned
cold/horizon features), guaranteeing:
- ``0.0 <= P(ice_closure <= t) <= 1.0``
- Monotonicity in horizon: ``P(closure <= t1) <= P(closure <= t2)`` for ``t1 < t2``
- Physical monotonicity in thermal forcing: higher FDD / colder temperatures
  strictly increase ``P(closure <= t)`` whenever unsaturated.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.features import (
    FREEZE_UP_TEMP_C,
    StationSeries,
    load_station_series,
    resolve_station_for_node,
)
from ml.fetch_open_data import STATIONS

RAW_CACHE_DIR = ROOT_DIR / "data" / "raw_cache"
REGIONS_PATH = ROOT_DIR / "data" / "regions_2026.json"

DEFAULT_HORIZONS: tuple[int, ...] = (7, 14, 21, 30)
ICE_MODEL_METHOD = "PROBABILISTIC_ERA5_FDD_THERMAL_LOGREG"
ICE_FEATURE_NAMES: tuple[str, ...] = (
    "fdd_cum_h",
    "neg_temp_min_7d",
    "neg_temp_mean_14d",
    "cooling_trend_7d",
    "target_doy_rel",
    "horizon_norm",
    "clim_logit",
)

TRAIN_MIN_YEAR = 2015
AUTUMN_START_DOY = 227  # ~Aug 15
AUTUMN_END_DOY = 305  # ~Nov 1
DEFAULT_L2_ALPHA = 2.0
MIN_WEIGHT_BOUND = 0.02
DEFAULT_FALLBACK_FREEZE_DOY_MEAN = 280.0
DEFAULT_FALLBACK_FREEZE_DOY_SD = 6.0


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    arr = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-arr))


def detect_observed_freeze_up_in_year(
    series: StationSeries,
    year: int,
    max_date: date | None = None,
) -> tuple[date | None, int | None]:
    """Detect objective ERA5 autumn freeze-up onset strictly using observations ``<= max_date``.

    Definition matches ``ml/features.py``: first autumn day (months 9..11) with
    7-day rolling mean temperature ``<= FREEZE_UP_TEMP_C`` (``-2.0 C``).
    """
    idx_aut = np.where((series.years == int(year)) & (series.months >= 9) & (series.months <= 11))[0]
    for idx in idx_aut:
        dt = series.dates[int(idx)]
        if max_date is not None and dt > max_date:
            break
        if int(idx) >= 6 and float(np.mean(series.temp[int(idx) - 6 : int(idx) + 1])) <= FREEZE_UP_TEMP_C:
            return dt, int(series.doys[int(idx)])
    return None, None


def _fit_station_freeze_climatology(
    series: StationSeries,
    max_train_year: int,
    min_train_year: int = TRAIN_MIN_YEAR,
) -> dict[str, Any]:
    """Fit station freeze-up DOY distribution STRICTLY on ``[min_train_year..max_train_year]``."""
    freeze_doys: list[int] = []
    for y in range(int(min_train_year), int(max_train_year) + 1):
        _, fdoy = detect_observed_freeze_up_in_year(series, y)
        if fdoy is not None:
            freeze_doys.append(fdoy)

    if len(freeze_doys) >= 2:
        arr = np.asarray(freeze_doys, dtype=np.float64)
        mu = float(np.mean(arr))
        med = float(np.median(arr))
        sd = max(3.0, float(np.std(arr, ddof=1)))
    elif len(freeze_doys) == 1:
        mu = float(freeze_doys[0])
        med = float(freeze_doys[0])
        sd = DEFAULT_FALLBACK_FREEZE_DOY_SD
    else:
        mu = DEFAULT_FALLBACK_FREEZE_DOY_MEAN
        med = DEFAULT_FALLBACK_FREEZE_DOY_MEAN
        sd = DEFAULT_FALLBACK_FREEZE_DOY_SD

    return {
        "station_id": series.station_id,
        "min_train_year": int(min_train_year),
        "max_train_year": int(max_train_year),
        "n_train_years": len(freeze_doys),
        "freeze_doy_mean": mu,
        "freeze_doy_median": med,
        "freeze_doy_sd": sd,
    }


def _conditional_clim_prob(doy: int, horizon_days: int, clim: dict[str, Any]) -> float:
    """Conditional climatological survival probability ``P_clim(F <= doy + h | F > doy)``."""
    mu = float(clim["freeze_doy_mean"])
    sd = max(3.0, float(clim["freeze_doy_sd"]))
    p_le_doy = _normal_cdf((float(doy) - mu) / sd)
    p_gt_doy = max(1e-4, 1.0 - p_le_doy)
    p_le_tgt = _normal_cdf((float(doy + horizon_days) - mu) / sd)
    raw = (p_le_tgt - p_le_doy) / p_gt_doy
    return float(max(1e-3, min(1.0 - 1e-3, raw)))


def _extract_thermal_state(series: StationSeries, idx: int) -> dict[str, float]:
    """Extract strictly causal ERA5 thermal & FDD state using ONLY indices ``<= idx``."""
    i0 = max(0, int(idx))
    temp = series.temp
    w7_start = max(0, i0 - 6)
    w14_start = max(0, i0 - 13)
    prev7_end = max(1, i0 - 6)
    prev7_start = max(0, i0 - 13)

    def _finite_mean(arr: np.ndarray, default: float = 0.0) -> float:
        vals = arr[np.isfinite(arr)]
        return float(np.mean(vals)) if vals.size else default

    def _finite_min(arr: np.ndarray, default: float = 0.0) -> float:
        vals = arr[np.isfinite(arr)]
        return float(np.min(vals)) if vals.size else default

    temp_mean_7d = _finite_mean(temp[w7_start : i0 + 1], 0.0)
    temp_min_7d = _finite_min(temp[w7_start : i0 + 1], temp_mean_7d)
    temp_mean_14d = _finite_mean(temp[w14_start : i0 + 1], temp_mean_7d)
    temp_prev_7d = _finite_mean(temp[prev7_start:prev7_end], temp_mean_7d) if prev7_end > prev7_start else temp_mean_7d
    temp_delta_7d = temp_mean_7d - temp_prev_7d
    raw_fdd = float(series.fdd[i0])
    fdd_raw = max(0.0, raw_fdd) if math.isfinite(raw_fdd) else 0.0
    fdd_cum_h = fdd_raw / 100.0

    return {
        "fdd_raw_c_days": fdd_raw,
        "fdd_cum_h": fdd_cum_h,
        "temp_min_7d_c": temp_min_7d,
        "temp_mean_14d_c": temp_mean_14d,
        "temp_mean_7d_c": temp_mean_7d,
        "temp_delta_7d_c": temp_delta_7d,
    }


def _build_feature_row(
    thermal: dict[str, float],
    doy: int,
    horizon_days: int,
    clim: dict[str, Any],
) -> tuple[list[float], float]:
    """Build the 7 physics-aligned feature vector and conditional climatology probability."""
    mu = float(clim["freeze_doy_mean"])
    sd = max(3.0, float(clim["freeze_doy_sd"]))
    p_clim = _conditional_clim_prob(doy, horizon_days, clim)
    clim_logit = math.log(p_clim / (1.0 - p_clim))

    row = [
        float(thermal["fdd_cum_h"]),
        -float(thermal["temp_min_7d_c"]),
        -float(thermal["temp_mean_14d_c"]),
        -float(thermal["temp_delta_7d_c"]),
        (float(doy + horizon_days) - mu) / sd,
        float(horizon_days) / 30.0,
        clim_logit,
    ]
    return row, p_clim


def _fit_monotone_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2_alpha: float = DEFAULT_L2_ALPHA,
) -> dict[str, Any]:
    """Fit convex L2-regularized logistic regression with strictly positive physical weights."""
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    y_f = np.asarray(y, dtype=np.float64)
    n, d = Xs.shape

    def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = float(theta[d])
        z = Xs @ w + b
        p = _sigmoid(z)
        loss = float(np.mean(np.logaddexp(0.0, z) - y_f * z) + 0.5 * (l2_alpha / max(1, n)) * float(np.dot(w, w)))
        err = (p - y_f) / max(1, n)
        gw = Xs.T @ err + (l2_alpha / max(1, n)) * w
        gb = float(np.sum(err))
        return loss, np.append(gw, gb)

    bounds = [(MIN_WEIGHT_BOUND, None)] * d + [(None, None)]
    x0 = np.append(np.full(d, 0.2, dtype=np.float64), 0.0)
    res = minimize(_obj_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    weights = np.asarray(res.x[:d], dtype=np.float64)
    bias = float(res.x[d])

    return {
        "scaler": scaler,
        "weights": weights,
        "bias": bias,
        "l2_alpha": float(l2_alpha),
        "converged": bool(res.success),
    }


def _predict_logits(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Xs = model["scaler"].transform(X)
    return np.asarray(Xs @ model["weights"] + model["bias"], dtype=np.float64)


def _predict_proba(model: dict[str, Any], X: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    logits = _predict_logits(model, X)
    t_safe = max(0.25, float(temperature))
    return np.asarray(_sigmoid(logits / t_safe), dtype=np.float64)


def _expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and full reliability-diagram bins."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_total = 0.0
    bins: list[dict[str, Any]] = []
    n_tot = int(y_arr.size)

    for b in range(n_bins):
        lo = float(edges[b])
        hi = float(edges[b + 1])
        mask = (p_arr >= lo) & (p_arr < hi) if b < n_bins - 1 else (p_arr >= lo) & (p_arr <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(p_arr[mask]))
            obs_freq = float(np.mean(y_arr[mask]))
            gap = abs(obs_freq - mean_p)
            ece_total += (cnt / max(1, n_tot)) * gap
            bins.append(
                {
                    "bin_lower": round(lo, 2),
                    "bin_upper": round(hi, 2),
                    "count": cnt,
                    "mean_predicted_prob": round(mean_p, 4),
                    "observed_frequency": round(obs_freq, 4),
                    "abs_gap": round(gap, 4),
                }
            )
        else:
            bins.append(
                {
                    "bin_lower": round(lo, 2),
                    "bin_upper": round(hi, 2),
                    "count": 0,
                    "mean_predicted_prob": None,
                    "observed_frequency": None,
                    "abs_gap": None,
                }
            )
    return float(ece_total), bins


def _discover_cached_stations_and_regions() -> tuple[
    dict[str, StationSeries],
    dict[str, list[str]],
]:
    csv_files = sorted(RAW_CACHE_DIR.glob("*_2015_2026.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *_2015_2026.csv files found in {RAW_CACHE_DIR}")

    stations: dict[str, StationSeries] = {}
    for p in csv_files:
        series = load_station_series(p)
        stations[series.station_id] = series

    station_coords: dict[str, tuple[float, float]] = {}
    for sid, cfg in STATIONS.items():
        if sid in stations:
            station_coords[sid] = tuple(cfg["weather_coords"])  # type: ignore[assignment]

    region_groups: dict[str, list[str]] = {}
    if REGIONS_PATH.is_file():
        payload = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
        for reg in payload.get("regions", []):
            rid = str(reg["region_id"])
            sids: list[str] = []
            for node in reg.get("nodes", []):
                sid, _, _ = resolve_station_for_node(node, station_coords)
                if sid is not None and sid not in sids:
                    sids.append(sid)
            if sids:
                region_groups[rid] = sids

    return stations, region_groups


def _build_chronological_ice_dataset(
    stations: dict[str, StationSeries],
    max_train_year: int,
    eval_years: Iterable[int],
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> tuple[
    dict[str, dict[str, Any]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[int, dict[str, Any]],
]:
    """Construct zero-leakage train (``<= max_train_year``) and eval datasets."""
    clims: dict[str, dict[str, Any]] = {
        sid: _fit_station_freeze_climatology(series, max_train_year=max_train_year)
        for sid, series in sorted(stations.items())
    }

    def _collect(years_iter: Iterable[int]) -> dict[str, Any]:
        X_rows: list[list[float]] = []
        y_rows: list[int] = []
        p_clim_rows: list[float] = []
        p_static_rows: list[float] = []
        metas: list[dict[str, Any]] = []
        right_censored = 0

        for sid, series in sorted(stations.items()):
            clim = clims[sid]
            last_dt = series.dates[-1]
            for yr in sorted(years_iter):
                fdt, _ = detect_observed_freeze_up_in_year(series, yr)
                idxs = np.where(
                    (series.years == int(yr))
                    & (series.doys >= AUTUMN_START_DOY)
                    & (series.doys <= AUTUMN_END_DOY)
                )[0]
                for idx_raw in idxs:
                    idx = int(idx_raw)
                    dt = series.dates[idx]
                    # Only score pre-freeze active open-water forecast checkpoints
                    if fdt is not None and dt >= fdt:
                        continue
                    doy = int(series.doys[idx])
                    thermal = _extract_thermal_state(series, idx)
                    for h in horizons:
                        t_tgt = dt + timedelta(days=int(h))
                        if fdt is not None:
                            label = 1 if fdt <= t_tgt else 0
                        else:
                            if t_tgt <= last_dt:
                                label = 0
                            else:
                                right_censored += 1
                                continue
                        feat_row, p_clim = _build_feature_row(thermal, doy, int(h), clim)
                        p_static = 1.0 if float(doy + int(h)) >= float(clim["freeze_doy_median"]) else 0.0
                        X_rows.append(feat_row)
                        y_rows.append(label)
                        p_clim_rows.append(p_clim)
                        p_static_rows.append(p_static)
                        metas.append(
                            {
                                "station_id": sid,
                                "year": int(yr),
                                "as_of_date": dt.isoformat(),
                                "horizon_days": int(h),
                                "target_date": t_tgt.isoformat(),
                            }
                        )

        return {
            "X": np.asarray(X_rows, dtype=np.float64) if X_rows else np.empty((0, len(ICE_FEATURE_NAMES)), dtype=np.float64),
            "y": np.asarray(y_rows, dtype=np.int32),
            "p_clim": np.asarray(p_clim_rows, dtype=np.float64),
            "p_static": np.asarray(p_static_rows, dtype=np.float64),
            "metas": metas,
            "right_censored_excluded": right_censored,
        }

    tr_bundle = _collect(range(TRAIN_MIN_YEAR, int(max_train_year) + 1))
    ev_bundles = {int(yr): _collect([int(yr)]) for yr in eval_years}
    return (
        clims,
        tr_bundle["X"],
        tr_bundle["y"],
        tr_bundle["p_clim"],
        tr_bundle["p_static"],
        ev_bundles,
    )


def _evaluate_prob_metrics(
    y_true: np.ndarray,
    prob_model: np.ndarray,
    prob_clim: np.ndarray,
    prob_static: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    y_arr = np.asarray(y_true, dtype=np.int32)
    pm = np.clip(np.asarray(prob_model, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pc = np.clip(np.asarray(prob_clim, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    ps = np.clip(np.asarray(prob_static, dtype=np.float64), 0.0, 1.0)

    bs_m = float(brier_score_loss(y_arr, pm))
    bs_c = float(brier_score_loss(y_arr, pc))
    bs_s = float(brier_score_loss(y_arr, ps))
    bss_clim = 1.0 - (bs_m / bs_c) if bs_c > 1e-12 else 0.0
    bss_static = 1.0 - (bs_m / bs_s) if bs_s > 1e-12 else 0.0
    ece_m, cal_bins = _expected_calibration_error(y_arr, pm, n_bins=n_bins)
    ece_c, _ = _expected_calibration_error(y_arr, pc, n_bins=n_bins)

    has_both = len(np.unique(y_arr)) == 2
    auc_m = float(roc_auc_score(y_arr, pm)) if has_both else None
    auc_c = float(roc_auc_score(y_arr, pc)) if has_both else None

    return {
        "n_samples": int(y_arr.size),
        "positive_rate": round(float(np.mean(y_arr)), 4) if y_arr.size else 0.0,
        "brier_score": round(bs_m, 4),
        "climatology_brier_score": round(bs_c, 4),
        "static_calendar_brier_score": round(bs_s, 4),
        "bss_vs_climatology": round(bss_clim, 4),
        "bss_vs_static_calendar": round(bss_static, 4),
        "ece": round(ece_m, 4),
        "climatology_ece": round(ece_c, 4),
        "roc_auc": round(auc_m, 4) if auc_m is not None else None,
        "climatology_roc_auc": round(auc_c, 4) if auc_c is not None else None,
        "calibration_bins": cal_bins,
    }


@lru_cache(maxsize=8)
def _get_fitted_ice_bundle(max_train_year: int = 2025) -> dict[str, Any]:
    """Fit and cache the strictly chronological monotone logistic ice-closure bundle."""
    stations, _ = _discover_cached_stations_and_regions()
    clims, X_tr, y_tr, _, _, _ = _build_chronological_ice_dataset(
        stations=stations,
        max_train_year=int(max_train_year),
        eval_years=[],
        horizons=DEFAULT_HORIZONS,
    )
    model = _fit_monotone_logistic(X_tr, y_tr, l2_alpha=DEFAULT_L2_ALPHA)
    return {
        "max_train_year": int(max_train_year),
        "model": model,
        "clims": clims,
        "feature_names": list(ICE_FEATURE_NAMES),
    }


def _find_causal_index(series: StationSeries, target_date: date) -> int:
    """Find the largest index ``i`` such that ``series.dates[i] <= target_date``."""
    idx = 0
    for i, dt in enumerate(series.dates):
        if dt <= target_date:
            idx = i
        else:
            break
    return idx


def _resolve_station_clim_causal(
    station_series: StationSeries,
    as_of_dt: date,
    cached_clims: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Resolve station freeze climatology strictly from years ``< as_of_dt.year`` (zero leakage)."""
    prior_max_year = as_of_dt.year - 1
    prior_doys: list[int] = []
    min_yr = int(np.min(station_series.years)) if station_series.years.size else TRAIN_MIN_YEAR
    for y in range(min_yr, prior_max_year + 1):
        _, fdoy = detect_observed_freeze_up_in_year(station_series, y)
        if fdoy is not None:
            prior_doys.append(fdoy)

    if len(prior_doys) >= 2:
        arr = np.asarray(prior_doys, dtype=np.float64)
        return {
            "station_id": station_series.station_id,
            "min_train_year": min_yr,
            "max_train_year": prior_max_year,
            "n_train_years": len(prior_doys),
            "freeze_doy_mean": float(np.mean(arr)),
            "freeze_doy_median": float(np.median(arr)),
            "freeze_doy_sd": max(3.0, float(np.std(arr, ddof=1))),
        }

    if station_series.station_id in cached_clims:
        cached = cached_clims[station_series.station_id]
        if int(cached.get("max_train_year", 9999)) < as_of_dt.year:
            return cached

    if len(prior_doys) == 1:
        return {
            "station_id": station_series.station_id,
            "min_train_year": min_yr,
            "max_train_year": prior_max_year,
            "n_train_years": 1,
            "freeze_doy_mean": float(prior_doys[0]),
            "freeze_doy_median": float(prior_doys[0]),
            "freeze_doy_sd": DEFAULT_FALLBACK_FREEZE_DOY_SD,
        }

    return {
        "station_id": station_series.station_id,
        "min_train_year": min_yr,
        "max_train_year": prior_max_year,
        "n_train_years": 0,
        "freeze_doy_mean": DEFAULT_FALLBACK_FREEZE_DOY_MEAN,
        "freeze_doy_median": DEFAULT_FALLBACK_FREEZE_DOY_MEAN,
        "freeze_doy_sd": DEFAULT_FALLBACK_FREEZE_DOY_SD,
    }


def predict_probabilistic_ice_closure(
    station_series: StationSeries,
    as_of_date: date | str,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
) -> dict[str, Any]:
    """Predict calibrated ``P(ice_closure <= as_of_date + h)`` strictly from observations ``<= as_of_date``.

    Zero data leakage guarantee:
    - Model weights are trained strictly on years ``<= min(2025, as_of_date.year - 1)``.
    - Station freeze climatology uses strictly years ``< as_of_date.year``.
    - All thermal/FDD features and observed-freeze checks read ONLY ``station_series``
      entries with ``date <= as_of_date``. Perturbing any future temperatures after
      ``as_of_date`` has identically zero effect on the returned probabilities.
    """
    req_dt = date.fromisoformat(as_of_date) if isinstance(as_of_date, str) else as_of_date
    sorted_horizons = tuple(sorted({int(h) for h in horizons if int(h) > 0}))
    if not sorted_horizons:
        raise ValueError("horizons must contain at least one positive integer day offset")

    # Clamp training cutoff strictly before as_of_date.year (never peeking into forecast year)
    train_cutoff = min(2025, req_dt.year - 1)
    idx = _find_causal_index(station_series, req_dt)
    used_dt = station_series.dates[idx]
    doy = int(station_series.doys[idx])

    if train_cutoff >= 2018:
        bundle = _get_fitted_ice_bundle(max_train_year=train_cutoff)
        model = bundle["model"]
        cached_clims = bundle["clims"]
    else:
        # Strictly zero future leakage for historical dates <= 2018: do NOT fall back to 2024 weights/clims.
        model = None
        cached_clims = {}

    clim = _resolve_station_clim_causal(station_series, used_dt, cached_clims)
    thermal = _extract_thermal_state(station_series, idx)

    obs_freeze_dt, _ = detect_observed_freeze_up_in_year(
        station_series,
        year=used_dt.year,
        max_date=used_dt,
    )
    already_frozen = obs_freeze_dt is not None

    if already_frozen:
        probs_model = np.ones(len(sorted_horizons), dtype=np.float64)
        probs_clim = np.array(
            [_conditional_clim_prob(doy, h, clim) for h in sorted_horizons],
            dtype=np.float64,
        )
        expected_freeze_dt = obs_freeze_dt
    elif model is None:
        # Causal climatology-only fallback (uses strictly years < used_dt.year or static priors)
        clim_probs_list = [_conditional_clim_prob(doy, h, clim) for h in sorted_horizons]
        probs_clim = np.clip(np.maximum.accumulate(np.asarray(clim_probs_list, dtype=np.float64)), 0.0, 1.0)
        probs_model = probs_clim.copy()
        expected_freeze_dt = date(used_dt.year, 1, 1) + timedelta(
            days=int(round(float(clim["freeze_doy_median"]))) - 1
        )
    else:
        feat_rows: list[list[float]] = []
        clim_probs_list: list[float] = []
        for h in sorted_horizons:
            row, pc = _build_feature_row(thermal, doy, h, clim)
            feat_rows.append(row)
            clim_probs_list.append(pc)
        X_q = np.asarray(feat_rows, dtype=np.float64)
        probs_raw = _predict_proba(model, X_q, temperature=1.0)
        # Enforce cumulative non-decreasing monotonicity across horizons and [0, 1] bounds
        probs_model = np.clip(np.maximum.accumulate(probs_raw), 0.0, 1.0)
        probs_clim = np.clip(np.maximum.accumulate(np.asarray(clim_probs_list, dtype=np.float64)), 0.0, 1.0)

        # Estimate P=0.5 median freeze-up date over a causal 1..90 day scan
        scan_h = list(range(1, 91))
        X_scan = np.asarray([_build_feature_row(thermal, doy, h, clim)[0] for h in scan_h], dtype=np.float64)
        p_scan = np.maximum.accumulate(_predict_proba(model, X_scan, temperature=1.0))
        cross = np.where(p_scan >= 0.5)[0]
        if cross.size > 0:
            h_med = int(scan_h[int(cross[0])])
            expected_freeze_dt = used_dt + timedelta(days=h_med)
        else:
            expected_freeze_dt = date(used_dt.year, 1, 1) + timedelta(
                days=int(round(float(clim["freeze_doy_median"]))) - 1
            )

    ice_closure_prob: dict[str, float] = {}
    ice_closure_curve: list[dict[str, Any]] = []
    for h, pm, pc in zip(sorted_horizons, probs_model, probs_clim):
        pm_r = round(float(pm), 4)
        pc_r = round(float(pc), 4)
        ice_closure_prob[f"{h}d"] = pm_r
        ice_closure_curve.append(
            {
                "horizon_days": int(h),
                "target_date": (used_dt + timedelta(days=int(h))).isoformat(),
                "prob_ice_closure": pm_r,
                "climatology_prob": pc_r,
                "delta_vs_climatology": round(pm_r - pc_r, 4),
            }
        )

    def _nearest_prob(target_h: int) -> float:
        best_h = min(sorted_horizons, key=lambda x: abs(x - target_h))
        return ice_closure_prob[f"{best_h}d"]

    return {
        "station_id": station_series.station_id,
        "as_of_date": used_dt.isoformat(),
        "already_frozen": bool(already_frozen),
        "observed_freeze_up_date": obs_freeze_dt.isoformat() if obs_freeze_dt else None,
        "horizons_days": list(sorted_horizons),
        "ice_closure_prob": ice_closure_prob,
        "ice_closure_curve": ice_closure_curve,
        "prob_14d": _nearest_prob(14),
        "prob_30d": _nearest_prob(30),
        "expected_freeze_up_date": expected_freeze_dt.isoformat(),
        "predicted_freeze_up_doy_p50": int(expected_freeze_dt.timetuple().tm_yday),
        "thermal_drivers": {
            "fdd_cum_h": round(float(thermal["fdd_cum_h"]), 4),
            "fdd_raw_c_days": round(float(thermal["fdd_raw_c_days"]), 2),
            "temp_min_7d_c": round(float(thermal["temp_min_7d_c"]), 2),
            "temp_mean_14d_c": round(float(thermal["temp_mean_14d_c"]), 2),
            "temp_mean_7d_c": round(float(thermal["temp_mean_7d_c"]), 2),
            "temp_delta_7d_c": round(float(thermal["temp_delta_7d_c"]), 2),
            "clim_freeze_doy_mean": round(float(clim["freeze_doy_mean"]), 2),
            "clim_freeze_doy_sd": round(float(clim["freeze_doy_sd"]), 2),
        },
        "model_method": ICE_MODEL_METHOD,
        "train_max_year": int(train_cutoff),
        "provenance": "MODEL",
    }


def aggregate_region_ice_closure(station_preds: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-station probabilistic ice-closure predictions cleanly to region level."""
    if not station_preds:
        return {}

    horizons = list(station_preds[0]["horizons_days"])
    prob_map: dict[str, float] = {}
    curve: list[dict[str, Any]] = []
    for idx_h, h in enumerate(horizons):
        key = f"{h}d"
        pm = float(np.mean([p["ice_closure_prob"][key] for p in station_preds]))
        pc = float(np.mean([p["ice_closure_curve"][idx_h]["climatology_prob"] for p in station_preds]))
        pm_r = round(pm, 4)
        pc_r = round(pc, 4)
        prob_map[key] = pm_r
        curve.append(
            {
                "horizon_days": int(h),
                "target_date": station_preds[0]["ice_closure_curve"][idx_h]["target_date"],
                "prob_ice_closure": pm_r,
                "climatology_prob": pc_r,
                "delta_vs_climatology": round(pm_r - pc_r, 4),
            }
        )

    # Guarantee monotonicity after rounding/averaging
    running_max = 0.0
    for item in curve:
        running_max = max(running_max, float(item["prob_ice_closure"]))
        clamped = round(running_max, 4)
        item["prob_ice_closure"] = clamped
        item["delta_vs_climatology"] = round(clamped - float(item["climatology_prob"]), 4)
        prob_map[f"{item['horizon_days']}d"] = clamped

    exp_ords = [date.fromisoformat(p["expected_freeze_up_date"]).toordinal() for p in station_preds]
    med_exp_dt = date.fromordinal(int(round(float(np.median(exp_ords))))).isoformat()

    return {
        "as_of_date": station_preds[0]["as_of_date"],
        "stations_used": [p["station_id"] for p in station_preds],
        "already_frozen_any": any(bool(p["already_frozen"]) for p in station_preds),
        "horizons_days": horizons,
        "ice_closure_prob": prob_map,
        "ice_closure_curve": curve,
        "prob_14d": prob_map.get("14d", curve[0]["prob_ice_closure"]),
        "prob_30d": prob_map.get("30d", curve[-1]["prob_ice_closure"]),
        "expected_freeze_up_date": med_exp_dt,
        "thermal_drivers_mean": {
            "fdd_cum_h": round(float(np.mean([p["thermal_drivers"]["fdd_cum_h"] for p in station_preds])), 4),
            "temp_min_7d_c": round(float(np.mean([p["thermal_drivers"]["temp_min_7d_c"] for p in station_preds])), 2),
            "temp_mean_14d_c": round(float(np.mean([p["thermal_drivers"]["temp_mean_14d_c"] for p in station_preds])), 2),
        },
        "model_method": ICE_MODEL_METHOD,
        "provenance": "MODEL",
    }


def _slice_eval_dict(
    ev_bundle: dict[str, Any],
    probs: np.ndarray,
    region_groups: dict[str, list[str]],
    horizons: tuple[int, ...],
) -> dict[str, Any]:
    y = ev_bundle["y"]
    pc = ev_bundle["p_clim"]
    ps = ev_bundle["p_static"]
    metas = ev_bundle["metas"]

    agg = _evaluate_prob_metrics(y, probs, pc, ps)
    agg["right_censored_excluded"] = int(ev_bundle["right_censored_excluded"])

    per_region: dict[str, Any] = {}
    for rid, sids in region_groups.items():
        sid_set = set(sids)
        idxs = [i for i, m in enumerate(metas) if m["station_id"] in sid_set]
        if idxs:
            per_region[rid] = _evaluate_prob_metrics(y[idxs], probs[idxs], pc[idxs], ps[idxs])
            per_region[rid]["stations"] = sorted(sid_set)
    agg["per_region"] = per_region

    per_horizon: dict[str, Any] = {}
    for h in horizons:
        idxs = [i for i, m in enumerate(metas) if int(m["horizon_days"]) == int(h)]
        if idxs:
            per_horizon[f"{h}d"] = _evaluate_prob_metrics(y[idxs], probs[idxs], pc[idxs], ps[idxs])
    agg["per_horizon"] = per_horizon
    return agg


@lru_cache(maxsize=1)
def get_ice_calibration_summary() -> dict[str, Any]:
    """Lightweight cached calibration summary for embedding in ``build_region_forecast()``."""
    bm = run_ice_model_benchmark()
    cv = bm["walk_forward_cv_2021_2025"]
    h26 = bm["holdout_2026_train_le_2025"]
    return {
        "model_method": ICE_MODEL_METHOD,
        "cv_2021_2025_brier": cv["brier_score"],
        "cv_2021_2025_bss_vs_climatology": cv["bss_vs_climatology"],
        "cv_2021_2025_bss_vs_static_calendar": cv["bss_vs_static_calendar"],
        "cv_2021_2025_ece": cv["ece"],
        "cv_2021_2025_roc_auc": cv["roc_auc"],
        "holdout_2026_brier": h26["brier_score"],
        "holdout_2026_bss_vs_climatology": h26["bss_vs_climatology"],
        "holdout_2026_bss_vs_static_calendar": h26["bss_vs_static_calendar"],
        "holdout_2026_ece": h26["ece"],
        "holdout_2026_roc_auc": h26["roc_auc"],
        "provenance": "MODEL",
    }


def run_ice_model_benchmark(horizons: tuple[int, ...] = DEFAULT_HORIZONS) -> dict[str, Any]:
    """Run full chronological walk-forward CV (2021-2025) + Val 2025 + Holdout Test 2026 benchmark."""
    t_start = time.perf_counter()
    stations, region_groups = _discover_cached_stations_and_regions()
    cv_years = [2021, 2022, 2023, 2024, 2025]

    # 1. Expanding-window chronological Walk-Forward CV (2021..2025)
    oof_logits: list[np.ndarray] = []
    oof_probs: list[np.ndarray] = []
    oof_y: list[np.ndarray] = []
    oof_clim: list[np.ndarray] = []
    oof_static: list[np.ndarray] = []
    oof_metas: list[dict[str, Any]] = []
    cv_per_year: dict[str, Any] = {}

    for vy in cv_years:
        _, X_tr, y_tr, _, _, ev_map = _build_chronological_ice_dataset(
            stations=stations,
            max_train_year=vy - 1,
            eval_years=[vy],
            horizons=horizons,
        )
        model_cv = _fit_monotone_logistic(X_tr, y_tr, l2_alpha=DEFAULT_L2_ALPHA)
        ev = ev_map[vy]
        z_v = _predict_logits(model_cv, ev["X"])
        p_v = np.asarray(_sigmoid(z_v), dtype=np.float64)
        cv_per_year[str(vy)] = _evaluate_prob_metrics(ev["y"], p_v, ev["p_clim"], ev["p_static"])
        oof_logits.append(z_v)
        oof_probs.append(p_v)
        oof_y.append(ev["y"])
        oof_clim.append(ev["p_clim"])
        oof_static.append(ev["p_static"])
        oof_metas.extend(ev["metas"])

    all_oof_z = np.concatenate(oof_logits)
    all_oof_p = np.concatenate(oof_probs)
    all_oof_y = np.concatenate(oof_y)
    all_oof_c = np.concatenate(oof_clim)
    all_oof_s = np.concatenate(oof_static)

    cv_agg = _slice_eval_dict(
        {
            "y": all_oof_y,
            "p_clim": all_oof_c,
            "p_static": all_oof_s,
            "metas": oof_metas,
            "right_censored_excluded": 0,
        },
        all_oof_p,
        region_groups=region_groups,
        horizons=horizons,
    )
    cv_agg["per_year"] = cv_per_year

    # Chronological OOF temperature-scaling calibration diagnostic (strictly <= 2025)
    t_opt = float(
        minimize_scalar(
            lambda t: float(log_loss(all_oof_y, _sigmoid(all_oof_z / t))),
            bounds=(0.5, 2.5),
            method="bounded",
        ).x
    )
    oof_p_temp = np.asarray(_sigmoid(all_oof_z / t_opt), dtype=np.float64)
    oof_temp_metrics = _evaluate_prob_metrics(all_oof_y, oof_p_temp, all_oof_c, all_oof_s)

    # 2. Split A: Train <= 2024, Val 2025, Holdout Test 2026 (aligned with ml/train_forecast.py)
    _, X_tr24, y_tr24, _, _, ev24 = _build_chronological_ice_dataset(
        stations=stations,
        max_train_year=2024,
        eval_years=[2025, 2026],
        horizons=horizons,
    )
    model_24 = _fit_monotone_logistic(X_tr24, y_tr24, l2_alpha=DEFAULT_L2_ALPHA)
    p_val25 = _predict_proba(model_24, ev24[2025]["X"])
    p_test26_tr24 = _predict_proba(model_24, ev24[2026]["X"])
    val_2025_report = _slice_eval_dict(ev24[2025], p_val25, region_groups=region_groups, horizons=horizons)
    test_2026_tr24_report = _slice_eval_dict(ev24[2026], p_test26_tr24, region_groups=region_groups, horizons=horizons)

    # 3. Split B: Production Walk-Forward Train <= 2025 -> Holdout Test 2026
    t_fit0 = time.perf_counter()
    _, X_tr25, y_tr25, _, _, ev25 = _build_chronological_ice_dataset(
        stations=stations,
        max_train_year=2025,
        eval_years=[2026],
        horizons=horizons,
    )
    model_25 = _fit_monotone_logistic(X_tr25, y_tr25, l2_alpha=DEFAULT_L2_ALPHA)
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    t_pred0 = time.perf_counter()
    p_test26_tr25 = _predict_proba(model_25, ev25[2026]["X"])
    pred_ms = (time.perf_counter() - t_pred0) * 1000.0
    test_2026_tr25_report = _slice_eval_dict(ev25[2026], p_test26_tr25, region_groups=region_groups, horizons=horizons)

    # Sample operational lead-time curves at Sep 20, 2026 for each cached station
    sample_curves: dict[str, Any] = {}
    t_q0 = time.perf_counter()
    for sid, series in sorted(stations.items()):
        sample_curves[sid] = predict_probabilistic_ice_closure(series, date(2026, 9, 20), horizons=horizons)
    query_ms = ((time.perf_counter() - t_q0) * 1000.0) / max(1, len(stations))
    test_2026_tr25_report["sample_curves_2026_09_20"] = sample_curves

    total_ms = (time.perf_counter() - t_start) * 1000.0
    fitted_weights = {
        fname: round(float(w), 4)
        for fname, w in zip(ICE_FEATURE_NAMES, model_25["weights"])
    }

    return {
        "provenance": "MODEL",
        "model_method": ICE_MODEL_METHOD,
        "freeze_onset_definition": (
            f"First autumn day (Sep-Nov) with 7-day rolling mean ERA5 2m temperature <= {FREEZE_UP_TEMP_C:.1f} C"
        ),
        "horizons_days": list(horizons),
        "feature_names": list(ICE_FEATURE_NAMES),
        "fitted_weights_train_le_2025": fitted_weights,
        "fitted_bias_train_le_2025": round(float(model_25["bias"]), 4),
        "n_train_rows_le_2024": int(X_tr24.shape[0]),
        "n_train_rows_le_2025": int(X_tr25.shape[0]),
        "zero_leakage_guarantees": [
            "All station freeze-up climatologies (mean, median, sd) fitted strictly on years <= max_train_year.",
            "All thermal/FDD features (fdd_cum_h, temp_min_7d, temp_mean_14d, temp_delta_7d) computed strictly from ERA5 dates <= as_of_date.",
            "Right-censored 2026 samples whose target date exceeds cached ERA5 horizon (2026-10-15) without observed freeze-up are explicitly excluded, never imputed.",
            "Monotone positive physical weights guarantee P(closure <= t1) <= P(closure <= t2) and colder FDD increases P(closure <= t).",
        ],
        "walk_forward_cv_2021_2025": cv_agg,
        "val_2025_train_le_2024": val_2025_report,
        "holdout_2026_train_le_2024": test_2026_tr24_report,
        "holdout_2026_train_le_2025": test_2026_tr25_report,
        "calibration_diagnostics": {
            "primary_method": "l2_regularized_monotone_logistic_mle",
            "l2_alpha": float(DEFAULT_L2_ALPHA),
            "oof_2021_2025_raw_brier": cv_agg["brier_score"],
            "oof_2021_2025_raw_ece": cv_agg["ece"],
            "oof_temperature_scaling_t": round(t_opt, 4),
            "oof_temperature_scaled_brier": oof_temp_metrics["brier_score"],
            "oof_temperature_scaled_ece": oof_temp_metrics["ece"],
        },
        "fit_ms_train_le_2025": round(fit_ms, 3),
        "predict_ms_holdout_2026": round(pred_ms, 3),
        "predict_latency_ms_per_query": round(query_ms, 3),
        "latency_ms": round(total_ms, 2),
    }


if __name__ == "__main__":
    res = run_ice_model_benchmark()
    print(json.dumps(
        {
            "cv_2021_2025": {k: res["walk_forward_cv_2021_2025"][k] for k in ("n_samples", "brier_score", "climatology_brier_score", "static_calendar_brier_score", "bss_vs_climatology", "bss_vs_static_calendar", "ece", "roc_auc")},
            "val_2025": {k: res["val_2025_train_le_2024"][k] for k in ("n_samples", "brier_score", "climatology_brier_score", "bss_vs_climatology", "ece", "roc_auc")},
            "holdout_2026_le_2025": {k: res["holdout_2026_train_le_2025"][k] for k in ("n_samples", "right_censored_excluded", "brier_score", "climatology_brier_score", "static_calendar_brier_score", "bss_vs_climatology", "bss_vs_static_calendar", "ece", "roc_auc")},
            "latency_ms": res["latency_ms"],
        },
        indent=2,
        ensure_ascii=False,
    ))
