"""Быстрый интерфейс бандла для сервиса прогноза."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.config import (ALL_QUANTILES, ARTIFACTS_DIR, CDF_MAX_PROBABILITY,
                       CDF_MIN_PROBABILITY, DECADE_WINDOWS, DEPTH_CALIBRATION_START, H_DAYS)
from ml.features import build_feature_matrix
from ml.series import PointSeries, load_point_series


def load_bundle(path: Path | None = None) -> dict[str, Any]:
    bundle_path = path or ARTIFACTS_DIR / "forecast_bundle_v3.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Нет бандла прогноза: {bundle_path}")
    bundle = joblib.load(bundle_path)
    if bundle.get("schema_version") != "3.0":
        raise ValueError(f"Неподдерживаемая версия бандла: {bundle.get('schema_version')}")
    return bundle


def calibrated_quantiles(prediction: np.ndarray, correction: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(np.asarray(prediction) + np.asarray(correction), axis=-1)


def _predict(bundle: dict[str, Any], point_id: str, ps: PointSeries, as_of_idx: int,
             layer: str, horizons: list[int]) -> np.ndarray:
    if ps.point_id != point_id:
        raise ValueError(f"Ряд {ps.point_id} не соответствует точке {point_id}")
    context = bundle["contexts"][point_id]
    features = build_feature_matrix(ps, np.array([as_of_idx]), context)
    X = np.repeat(features, len(horizons), axis=0)
    X[:, -1] = horizons
    river = ps.river
    model = bundle["models"][layer][river]
    raw = model.predict_quantiles(X)
    if layer == "decade":
        for i, horizon in enumerate(horizons):
            if bundle["decade_source"][river][str(horizon)] == "CLIMATOLOGY":
                raw[i] = bundle["decade_climatology_model"].predict_quantiles(X[i:i + 1])[0]
    corrections = np.array([bundle["conformal"][layer][river][str(h)] for h in horizons])
    return calibrated_quantiles(raw, corrections)


def predict_daily_quantiles(bundle: dict[str, Any], point_id: str, as_of_idx: int,
                            ps: PointSeries | None = None) -> np.ndarray:
    """Возвращает log(Q[t+h]/Q[t]), строки h=1..14, колонки ALL_QUANTILES."""
    return _predict(bundle, point_id, ps or load_point_series(point_id), as_of_idx,
                    "daily", list(range(1, H_DAYS + 1)))


def predict_decade_quantiles(bundle: dict[str, Any], point_id: str, as_of_idx: int,
                             ps: PointSeries | None = None) -> np.ndarray:
    """Возвращает квантиль минимума log(Q) по пяти декадным окнам."""
    return _predict(bundle, point_id, ps or load_point_series(point_id), as_of_idx,
                    "decade", list(range(1, len(DECADE_WINDOWS) + 1)))


def cdf_below(quantiles: np.ndarray, threshold_log_ratio: float) -> float:
    """Линейная интерполяция CDF и линейные хвосты, границы [0.001, 0.999]."""
    values = np.maximum.accumulate(np.asarray(quantiles, dtype=float))
    if values.shape != (len(ALL_QUANTILES),):
        raise ValueError("Неверное число квантилей для CDF")
    unique_values, indices = np.unique(values, return_index=True)
    probabilities = np.asarray(ALL_QUANTILES)[indices]
    if len(unique_values) == 1:
        return float(CDF_MIN_PROBABILITY if threshold_log_ratio < unique_values[0]
                     else CDF_MAX_PROBABILITY)
    left_slope = (probabilities[1] - probabilities[0]) / (unique_values[1] - unique_values[0])
    right_slope = (probabilities[-1] - probabilities[-2]) / (unique_values[-1] - unique_values[-2])
    if threshold_log_ratio < unique_values[0]:
        probability = probabilities[0] + left_slope * (threshold_log_ratio - unique_values[0])
    elif threshold_log_ratio > unique_values[-1]:
        probability = probabilities[-1] + right_slope * (threshold_log_ratio - unique_values[-1])
    else:
        probability = np.interp(threshold_log_ratio, unique_values, probabilities)
    return float(np.clip(probability, CDF_MIN_PROBABILITY, CDF_MAX_PROBABILITY))


def predict_below_probability(bundle: dict[str, Any], point_id: str, as_of_idx: int,
                              horizon: int, draft_cm: float, anchor_depth_cm: float,
                              ps: PointSeries | None = None, water_drop_cm: float = 0.0) -> float:
    """Вероятность глубины ниже осадки из выбранного по OOF метода."""
    if anchor_depth_cm <= 0 or draft_cm <= 0:
        raise ValueError("Глубина якоря и осадка должны быть положительными")
    point = ps or load_point_series(point_id)
    rating = next((value for value in bundle["ratings"].values() if value["point_id"] == point_id), None)
    if rating is None:
        raise ValueError(f"Нет кривой глубины для {point_id}")
    if rating.get("available_from") and str(point.dates[as_of_idx]) < rating["available_from"]:
        rating = rating["prior"]
    quantiles = predict_daily_quantiles(bundle, point_id, as_of_idx, point)[horizon - 1]
    as_of_date = str(point.dates[as_of_idx])
    if bundle.get("depth_calibration_enabled", False):
        depth = anchor_depth_cm * np.exp(float(rating["b"]) * quantiles)
        region_kind = "evenkia" if point.river == "Нижняя Тунгуска" else "yakutia"
        calibrated_depth = apply_depth_calibration(bundle, depth, horizon, as_of_date,
                                                   region_kind, water_drop_cm)
        return cdf_below(calibrated_depth, draft_cm)
    threshold = float(np.log(draft_cm / anchor_depth_cm) / max(float(rating["b"]), 1e-6))
    if bundle["probability_method"] == "quantile_cdf":
        return cdf_below(quantiles, threshold)
    features = build_feature_matrix(point, np.array([as_of_idx]), bundle["contexts"][point_id])
    features[0, -1] = horizon
    X = np.column_stack([features, [threshold]])
    raw = bundle["probability_model"]["classifier"].predict_proba(X)[0, 1]
    return float(bundle["probability_model"]["isotonic"].predict([raw])[0])


def rating_for_date(bundle: dict[str, Any], segment_id: str, as_of_date: str) -> dict[str, Any]:
    rating = bundle["ratings"][segment_id]
    if rating.get("available_from") and as_of_date < rating["available_from"]:
        return rating["prior"]
    return rating


def apply_depth_calibration(bundle: dict[str, Any], depth_quantiles_cm: np.ndarray,
                            horizon_or_window: int | tuple[int, int], as_of_date: str,
                            region_kind: str, water_drop_cm: float = 0.0) -> np.ndarray:
    """Применяет поправку глубины после выбора кривой и до сценарного сгона."""
    values = np.asarray(depth_quantiles_cm, dtype=float)
    if values.shape[-1] != len(ALL_QUANTILES) or not np.all(np.isfinite(values)):
        raise ValueError(f"Глубины должны содержать {len(ALL_QUANTILES)} конечных квантилей")
    if np.any(values < 0) or water_drop_cm < 0:
        raise ValueError("Глубины и water_drop_cm не могут быть отрицательными")
    if region_kind not in {"yakutia", "evenkia"}:
        raise ValueError(f"Неизвестный тип региона: {region_kind}")
    if isinstance(horizon_or_window, int):
        if not 1 <= horizon_or_window <= H_DAYS:
            raise ValueError(f"Горизонт вне 1..{H_DAYS}: {horizon_or_window}")
        key = next(f"{start}-{end}" for start, end in ((1, 3), (4, 7), (8, 14))
                   if start <= horizon_or_window <= end)
        layer = "daily"
    else:
        if horizon_or_window not in DECADE_WINDOWS:
            raise ValueError(f"Неизвестное декадное окно: {horizon_or_window}")
        key = f"{horizon_or_window[0]}-{horizon_or_window[1]}"
        layer = "decade"
    result = values.copy()
    if bundle.get("depth_calibration_enabled", False) and as_of_date >= DEPTH_CALIBRATION_START:
        calibration = bundle.get("depth_calibration")
        if calibration is None:
            raise ValueError("В бандле нет калибровки глубины")
        result *= np.exp(np.asarray(calibration[layer][key]["correction_log"], dtype=float))
    return np.maximum(0.0, np.maximum.accumulate(result, axis=-1) - water_drop_cm)


def predict_freeze_up(bundle: dict[str, Any], point_id: str, as_of_idx: int,
                      ps: PointSeries) -> dict[str, str]:
    """Условный ледостав по FDD, известным к дате выпуска."""
    if ps.point_id != point_id:
        raise ValueError(f"Ряд {ps.point_id} не соответствует точке {point_id}")
    if not 0 <= as_of_idx < len(ps.dates):
        raise ValueError(f"Индекс выпуска вне ряда: {as_of_idx}")
    year = int(ps.years[as_of_idx])
    september = np.datetime64(f"{year}-09-01")
    if ps.dates[as_of_idx] < september:
        raise ValueError("Для прогноза ледостава дата выпуска должна быть не раньше 1 сентября")
    freeze = bundle["freeze"][ps.river]
    threshold = float(freeze["fdd_threshold"])
    season = np.flatnonzero((ps.dates >= september) & (np.arange(len(ps.dates)) <= as_of_idx))
    reached = season[np.asarray(ps.fdd[season]) >= threshold]
    if len(reached):
        day = str(ps.dates[int(reached[0])])
        return {"p10": day, "p50": day, "p90": day,
                "proxy": freeze["proxy"], "source": "FDD_OBSERVED"}
    current_doy = int(ps.day_of_year[as_of_idx])
    historical = np.asarray(freeze["historical_freeze_doy"], dtype=int)
    remaining = historical[historical > current_doy]
    if not len(remaining):
        raise ValueError(f"После {ps.dates[as_of_idx]} нет исторических дат ледостава для {ps.river}")
    dates = {}
    for label, tau in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
        day_of_year = int(np.rint(np.quantile(remaining, tau)))
        dates[label] = str(np.datetime64(f"{year}-01-01") + np.timedelta64(day_of_year - 1, "D"))
    return {**dates, "proxy": freeze["proxy"], "source": "CLIMATOLOGY_CONDITIONAL"}
