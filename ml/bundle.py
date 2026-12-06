"""Быстрый интерфейс бандла для сервиса прогноза."""

from __future__ import annotations

import sys

import math
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from threadpoolctl import ThreadpoolController

_THREADPOOL_CONTROLLER: ThreadpoolController | None = None


def _get_threadpool_controller() -> ThreadpoolController:
    """Lazy singleton avoids repeated Windows EnumProcessModulesEx scans per predict call."""
    global _THREADPOOL_CONTROLLER
    if _THREADPOOL_CONTROLLER is None:
        _THREADPOOL_CONTROLLER = ThreadpoolController()
    return _THREADPOOL_CONTROLLER

from ml.config import (ALL_QUANTILES, ARTIFACTS_DIR, CDF_MAX_PROBABILITY,
                       CDF_MIN_PROBABILITY, DECADE_WINDOWS,
                       DEPTH_CALIBRATION_HORIZON_BUCKETS,
                       DEPTH_CALIBRATION_MIN_PAIRS,
                       DEPTH_CALIBRATION_START, H_DAYS)
from ml.features import build_feature_matrix
from ml.series import PointSeries, load_point_series


def _configure_single_thread_inference(bundle: dict[str, Any]) -> None:
    """Переводит модели бандла в 1 поток для быстрой одиночной инференции без OpenMP-состязания."""
    models_root = bundle.get("models") or {}
    for layer_models in models_root.values():
        if not isinstance(layer_models, dict):
            continue
        for qmodel in layer_models.values():
            if not getattr(qmodel, "models", None):
                continue
            name = getattr(qmodel, "name", "")
            if name in {"xgboost", "lightgbm"}:
                for est in qmodel.models:
                    if hasattr(est, "set_params"):
                        est.set_params(n_jobs=1)
            elif name == "catboost":
                for est in qmodel.models:
                    if hasattr(est, "set_params"):
                        try:
                            est.set_params(thread_count=1)
                        except Exception:
                            pass


def load_bundle(path: Path | None = None) -> dict[str, Any]:
    bundle_path = path or ARTIFACTS_DIR / "forecast_bundle_v3.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Нет бандла прогноза: {bundle_path}")
    # Cross-version scikit-learn compatibility (1.7 pickled HistGBR -> 1.9+ runtime)
    if "_loss" not in sys.modules:
        try:
            import sklearn._loss._loss as _sk_loss  # type: ignore[import-not-found]
            sys.modules.setdefault("_loss", _sk_loss)
        except Exception:
            pass
    bundle = joblib.load(bundle_path)
    if bundle.get("schema_version") != "3.0":
        raise ValueError(f"Неподдерживаемая версия бандла: {bundle.get('schema_version')}")
    _configure_single_thread_inference(bundle)
    return bundle


def calibrated_quantiles(prediction: np.ndarray, correction: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(np.asarray(prediction) + np.asarray(correction), axis=-1)


def _predict_single_thread(model: Any, X: np.ndarray) -> np.ndarray:
    """Вызов predict_quantiles в одном потоке (исключает 200x OpenMP-замедление HistGBR на 14 строках)."""
    if getattr(model, "name", "") == "catboost" and getattr(model, "models", None):
        raw = np.asarray(model.models[0].predict(X, thread_count=1))
        return np.maximum.accumulate(raw, axis=1)
    with _get_threadpool_controller().limit(limits=1):
        return model.predict_quantiles(X)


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
    raw = _predict_single_thread(model, X)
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


def predict_daily_quantiles_batch(
    bundle: dict[str, Any],
    point_id: str,
    as_of_indices: np.ndarray,
    ps: PointSeries | None = None,
) -> np.ndarray:
    """Векторизованный расчёт daily-квантилей для набора дат (строго построчно причинный)."""
    series = ps or load_point_series(point_id)
    if series.point_id != point_id:
        raise ValueError(f"Ряд {series.point_id} не соответствует точке {point_id}")
    idx_arr = np.asarray(as_of_indices, dtype=int)
    n_dates = len(idx_arr)
    if n_dates == 0:
        return np.empty((0, H_DAYS, len(ALL_QUANTILES)), dtype=float)
    context = bundle["contexts"][point_id]
    features = build_feature_matrix(series, idx_arr, context)
    X = np.repeat(features, H_DAYS, axis=0)
    horizons = np.arange(1, H_DAYS + 1, dtype=float)
    X[:, -1] = np.tile(horizons, n_dates)
    river = series.river
    model = bundle["models"]["daily"][river]
    raw = _predict_single_thread(model, X).reshape(n_dates, H_DAYS, len(ALL_QUANTILES))
    corrections = np.array([bundle["conformal"]["daily"][river][str(h)] for h in range(1, H_DAYS + 1)])
    return calibrated_quantiles(raw, corrections[None, :, :])


def predict_daily_quantiles_multi_point(
    bundle: dict[str, Any],
    items: list[tuple[str, PointSeries, np.ndarray]],
) -> list[np.ndarray]:
    """Векторизованный расчёт daily-квантилей по группе точек одной или нескольких рек (1 проход модели на реку)."""
    if not items:
        return []
    results: list[np.ndarray] = [
        np.empty((0, H_DAYS, len(ALL_QUANTILES)), dtype=float) for _ in items
    ]
    by_river: dict[str, list[tuple[int, np.ndarray, int]]] = {}
    horizons = np.arange(1, H_DAYS + 1, dtype=float)
    for out_idx, (point_id, series, as_of_indices) in enumerate(items):
        if series.point_id != point_id:
            raise ValueError(f"Ряд {series.point_id} не соответствует точке {point_id}")
        idx_arr = np.asarray(as_of_indices, dtype=int)
        n_dates = len(idx_arr)
        if n_dates == 0:
            continue
        context = bundle["contexts"][point_id]
        features = build_feature_matrix(series, idx_arr, context)
        X = np.repeat(features, H_DAYS, axis=0)
        X[:, -1] = np.tile(horizons, n_dates)
        by_river.setdefault(series.river, []).append((out_idx, X, n_dates))

    for river, chunks in by_river.items():
        X_all = chunks[0][1] if len(chunks) == 1 else np.vstack([c[1] for c in chunks])
        model = bundle["models"]["daily"][river]
        raw_all = _predict_single_thread(model, X_all)
        corrections = np.array([bundle["conformal"]["daily"][river][str(h)] for h in range(1, H_DAYS + 1)])
        offset = 0
        for out_idx, _X, n_dates in chunks:
            rows = n_dates * H_DAYS
            raw_slice = raw_all[offset : offset + rows].reshape(n_dates, H_DAYS, len(ALL_QUANTILES))
            results[out_idx] = calibrated_quantiles(raw_slice, corrections[None, :, :])
            offset += rows
    return results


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
    # Для совпадающих квантилей (атом распределения) CDF в точке атома — наибольший τ (R2 #3):
    # берём последнее вхождение каждого значения, иначе P(ниже осадки) занижается.
    reversed_values = values[::-1]
    unique_values, rev_indices = np.unique(reversed_values, return_index=True)
    indices = len(values) - 1 - rev_indices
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


def _bucket_layer_and_key(horizon_or_window: int | tuple[int, int]) -> tuple[str, str]:
    if isinstance(horizon_or_window, int):
        if not 1 <= horizon_or_window <= H_DAYS:
            raise ValueError(f"Горизонт вне 1..{H_DAYS}: {horizon_or_window}")
        key = next(f"{start}-{end}" for start, end in DEPTH_CALIBRATION_HORIZON_BUCKETS
                   if start <= horizon_or_window <= end)
        return "daily", key
    if horizon_or_window not in DECADE_WINDOWS:
        raise ValueError(f"Неизвестное декадное окно: {horizon_or_window}")
    return "decade", f"{horizon_or_window[0]}-{horizon_or_window[1]}"


def _persistence_band_unclamped(
    bundle: dict[str, Any],
    segment_id: str | None,
    anchor_depth_cm: float,
    horizon_or_window: int | tuple[int, int],
    as_of_date: str,
) -> np.ndarray | None:
    """Неотсечённые квантили глубины (см) для участка с b=0 по эмпирической полосе persistence (F37)."""
    if not segment_id or not bundle.get("persistence_band_enabled", False):
        return None
    bands = bundle.get("persistence_bands") or {}
    band = bands.get(segment_id)
    if not isinstance(band, dict):
        return None
    available_from = band.get("available_from") or DEPTH_CALIBRATION_START
    if as_of_date < str(available_from):
        return None
    layer, key = _bucket_layer_and_key(horizon_or_window)
    entry = (band.get(layer) or {}).get(key)
    if not isinstance(entry, dict) or "offsets_cm" not in entry:
        return None
    offsets = np.asarray(entry["offsets_cm"], dtype=float).copy()
    if offsets.shape != (len(ALL_QUANTILES),):
        raise ValueError(f"Неверная форма offsets_cm для {segment_id}/{layer}/{key}")
    # ML #5: если декадная полоса взята как fallback из 8-14 сут, расширяем нижние квантили
    # пропорционально sqrt(h_mid / 11), чтобы полоса минимума росла с горизонтом до 60 сут.
    if layer == "decade" and isinstance(horizon_or_window, tuple) and entry.get("source") == "daily_8-14_fallback":
        h_mid = 0.5 * (float(horizon_or_window[0]) + float(horizon_or_window[1]))
        scale = math.sqrt(max(1.0, h_mid / 11.0))
        for q_idx in range(4):  # p01, p02, p05, p10
            if offsets[q_idx] < 0.0:
                offsets[q_idx] *= scale
    return np.maximum.accumulate(float(anchor_depth_cm) + offsets)


def apply_persistence_band(
    bundle: dict[str, Any],
    segment_id: str,
    anchor_depth_cm: float,
    horizon_or_window: int | tuple[int, int],
    as_of_date: str,
    water_drop_cm: float = 0.0,
) -> np.ndarray | None:
    """Возвращает монотонные неотрицательные квантили глубины (см) для участка с b=0 или None."""
    if anchor_depth_cm < 0 or water_drop_cm < 0:
        raise ValueError("Глубина якоря и water_drop_cm не могут быть отрицательными")
    unclamped = _persistence_band_unclamped(
        bundle, segment_id, anchor_depth_cm, horizon_or_window, as_of_date
    )
    if unclamped is None:
        return None
    return np.maximum(0.0, unclamped - float(water_drop_cm))


def predict_below_probability_from_quantiles(
    bundle: dict[str, Any],
    quantiles: np.ndarray,
    b: float,
    anchor_depth_cm: float,
    draft_cm: float,
    horizon_or_window: int | tuple[int, int],
    as_of_date: str,
    region_kind: str = "yakutia",
    water_drop_cm: float = 0.0,
    segment_id: str | None = None,
) -> float:
    """Вероятность глубины ниже осадки по уже вычисленным квантилям log(Q_future/Q_today)."""
    if anchor_depth_cm <= 0 or draft_cm <= 0:
        raise ValueError("Глубина якоря и осадка должны быть положительными")
    if water_drop_cm < 0:
        raise ValueError("water_drop_cm не может быть отрицательным")
    b_val = float(b)
    if b_val <= 1e-9:
        band_unclamped = _persistence_band_unclamped(
            bundle, segment_id, anchor_depth_cm, horizon_or_window, as_of_date
        )
        if band_unclamped is not None:
            if bundle.get("depth_calibration_enabled", False):
                band_pos = np.maximum(0.0, band_unclamped)
                cal_unclamped = apply_depth_calibration(
                    bundle, band_pos, horizon_or_window, as_of_date, region_kind, water_drop_cm=0.0
                )
                return cdf_below(cal_unclamped - float(water_drop_cm), float(draft_cm))
            return cdf_below(band_unclamped - float(water_drop_cm), float(draft_cm))
    if bundle.get("depth_calibration_enabled", False):
        depth = anchor_depth_cm * np.exp(b_val * np.asarray(quantiles, dtype=float))
        cal_unclamped = apply_depth_calibration(
            bundle, depth, horizon_or_window, as_of_date, region_kind, water_drop_cm=0.0
        )
        return cdf_below(cal_unclamped - float(water_drop_cm), float(draft_cm))
    effective_draft = float(draft_cm) + float(water_drop_cm)
    if b_val <= 1e-9:
        return float(
            CDF_MAX_PROBABILITY if float(anchor_depth_cm) < effective_draft else CDF_MIN_PROBABILITY
        )
    threshold = float(np.log(effective_draft / float(anchor_depth_cm)) / b_val)
    return cdf_below(quantiles, threshold)


def predict_below_probability(bundle: dict[str, Any], point_id: str, as_of_idx: int,
                              horizon: int, draft_cm: float, anchor_depth_cm: float,
                              ps: PointSeries | None = None, water_drop_cm: float = 0.0) -> float:
    """Вероятность глубины ниже осадки из выбранного по OOF метода."""
    if anchor_depth_cm <= 0 or draft_cm <= 0:
        raise ValueError("Глубина якоря и осадка должны быть положительными")
    point = ps or load_point_series(point_id)
    found = next(
        ((seg_id, value) for seg_id, value in bundle["ratings"].items() if value["point_id"] == point_id),
        None,
    )
    if found is None:
        raise ValueError(f"Нет кривой глубины для {point_id}")
    segment_id, rating = found
    as_of_date = str(point.dates[as_of_idx])
    if rating.get("available_from") and as_of_date < rating["available_from"]:
        rating = rating["prior"]
    quantiles = predict_daily_quantiles(bundle, point_id, as_of_idx, point)[horizon - 1]
    region_kind = "evenkia" if point.river == "Нижняя Тунгуска" else "yakutia"
    if bundle.get("depth_calibration_enabled", False) or bundle["probability_method"] == "quantile_cdf":
        return predict_below_probability_from_quantiles(
            bundle=bundle,
            quantiles=quantiles,
            b=float(rating["b"]),
            anchor_depth_cm=anchor_depth_cm,
            draft_cm=draft_cm,
            horizon_or_window=horizon,
            as_of_date=as_of_date,
            region_kind=region_kind,
            water_drop_cm=water_drop_cm,
            segment_id=segment_id,
        )
    b_val = float(rating["b"])
    effective_draft = float(draft_cm) + float(water_drop_cm)
    if b_val <= 1e-9:
        band_unclamped = _persistence_band_unclamped(
            bundle, segment_id, anchor_depth_cm, horizon, as_of_date
        )
        if band_unclamped is not None:
            return cdf_below(band_unclamped - float(water_drop_cm), float(draft_cm))
        return float(
            CDF_MAX_PROBABILITY if float(anchor_depth_cm) < effective_draft else CDF_MIN_PROBABILITY
        )
    threshold = float(np.log(effective_draft / float(anchor_depth_cm)) / b_val)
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


ONLINE_LOWER_QUANTILES: tuple[tuple[int, float], ...] = (
    (0, 0.01),
    (1, 0.02),
    (2, 0.05),
    (3, 0.10),
)
ONLINE_CALIBRATED_QUANTILES: tuple[tuple[int, float], ...] = (
    (0, 0.01),
    (1, 0.02),
    (2, 0.05),
    (3, 0.10),
    (4, 0.25),
)


def hydrograph_phase_at_index(ps: PointSeries, as_of_idx: int) -> str:
    """Причинная фаза гидрографа на дату as_of_idx по Q(t) и Q(t-3): rise / fall / low_water."""
    if as_of_idx < 3 or as_of_idx >= len(ps.q):
        return "low_water"
    q_now = float(ps.q[as_of_idx])
    q_prev = float(ps.q[as_of_idx - 3])
    if not (math.isfinite(q_now) and math.isfinite(q_prev)) or q_now <= 0.0 or q_prev <= 0.0:
        return "low_water"
    if q_now > q_prev * 1.05:
        return "rise"
    if q_now < q_prev * 0.95:
        return "fall"
    return "low_water"


def horizon_bucket_key(h: int) -> str:
    """Возвращает ключ корзины горизонта 1-3 / 4-7 / 8-14."""
    for start, end in DEPTH_CALIBRATION_HORIZON_BUCKETS:
        if start <= h <= end:
            return f"{start}-{end}"
    return f"{h}"


# ASSUMPTION: вес пары «прогноз — факт» убывает вдвое за 30 сут — режим реки меняется внутри сезона.
# Выбрано на бюллетенях 2026 по бутстрапу недель (30 сут: 8/10 участков в 90%-интервале за август–сентябрь,
# 9/10 за сезон; 21 и 45 сут — 7/10 за август–сентябрь).
ONLINE_CALIBRATION_HALF_LIFE_DAYS = 30.0
# ASSUMPTION: собственная калибровка участка — не раньше 15 разных дней с замерами; прогнозы на 1–14 сут
# с одного дня ошибаются совместно, поэтому число пар не отражает объём независимых данных.
ONLINE_CALIBRATION_MIN_DAYS = 15
ONLINE_CALIBRATION_MIN_EFFECTIVE_PAIRS = 12.0
# Холодный старт: "first" — ближайший уровень иерархии (тип участка, река, регион). "min" — самый осторожный
# сдвиг из всех уровней: на бюллетенях 2026 он делал прогноз систематически осторожнее заявленного.
ONLINE_COLD_START_MODE = "first"
USE_PHASE = True


def anchor_kind_for_method(method: str | None) -> str:
    """Класс стартовой глубины для калибровки: свежий замер, перенесённый замер или расчёт по кривой."""
    if method in ("bulletin", "bulletin_censored"):
        return "fresh"
    if method == "bulletin_carried":
        return "carried"
    return "synthetic"


def _weighted_lower_quantile(values_weights: list[tuple[float, float]], tau: float) -> float:
    ordered = sorted(values_weights)
    total = sum(w for _, w in ordered)
    acc = 0.0
    for value, weight in ordered:
        acc += weight
        if acc >= tau * total:
            return value
    return ordered[-1][0]


def compute_online_depth_shifts(
    residuals_by_key: dict[tuple[str, ...], list[tuple[date, tuple[float, float, float, float]]]],
    segment_id: str,
    segment_kind: str,
    river: str,
    region_id: str,
    bucket: str,
    anchor_kind: str,
    as_of: date,
    phase: str | None = None,
) -> tuple[np.ndarray, str, int]:
    """Причинная калибровка нижних квантилей глубины (p01..p10) по участку.

    Сдвиг — взвешенный по давности τ-квантиль остатков «факт − квантиль» прошлых прогнозов того же участка,
    класса стартовой глубины и корзины горизонта. Сдвиг двусторонний: перестраховку прогноз тоже убирает.
    Пока у участка меньше ONLINE_CALIBRATION_MIN_DAYS дней с замерами, берётся сдвиг ближайшего уровня:
    участки того же типа, затем река, затем регион.
    """
    own_key = ("seg", anchor_kind, segment_id, bucket)
    pool_keys = (
        ("kind", segment_kind, bucket),
        ("river", anchor_kind, river, bucket),
        ("region", anchor_kind, region_id, bucket),
        ("region_all", region_id, bucket),
    )
    decay = math.log(2.0) / ONLINE_CALIBRATION_HALF_LIFE_DAYS

    def _shifts(key: tuple[str, ...]) -> np.ndarray | None:
        rows = residuals_by_key.get(key)
        if not rows or len({d for d, _ in rows}) < ONLINE_CALIBRATION_MIN_DAYS:
            return None
        weights = [math.exp(-decay * max(0, (as_of - d).days)) for d, _ in rows]
        if sum(weights) ** 2 / sum(w * w for w in weights) < ONLINE_CALIBRATION_MIN_EFFECTIVE_PAIRS:
            return None
        out = np.zeros(len(ALL_QUANTILES), dtype=float)
        n_cols = len(rows[0][1])
        q_specs = (
            ONLINE_CALIBRATED_QUANTILES
            if n_cols >= len(ONLINE_CALIBRATED_QUANTILES)
            else ONLINE_LOWER_QUANTILES
        )
        for col, (q_idx, tau) in enumerate(q_specs):
            out[q_idx] = _weighted_lower_quantile([(err[col], w) for (_, err), w in zip(rows, weights)], tau)
        return out

    # Ошибки на перекатах-шлейфах зависят от фазы гидрографа (половодье, спад, межень); на барах глубину
    # гоняет ветер, и разбиение по фазе лишь дробит и без того короткую историю.
    if phase is not None and USE_PHASE and segment_kind != "bar":
        own_phase_key = ("seg_phase", anchor_kind, segment_id, phase, bucket)
        own_phase = _shifts(own_phase_key)
        if own_phase is not None:
            return own_phase, "segment", len(residuals_by_key[own_phase_key])
    own = _shifts(own_key)
    if own is not None:
        return own, "segment", len(residuals_by_key[own_key])
    if ONLINE_COLD_START_MODE == "first":
        for k in pool_keys:
            s = _shifts(k)
            if s is not None:
                return s, "cold_start_pool", 1
        return np.zeros(len(ALL_QUANTILES), dtype=float), "none", 0
    candidates = [s for s in (_shifts(k) for k in pool_keys) if s is not None]
    if not candidates:
        return np.zeros(len(ALL_QUANTILES), dtype=float), "none", 0
    return np.minimum.reduce(candidates), "cold_start_conservative", len(candidates)


def apply_online_depth_calibration(
    raw_depth_cm: np.ndarray,
    shifts_cm: np.ndarray | None,
    water_drop_cm: float = 0.0,
) -> np.ndarray:
    """Применяет причинный сдвиг нижних квантилей глубины (p01..p25), затем сгон и порядок квантилей.

    Сдвиг двусторонний, но нижние квантили не поднимаются выше p50 (медиана сохраняется без смещения).
    """
    values = np.asarray(raw_depth_cm, dtype=float).copy()
    if shifts_cm is not None:
        s = np.asarray(shifts_cm, dtype=float)
        idx_p50 = ALL_QUANTILES.index(0.5)
        p50 = float(values[idx_p50])
        for q_idx, _ in ONLINE_CALIBRATED_QUANTILES:
            if abs(float(s[q_idx])) > 1e-12:
                values[q_idx] = min(p50, values[q_idx] + float(s[q_idx]))
        lower_chain = [q_idx for q_idx, _ in ONLINE_CALIBRATED_QUANTILES] + [idx_p50]
        for q_lo, q_hi in zip(lower_chain[::-1][1:], lower_chain[::-1]):
            values[q_lo] = min(values[q_lo], values[q_hi])
    values -= float(water_drop_cm)
    values = np.maximum(0.0, values)
    return np.maximum.accumulate(values, axis=-1)


_Q_IDX_P01 = ALL_QUANTILES.index(0.01)
_Q_IDX_P02 = ALL_QUANTILES.index(0.02)
_Q_IDX_P05 = ALL_QUANTILES.index(0.05)
_Q_IDX_P10 = ALL_QUANTILES.index(0.10)
_Q_IDX_P50 = ALL_QUANTILES.index(0.50)

# ASSUMPTION: минимальная погрешность промера глубины (см) на h=1 (ML #12),
# предотвращает схлопывание нижних квантилей (p01==p05==p10≈p50) на малых горизонтах.
DEPTH_MEASUREMENT_FLOOR_H1_CM: tuple[tuple[int, float], ...] = (
    (_Q_IDX_P01, -15.0),
    (_Q_IDX_P02, -13.0),
    (_Q_IDX_P05, -10.0),
    (_Q_IDX_P10, -5.0),
)


def apply_depth_measurement_floor(depth_quantiles_cm: np.ndarray, h: int) -> np.ndarray:
    """Разводит нижние квантили минимальным шагом, чтобы они не схлопывались (ML #12).

    Фиксированный зазор относительно p50 (DEPTH_MEASUREMENT_FLOOR_H1_CM) больше не применяется: ширину
    полосы задаёт калибровка по участку, а зазор делал прогноз осторожнее заявленного (бюллетени 2026).
    """
    values = np.asarray(depth_quantiles_cm, dtype=float).copy()
    # Минимальный шаг хвоста вниз, чтобы после округления p01 < p02 < p05 < p10 не схлопывались.
    min_steps = (
        (_Q_IDX_P10, _Q_IDX_P50, 2.0),
        (_Q_IDX_P05, _Q_IDX_P10, 2.0),
        (_Q_IDX_P02, _Q_IDX_P05, 1.0),
        (_Q_IDX_P01, _Q_IDX_P02, 1.0),
    )
    for q_lo, q_hi, step in min_steps:
        if values[q_hi] > step and values[q_lo] > values[q_hi] - step:
            values[q_lo] = max(0.0, values[q_hi] - step)
    return np.maximum(0.0, np.maximum.accumulate(values, axis=-1))


def cdf_below_depth_quantiles(depth_quantiles_cm: np.ndarray, draft_cm: float) -> float:
    """Вероятность глубины ниже осадки, согласованная с откалиброванными квантилями глубины (в log-пространстве)."""
    if draft_cm <= 0.0:
        return float(CDF_MIN_PROBABILITY)
    log_q = np.log(np.maximum(np.asarray(depth_quantiles_cm, dtype=float), 1.0))
    log_thr = math.log(max(float(draft_cm), 1.0))
    return cdf_below(log_q, log_thr)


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


def predict_freeze_up_for_river(
    bundle: dict[str, Any],
    river: str,
    as_of_date: str,
    ps: PointSeries | None = None,
) -> dict[str, str]:
    """Прогноз ледостава для любой даты выпуска: до 1 сентября — климатология, с 1 сентября — условный FDD."""
    freeze_map = bundle.get("freeze") or {}
    if river not in freeze_map:
        raise ValueError(f"В бандле нет данных о ледоставе для реки: {river}")
    freeze = freeze_map[river]
    year = int(as_of_date[:4])
    if as_of_date < f"{year}-09-01":
        historical = np.asarray(freeze["historical_freeze_doy"], dtype=int)
        dates = {}
        for label, tau in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            day_of_year = int(np.rint(np.quantile(historical, tau)))
            dates[label] = str(np.datetime64(f"{year}-01-01") + np.timedelta64(day_of_year - 1, "D"))
        return {**dates, "proxy": freeze["proxy"], "source": "CLIMATOLOGY", "provenance": "MODEL"}
    proxy_point_id = str(freeze["proxy_point_id"])
    point = ps if (ps is not None and ps.point_id == proxy_point_id) else load_point_series(proxy_point_id)
    idx = point.index_for(as_of_date)
    try:
        res = predict_freeze_up(bundle, proxy_point_id, idx, point)
    except ValueError:
        # ML #9: дата выпуска позже всех исторических дат прокси и порог FDD ещё не достигнут —
        # возвращаем климатологический fallback (а не «уже лёд = as_of_date»).
        historical = np.asarray(freeze["historical_freeze_doy"], dtype=int)
        dates = {}
        for label, tau in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            day_of_year = int(np.rint(np.quantile(historical, tau)))
            dates[label] = str(np.datetime64(f"{year}-01-01") + np.timedelta64(day_of_year - 1, "D"))
        res = {
            **dates,
            "proxy": freeze["proxy"],
            "source": "CLIMATOLOGY_FALLBACK",
            "fallback": True,
        }
    return {**res, "provenance": "MODEL"}
