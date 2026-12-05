"""Причинные признаки v3 (без pandas, без утечки будущего)."""

from __future__ import annotations

from typing import Any

import numpy as np

V3_FEATURE_NAMES = [
    "log_q_relative", "log_q_lag1", "log_q_lag3", "log_q_lag7", "log_q_lag14",
    "log_q_lag30", "change_3", "change_7", "change_14", "rolling_q_min7",
    "rolling_q_mean7", "rolling_q_mean30", "q_climatology_z", "temperature_3",
    "temperature_7", "temperature_14", "temperature_30", "pdd_since_april",
    "fdd_since_september", "precipitation_7", "precipitation_14",
    "precipitation_30", "snowfall_30", "snow_depth", "wind_max_7",
    "gust_max_7", "wind_along_bar", "wind_across_bar", "sin_doy", "cos_doy",
    "river_id", "horizon",
]


def feature_names() -> list[str]:
    return V3_FEATURE_NAMES.copy()


def fit_context(ps: "PointSeries", last_train_year: int) -> dict[str, Any]:
    """Статистики только по годам обучающего окна."""
    from ml.config import TRAIN_START

    mask = (ps.years >= int(TRAIN_START[:4])) & (ps.years <= last_train_year) & np.isfinite(ps.q) & (ps.q >= 1)
    if not np.any(mask):
        raise ValueError(f"Нет обучающего расхода для {ps.point_id} до {last_train_year}")
    log_q = np.log(np.maximum(ps.q, 1))
    median = float(np.median(log_q[mask]))
    doy_mean = np.full(367, median, dtype=float)
    doy_std = np.ones(367, dtype=float)
    for doy in range(1, 367):
        distance = np.minimum(abs(ps.day_of_year - doy), 366 - abs(ps.day_of_year - doy))
        values = log_q[mask & (distance <= 15)]
        if len(values) >= 5:
            doy_mean[doy] = float(np.mean(values))
            doy_std[doy] = max(float(np.std(values)), 0.1)
    river_ids = {"Яна": 0, "Индигирка": 1, "Нижняя Тунгуска": 2}
    return {
        "point_id": ps.point_id, "last_train_year": last_train_year,
        "log_q_median": median, "doy_mean": doy_mean.tolist(),
        "doy_std": doy_std.tolist(), "river_id": river_ids[ps.river],
        # ASSUMPTION: ось бара ориентирована север-юг при отсутствии батиметрии.
        "bar_axis_deg": 0.0,
    }


def build_feature_matrix(ps: "PointSeries", idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
    """Причинные признаки: каждая строка использует наблюдения не позднее своей даты."""
    idx = np.asarray(idx, dtype=int)
    if np.any(idx < 30) or np.any(idx >= len(ps.dates)):
        raise ValueError(f"Индексы {ps.point_id} должны быть в интервале [30, {len(ps.dates)})")
    if ctx.get("point_id") != ps.point_id:
        raise ValueError(f"Контекст не относится к точке {ps.point_id}")
    if len(idx) == 0:
        return np.empty((0, len(V3_FEATURE_NAMES)), dtype=float)
    log_q = np.log(np.maximum(ps.q, 1))
    median = float(ctx["log_q_median"])

    def mean_back(values: np.ndarray, window: int) -> np.ndarray:
        return np.nanmean(values[idx[:, None] - np.arange(window)], axis=1)

    def sum_back(values: np.ndarray, window: int) -> np.ndarray:
        return np.nansum(values[idx[:, None] - np.arange(window)], axis=1)

    def max_back(values: np.ndarray, window: int) -> np.ndarray:
        return np.nanmax(values[idx[:, None] - np.arange(window)], axis=1)

    qlog = log_q[idx]
    doy = ps.day_of_year[idx]
    pdd = ps.pdd[idx]
    fdd = ps.fdd[idx]
    direction = np.deg2rad(ps.wind_direction[idx] - float(ctx["bar_axis_deg"]))
    is_bar = ps.point_id.endswith("bar")
    wind_along = ps.wind[idx] * np.cos(direction) if is_bar else np.zeros(len(idx))
    wind_across = ps.wind[idx] * np.sin(direction) if is_bar else np.zeros(len(idx))
    features = np.column_stack([
        qlog - median, *[log_q[idx - lag] - median for lag in (1, 3, 7, 14, 30)],
        *[qlog - log_q[idx - lag] for lag in (3, 7, 14)],
        np.nanmin(log_q[idx[:, None] - np.arange(7)], axis=1) - median,
        mean_back(log_q, 7) - median, mean_back(log_q, 30) - median,
        (qlog - np.asarray(ctx["doy_mean"])[doy]) / np.asarray(ctx["doy_std"])[doy],
        *[mean_back(ps.temperature, window) for window in (3, 7, 14, 30)],
        pdd / 1000, fdd / 100, *[sum_back(ps.precipitation, window) for window in (7, 14, 30)],
        sum_back(ps.snowfall, 30), ps.snow_depth[idx], max_back(ps.wind, 7),
        max_back(ps.gust, 7), wind_along, wind_across,
        np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
        np.full(len(idx), ctx["river_id"]), np.zeros(len(idx)),
    ])
    # Отсутствие SWE и редкий снег явно кодируется нулём, без просмотра будущих дат.
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
