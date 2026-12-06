"""Вероятностная модель готовности автозимников (ледовых переправ) по закону Стефана/Лебедева.

Строго причинная модель:
- до ``as_of_date`` использует фактические суточные температуры и снегопад из рядов ERA5 точки;
- после ``as_of_date`` разыгрывает 30-летний исторический ансамбль траекторий (1996–2025, строго < TEST_YEAR),
  выдавая непараметрическое распределение (p10 / p50 / p90) даты выхода зимника на грузоподъёмность
  10 т (40 см), 20 т (55 см) и 30 т (70 см) по нормам ОДМ 218.2.030-2013 / ВСН 137-89,
  а также разрыв в днях между ледоставом и открытием тяжёлого зимника и оценку аномалии тёплой осени.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import numpy as np

from ml.config import TEST_YEAR
from ml.series import PointSeries, load_point_series

# Нормативная толщина пресноводного речного льда (см) по классам нагрузки (ОДМ 218.2.030-2013).
ICE_ROAD_LOAD_CLASSES_CM: dict[str, float] = {
    "10t": 40.0,
    "20t": 55.0,
    "30t": 70.0,
}

# Базовый коэффициент Стефана для арктических рек (см / sqrt(°C·сут)) при среднем снежном покрове.
STEFAN_ALPHA_BASE = 2.15
# Снижение эффективного коэффициента теплопроводности при обильном снегопаде (снег — теплоизолятор).
SNOW_INSULATION_SENSITIVITY = 0.004
STEFAN_ALPHA_MIN = 1.65

# Начало расчётного зимнего сезона (день года, 1 октября) и горизонт (150 сут → конец февраля).
WINTER_START_DOY = 274
WINTER_HORIZON_DAYS = 150


def _ice_thickness_trajectory(temps: np.ndarray, snowfalls: np.ndarray) -> np.ndarray:
    """Суточная траектория толщины льда (см) по формуле Стефана с учётом снежной теплоизоляции."""
    t_clean = np.nan_to_num(temps, nan=0.0)
    s_clean = np.maximum(0.0, np.nan_to_num(snowfalls, nan=0.0))
    fdd = np.cumsum(np.maximum(0.0, -t_clean))
    cum_snow = np.cumsum(s_clean)
    alpha = np.maximum(STEFAN_ALPHA_MIN, STEFAN_ALPHA_BASE - SNOW_INSULATION_SENSITIVITY * cum_snow)
    return alpha * np.sqrt(fdd)


def _historical_winter_trajectories(ps: PointSeries) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Извлекает 30-летний архив зимних траекторий (1996..TEST_YEAR-1) с 1 октября на 150 суток."""
    out: list[tuple[int, np.ndarray, np.ndarray]] = []
    date_to_idx = {str(d): i for i, d in enumerate(ps.dates)}
    for yr in range(1996, TEST_YEAR):
        start_iso = f"{yr}-10-01"
        idx0 = date_to_idx.get(start_iso)
        if idx0 is None or idx0 + WINTER_HORIZON_DAYS > len(ps.dates):
            continue
        t_seg = ps.temperature[idx0 : idx0 + WINTER_HORIZON_DAYS]
        s_seg = ps.snowfall[idx0 : idx0 + WINTER_HORIZON_DAYS]
        if int(np.isfinite(t_seg).sum()) < int(0.85 * WINTER_HORIZON_DAYS):
            continue
        out.append((yr, np.nan_to_num(t_seg, nan=0.0), np.nan_to_num(s_seg, nan=0.0)))
    return out


def predict_ice_road_readiness(
    point_id: str,
    as_of_date: str | date,
    *,
    freeze_up_date: str | date | None = None,
    ps: PointSeries | None = None,
) -> dict[str, Any]:
    """Строго причинный вероятностный прогноз готовности автозимника для точки ``point_id``.

    Возвращает:
    - ``opening_dates``: для каждого класса нагрузки (``10t``, ``20t``, ``30t``) даты ``p10``, ``p50``, ``p90``,
      смещение ``delay_vs_climatology_days`` (положительное = задержка из-за тёплой осени) и
      ``gap_after_freeze_days`` (если передан ``freeze_up_date``).
    - ``observed_fdd`` и ``observed_ice_cm`` на ``as_of_date`` (0 до 1 октября).
    - ``climatology_years``: число исторических лет в ансамбле.
    """
    as_of_dt = date.fromisoformat(str(as_of_date)[:10]) if isinstance(as_of_date, str) else as_of_date
    series = ps or load_point_series(point_id)
    hist = _historical_winter_trajectories(series)
    if not hist:
        raise ValueError(f"Недостаточно зимних данных (1996–{TEST_YEAR - 1}) для точки {point_id}")

    winter_year = as_of_dt.year if as_of_dt.month >= 5 else as_of_dt.year - 1
    season_start = date(winter_year, 10, 1)
    obs_days = max(0, min(WINTER_HORIZON_DAYS, (as_of_dt - season_start).days + 1))

    # Причинно извлекаем фактические наблюдения строго в [season_start, as_of_dt]
    obs_t = np.zeros(obs_days, dtype=float)
    obs_s = np.zeros(obs_days, dtype=float)
    if obs_days > 0:
        date_to_idx = {str(d): i for i, d in enumerate(series.dates)}
        for k in range(obs_days):
            cur_iso = (season_start + timedelta(days=k)).isoformat()
            idx = date_to_idx.get(cur_iso)
            if idx is not None:
                tv = series.temperature[idx]
                sv = series.snowfall[idx]
                obs_t[k] = float(tv) if np.isfinite(tv) else 0.0
                obs_s[k] = float(sv) if np.isfinite(sv) else 0.0

    obs_fdd = float(np.sum(np.maximum(0.0, -obs_t))) if obs_days > 0 else 0.0
    obs_ice_cm = float(_ice_thickness_trajectory(obs_t, obs_s)[-1]) if obs_days > 0 else 0.0

    # Ансамбль сценариев: фактический префикс [0:obs_days] + исторический хвост [obs_days:150]
    ensemble_thick = np.empty((len(hist), WINTER_HORIZON_DAYS), dtype=float)
    clim_thick = np.empty((len(hist), WINTER_HORIZON_DAYS), dtype=float)
    for i, (_, ht, hs) in enumerate(hist):
        clim_thick[i] = _ice_thickness_trajectory(ht, hs)
        if obs_days > 0:
            comb_t = np.concatenate([obs_t, ht[obs_days:]])
            comb_s = np.concatenate([obs_s, hs[obs_days:]])
            ensemble_thick[i] = _ice_thickness_trajectory(comb_t, comb_s)
        else:
            ensemble_thick[i] = clim_thick[i]

    freeze_dt = (
        date.fromisoformat(str(freeze_up_date)[:10])
        if isinstance(freeze_up_date, str)
        else freeze_up_date
    )

    def _crossing_offsets(mat: np.ndarray, threshold_cm: float) -> np.ndarray:
        offsets = np.full(mat.shape[0], WINTER_HORIZON_DAYS, dtype=float)
        for row_i in range(mat.shape[0]):
            hits = np.flatnonzero(mat[row_i] >= threshold_cm)
            if len(hits) > 0:
                offsets[row_i] = float(hits[0])
        return offsets

    opening_dates: dict[str, dict[str, Any]] = {}
    for cls_name, req_cm in ICE_ROAD_LOAD_CLASSES_CM.items():
        ens_off = _crossing_offsets(ensemble_thick, req_cm)
        clim_off = _crossing_offsets(clim_thick, req_cm)
        q10, q50, q90 = np.percentile(ens_off, [10, 50, 90])
        clim_q50 = float(np.percentile(clim_off, 50))
        d10 = season_start + timedelta(days=int(round(q10)))
        d50 = season_start + timedelta(days=int(round(q50)))
        d90 = season_start + timedelta(days=int(round(q90)))
        entry: dict[str, Any] = {
            "required_ice_cm": req_cm,
            "p10_date": d10.isoformat(),
            "p50_date": d50.isoformat(),
            "p90_date": d90.isoformat(),
            "climatology_p50_date": (season_start + timedelta(days=int(round(clim_q50)))).isoformat(),
            "delay_vs_climatology_days": round(float(q50 - clim_q50), 1),
            "prob_ready_by_dec15": round(float(np.mean(ensemble_thick[:, (date(winter_year, 12, 15) - season_start).days] >= req_cm)), 4),
            "prob_ready_by_jan01": round(float(np.mean(ensemble_thick[:, (date(winter_year + 1, 1, 1) - season_start).days] >= req_cm)), 4),
        }
        if freeze_dt is not None:
            entry["gap_after_freeze_days"] = max(0, (d50 - freeze_dt).days)
        opening_dates[cls_name] = entry

    return {
        "point_id": point_id,
        "river": series.river,
        "as_of_date": as_of_dt.isoformat(),
        "winter_season_start": season_start.isoformat(),
        "observed_days_in_winter": obs_days,
        "observed_fdd": round(obs_fdd, 1),
        "observed_ice_cm": round(obs_ice_cm, 1),
        "climatology_years": len(hist),
        "opening_dates": opening_dates,
        "provenance": "MODEL",
    }
