"""Вероятностная модель штормовых окон и риска простоя лихтеровки на морских барах и реках.

Строго причинная модель:
- использует 30-летнюю климатологию штормовых дней (1996..TEST_YEAR-1) вокруг каждого дня года (±7 сут);
- на коротком горизонте (h = 1..3 сут) сочетает климатологию с текущим наблюдаемым ветром/порывами на ``as_of_date``
  (экспоненциальное затухание автокорреляции ветра);
- возвращает суточную вероятность запрета лихтеровки / штормового простоя и ожидаемое число штормовых суток на 14 сут.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import numpy as np

from ml.config import H_DAYS, TEST_YEAR
from ml.series import PointSeries, load_point_series

# Эксплуатационные пороги штормового ограничения для речной/баржевой лихтеровки (м/с).
DEFAULT_STORM_WIND_MS = 11.0
DEFAULT_STORM_GUST_MS = 16.0
CLIM_WINDOW_DAYS = 7
STORM_PERSISTENCE_ALPHA = 0.55


def _is_storm_day(wind: np.ndarray, gust: np.ndarray, wind_thr: float, gust_thr: float) -> np.ndarray:
    w_ok = np.isfinite(wind) & (wind >= wind_thr)
    g_ok = np.isfinite(gust) & (gust >= gust_thr)
    return w_ok | g_ok


def predict_storm_downtime_risk(
    point_id: str,
    as_of_date: str | date,
    *,
    horizon_days: int = H_DAYS,
    wind_threshold_ms: float = DEFAULT_STORM_WIND_MS,
    gust_threshold_ms: float = DEFAULT_STORM_GUST_MS,
    ps: PointSeries | None = None,
) -> dict[str, Any]:
    """Строго причинный 1..14-суточный прогноз вероятности штормового простоя / запрета лихтеровки."""
    as_of_dt = date.fromisoformat(str(as_of_date)[:10]) if isinstance(as_of_date, str) else as_of_date
    series = ps or load_point_series(point_id)

    hist_mask = series.years < TEST_YEAR
    hist_doy = series.day_of_year[hist_mask]
    hist_storm = _is_storm_day(
        series.wind[hist_mask], series.gust[hist_mask], wind_threshold_ms, gust_threshold_ms
    )
    hist_valid = np.isfinite(series.wind[hist_mask]) | np.isfinite(series.gust[hist_mask])

    # Текущее состояние ветра строго на <= as_of_date
    today_wind = float("nan")
    today_gust = float("nan")
    try:
        idx_today = series.index_for(as_of_dt.isoformat())
        today_wind = float(series.wind[idx_today])
        today_gust = float(series.gust[idx_today])
    except ValueError:
        pass

    today_storm_prob: float | None = None
    if math.isfinite(today_wind) or math.isfinite(today_gust):
        w_ratio = (today_wind / wind_threshold_ms) if math.isfinite(today_wind) else 0.0
        g_ratio = (today_gust / gust_threshold_ms) if math.isfinite(today_gust) else 0.0
        stress = max(w_ratio, g_ratio)
        # Плавная сигмоида вокруг порога 1.0 (stress=1.0 -> 0.5, stress=1.3 -> ~0.85, stress=0.6 -> ~0.08)
        today_storm_prob = 1.0 / (1.0 + math.exp(-6.0 * (stress - 1.0)))

    days_out: list[dict[str, Any]] = []
    expected_storm_days = 0.0
    for h in range(1, horizon_days + 1):
        tgt = as_of_dt + timedelta(days=h)
        doy = tgt.timetuple().tm_yday
        doy_diff = np.minimum(np.abs(hist_doy - doy), 365 - np.abs(hist_doy - doy))
        win_mask = (doy_diff <= CLIM_WINDOW_DAYS) & hist_valid
        clim_p = float(np.mean(hist_storm[win_mask])) if np.any(win_mask) else 0.10
        if today_storm_prob is not None:
            w_p = STORM_PERSISTENCE_ALPHA ** h
            p_storm = w_p * today_storm_prob + (1.0 - w_p) * clim_p
        else:
            p_storm = clim_p
        p_storm = max(0.0, min(1.0, p_storm))
        expected_storm_days += p_storm
        days_out.append(
            {
                "date": tgt.isoformat(),
                "h": h,
                "prob_storm_downtime": round(p_storm, 4),
                "climatology_prob": round(clim_p, 4),
            }
        )

    return {
        "point_id": point_id,
        "river": series.river,
        "as_of_date": as_of_dt.isoformat(),
        "observed_wind_ms": round(today_wind, 2) if math.isfinite(today_wind) else None,
        "observed_gust_ms": round(today_gust, 2) if math.isfinite(today_gust) else None,
        "wind_threshold_ms": wind_threshold_ms,
        "gust_threshold_ms": gust_threshold_ms,
        "expected_storm_days_14d": round(expected_storm_days, 2),
        "max_storm_prob_14d": round(max((d["prob_storm_downtime"] for d in days_out), default=0.0), 4),
        "days": days_out,
        "provenance": "MODEL",
    }
