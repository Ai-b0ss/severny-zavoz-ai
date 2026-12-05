"""Дневные ряды гидроточек без зависимости от pandas."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date

import numpy as np

from ml.config import DATA_DIR, POINTS_DIR


@dataclass
class PointSeries:
    point_id: str
    river: str
    role: str
    dates: np.ndarray
    years: np.ndarray
    day_of_year: np.ndarray
    q: np.ndarray
    temperature: np.ndarray
    precipitation: np.ndarray
    snowfall: np.ndarray
    wind: np.ndarray
    gust: np.ndarray
    wind_direction: np.ndarray
    snow_depth: np.ndarray
    swe: np.ndarray
    pdd: np.ndarray
    fdd: np.ndarray

    def index_for(self, day: str) -> int:
        matches = np.flatnonzero(self.dates == np.datetime64(day))
        if len(matches) != 1:
            raise ValueError(f"Нет даты {day} в ряду {self.point_id}")
        return int(matches[0])


def load_point_series(point_id: str) -> PointSeries:
    registry = json.loads((DATA_DIR / "hydro_points.json").read_text(encoding="utf-8"))
    points = {point["point_id"]: point for point in registry["points"]}
    if point_id not in points:
        raise ValueError(f"Неизвестная гидроточка: {point_id}")
    path = POINTS_DIR / f"{point_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Нет ряда гидроточки: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Пустой ряд гидроточки: {point_id}")
    dates = np.array([np.datetime64(row["date"]) for row in rows], dtype="datetime64[D]")
    if len(np.unique(dates)) != len(dates) or np.any(np.diff(dates).astype(int) != 1):
        raise ValueError(f"Даты {point_id} не уникальны или имеют пропуски")

    def column(name: str) -> np.ndarray:
        if name not in rows[0]:
            raise ValueError(f"В {path} нет колонки {name}")
        return np.array([float(row[name]) if row[name] else np.nan for row in rows], dtype=float)

    years = np.array([int(str(value)[:4]) for value in dates], dtype=np.int16)
    day_of_year = np.array([date.fromisoformat(str(value)).timetuple().tm_yday for value in dates], dtype=np.int16)
    point = points[point_id]
    temperature = column("temperature_2m_mean_c")
    month_day = np.array([str(value)[5:] for value in dates])
    pdd = np.zeros(len(rows), dtype=float)
    fdd = np.zeros(len(rows), dtype=float)
    for year in np.unique(years):
        year_idx = np.flatnonzero(years == year)
        pdd[year_idx] = np.cumsum(np.where(month_day[year_idx] >= "04-01",
                                                np.maximum(np.nan_to_num(temperature[year_idx]), 0), 0))
        fdd[year_idx] = np.cumsum(np.where(month_day[year_idx] >= "09-01",
                                                np.maximum(-np.nan_to_num(temperature[year_idx]), 0), 0))
    return PointSeries(
        point_id=point_id, river=point["river"], role=point["role"], dates=dates,
        years=years, day_of_year=day_of_year,
        q=column("river_discharge_m3s"), temperature=temperature,
        precipitation=column("precipitation_sum_mm"), snowfall=column("snowfall_sum_cm"),
        wind=column("wind_speed_10m_max_ms"), gust=column("wind_gusts_10m_max_ms"),
        wind_direction=column("wind_direction_10m_dominant_deg"),
        snow_depth=column("snow_depth_m"), swe=column("swe_mm"), pdd=pdd, fdd=fdd,
    )
