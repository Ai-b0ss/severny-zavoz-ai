"""Shared causal hydrological & meteorological feature engineering (zero pandas, zero data leakage)."""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

HORIZON_DAYS = 14
RATING_CURVE_EXPONENT = 0.40
LOW_WATER_QUANTILE = 0.20
ALERT_THRESHOLD = 0.45

# Physical ice-calendar constants (Ashton 1989 / ODM 218.2.030-2013 Arctic river engineering):
# - Spring breakup: cumulative thawing degree-days PDD >= 80 C*d with 7-day mean T > 0 C.
# - Autumn freeze-up: first autumn day with 7-day rolling mean T <= -2.0 C.
# - Winter road bearing ice: Stefan thickness h = alpha * sqrt(sum(|T|)) >= 40 cm (20-30t trucks),
#   with snow-covered Arctic river coefficient alpha = 1.05 cm / sqrt(C*d) -> FDD_target = 1451.25 C*d.
BREAKUP_PDD_THRESHOLD = 80.0
FREEZE_UP_TEMP_C = -2.0
STEFAN_ALPHA_SNOW_RIVER = 1.05
WINTER_ROAD_BEARING_ICE_CM = 40.0
STEFAN_FDD_TARGET = (WINTER_ROAD_BEARING_ICE_CM / STEFAN_ALPHA_SNOW_RIVER) ** 2

FEATURE_NAMES: list[str] = [
    "log_q_rel_0",
    "log_q_rel_lag1",
    "log_q_rel_lag3",
    "log_q_rel_lag7",
    "log_q_rel_lag14",
    "log_q_rel_lag30",
    "log_q_delta_3d",
    "log_q_delta_7d",
    "log_q_delta_14d",
    "log_q_accel_3d_7d",
    "q_ratio_roll7",
    "q_ratio_roll30",
    "q_roll7_to_roll30",
    "log_q_roll7_min_rel",
    "log_q_roll14_min_rel",
    "log_q_margin_to_crit",
    "days_below_p30_14d",
    "z_q_doy",
    "doy_fut14_med_rel",
    "doy_disruption_prior",
    "temp_mean_3d",
    "temp_mean_7d",
    "temp_mean_14d",
    "temp_min_7d",
    "temp_delta_7d",
    "precip_sum_7d",
    "precip_sum_14d",
    "precip_sum_30d",
    "wind_ms_max_3d",
    "wind_ms_max_7d",
    "pdd_cum_k",
    "fdd_cum_h",
    "sin_doy",
    "cos_doy",
]


@dataclass
class StationSeries:
    station_id: str
    csv_path: Path
    sha256: str
    dates: list[date]
    years: np.ndarray
    months: np.ndarray
    doys: np.ndarray
    q: np.ndarray
    log_q: np.ndarray
    temp: np.ndarray
    precip: np.ndarray
    wind_ms: np.ndarray
    pdd: np.ndarray
    fdd: np.ndarray
    wind_unit_source: str


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 points."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def load_station_series(csv_path: Path) -> StationSeries:
    """Load a daily Open-Meteo Flood + Archive CSV using stdlib csv and numpy."""
    raw_bytes = csv_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()

    dates: list[date] = []
    q_list: list[float] = []
    temp_list: list[float] = []
    precip_list: list[float] = []
    wind_raw: list[float] = []
    wind_unit_explicit: str | None = None

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            dates.append(date.fromisoformat(row["date"].strip()))
            q_list.append(max(0.0, float(row["river_discharge"])))
            temp_list.append(float(row["temperature_2m_mean"]))
            precip_list.append(max(0.0, float(row["precipitation_sum"])))
            wind_raw.append(max(0.0, float(row["wind_speed_10m_max"])))
            if row.get("wind_speed_unit"):
                wind_unit_explicit = str(row["wind_speed_unit"]).strip().lower()

    if not dates:
        raise ValueError(f"Empty station CSV: {csv_path}")

    q = np.asarray(q_list, dtype=np.float64)
    temp = np.asarray(temp_list, dtype=np.float64)
    precip = np.asarray(precip_list, dtype=np.float64)
    wind_arr = np.asarray(wind_raw, dtype=np.float64)

    # Convert legacy PR#17 km/h wind speeds to m/s transparently; preserve explicit m/s caches.
    if wind_unit_explicit == "ms":
        wind_ms = wind_arr
        wind_unit_source = "ms"
    else:
        wind_ms = wind_arr / 3.6
        wind_unit_source = "kmh_converted_to_ms"

    years = np.asarray([d.year for d in dates], dtype=np.int32)
    months = np.asarray([d.month for d in dates], dtype=np.int32)
    doys = np.asarray([d.timetuple().tm_yday for d in dates], dtype=np.int32)
    log_q = np.log1p(q)

    # Causal within-year cumulative degree-days (snowmelt PDD from Apr 1, freeze-up FDD from Sep 1).
    n = len(dates)
    pdd = np.zeros(n, dtype=np.float64)
    fdd = np.zeros(n, dtype=np.float64)
    cp = 0.0
    cf = 0.0
    for i in range(n):
        if i == 0 or years[i] != years[i - 1]:
            cp = 0.0
            cf = 0.0
        if months[i] >= 4:
            cp += max(0.0, float(temp[i]))
        if months[i] >= 9:
            cf += max(0.0, float(-temp[i]))
        pdd[i] = cp
        fdd[i] = cf

    station_id = csv_path.stem.replace("_2015_2026", "")
    return StationSeries(
        station_id=station_id,
        csv_path=csv_path,
        sha256=digest,
        dates=dates,
        years=years,
        months=months,
        doys=doys,
        q=q,
        log_q=log_q,
        temp=temp,
        precip=precip,
        wind_ms=wind_ms,
        pdd=pdd,
        fdd=fdd,
        wind_unit_source=wind_unit_source,
    )


def compute_future_min_discharge(q: np.ndarray, horizon_days: int = HORIZON_DAYS) -> np.ndarray:
    """Target helper: strictly future minimum river discharge over [t+1 .. t+horizon_days]."""
    n = len(q)
    fut_min = np.full(n, np.nan, dtype=np.float64)
    for i in range(n - horizon_days):
        fut_min[i] = float(np.min(q[i + 1 : i + 1 + horizon_days]))
    return fut_min


def fit_station_climatology(
    series: StationSeries,
    max_train_year: int,
    min_train_year: int = 2015,
    horizon_days: int = HORIZON_DAYS,
    low_water_quantile: float = LOW_WATER_QUANTILE,
) -> dict[str, Any]:
    """Fit all basin normalization & seasonal statistics STRICTLY on [min_train_year..max_train_year]."""
    fut_min_q = compute_future_min_discharge(series.q, horizon_days=horizon_days)
    fut_min_log_q = np.log1p(np.maximum(np.nan_to_num(fut_min_q, nan=0.0), 0.0))

    # Mask ensuring BOTH t and t+horizon_days lie inside train years (zero boundary leakage).
    end_years = np.full(len(series.dates), 9999, dtype=np.int32)
    if len(series.dates) > horizon_days:
        end_years[:-horizon_days] = series.years[horizon_days:]

    tr_summer = (
        (series.years >= min_train_year)
        & (series.years <= max_train_year)
        & (series.months >= 6)
        & (series.months <= 9)
    )
    if not np.any(tr_summer):
        raise ValueError(f"No summer training samples for {series.station_id} in {min_train_year}..{max_train_year}")

    q_summer = series.q[tr_summer]
    q_p50 = float(np.median(q_summer))
    q_p30 = float(np.percentile(q_summer, 30.0))
    q_crit = float(np.percentile(q_summer, low_water_quantile * 100.0))
    log_q_p50 = math.log1p(q_p50)
    log_q_crit = math.log1p(q_crit)

    tr_valid_target = (
        (series.years >= min_train_year)
        & (series.years <= max_train_year)
        & (end_years <= max_train_year)
        & ~np.isnan(fut_min_q)
    )

    doy_mu: dict[int, float] = {}
    doy_sd: dict[int, float] = {}
    doy_fut14_med: dict[int, float] = {}
    doy_disruption_prior: dict[int, float] = {}

    for d in range(1, 367):
        m = tr_valid_target & (np.abs(series.doys - d) <= 7)
        if np.any(m):
            vals = series.log_q[m]
            fvals = fut_min_log_q[m]
            doy_mu[d] = float(np.mean(vals))
            doy_sd[d] = float(np.std(vals))
            doy_fut14_med[d] = float(np.median(fvals))
            doy_disruption_prior[d] = float(np.mean(fut_min_q[m] < q_crit))
        else:
            doy_mu[d] = log_q_p50
            doy_sd[d] = 1.0
            doy_fut14_med[d] = log_q_p50
            doy_disruption_prior[d] = low_water_quantile

    # Train-only thermal ice calendar (breakup, freeze-up, Stefan bearing ice for winter roads).
    breakup_doys: list[int] = []
    freeze_doys: list[int] = []
    winter_road_offsets: list[int] = []

    for y in range(min_train_year, max_train_year + 1):
        # 1. Spring breakup: first day Apr-Jul with cumulative PDD >= BREAKUP_PDD_THRESHOLD and 7d mean T > 0 C
        idx_spring = np.where((series.years == y) & (series.months >= 4) & (series.months <= 7))[0]
        for idx in idx_spring:
            if (
                idx >= 6
                and float(series.pdd[idx]) >= BREAKUP_PDD_THRESHOLD
                and float(np.mean(series.temp[idx - 6 : idx + 1])) > 0.0
            ):
                breakup_doys.append(int(series.doys[idx]))
                break

        # 2. Autumn freeze-up: first autumn day Sep-Nov with 7-day rolling mean T <= -2 C
        freeze_doy_y: int | None = None
        idx_autumn = np.where((series.years == y) & (series.months >= 9) & (series.months <= 11))[0]
        for idx in idx_autumn:
            if idx >= 6 and float(np.mean(series.temp[idx - 6 : idx + 1])) <= FREEZE_UP_TEMP_C:
                freeze_doy_y = int(series.doys[idx])
                freeze_doys.append(freeze_doy_y)
                break

        # 3. Winter-road bearing ice via Stefan law h = alpha * sqrt(FDD_since_freeze) >= 40 cm
        # Uses strictly train years (only when winter extends into y+1 <= max_train_year, or within y <= max_train_year)
        if freeze_doy_y is not None and (y + 1) <= max_train_year:
            idx_winter = np.where(
                ((series.years == y) & (series.doys >= freeze_doy_y))
                | ((series.years == y + 1) & (series.months <= 3))
            )[0]
            cum_fdd = 0.0
            jan1_y = date(y, 1, 1)
            for idx in idx_winter:
                cum_fdd += max(0.0, float(-series.temp[idx]))
                if cum_fdd >= STEFAN_FDD_TARGET:
                    winter_road_offsets.append((series.dates[idx] - jan1_y).days + 1)
                    break

    breakup_doy_median = int(round(float(np.median(breakup_doys)))) if breakup_doys else 150
    freeze_up_doy_median = int(round(float(np.median(freeze_doys)))) if freeze_doys else 280
    winter_road_open_offset_median = (
        int(round(float(np.median(winter_road_offsets))))
        if winter_road_offsets
        else freeze_up_doy_median + 72
    )
    stefan_dead_gap_days = max(1, winter_road_open_offset_median - freeze_up_doy_median)

    return {
        "station_id": series.station_id,
        "min_train_year": min_train_year,
        "max_train_year": max_train_year,
        "q_p50_train": round(q_p50, 4),
        "q_p30_train": round(q_p30, 4),
        "q_crit_train": round(q_crit, 4),
        "log_q_p50_train": log_q_p50,
        "log_q_crit_train": log_q_crit,
        "low_water_quantile": low_water_quantile,
        "breakup_doy_median": breakup_doy_median,
        "freeze_up_doy_median": freeze_up_doy_median,
        "winter_road_open_offset_median": winter_road_open_offset_median,
        "stefan_dead_gap_days_median": stefan_dead_gap_days,
        "stefan_alpha": STEFAN_ALPHA_SNOW_RIVER,
        "stefan_target_ice_cm": WINTER_ROAD_BEARING_ICE_CM,
        "stefan_fdd_target": round(STEFAN_FDD_TARGET, 1),
        "doy_mu": doy_mu,
        "doy_sd": doy_sd,
        "doy_fut14_med": doy_fut14_med,
        "doy_disruption_prior": doy_disruption_prior,
    }


def predict_ice_calendar_for_year(
    clim: dict[str, Any],
    target_year: int,
    series: StationSeries | None = None,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Predict spring breakup, autumn freeze-up, and Stefan winter-road opening dates causally.

    Calibrated strictly on train (<= 2024) ERA5 thermal climatology & Stefan's ice-growth law
    ``h = alpha * sqrt(sum |T|) >= 40 cm``; if ``series`` and ``as_of_date`` show causal autumn
    cooling already underway, adjusts freeze-up onset strictly using observations ``<= as_of_date``.
    """
    jan1 = date(int(target_year), 1, 1)
    breakup_doy = int(clim.get("breakup_doy_median", 150))
    freeze_doy = int(clim.get("freeze_up_doy_median", 280))
    winter_offset = int(clim.get("winter_road_open_offset_median", freeze_doy + 72))
    gap_days = max(1, winter_offset - freeze_doy)

    # Strictly causal refinement if freeze-up has already occurred <= as_of_date in target_year
    if series is not None and as_of_date is not None and as_of_date.year == int(target_year):
        idx_aut = np.where((series.years == int(target_year)) & (series.months >= 9) & (series.months <= 11))[0]
        for idx in idx_aut:
            if series.dates[idx] > as_of_date:
                break
            if idx >= 6 and float(np.mean(series.temp[idx - 6 : idx + 1])) <= FREEZE_UP_TEMP_C:
                freeze_doy = int(series.doys[idx])
                winter_offset = freeze_doy + gap_days
                break

    pred_breakup = jan1 + timedelta(days=breakup_doy - 1)
    pred_freeze = jan1 + timedelta(days=freeze_doy - 1)
    pred_winter = jan1 + timedelta(days=winter_offset - 1)
    return {
        "predicted_breakup_date": pred_breakup.isoformat(),
        "predicted_freeze_up_date": pred_freeze.isoformat(),
        "predicted_winter_road_open_date": pred_winter.isoformat(),
        "predicted_dead_gap_days": int((pred_winter - pred_freeze).days),
        "ice_calendar_method": "CLIMATOLOGY_ERA5_STEFAN",
        "stefan_alpha": float(clim.get("stefan_alpha", STEFAN_ALPHA_SNOW_RIVER)),
        "stefan_target_ice_cm": float(clim.get("stefan_target_ice_cm", WINTER_ROAD_BEARING_ICE_CM)),
        "provenance": "MODEL",
    }


def extract_feature_vector(series: StationSeries, idx: int, clim: dict[str, Any]) -> list[float]:
    """Extract 34 purely causal features for day index ``idx`` (strictly using observations <= idx)."""
    if idx < 30:
        raise ValueError(f"Index {idx} < 30: insufficient lag history for causal feature extraction")

    d = int(series.doys[idx])
    log_q_p50 = float(clim["log_q_p50_train"])
    log_q_crit = float(clim["log_q_crit_train"])
    q_p30 = float(clim["q_p30_train"])

    lq = series.log_q
    q = series.q
    temp = series.temp
    precip = series.precip
    wind_ms = series.wind_ms

    lq0 = float(lq[idx]) - log_q_p50
    lq1 = float(lq[idx - 1]) - log_q_p50
    lq3 = float(lq[idx - 3]) - log_q_p50
    lq7 = float(lq[idx - 7]) - log_q_p50
    lq14 = float(lq[idx - 14]) - log_q_p50
    lq30 = float(lq[idx - 30]) - log_q_p50

    r7_mean = float(np.mean(q[idx - 6 : idx + 1]))
    r30_mean = float(np.mean(q[idx - 29 : idx + 1]))
    r7_min = float(np.min(q[idx - 6 : idx + 1]))
    r14_min = float(np.min(q[idx - 13 : idx + 1]))
    days_below_p30 = float(np.mean(q[idx - 13 : idx + 1] < q_p30))

    doy_mu = float(clim["doy_mu"].get(d, log_q_p50))
    doy_sd = float(clim["doy_sd"].get(d, 1.0))
    doy_fut14_med = float(clim["doy_fut14_med"].get(d, log_q_p50))
    doy_prior = float(clim["doy_disruption_prior"].get(d, 0.20))

    t3 = float(np.mean(temp[idx - 2 : idx + 1]))
    t7 = float(np.mean(temp[idx - 6 : idx + 1]))
    t14 = float(np.mean(temp[idx - 13 : idx + 1]))
    t7_prev = float(np.mean(temp[idx - 13 : idx - 6]))
    t_min_7 = float(np.min(temp[idx - 6 : idx + 1]))

    return [
        lq0,
        lq1,
        lq3,
        lq7,
        lq14,
        lq30,
        lq0 - lq3,
        lq0 - lq7,
        lq0 - lq14,
        (lq0 - lq3) - (lq3 - lq7),
        float(q[idx]) / (r7_mean + 1.0),
        float(q[idx]) / (r30_mean + 1.0),
        r7_mean / (r30_mean + 1.0),
        math.log1p(r7_min) - log_q_p50,
        math.log1p(r14_min) - log_q_p50,
        float(lq[idx]) - log_q_crit,
        days_below_p30,
        (float(lq[idx]) - doy_mu) / (doy_sd + 0.1),
        doy_fut14_med - log_q_p50,
        doy_prior,
        t3,
        t7,
        t14,
        t_min_7,
        t7 - t7_prev,
        float(np.sum(precip[idx - 6 : idx + 1])),
        float(np.sum(precip[idx - 13 : idx + 1])),
        float(np.sum(precip[idx - 29 : idx + 1])),
        float(np.max(wind_ms[idx - 2 : idx + 1])),
        float(np.max(wind_ms[idx - 6 : idx + 1])),
        float(series.pdd[idx]) / 1000.0,
        float(series.fdd[idx]) / 100.0,
        math.sin(2.0 * math.pi * d / 365.25),
        math.cos(2.0 * math.pi * d / 365.25),
    ]


def discharge_to_depth_cm(
    discharge_m3s: float,
    normal_depth_cm: float,
    q_p50_train: float,
    exponent: float = RATING_CURVE_EXPONENT,
) -> float:
    """Convert river discharge Q [m3/s] to navigable channel depth [cm] via Manning / Leopold-Maddock law.

    H(Q) = H_normal * (max(Q, 0) / Q_p50_train) ** 0.40
    Uses ZERO 2026 actuals (zero leakage) and ZERO artificial 70 cm floor.
    """
    if q_p50_train <= 0.0 or normal_depth_cm <= 0.0:
        return 0.0
    ratio = max(0.0, float(discharge_m3s)) / float(q_p50_train)
    return float(normal_depth_cm) * (ratio ** float(exponent))


def resolve_station_for_node(
    node: dict[str, Any],
    station_coords: dict[str, tuple[float, float]],
    max_distance_km: float = 350.0,
) -> tuple[str | None, str, float | None]:
    """Resolve a region node to its nearest cached hydrological station (100% region-agnostic)."""
    nid = str(node.get("id", ""))
    if nid in station_coords:
        return nid, "exact_node_cache", 0.0

    lat = node.get("lat")
    lon = node.get("lon")
    if lat is None or lon is None or not station_coords:
        return None, "unmatched_no_coords", None

    best_sid: str | None = None
    best_dist = float("inf")
    for sid, (slat, slon) in station_coords.items():
        dist = haversine_km(float(lat), float(lon), float(slat), float(slon))
        if dist < best_dist:
            best_dist = dist
            best_sid = sid

    if best_sid is not None and best_dist <= max_distance_km:
        method = "nearest_station_same_basin" if best_dist <= 25.0 else "nearest_basin_station_proxy"
        return best_sid, method, round(best_dist, 1)

    return None, "unmatched_out_of_range", round(best_dist, 1) if math.isfinite(best_dist) else None


# ---------------------------------------------------------------------------
# ML v3 point-level causal features (strictly <= issue date, zero pandas)
# ---------------------------------------------------------------------------

V3_FEATURE_NAMES: list[str] = [
    "log_q_relative",
    "log_q_lag1",
    "log_q_lag3",
    "log_q_lag7",
    "log_q_lag14",
    "log_q_lag30",
    "change_3",
    "change_7",
    "change_14",
    "rolling_q_min7",
    "rolling_q_mean7",
    "rolling_q_mean30",
    "q_climatology_z",
    "temperature_3",
    "temperature_7",
    "temperature_14",
    "temperature_30",
    "pdd_since_april",
    "fdd_since_september",
    "precipitation_7",
    "precipitation_14",
    "precipitation_30",
    "snowfall_30",
    "snow_depth",
    "wind_max_7",
    "gust_max_7",
    "wind_along_bar",
    "wind_across_bar",
    "sin_doy",
    "cos_doy",
    "river_id",
    "horizon",
]


def feature_names() -> list[str]:
    return V3_FEATURE_NAMES.copy()


def fit_context(ps: Any, last_train_year: int) -> dict[str, Any]:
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
        "point_id": ps.point_id,
        "last_train_year": last_train_year,
        "log_q_median": median,
        "doy_mean": doy_mean.tolist(),
        "doy_std": doy_std.tolist(),
        "river_id": river_ids[ps.river],
        # ASSUMPTION: ось бара ориентирована север-юг при отсутствии батиметрии.
        "bar_axis_deg": 0.0,
    }


def build_feature_matrix(ps: Any, idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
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
        qlog - median,
        *[log_q[idx - lag] - median for lag in (1, 3, 7, 14, 30)],
        *[qlog - log_q[idx - lag] for lag in (3, 7, 14)],
        np.nanmin(log_q[idx[:, None] - np.arange(7)], axis=1) - median,
        mean_back(log_q, 7) - median,
        mean_back(log_q, 30) - median,
        (qlog - np.asarray(ctx["doy_mean"])[doy]) / np.asarray(ctx["doy_std"])[doy],
        *[mean_back(ps.temperature, window) for window in (3, 7, 14, 30)],
        pdd / 1000,
        fdd / 100,
        *[sum_back(ps.precipitation, window) for window in (7, 14, 30)],
        sum_back(ps.snowfall, 30),
        ps.snow_depth[idx],
        max_back(ps.wind, 7),
        max_back(ps.gust, 7),
        wind_along,
        wind_across,
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.full(len(idx), ctx["river_id"]),
        np.zeros(len(idx)),
    ])
    # Отсутствие SWE и редкий снег явно кодируется нулём, без просмотра будущих дат.
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

