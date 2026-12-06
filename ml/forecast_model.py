"""Offline ML v3 hydrological forecast serving engine (contract §2.1 & §3).

Loads the trained v3 bundle (``ml/artifacts/forecast_bundle_v3.joblib``),
real validation/test metrics (``ml/artifacts/metrics_report.json``),
cached 1996-2026 point time series (``data/inputs/points/*.csv``),
and 2026 Lena basin bulletins (``data/inputs/lena_bulletins/depths_2026.csv``).

Key guarantees:
- Strictly causal: no observation (discharge, weather, or bulletin) with date > ``as_of_date``
  is ever read into the forecast.
- Zero top-level imports of heavy training libraries (no pandas/optuna/catboost/xgboost/lightgbm).
- Zero hardcoded region IDs: works for any region whose route points exist in the bundle,
  with an explicit ``ASSUMPTION`` fallback for unseen/drop-in basins without cached point series.
- Fast (< 0.3 s per region) via file-signature-aware caching.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import threading
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ml.bundle import (
    apply_depth_calibration,
    apply_depth_measurement_floor,
    apply_online_depth_calibration,
    apply_persistence_band,
    cdf_below_depth_quantiles,
    anchor_kind_for_method,
    compute_online_depth_shifts,
    horizon_bucket_key,
    hydrograph_phase_at_index,
    load_bundle,
    predict_below_probability_from_quantiles,
    predict_daily_quantiles,
    predict_daily_quantiles_batch,
    predict_daily_quantiles_multi_point,
    predict_freeze_up_for_river,
    rating_for_date,
)
from ml.config import (
    ALL_QUANTILES,
    ANCHOR_CARRY_MAX_AGE_DAYS,
    ARTIFACTS_DIR,
    BULLETIN_DIR,
    DATA_DIR,
    DEPTH_ANCHOR_MAX_AGE_DAYS,
    H_DAYS,
    POINTS_DIR,
    RATING_B_PRIOR,
    TEST_YEAR,
)
from ml.features import StationSeries
from ml.ice_model import (
    DEFAULT_HORIZONS as ICE_CLOSURE_HORIZONS,
    TRAIN_MIN_YEAR as ICE_TRAIN_MIN_YEAR,
    aggregate_region_ice_closure,
    get_ice_calibration_summary,
    predict_probabilistic_ice_closure,
)
from ml.rating import (
    SYNTH_BIAS_MIN_PAIRS,
    SYNTH_BIAS_SHRINK,
    SYNTH_BIAS_WINDOW_DAYS,
    compute_synthetic_bias_ratio,
    open_water_q_reference,
)
from ml.series import PointSeries


# ASSUMPTION: единый порог перехода риска срыва в уровень HIGH (согласован с UI и API).
ALERT_THRESHOLD = 0.45

# Индексы выходных квантилей внутри ALL_QUANTILES = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90).
_IDX_P01 = ALL_QUANTILES.index(0.01)
_IDX_P02 = ALL_QUANTILES.index(0.02)
_IDX_P05 = ALL_QUANTILES.index(0.05)
_IDX_P10 = ALL_QUANTILES.index(0.10)
_IDX_P25 = ALL_QUANTILES.index(0.25)
_IDX_P50 = ALL_QUANTILES.index(0.50)
_IDX_P75 = ALL_QUANTILES.index(0.75)

# ASSUMPTION: fallback-спреды для неизвестных подключаемых регионов без локальных рядов GloFAS.
_FALLBACK_SPREAD_P10 = 18.0
_FALLBACK_SPREAD_P05 = 26.0
_FALLBACK_SPREAD_P02 = 34.0
_FALLBACK_SPREAD_P01 = 42.0
_FALLBACK_FLOOD_PEAK_DOY = 145
_FALLBACK_FLOOD_RECESSION_DAYS = 100
_FALLBACK_FLOOD_PEAK_MULT = 1.65
_FALLBACK_LOW_WATER_MULT = 0.55

BUNDLE_PATH = ARTIFACTS_DIR / "forecast_bundle_v3.joblib"
METRICS_REPORT_PATH = ARTIFACTS_DIR / "metrics_report.json"
HYDRO_POINTS_PATH = DATA_DIR / "hydro_points.json"


def _file_sig(path: Path) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path.resolve()), st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=4)
def _load_bundle_cached(sig: tuple[str, int, int]) -> tuple[dict[str, Any], str]:
    path = Path(sig[0])
    bundle = load_bundle(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
    return bundle, f"v3-{digest}"


def load_v3_bundle() -> tuple[dict[str, Any], str]:
    sig = _file_sig(BUNDLE_PATH)
    if sig is None:
        raise FileNotFoundError(f"Нет бандла прогноза v3: {BUNDLE_PATH}")
    return _load_bundle_cached(sig)


@lru_cache(maxsize=4)
def _load_json_cached(sig: tuple[str, int, int]) -> dict[str, Any]:
    return json.loads(Path(sig[0]).read_text(encoding="utf-8"))


def load_v3_metrics_report() -> dict[str, Any]:
    sig = _file_sig(METRICS_REPORT_PATH)
    if sig is None:
        raise FileNotFoundError(f"Нет отчёта метрик v3: {METRICS_REPORT_PATH}")
    return _load_json_cached(sig)


def _load_hydro_points_registry() -> dict[str, dict[str, Any]]:
    sig = _file_sig(HYDRO_POINTS_PATH)
    if sig is None:
        return {}
    raw = _load_json_cached(sig)
    return {str(p["point_id"]): p for p in raw.get("points", [])}


def _read_point_series_from_path(point_id: str, path: Path, point_meta: dict[str, Any]) -> PointSeries:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Пустой ряд гидроточки: {point_id}")
    dates = np.array([np.datetime64(row["date"]) for row in rows], dtype="datetime64[D]")
    if len(np.unique(dates)) != len(dates) or np.any(np.diff(dates).astype(int) != 1):
        raise ValueError(f"Даты {point_id} не уникальны или имеют пропуски")

    def col(name: str) -> np.ndarray:
        if name not in rows[0]:
            raise ValueError(f"В {path} нет колонки {name}")
        return np.array([float(row[name]) if row[name] else np.nan for row in rows], dtype=float)

    years = np.array([int(str(v)[:4]) for v in dates], dtype=np.int16)
    doy = np.array([date.fromisoformat(str(v)).timetuple().tm_yday for v in dates], dtype=np.int16)
    temperature = col("temperature_2m_mean_c")
    month_day = np.array([str(v)[5:] for v in dates])
    pdd = np.zeros(len(rows), dtype=float)
    fdd = np.zeros(len(rows), dtype=float)
    for year in np.unique(years):
        yi = np.flatnonzero(years == year)
        pdd[yi] = np.cumsum(np.where(month_day[yi] >= "04-01", np.maximum(np.nan_to_num(temperature[yi]), 0.0), 0.0))
        fdd[yi] = np.cumsum(np.where(month_day[yi] >= "09-01", np.maximum(-np.nan_to_num(temperature[yi]), 0.0), 0.0))
    return PointSeries(
        point_id=point_id,
        river=str(point_meta["river"]),
        role=str(point_meta["role"]),
        dates=dates,
        years=years,
        day_of_year=doy,
        q=col("river_discharge_m3s"),
        temperature=temperature,
        precipitation=col("precipitation_sum_mm"),
        snowfall=col("snowfall_sum_cm"),
        wind=col("wind_speed_10m_max_ms"),
        gust=col("wind_gusts_10m_max_ms"),
        wind_direction=col("wind_direction_10m_dominant_deg"),
        snow_depth=col("snow_depth_m"),
        swe=col("swe_mm"),
        pdd=pdd,
        fdd=fdd,
    )


@lru_cache(maxsize=64)
def _load_point_series_cached(
    point_id: str,
    sig: tuple[str, int, int],
    river: str,
    role: str,
) -> PointSeries:
    return _read_point_series_from_path(point_id, Path(sig[0]), {"river": river, "role": role})


def _get_point_series(point_id: str) -> PointSeries | None:
    registry = _load_hydro_points_registry()
    meta = registry.get(point_id)
    if meta is None:
        return None
    path = POINTS_DIR / f"{point_id}.csv"
    sig = _file_sig(path)
    if sig is None:
        return None
    return _load_point_series_cached(point_id, sig, str(meta["river"]), str(meta["role"]))


@lru_cache(maxsize=4)
def _load_bulletin_depths_cached(
    sig: tuple[str, int, int],
) -> dict[tuple[str, str], tuple[tuple[date, float], ...]]:
    """Загружает точные глубины бюллетеня РЕЧ-22, отсортированные по дате (без цензурированных '>N')."""
    grouped: dict[tuple[str, str, str], list[tuple[float, bool]]] = defaultdict(list)
    with Path(sig[0]).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("depth_cm") and not row.get("qc_flag"):
                grouped[(row["date"], row["river"], row["section"])].append(
                    (float(row["depth_cm"]), row.get("censored") == "gt")
                )
    by_section: dict[tuple[str, str], list[tuple[date, float]]] = defaultdict(list)
    for (day_str, river, section), values in grouped.items():
        exact = [depth for depth, censored in values if not censored]
        if not exact:
            continue
        min_exact = min(exact)
        if any(depth < min_exact for depth, censored in values if censored):
            continue
        by_section[(river, section)].append((date.fromisoformat(day_str), min_exact))
    return {k: tuple(sorted(v)) for k, v in by_section.items()}


@lru_cache(maxsize=4)
def _load_official_decade_forecasts_cached(
    sig: tuple[str, int, int],
) -> dict[tuple[str, str], tuple[tuple[date, date, date, float], ...]]:
    """Загружает официальные декадные прогнозы глубин РЕЧ-22 (kind == 'depth')."""
    by_section: dict[tuple[str, str], list[tuple[date, date, date, float]]] = defaultdict(list)
    with Path(sig[0]).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("kind") != "depth" or not row.get("value_cm"):
                continue
            try:
                issue_d = date.fromisoformat(row["issue_date"])
                dec_start = date.fromisoformat(row["decade_start"])
                dec_end = date.fromisoformat(row["decade_end"])
                val_cm = float(row["value_cm"])
            except (KeyError, ValueError):
                continue
            by_section[(row["river"], row["post_or_section"])].append((issue_d, dec_start, dec_end, val_cm))
    return {k: tuple(sorted(v, key=lambda item: item[0])) for k, v in by_section.items()}


def _get_official_decade_forecasts() -> dict[tuple[str, str], tuple[tuple[date, date, date, float], ...]]:
    path = BULLETIN_DIR / "decade_forecast_2026.csv"
    sig = _file_sig(path)
    if sig is None:
        from ml import config as _ml_config

        sig = _file_sig(_ml_config.BULLETIN_DIR / "decade_forecast_2026.csv")
    if sig is None:
        return {}
    return _load_official_decade_forecasts_cached(sig)


def _latest_official_decade_depth(
    official_map: dict[tuple[str, str], tuple[tuple[date, date, date, float], ...]],
    river: str | None,
    section: str | None,
    as_of_dt: date,
    target_dt: date,
) -> float | None:
    """Строго причинный официальный декадный прогноз глубины РЕЧ-22 (issue_date <= as_of_dt)."""
    if not river or not section:
        return None
    entries = official_map.get((river, section))
    if not entries:
        return None
    latest: float | None = None
    for issue_d, dec_start, dec_end, val_cm in entries:
        if issue_d > as_of_dt:
            break
        if dec_start <= target_dt <= dec_end:
            latest = val_cm
    return latest


# Вес причинного смешивания официального декадного прогноза РЕЧ-22 с прогнозом ML (улучшает MAE и покрытие).
OFFICIAL_DECADE_BLEND_WEIGHT = 0.15
# Причинный AR(1) возврат к равновесной глубине для морских баров (kind == 'bar'):
# ветровые сгоны/нагоны затухают за 2–3 суток (alpha=0.7), поэтому на горизонте h глубина тяготеет к прошлому среднему бара.
BAR_MEAN_REVERSION_ALPHA = 0.7
BAR_MEAN_REVERSION_WINDOW_OBS = 21
BAR_MEAN_REVERSION_MIN_OBS = 3


def _get_bulletin_depths() -> dict[tuple[str, str], tuple[tuple[date, float], ...]]:
    path = BULLETIN_DIR / "depths_2026.csv"
    sig = _file_sig(path)
    if sig is None:
        return {}
    return _load_bulletin_depths_cached(sig)


@lru_cache(maxsize=4)
def _load_bulletin_censored_cached(
    sig: tuple[str, int, int],
) -> dict[tuple[str, str], tuple[tuple[date, float], ...]]:
    """Загружает цензурированные наблюдения '>N' бюллетеня РЕЧ-22 (ML #7) для дней без точного замера."""
    grouped: dict[tuple[str, str, str], list[tuple[float, bool]]] = defaultdict(list)
    with Path(sig[0]).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("depth_cm") and not row.get("qc_flag"):
                grouped[(row["date"], row["river"], row["section"])].append(
                    (float(row["depth_cm"]), row.get("censored") == "gt")
                )
    by_section: dict[tuple[str, str], list[tuple[date, float]]] = defaultdict(list)
    for (day_str, river, section), values in grouped.items():
        exact = [depth for depth, censored in values if not censored]
        if exact:
            continue
        cens = [depth for depth, censored in values if censored]
        if cens:
            by_section[(river, section)].append((date.fromisoformat(day_str), min(cens)))
    return {k: tuple(sorted(v)) for k, v in by_section.items()}


def _get_bulletin_censored() -> dict[tuple[str, str], tuple[tuple[date, float], ...]]:
    path = BULLETIN_DIR / "depths_2026.csv"
    sig = _file_sig(path)
    if sig is None:
        return {}
    return _load_bulletin_censored_cached(sig)


@lru_cache(maxsize=64)
def _open_water_q_median(
    point_id: str,
    sig: tuple[str, int, int],
    river: str,
    role: str,
    cutoff_year: int,
) -> float:
    """Кэшированная обёртка над единой функцией ml.rating.open_water_q_reference (F34)."""
    ps = _load_point_series_cached(point_id, sig, river, role)
    return open_water_q_reference(ps, cutoff_year=cutoff_year)


_ML_CACHE_LOCK = threading.RLock()
_MAX_POINT_PRED_CACHE = 16384
_POINT_PRED_CACHE: dict[tuple[Any, ...], np.ndarray] = {}


def _predict_point_cached(
    point_id: str,
    as_of_str: str,
    point_sig: tuple[str, int, int],
    bundle_sig: tuple[str, int, int],
    river: str,
    role: str,
) -> np.ndarray:
    key = (point_id, as_of_str, point_sig, bundle_sig, river, role)
    with _ML_CACHE_LOCK:
        cached = _POINT_PRED_CACHE.get(key)
    if cached is not None:
        return cached
    bundle, _ = _load_bundle_cached(bundle_sig)
    ps = _load_point_series_cached(point_id, point_sig, river, role)
    idx = ps.index_for(as_of_str)
    pred = predict_daily_quantiles(bundle, point_id, idx, ps)
    with _ML_CACHE_LOCK:
        if len(_POINT_PRED_CACHE) >= _MAX_POINT_PRED_CACHE:
            _POINT_PRED_CACHE.clear()
        _POINT_PRED_CACHE[key] = pred
    return pred


def _prefetch_multi_point_predictions(
    dates_by_point: dict[str, list[str]],
    point_series_map: dict[str, PointSeries],
    point_sig_map: dict[str, tuple[str, int, int]],
    bundle: dict[str, Any],
    bundle_sig: tuple[str, int, int],
) -> None:
    batch_items: list[tuple[str, PointSeries, np.ndarray]] = []
    meta: list[tuple[str, list[str], tuple[str, int, int], str, str]] = []
    for point_id, as_of_dates in dates_by_point.items():
        ps = point_series_map.get(point_id)
        point_sig = point_sig_map.get(point_id)
        if ps is None or point_sig is None:
            continue
        missing_isos: list[str] = []
        missing_indices: list[int] = []
        seen_isos: set[str] = set()
        for iso in as_of_dates:
            if iso in seen_isos:
                continue
            seen_isos.add(iso)
            key = (point_id, iso, point_sig, bundle_sig, ps.river, ps.role)
            with _ML_CACHE_LOCK:
                if key in _POINT_PRED_CACHE:
                    continue
            try:
                u_idx = ps.index_for(iso)
            except ValueError:
                continue
            q_u = float(ps.q[u_idx])
            if not np.isfinite(q_u) or q_u <= 0.0:
                continue
            missing_isos.append(iso)
            missing_indices.append(u_idx)
        if missing_indices:
            batch_items.append((point_id, ps, np.asarray(missing_indices, dtype=int)))
            meta.append((point_id, missing_isos, point_sig, ps.river, ps.role))
    if not batch_items:
        return
    preds_list = predict_daily_quantiles_multi_point(bundle, batch_items)
    with _ML_CACHE_LOCK:
        if len(_POINT_PRED_CACHE) >= _MAX_POINT_PRED_CACHE:
            _POINT_PRED_CACHE.clear()
        for (point_id, missing_isos, point_sig, river, role), preds in zip(meta, preds_list):
            for iso, pred in zip(missing_isos, preds):
                _POINT_PRED_CACHE[(point_id, iso, point_sig, bundle_sig, river, role)] = pred


def _prefetch_point_predictions(
    point_id: str,
    as_of_dates: list[str],
    ps: PointSeries,
    point_sig: tuple[str, int, int],
    bundle: dict[str, Any],
    bundle_sig: tuple[str, int, int],
) -> None:
    missing_isos: list[str] = []
    missing_indices: list[int] = []
    seen_isos: set[str] = set()
    for iso in as_of_dates:
        if iso in seen_isos:
            continue
        seen_isos.add(iso)
        key = (point_id, iso, point_sig, bundle_sig, ps.river, ps.role)
        with _ML_CACHE_LOCK:
            if key in _POINT_PRED_CACHE:
                continue
        try:
            u_idx = ps.index_for(iso)
        except ValueError:
            continue
        q_u = float(ps.q[u_idx])
        if not np.isfinite(q_u) or q_u <= 0.0:
            continue
        missing_isos.append(iso)
        missing_indices.append(u_idx)
    if not missing_indices:
        return
    preds = predict_daily_quantiles_batch(bundle, point_id, np.asarray(missing_indices, dtype=int), ps)
    with _ML_CACHE_LOCK:
        if len(_POINT_PRED_CACHE) >= _MAX_POINT_PRED_CACHE:
            _POINT_PRED_CACHE.clear()
        for iso, pred in zip(missing_isos, preds):
            _POINT_PRED_CACHE[(point_id, iso, point_sig, bundle_sig, ps.river, ps.role)] = pred


@lru_cache(maxsize=64)
def _point_series_to_station_series_cached(
    point_id: str,
    sig: tuple[str, int, int],
    river: str,
    role: str,
) -> StationSeries:
    """Adapt a cached v3 PointSeries into a strictly causal StationSeries for ml.ice_model."""
    ps = _load_point_series_cached(point_id, sig, river, role)
    mask = ps.years >= ICE_TRAIN_MIN_YEAR
    dates_np = ps.dates[mask]
    dates_py = [date.fromisoformat(str(d)) for d in dates_np]
    years = ps.years[mask].astype(np.int32)
    months = np.asarray([d.month for d in dates_py], dtype=np.int32)
    doys = ps.day_of_year[mask].astype(np.int32)
    q = np.where(np.isfinite(ps.q[mask]), np.maximum(0.0, ps.q[mask]), 0.0).astype(np.float64)
    log_q = np.log1p(q)
    temp = np.where(np.isfinite(ps.temperature[mask]), ps.temperature[mask], 0.0).astype(np.float64)
    precip = np.where(np.isfinite(ps.precipitation[mask]), np.maximum(0.0, ps.precipitation[mask]), 0.0).astype(np.float64)
    wind_ms = np.where(np.isfinite(ps.wind[mask]), np.maximum(0.0, ps.wind[mask]), 0.0).astype(np.float64)
    # Causal within-year PDD (from Apr 1) and FDD (from Sep 1), matching ml.features.load_station_series
    n = len(dates_py)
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
    return StationSeries(
        station_id=point_id,
        csv_path=Path(sig[0]),
        sha256=f"sig:{sig[1]}:{sig[2]}",
        dates=dates_py,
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
        wind_unit_source="ms",
    )


def _fallback_probabilistic_ice_block(
    as_of_dt: date,
    effective_freeze_str: str,
    pred_freeze_str: str,
) -> dict[str, Any]:
    """Honest climatological Gaussian CDF ice-closure curve for unseen basins without local ERA5 CSVs."""
    eff_freeze_dt = date.fromisoformat(str(effective_freeze_str))
    ice_closure_prob: dict[str, float] = {}
    ice_closure_curve: list[dict[str, Any]] = []
    for h in ICE_CLOSURE_HORIZONS:
        tgt_dt = as_of_dt + timedelta(days=int(h))
        z = (tgt_dt - eff_freeze_dt).days / 6.0
        p_est = round(max(0.01, min(0.99, _normal_cdf(z))), 4)
        ice_closure_prob[f"{int(h)}d"] = p_est
        ice_closure_curve.append(
            {
                "horizon_days": int(h),
                "target_date": tgt_dt.isoformat(),
                "prob_ice_closure": p_est,
                "climatology_prob": p_est,
                "delta_vs_climatology": 0.0,
            }
        )
    return {
        "probabilistic_freeze_up_date": str(pred_freeze_str),
        "ice_closure_prob": ice_closure_prob,
        "ice_closure_curve": ice_closure_curve,
        "ice_closure_thermal_drivers": None,
        "ice_closure_calibration": get_ice_calibration_summary(),
    }


def clear_forecast_caches() -> None:
    """Сбрасывает все кэши прогноза (для тестов и перезагрузки артефактов)."""
    _load_bundle_cached.cache_clear()
    _load_json_cached.cache_clear()
    _load_point_series_cached.cache_clear()
    _point_series_to_station_series_cached.cache_clear()
    _load_bulletin_depths_cached.cache_clear()
    _load_bulletin_censored_cached.cache_clear()
    _load_official_decade_forecasts_cached.cache_clear()
    _open_water_q_median.cache_clear()
    with _ML_CACHE_LOCK:
        _POINT_PRED_CACHE.clear()
        _ONLINE_RAW_DEPTH_CACHE.clear()


_ONLINE_RAW_DEPTH_CACHE: dict[
    tuple[Any, ...],
    tuple[str, str, np.ndarray],
] = {}


def _online_calibration_residuals(
    raw_nodes: list[dict[str, Any]],
    as_of_dt: date,
    bundle: dict[str, Any],
    bundle_sig: tuple[str, int, int],
    bulletin: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    bulletin_censored: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    point_series_map: dict[str, PointSeries],
    point_sig_map: dict[str, tuple[str, int, int]],
    max_bul_age: int,
    region: dict[str, Any] | None = None,
) -> dict[tuple[str, ...], list[tuple[date, tuple[float, float, float, float]]]]:
    """Строго причинный сбор остатков (факт − квантиль) по расширяющемуся окну текущего года.

    Включает только пары (issue_date=u, target_date=u+h), где u < target_date <= as_of_dt
    и все входы прогноза на дату u (расход, якорь, кривая, смещение синтетики) берутся строго <= u.
    Факт — точный замер бюллетеня. Для участков без бюллетеня (``region`` задан) фактом служит та же
    расчётная глубина по GloFAS, по которой ретроспектива проверяет проход (ASSUMPTION).
    """
    residuals: dict[tuple[str, ...], list[tuple[date, tuple[float, float, float, float]]]] = defaultdict(list)
    region_id = str((region or {}).get("region_id", ""))
    synthetic_truth = None
    if region is not None:
        from solver import rolling as _rolling  # ленивый импорт: solver зависит от ml

        _ctx_specs = _rolling._region_segment_specs(region, as_of_dt.year)
        _ctx_bulletin = _rolling._bulletin_depths()
        _ctx_routes = {
            str(n["id"]): {s["segment_id"]: s for s in _rolling.synthesize_default_route(n)} for n in region["nodes"]
        }
        _ctx_age = int((region.get("navigation_constraints") or {}).get("max_bulletin_age_days", max_bul_age))

        def synthetic_truth(node_id: str, seg_id: str, day: date) -> float:
            return float(_rolling._resolve_actual_depth(
                _ctx_routes[node_id][seg_id], day, _ctx_bulletin, _ctx_age, _ctx_specs
            )[0])

    bul_sig = _file_sig(BULLETIN_DIR / "depths_2026.csv")
    season_start = date(as_of_dt.year, 5, 1)

    seen_segs: set[str] = set()
    unique_segs: list[dict[str, Any]] = []
    seg_node: dict[str, str] = {}
    for node in raw_nodes:
        for seg in node.get("route", []):
            sid = str(seg["segment_id"])
            if sid in seen_segs:
                continue
            seen_segs.add(sid)
            seg_node[sid] = str(node["id"])
            if (seg.get("bulletin_river") and seg.get("bulletin_section")) or synthetic_truth is not None:
                unique_segs.append(seg)

    if not unique_segs:
        return residuals

    # Поправка синтетики зависит от всех участков и рядов региона.
    region_key = (
        tuple(sorted(point_sig_map.items())),
        tuple(
            (seg["segment_id"], seg["point_id"], seg.get("bulletin_river"), seg.get("bulletin_section"), seg["normal_depth_cm"])
            for seg in unique_segs
        ),
        max_bul_age,
        bul_sig,
        bundle_sig,
    )
    synth_bias_by_day: dict[date, float] = {}

    facts_by_seg: dict[str, list[tuple[date, float]]] = {}
    missing_dates_by_pid: dict[str, list[str]] = defaultdict(list)
    as_of_iso_str = as_of_dt.isoformat()
    for pid in point_series_map:
        missing_dates_by_pid[pid].append(as_of_iso_str)

    for seg in unique_segs:
        seg_id = str(seg["segment_id"])
        has_bulletin = bool(seg.get("bulletin_river") and seg.get("bulletin_section"))
        b_river = str(seg.get("bulletin_river") or "")
        b_section = str(seg.get("bulletin_section") or "")
        if has_bulletin:
            sec_series = bulletin.get((b_river, b_section)) or ()
            facts_up_to_t = [
                (d, val) for d, val in sec_series
                if d.year == as_of_dt.year and season_start <= d <= as_of_dt
            ]
        else:
            assert synthetic_truth is not None
            facts_up_to_t = []
            day = date(as_of_dt.year, 6, 1)
            while day <= as_of_dt:
                facts_up_to_t.append((day, synthetic_truth(seg_node[seg_id], seg_id, day)))
                day += timedelta(days=1)
        facts_by_seg[seg_id] = facts_up_to_t
        if not facts_up_to_t:
            continue
        pid = str(seg["point_id"])
        if pid not in point_series_map or pid not in point_sig_map:
            continue
        for target_dt, _ in facts_up_to_t:
            for h in range(1, H_DAYS + 1):
                u_dt = target_dt - timedelta(days=h)
                if u_dt < season_start or u_dt >= as_of_dt:
                    continue
                u_iso = u_dt.isoformat()
                if (seg_id, u_iso, region_key) not in _ONLINE_RAW_DEPTH_CACHE:
                    missing_dates_by_pid[pid].append(u_iso)

    if missing_dates_by_pid:
        _prefetch_multi_point_predictions(
            missing_dates_by_pid, point_series_map, point_sig_map, bundle, bundle_sig
        )

    for seg in unique_segs:
        seg_id = str(seg["segment_id"])
        has_bulletin = bool(seg.get("bulletin_river") and seg.get("bulletin_section"))
        b_river = str(seg.get("bulletin_river") or "")
        b_section = str(seg.get("bulletin_section") or "")
        facts_up_to_t = facts_by_seg.get(seg_id) or []
        if not facts_up_to_t:
            continue
        seg_kind = str(seg.get("kind", "shoal"))

        pid = str(seg["point_id"])
        ps = point_series_map.get(pid)
        ps_sig = point_sig_map.get(pid)
        if ps is None or ps_sig is None:
            continue
        raw_rating_entry = (bundle.get("ratings") or {}).get(seg_id)

        for target_dt, fact_cm in facts_up_to_t:
            for h in range(1, H_DAYS + 1):
                u_dt = target_dt - timedelta(days=h)
                if u_dt < season_start or u_dt >= as_of_dt:
                    continue
                u_iso = u_dt.isoformat()
                cache_key = (seg_id, u_iso, region_key)
                with _ML_CACHE_LOCK:
                    cached = _ONLINE_RAW_DEPTH_CACHE.get(cache_key)
                if cached is None:
                    try:
                        u_idx = ps.index_for(u_iso)
                    except ValueError:
                        continue
                    q_u = float(ps.q[u_idx])
                    if not np.isfinite(q_u) or q_u <= 0.0:
                        continue
                    phase_u = hydrograph_phase_at_index(ps, u_idx)
                    daily_q_u = _predict_point_cached(
                        pid, u_iso, ps_sig, bundle_sig, ps.river, ps.role
                    )
                    if raw_rating_entry is not None:
                        rt_u = rating_for_date(bundle, seg_id, u_iso)
                        prior_u = raw_rating_entry["prior"]
                        is_cal_u = rt_u is not prior_u and raw_rating_entry.get("available_from") is not None
                    else:
                        rt_u = {"b": RATING_B_PRIOR, "h_ref_cm": float(seg["normal_depth_cm"]), "q_ref_m3s": q_u}
                        prior_u = rt_u
                        is_cal_u = False
                    b_u = float(rt_u["b"])

                    bul_hit_u = _latest_bulletin_anchor(
                        bulletin,
                        b_river,
                        b_section,
                        u_dt,
                        max_age_days=max(max_bul_age, ANCHOR_CARRY_MAX_AGE_DAYS),
                    ) if has_bulletin else None
                    if bul_hit_u is not None and bul_hit_u[0].year != u_dt.year:
                        bul_hit_u = None
                    if bul_hit_u is not None:
                        anchor_u = float(bul_hit_u[1])
                        age_u = (u_dt - bul_hit_u[0]).days
                        anchor_kind_u = "fresh" if age_u <= max_bul_age else "carried"
                        if age_u > 0 and b_u > 1e-9:
                            try:
                                q_fact_u = float(ps.q[ps.index_for(bul_hit_u[0].isoformat())])
                            except ValueError:
                                q_fact_u = float("nan")
                            if np.isfinite(q_fact_u) and q_fact_u > 0.0:
                                anchor_u *= (q_u / q_fact_u) ** b_u
                    else:
                        anchor_kind_u = "synthetic"
                        if is_cal_u:
                            anchor_u = float(rt_u["h_ref_cm"]) * (
                                max(q_u, 1e-6) / max(float(rt_u["q_ref_m3s"]), 1e-6)
                            ) ** b_u
                        else:
                            if u_dt.year >= TEST_YEAR and raw_rating_entry is not None and prior_u.get("q_ref_window"):
                                q_ow_u = float(prior_u["q_ref_m3s"])
                            else:
                                q_ow_u = _open_water_q_median(pid, ps_sig, ps.river, ps.role, min(TEST_YEAR, u_dt.year))
                            sb_u = synth_bias_by_day.get(u_dt)
                            if sb_u is None:
                                sb_u, _ = _synthetic_bias_ratio(bundle, raw_nodes, bulletin, point_series_map, u_dt)
                                synth_bias_by_day[u_dt] = sb_u
                            anchor_u = float(prior_u["h_ref_cm"]) * (
                                (q_u / max(1e-6, q_ow_u)) ** RATING_B_PRIOR
                            ) * sb_u

                    lower_bound = _latest_censored_bound(
                        bulletin_censored, seg, u_dt, max_bul_age, bul_hit_u
                    ) if has_bulletin else None
                    if lower_bound is not None:
                        anchor_u = max(anchor_u, lower_bound[1])
                        anchor_kind_u = "fresh"

                    raw_mat = np.empty((H_DAYS, 5), dtype=float)
                    for hh_idx in range(H_DAYS):
                        hh = hh_idx + 1
                        lq_u = daily_q_u[hh_idx]
                        if b_u <= 1e-9:
                            band_u = apply_persistence_band(
                                bundle, seg_id, anchor_u, hh, u_iso, water_drop_cm=0.0
                            )
                            rd_u = band_u if band_u is not None else anchor_u * np.exp(b_u * lq_u)
                        else:
                            rd_u = anchor_u * np.exp(b_u * lq_u)
                        rd_u = np.maximum(0.0, np.maximum.accumulate(np.asarray(rd_u, dtype=float)))
                        raw_mat[hh_idx, 0] = rd_u[_IDX_P01]
                        raw_mat[hh_idx, 1] = rd_u[_IDX_P02]
                        raw_mat[hh_idx, 2] = rd_u[_IDX_P05]
                        raw_mat[hh_idx, 3] = rd_u[_IDX_P10]
                        raw_mat[hh_idx, 4] = rd_u[_IDX_P25]
                    with _ML_CACHE_LOCK:
                        if len(_ONLINE_RAW_DEPTH_CACHE) >= 8192:
                            _ONLINE_RAW_DEPTH_CACHE.clear()
                        _ONLINE_RAW_DEPTH_CACHE[cache_key] = (phase_u, anchor_kind_u, raw_mat)
                    cached = (phase_u, anchor_kind_u, raw_mat)

                phase_u, anchor_kind_u, raw_mat = cached
                row = raw_mat[h - 1]
                err = (
                    float(fact_cm - row[0]),
                    float(fact_cm - row[1]),
                    float(fact_cm - row[2]),
                    float(fact_cm - row[3]),
                    float(fact_cm - row[4]),
                )
                bkt = horizon_bucket_key(h)
                item = (target_dt, err)
                residuals[("seg", anchor_kind_u, seg_id, bkt)].append(item)
                residuals[("seg_phase", anchor_kind_u, seg_id, phase_u, bkt)].append(item)
                residuals[("kind", seg_kind, bkt)].append(item)
                residuals[("river", anchor_kind_u, ps.river, bkt)].append(item)
                residuals[("region", anchor_kind_u, region_id, bkt)].append(item)
                residuals[("region_all", region_id, bkt)].append(item)

    return residuals


def _risk_level(prob: float) -> str:
    if prob >= 0.75:
        return "CRITICAL"
    if prob >= ALERT_THRESHOLD:
        return "HIGH"
    if prob >= 0.25:
        return "MEDIUM"
    return "LOW"


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2.0) ** 2
    )
    return round(2.0 * r * math.asin(math.sqrt(min(1.0, a))), 1)


def _doy_to_iso(year: int, doy: float) -> str:
    day_num = max(1, min(365, int(round(doy))))
    return (date(year, 1, 1) + timedelta(days=day_num - 1)).isoformat()


def _default_as_of_date(region: dict[str, Any]) -> date:
    """Дата выпуска по умолчанию (§3): historical_2026.disruption_date − 14 сут."""
    hist = region.get("historical_2026") or {}
    disruption = hist.get("disruption_date")
    if disruption:
        return date.fromisoformat(str(disruption)) - timedelta(days=H_DAYS)
    freeze_str = hist.get("freeze_up_date")
    if freeze_str:
        return date.fromisoformat(str(freeze_str)) - timedelta(days=30)
    year = int(region.get("year", 2026))
    return date(year, 8, 15)


def _latest_bulletin_anchor(
    bulletin: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    river: str | None,
    section: str | None,
    as_of_dt: date,
    max_age_days: int = DEPTH_ANCHOR_MAX_AGE_DAYS,
) -> tuple[date, float] | None:
    """Последняя точная глубина бюллетеня строго в окне [as_of - max_age_days, as_of]."""
    if not river or not section:
        return None
    series = bulletin.get((river, section))
    if not series:
        return None
    earliest = as_of_dt - timedelta(days=max_age_days)
    best: tuple[date, float] | None = None
    for obs_d, depth in series:
        if obs_d > as_of_dt:
            break
        if obs_d >= earliest:
            best = (obs_d, depth)
    return best


def _latest_censored_bound(
    censored: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    segment: dict[str, Any],
    issue_date: date,
    max_bulletin_age_days: int,
    exact: tuple[date, float] | None,
) -> tuple[date, float] | None:
    bound = _latest_bulletin_anchor(
        censored, segment.get("bulletin_river"), segment.get("bulletin_section"), issue_date,
        max_age_days=max(max_bulletin_age_days, ANCHOR_CARRY_MAX_AGE_DAYS),
    )
    if bound is not None and bound[0].year == issue_date.year and (exact is None or bound[0] > exact[0]):
        return bound
    return None


def _synthetic_bias_ratio(
    bundle: dict[str, Any],
    raw_nodes: list[dict[str, Any]],
    bulletin: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    point_series_map: dict[str, PointSeries],
    as_of_dt: date,
) -> tuple[float, int]:
    """Причинная поправка смещения prior-синтетики по фактам бюллетеней региона за [t−30, t]."""
    specs: list[tuple[str, str | None, str | None, str, float, float]] = []
    ratings = bundle.get("ratings") or {}
    for node in raw_nodes:
        for seg in node.get("route", []):
            seg_id = str(seg["segment_id"])
            if seg_id not in ratings:
                continue
            prior = ratings[seg_id]["prior"]
            specs.append(
                (
                    seg_id,
                    seg.get("bulletin_river"),
                    seg.get("bulletin_section"),
                    str(seg["point_id"]),
                    float(prior["h_ref_cm"]),
                    float(prior["q_ref_m3s"]),
                )
            )

    def _q_at(point_id: str, obs_d: date) -> float | None:
        ps = point_series_map.get(point_id)
        if ps is None:
            return None
        try:
            return float(ps.q[ps.index_for(obs_d.isoformat())])
        except ValueError:
            return None

    return compute_synthetic_bias_ratio(specs, bulletin, _q_at, as_of_dt)


def _enforce_quantile_order(q_vals: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.maximum.accumulate(np.asarray(q_vals, dtype=float)))


def _freeze_up_by_river(
    bundle: dict[str, Any],
    rivers: list[str],
    as_of_str: str,
) -> dict[str, dict[str, Any]]:
    """Прогноз ледостава отдельно по каждой реке региона (ML #9)."""
    freeze_map = bundle.get("freeze") or {}
    out: dict[str, dict[str, Any]] = {}
    for river in dict.fromkeys(rivers):
        if river not in freeze_map:
            continue
        proxy_pid = str(freeze_map[river]["proxy_point_id"])
        ps = _get_point_series(proxy_pid)
        out[river] = predict_freeze_up_for_river(bundle, river, as_of_str, ps=ps)
    return out


def _aggregate_freeze_up(
    bundle: dict[str, Any],
    rivers: list[str],
    as_of_str: str,
    region_hist: dict[str, Any],
) -> dict[str, str]:
    freeze_map = bundle.get("freeze") or {}
    per_river: list[dict[str, str]] = []
    for river in dict.fromkeys(rivers):
        if river not in freeze_map:
            continue
        proxy_pid = str(freeze_map[river]["proxy_point_id"])
        ps = _get_point_series(proxy_pid)
        per_river.append(predict_freeze_up_for_river(bundle, river, as_of_str, ps=ps))
    if not per_river:
        fallback_dt = str(region_hist.get("freeze_up_date") or f"{as_of_str[:4]}-10-10")
        d0 = date.fromisoformat(fallback_dt)
        return {
            "p10": (d0 - timedelta(days=5)).isoformat(),
            "p50": d0.isoformat(),
            "p90": (d0 + timedelta(days=5)).isoformat(),
            "proxy": "CLIMATOLOGY_FALLBACK",
            "source": "ASSUMPTION",
            "provenance": "ASSUMPTION",
        }
    if len(per_river) == 1:
        return per_river[0]
    p10 = min(item["p10"] for item in per_river)
    p50_ords = sorted(date.fromisoformat(item["p50"]).toordinal() for item in per_river)
    p50 = date.fromordinal(p50_ords[len(p50_ords) // 2]).isoformat()
    p90 = max(item["p90"] for item in per_river)
    p50 = max(p10, min(p50, p90))
    sources = {item["source"] for item in per_river}
    if "FDD_OBSERVED" in sources and len(sources) == 1:
        src = "FDD_OBSERVED"
    elif "CLIMATOLOGY_CONDITIONAL" in sources or "FDD_OBSERVED" in sources:
        src = "CLIMATOLOGY_CONDITIONAL"
    else:
        src = "CLIMATOLOGY"
    return {
        "p10": p10,
        "p50": p50,
        "p90": p90,
        "proxy": per_river[0]["proxy"],
        "source": src,
        "provenance": "MODEL",
    }


def _build_sensor_health(
    node: dict[str, Any],
    ps: PointSeries | None,
    as_of_idx: int | None,
    has_bulletin_anchor: bool,
    sentinel_available: bool,
) -> dict[str, Any]:
    """Причинный статус наблюдений по узлу (только данные <= as_of_idx)."""
    raw_status = str(node.get("hydropost_status", "LIVE_HYDROPOST"))
    is_archived = "ARCHIVED" in raw_status.upper() or "SENTINEL" in raw_status.upper()
    flatline = False
    max_run = 0
    if ps is not None and as_of_idx is not None:
        start = max(0, as_of_idx - 20)
        window = ps.q[start : as_of_idx + 1]
        run = 1
        for i in range(1, len(window)):
            if np.isfinite(window[i]) and np.isfinite(window[i - 1]) and abs(window[i] - window[i - 1]) < 1e-6:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 1
        flatline = max_run >= 5

    if is_archived:
        status = "ARCHIVED_USE_SENTINEL_AND_OPENMETEO"
        chain = (
            ["Sentinel-2 L2A STAC", "SWOT Hydrocron", "Open-Meteo GloFAS v4", "ERA5"]
            if sentinel_available
            else ["SWOT Hydrocron", "Open-Meteo GloFAS v4", "ERA5"]
        )
        score = 78 if sentinel_available else 68
        summary = "Архивный гидропост: используется каскад ДЗЗ Sentinel-2 / SWOT + GloFAS v4 / ERA5."
    elif flatline:
        status = "DEGRADED_FLATLINE"
        chain = ["РЕЧ-22 север", "Open-Meteo GloFAS v4", "ERA5"] if has_bulletin_anchor else ["Open-Meteo GloFAS v4", "ERA5"]
        score = 62
        summary = f"Обнаружено плато ряда расхода ({max_run} сут подряд до даты выпуска)."
    else:
        status = "LIVE_HYDROPOST"
        chain = (
            ["РЕЧ-22 север (якорь FACT_2026)", "Open-Meteo GloFAS v4", "ERA5"]
            if has_bulletin_anchor
            else ["Open-Meteo GloFAS v4", "ERA5"]
        )
        score = 94 if has_bulletin_anchor else 82
        summary = (
            "Активный гидропост с причинным якорением к бюллетеню РЕЧ-22 (≤ 3 сут)."
            if has_bulletin_anchor
            else "Активный расчётный контур GloFAS v4 + ERA5 (синтетический якорь без свежего бюллетеня)."
        )

    return {
        "status": status,
        "data_health_score": score,
        "flatline_detected": flatline,
        "flatline_max_run_days": max_run,
        "active_source_chain": chain,
        "cusum_early_drop_signal": False,
        "cusum_trigger_date": None,
        "cusum_drop_stat": 0.0,
        "cusum_rise_stat": 0.0,
        "summary_ru": summary,
        "provenance": "MODEL",
    }


def _compute_navigable_window_days(node_days: list[dict[str, Any]], std_draft_cm: int) -> int:
    """Подряд дней от as_of, где depth_p05_cm >= std_draft, в пределах 14-суточного прогноза."""
    window = 0
    for row in node_days:
        if float(row["depth_p05_cm"]) < float(std_draft_cm):
            break
        window += 1
    return window


def _build_causal_timeline(
    as_of_dt: date,
    forecast_year: int,
    node_days: list[dict[str, Any]],
    segment_meta: list[tuple[dict[str, Any], PointSeries, float]],
    bulletin: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    eff_depth_cm: int,
    depth_p10_cm: int,
    depth_p05_cm: int,
    depth_p02_cm: int,
) -> list[dict[str, Any]]:
    """Периоды для UI-гидрографа: прошедшие (без данных > as_of_dt) и 14-суточный прогноз."""
    days_by_date = {row["date"]: float(row["depth_p50_cm"]) for row in node_days}
    def _causal_depth_on(day: date) -> float | None:
        iso = day.isoformat()
        if day > as_of_dt:
            return days_by_date.get(iso)
        seg_depths: list[float] = []
        for seg_cfg, ps, q_ow_ref in segment_meta:
            bul_hit = _latest_bulletin_anchor(
                bulletin, seg_cfg.get("bulletin_river"), seg_cfg.get("bulletin_section"), day, max_age_days=3
            )
            if bul_hit is not None:
                seg_depths.append(bul_hit[1])
                continue
            matches = np.flatnonzero(ps.dates == np.datetime64(iso))
            if len(matches) == 1:
                q_val = float(ps.q[int(matches[0])])
                if np.isfinite(q_val) and q_val > 0 and q_ow_ref > 0:
                    seg_depths.append(float(seg_cfg["normal_depth_cm"]) * (q_val / q_ow_ref) ** RATING_B_PRIOR)
        return min(seg_depths) if seg_depths else None

    period_specs = [
        ("Июн", date(forecast_year, 6, 1), date(forecast_year, 6, 30)),
        ("Июл", date(forecast_year, 7, 1), date(forecast_year, 7, 31)),
        ("Авг (1-15)", date(forecast_year, 8, 1), date(forecast_year, 8, 15)),
        ("Авг (16-31)", date(forecast_year, 8, 16), date(forecast_year, 8, 31)),
        ("Сен (1-15)", date(forecast_year, 9, 1), date(forecast_year, 9, 15)),
    ]

    timeline: list[dict[str, Any]] = []
    for label, p_start, p_end in period_specs:
        vals: list[float] = []
        cur = p_start
        while cur <= p_end:
            v = _causal_depth_on(cur)
            if v is not None:
                vals.append(v)
            cur += timedelta(days=3)
        if not vals:
            continue
        h_val = int(round(float(np.median(vals))))
        timeline.append({"period": label, "depth_cm": max(0, h_val)})

    timeline.append(
        {
            "period": "Прогноз (14 сут)",
            "depth_cm": int(eff_depth_cm),
            "depth_p02_cm": int(depth_p02_cm),
            "depth_p05_cm": int(depth_p05_cm),
            "depth_p10_cm": int(depth_p10_cm),
            "depth_p50_cm": int(eff_depth_cm),
            "depth_p90_cm": None,
        }
    )
    return timeline


def _select_v3_metrics(
    region: dict[str, Any],
    bundle: dict[str, Any],
    metrics_report: dict[str, Any],
) -> dict[str, Any]:
    """Формирует блок metrics из ml/artifacts/metrics_report.json v3 (главное — bulletin_2026 без калибровки)."""
    daily = metrics_report["layers"]["daily"]
    bulletin_2026 = daily["bulletin_2026"]
    holdout = bulletin_2026.get("holdout_august_september") or bulletin_2026
    prob = daily["probability"]
    cdf_m = prob["cdf_metrics_2024_2025"]

    region_rivers = [str(r) for r in region.get("rivers", []) if str(r) in daily.get("test_2026_by_river", {})]
    if region_rivers:
        river_tests = [daily["test_2026_by_river"][r] for r in region_rivers]
        river_cvs = [daily["cv_by_river"][r] for r in region_rivers if r in daily.get("cv_by_river", {})]
        total_n = sum(int(x["n"]) for x in river_tests)
        glofas_mae_log_q = (
            sum(float(x["mae_p50"]) * int(x["n"]) for x in river_tests) / max(1, total_n)
        )
        glofas_pinball = (
            sum(float(x["pinball_mean"]) * int(x["n"]) for x in river_tests) / max(1, total_n)
        )
        glofas_test_summary: dict[str, Any] = {
            "scope": "region_rivers",
            "rivers": region_rivers,
            "n": total_n,
            "pinball_mean": round(glofas_pinball, 4),
            "mae_p50_log_q": round(glofas_mae_log_q, 4),
            "by_river": {r: daily["test_2026_by_river"][r] for r in region_rivers},
            "overall": daily["test_2026_glofas"],
        }
        cv_summary: dict[str, Any] = {
            "scope": "region_rivers",
            "rivers": region_rivers,
            "by_river": {r: daily["cv_by_river"][r] for r in region_rivers if r in daily.get("cv_by_river", {})},
            "overall": daily["cv_2012_2025"],
        }
        _ = river_cvs
    else:
        glofas_mae_log_q = float(daily["test_2026_glofas"]["mae_p50"])
        glofas_test_summary = {"scope": "all_rivers", "overall": daily["test_2026_glofas"]}
        cv_summary = {"scope": "all_rivers", "overall": daily["cv_2012_2025"]}

    draft_290 = (holdout.get("drafts") or {}).get("290") or {}
    dangerous_miss = round(float(draft_290.get("dangerous_miss_rate", 0.0)), 4)
    false_alarm = round(float(draft_290.get("false_alarm_rate", 0.0)), 4)

    mae_depth = round(float(holdout["mae_p50_cm"]), 2)
    pers_mae = round(float(holdout["persistence_mae_cm"]), 2)
    pinball_cm = holdout.get("pinball") or {}
    bul_cov = holdout.get("coverage") or {}
    glofas_cov_26 = daily["test_2026_glofas"].get("coverage") or {}
    glofas_cov_cv = daily["cv_2012_2025"].get("coverage") or {}

    depth_cal_exp = metrics_report.get("depth_calibration_experiment") or {}
    cal_enabled = bool(bundle.get("depth_calibration_enabled", False))
    cal_status = str((bundle.get("metadata") or {}).get("depth_calibration", "disabled"))
    cal_exp_holdout = (
        daily.get("bulletin_2026_depth_calibration_experiment", {}).get("holdout_august_september") or {}
    )
    cal_note_ru = (
        "Второй этап калибровки глубины отключён (F28): на независимом тесте бюллетеней РЕЧ-22 "
        f"(август–сентябрь 2026, n={holdout.get('n', 0)}) поправка ухудшала покрытие p05 с "
        f"{float(bul_cov.get('0.05', 0.0)) * 100:.1f}% до "
        f"{float((cal_exp_holdout.get('coverage') or {}).get('0.05', 0.0)) * 100:.1f}% и MAE с "
        f"{mae_depth:.1f} до {float(cal_exp_holdout.get('mae_p50_cm', 0.0)):.1f} см. "
        "Квантиль p05 отражает конформный квантиль расхода GloFAS, а не калиброванную гарантию фарватера."
    )

    has_bulletin_river = any(
        bool(seg.get("bulletin_section"))
        for node in region.get("nodes", [])
        for seg in node.get("route", [])
    )
    target_note_ru = (
        "Независимая оценка глубин — по бюллетеням РЕЧ-22 север за август–сентябрь 2026 "
        f"(MAE {mae_depth:.2f} см против persistence {pers_mae:.2f} см, официальная декада "
        f"{float((bulletin_2026.get('official_decade') or {}).get('model_mae_cm', 0.0)):.2f} vs "
        f"{float((bulletin_2026.get('official_decade') or {}).get('official_mae_cm', 0.0)):.2f} см)."
        if has_bulletin_river
        else (
            "Независимые бюллетени глубин отсутствуют: глубина участка синтетическая по GloFAS v4 "
            "(ASSUMPTION); метрики MAE глубин приведены по независимому тесту РЕЧ-22 Якутии, "
            "а точность стока по реке региона — в test_2026_glofas."
        )
    )

    compat_test = {
        "mae_depth_cm": mae_depth,
        "mae_log_q": round(glofas_mae_log_q, 4),
        "pinball_p10": round(float(pinball_cm.get("0.1", 0.0)), 2),
        "pinball_p50": round(float(pinball_cm.get("0.5", 0.0)), 2),
        "pinball_p90": None,
        "roc_auc_disruption": round(float(cdf_m["roc_auc"]), 4),
        "pr_auc_disruption": round(float(cdf_m["pr_auc"]), 4),
        "brier_score": round(float(cdf_m["brier"]), 4),
        "coverage_p05_lower": round(float(bul_cov.get("0.05", 0.0)), 4),
        "coverage_p02_lower": round(float(bul_cov.get("0.02", 0.0)), 4),
        "naive_persistence_mae_depth_cm_overall": pers_mae,
    }

    return {
        "model_type": "ML v3 Quantile Ensemble (HistGBR / CatBoost / XGBoost + Conformal CQR)",
        "selected_models": metrics_report.get("selected"),
        "horizon_days": H_DAYS,
        "alert_threshold": ALERT_THRESHOLD,
        "mae_depth_cm": mae_depth,
        "rmse_depth_cm": None,
        "mae_log_q": round(glofas_mae_log_q, 4),
        "pinball_p10": round(float(pinball_cm.get("0.1", 0.0)), 2),
        "pinball_p50": round(float(pinball_cm.get("0.5", 0.0)), 2),
        "pinball_p90": None,
        "roc_auc_disruption": round(float(cdf_m["roc_auc"]), 4),
        "pr_auc_disruption": round(float(cdf_m["pr_auc"]), 4),
        "brier_score": round(float(cdf_m["brier"]), 4),
        "coverage_p10_p90": None,
        "coverage_p05_lower": round(float(bul_cov.get("0.05", 0.0)), 4),
        "coverage_p02_lower": round(float(bul_cov.get("0.02", 0.0)), 4),
        "dangerous_miss_rate": dangerous_miss,
        "false_alarm_rate": false_alarm,
        "depth_calibration_enabled": cal_enabled,
        "depth_calibration_status": cal_status,
        "depth_calibration_experiment": {
            "enabled_in_bundle": bool(depth_cal_exp.get("enabled_in_bundle", False)),
            "reason": depth_cal_exp.get("reason", cal_status),
            "holdout_aug_sep_after_mae_cm": cal_exp_holdout.get("mae_p50_cm"),
            "holdout_aug_sep_after_p05_coverage": (cal_exp_holdout.get("coverage") or {}).get("0.05"),
        },
        "depth_calibration_note_ru": cal_note_ru,
        "target_provenance_note_ru": target_note_ru,
        "test_2026_bulletin": bulletin_2026,
        "test_2026_glofas": glofas_test_summary,
        "cv_2012_2025": cv_summary,
        "skill_by_h": daily.get("skill_by_h", []),
        "coverage_by_quantile": {
            "glofas_cv_2012_2025": glofas_cov_cv,
            "glofas_test_2026": glofas_cov_26,
            "bulletin_holdout_aug_sep_2026": bul_cov,
        },
        "test_2026": compat_test,
        "overall_test_2026": compat_test,
        "data_sources": [
            "Open-Meteo Flood API (GloFAS v4, 1997–2026)",
            "Open-Meteo Archive API (ERA5, 1996–2026)",
            "Бюллетени РЕЧ-22 север (ФБУ «Администрация Ленского бассейна», 2026)",
            "SWOT Hydrocron (2023–2026)",
            "Sentinel-2 L2A STAC MNDWI (для архивных постов)",
        ],
        "planned_integrations": [
            "Оперативные уровни Росгидромета / AllRivers API",
            "Расширенная калибровка фарватера по нескольким навигациям",
        ],
        "provenance": "MODEL",
    }


def _fallback_seasonal_depth(normal_depth_cm: float, target: date) -> float:
    doy = target.timetuple().tm_yday
    if doy <= _FALLBACK_FLOOD_PEAK_DOY:
        mult = _FALLBACK_FLOOD_PEAK_MULT
    else:
        decay = min(1.0, (doy - _FALLBACK_FLOOD_PEAK_DOY) / float(_FALLBACK_FLOOD_RECESSION_DAYS))
        mult = _FALLBACK_FLOOD_PEAK_MULT - (_FALLBACK_FLOOD_PEAK_MULT - _FALLBACK_LOW_WATER_MULT) * decay
    return max(0.0, normal_depth_cm * mult)


def _build_unseen_region_forecast(
    region: dict[str, Any],
    wd: int,
    as_of_dt: date,
    std_draft: int,
    lgt_draft: int,
    model_version: str,
    bundle: dict[str, Any],
    metrics_report: dict[str, Any],
) -> dict[str, Any]:
    """Честный fallback (ASSUMPTION) для произвольных подключаемых регионов без локальных CSV точек."""
    hist = region.get("historical_2026") or {}
    forecast_year = int(region.get("year", as_of_dt.year))
    as_of_str = as_of_dt.isoformat()
    freeze_str = str(hist.get("freeze_up_date") or f"{forecast_year}-10-10")
    winter_str = str(hist.get("winter_road_open_date") or f"{forecast_year + 1}-01-10")
    freeze_dt = date.fromisoformat(freeze_str)
    dead_gap = int(hist.get("dead_gap_days") or max(1, (date.fromisoformat(winter_str) - freeze_dt).days))
    freeze_fc = {
        "p10": (freeze_dt - timedelta(days=4)).isoformat(),
        "p50": freeze_dt.isoformat(),
        "p90": (freeze_dt + timedelta(days=4)).isoformat(),
        "proxy": "CLIMATOLOGY_FALLBACK",
        "source": "ASSUMPTION",
        "provenance": "ASSUMPTION",
    }

    raw_nodes = region.get("nodes", [])
    sentinel_available = (
        bool(region["sentinel_available"])
        if "sentinel_available" in region
        else any("SENTINEL" in str(n.get("hydropost_status", "")).upper() for n in raw_nodes)
    )

    nodes_out: list[dict[str, Any]] = []
    w_num = 0.0
    w_den = 0.0
    unweighted: list[float] = []

    for node in raw_nodes:
        nrm = int(node["normal_depth_cm"])
        raw_route = node.get("route") or [
            {
                "segment_id": f"{node['id']}_main",
                "name_ru": str(node.get("limiting_shoal") or node["name"]),
                "point_id": str(node["id"]),
                "bulletin_river": node.get("river"),
                "bulletin_section": None,
                "kind": "shoal",
                "transit_offset_days": max(1, int(node.get("river_transit_days", 8)) // 2),
                "normal_depth_cm": nrm,
            }
        ]

        route_out: list[dict[str, Any]] = []
        for seg in raw_route:
            seg_norm = float(seg.get("normal_depth_cm", nrm))
            anchor_depth = _fallback_seasonal_depth(seg_norm, as_of_dt)
            seg_days: list[dict[str, Any]] = []
            for h in range(1, H_DAYS + 1):
                d = as_of_dt + timedelta(days=h)
                p50 = max(0.0, _fallback_seasonal_depth(seg_norm, d) - wd)
                p10 = max(0.0, p50 - _FALLBACK_SPREAD_P10)
                p05 = max(0.0, p50 - _FALLBACK_SPREAD_P05)
                p02 = max(0.0, p50 - _FALLBACK_SPREAD_P02)
                p01 = max(0.0, p50 - _FALLBACK_SPREAD_P01)
                sigma = max(10.0, _FALLBACK_SPREAD_P10 / 1.2816)
                p_std = round(max(0.001, min(0.999, _normal_cdf((std_draft - p50) / sigma))), 4)
                p_lgt = round(max(0.001, min(p_std, _normal_cdf((lgt_draft - p50) / sigma))), 4)
                seg_days.append(
                    {
                        "date": d.isoformat(),
                        "h": h,
                        "discharge_p50_m3s": None,
                        "depth_p50_cm": round(p50, 1),
                        "depth_p10_cm": round(p10, 1),
                        "depth_p05_cm": round(p05, 1),
                        "depth_p02_cm": round(p02, 1),
                        "depth_p01_cm": round(p01, 1),
                        "p_below_std_draft": p_std,
                        "p_below_lgt_draft": p_lgt,
                    }
                )
            route_out.append(
                {
                    "segment_id": str(seg["segment_id"]),
                    "name_ru": str(seg.get("name_ru") or seg["segment_id"]),
                    "kind": str(seg.get("kind", "shoal")),
                    "transit_offset_days": int(seg.get("transit_offset_days", 1)),
                    "bulletin_section": seg.get("bulletin_section"),
                    "anchor": {
                        "date": as_of_str,
                        "depth_cm": round(anchor_depth, 1),
                        "source": "ASSUMPTION",
                    },
                    "rating": {
                        "b": RATING_B_PRIOR,
                        "h_ref_cm": round(seg_norm, 2),
                        "q_ref_m3s": None,
                        "provenance": "ASSUMPTION",
                    },
                    "days": seg_days,
                }
            )

        node_days: list[dict[str, Any]] = []
        for idx_d in range(H_DAYS):
            p50 = min(s["days"][idx_d]["depth_p50_cm"] for s in route_out)
            p10 = min(p50, min(s["days"][idx_d]["depth_p10_cm"] for s in route_out))
            p05 = min(p10, min(s["days"][idx_d]["depth_p05_cm"] for s in route_out))
            p02 = min(p05, min(s["days"][idx_d]["depth_p02_cm"] for s in route_out))
            p01 = min(p02, min(s["days"][idx_d]["depth_p01_cm"] for s in route_out))
            p_std = max(s["days"][idx_d]["p_below_std_draft"] for s in route_out)
            p_lgt = min(p_std, max(s["days"][idx_d]["p_below_lgt_draft"] for s in route_out))
            node_days.append(
                {
                    "date": route_out[0]["days"][idx_d]["date"],
                    "h": idx_d + 1,
                    "depth_p50_cm": round(p50, 1),
                    "depth_p10_cm": round(p10, 1),
                    "depth_p05_cm": round(p05, 1),
                    "depth_p02_cm": round(p02, 1),
                    "depth_p01_cm": round(p01, 1),
                    "p_below_std_draft": p_std,
                    "p_below_lgt_draft": p_lgt,
                    "passable_std_at_p05": bool(p05 >= std_draft),
                    "passable_lgt_at_p05": bool(p05 >= lgt_draft),
                }
            )
        eff_depth = int(round(min(d["depth_p50_cm"] for d in node_days)))
        eff_p10 = min(eff_depth, int(round(min(d["depth_p10_cm"] for d in node_days))))
        eff_p05 = min(eff_p10, int(round(min(d["depth_p05_cm"] for d in node_days))))
        eff_p02 = min(eff_p05, int(round(min(d["depth_p02_cm"] for d in node_days))))
        risk = round(max(d["p_below_std_draft"] for d in node_days), 4)
        nav_win = _compute_navigable_window_days(node_days, std_draft)
        timeline = [
            {"period": label, "depth_cm": int(round(_fallback_seasonal_depth(float(nrm), target)))}
            for label, target in (
                ("Июн", date(forecast_year, 6, 15)),
                ("Июл", date(forecast_year, 7, 15)),
                ("Авг (1-15)", date(forecast_year, 8, 8)),
                ("Авг (16-31)", date(forecast_year, 8, 24)),
                ("Сен (1-15)", date(forecast_year, 9, 8)),
            )
            if target <= as_of_dt
        ] + [
            {
                "period": "Прогноз (14 сут)",
                "depth_cm": eff_depth,
                "depth_p02_cm": eff_p02,
                "depth_p05_cm": eff_p05,
                "depth_p10_cm": eff_p10,
                "depth_p50_cm": eff_depth,
                "depth_p90_cm": None,
            },
        ]

        demand = float(node.get("demand_cat1_tons", 0.0)) + float(node.get("demand_cat2_tons", 0.0))
        if demand > 0.0:
            w_num += risk * demand
            w_den += demand
        unweighted.append(risk)

        nodes_out.append(
            {
                "node_id": node["id"],
                "node_name": node["name"],
                "river": node["river"],
                "lat": node["lat"],
                "lon": node["lon"],
                "limiting_shoal": node.get("limiting_shoal", node["name"]),
                "hydropost_status": node.get("hydropost_status", "LIVE_ALLRIVERS"),
                "normal_depth_cm": nrm,
                "forecast_min_depth_cm": eff_depth,
                "forecast_depth_p10_cm": eff_p10,
                "forecast_depth_p90_cm": None,
                "forecast_depth_p05_cm": eff_p05,
                "forecast_depth_p02_cm": eff_p02,
                "depth_p05_cm": eff_p05,
                "depth_p02_cm": eff_p02,
                "forecast_min_discharge_m3s": None,
                "forecast_discharge_p10_m3s": None,
                "forecast_discharge_p90_m3s": None,
                "station_id": None,
                "station_match_method": "synthetic_fallback",
                "station_distance_km": None,
                "required_loaded_draft_cm": std_draft,
                "lighterage_draft_cm": lgt_draft,
                "depth_deficit_cm": max(0, std_draft - eff_depth),
                "navigable_window_days": nav_win,
                "disruption_probability": risk,
                "risk_level": _risk_level(risk),
                "timeline": timeline,
                "sensor_health": _build_sensor_health(node, None, None, False, sentinel_available),
                "depth_provenance": "ASSUMPTION",
                "provenance": "ASSUMPTION",
                "days": node_days,
                "route": route_out,
            }
        )

    overall_prob = round(w_num / w_den, 4) if w_den > 0 else (round(sum(unweighted) / len(unweighted), 4) if unweighted else 0.0)
    prob_ice_fallback = _fallback_probabilistic_ice_block(as_of_dt, freeze_str, freeze_fc["p50"])
    return {
        "region_id": region["region_id"],
        "region_name": region["name"],
        "as_of_date": as_of_str,
        "issued_at": as_of_str,
        "model_version": model_version,
        "horizon_days": H_DAYS,
        "freeze_up_date": freeze_str,
        "freeze_up_forecast": freeze_fc,
        "winter_road_open_date": winter_str,
        "dead_gap_days": dead_gap,
        "predicted_breakup_date": None,
        "predicted_freeze_up_date": freeze_fc["p50"],
        "predicted_winter_road_open_date": None,
        "predicted_dead_gap_days": None,
        "probabilistic_freeze_up_date": prob_ice_fallback["probabilistic_freeze_up_date"],
        "ice_closure_prob": prob_ice_fallback["ice_closure_prob"],
        "ice_closure_curve": prob_ice_fallback["ice_closure_curve"],
        "ice_closure_thermal_drivers": prob_ice_fallback["ice_closure_thermal_drivers"],
        "ice_closure_calibration": prob_ice_fallback["ice_closure_calibration"],
        "ice_calendar_method": freeze_fc["proxy"],
        "ice_forecast_provenance": "ASSUMPTION",
        "fact_freeze_up_date": hist.get("freeze_up_date"),
        "fact_winter_road_open_date": hist.get("winter_road_open_date"),
        "fact_dates_provenance": "FACT_2026" if hist.get("freeze_up_date") else None,
        "storm_date": hist.get("storm_date"),
        "disruption_type": hist.get("disruption_type"),
        "disruption_date": hist.get("disruption_date"),
        "disruption_label_ru": hist.get("disruption_label_ru"),
        "sentinel_available": sentinel_available,
        "alert_threshold": ALERT_THRESHOLD,
        "overall_disruption_probability": overall_prob,
        "overall_risk_level": _risk_level(overall_prob),
        "scenario": {"water_drop_cm": wd, "provenance": "ASSUMPTION"},
        "nodes": nodes_out,
        "metrics": _select_v3_metrics(region, bundle, metrics_report),
        "provenance": "ASSUMPTION",
    }


def _region_uses_v3_points(region: dict[str, Any], bundle: dict[str, Any]) -> bool:
    contexts = bundle.get("contexts") or {}
    nodes = region.get("nodes") or []
    if not nodes:
        return False
    for node in nodes:
        route = node.get("route") or []
        if not route:
            return False
        for seg in route:
            pid = str(seg.get("point_id", ""))
            if pid not in contexts:
                return False
            if _get_point_series(pid) is None:
                return False
    return True


def build_region_forecast(
    region: dict[str, Any],
    water_drop_cm: int = 0,
    as_of_date: str | None = None,
    *,
    apply_online_calibration: bool = True,
    apply_dzz_assimilation: bool = False,
) -> dict[str, Any]:
    """Строит причинный гидрологический прогноз ML v3 по контракту §3."""
    if not isinstance(water_drop_cm, (int, float)) or isinstance(water_drop_cm, bool):
        raise ValueError("water_drop_cm must be a finite non-negative integer")
    if not math.isfinite(float(water_drop_cm)) or int(water_drop_cm) < 0:
        raise ValueError("water_drop_cm must be >= 0")
    wd = int(water_drop_cm)

    fleet = region.get("fleet") or []
    if not fleet:
        raise ValueError(f"Region '{region.get('region_id')}' has empty fleet list")
    std = next((f for f in fleet if f["type"] == "RIVER_STANDARD"), None)
    if std is None:
        raise ValueError(f"Region '{region.get('region_id')}' is missing RIVER_STANDARD fleet definition")
    lgt = next((f for f in fleet if f["type"] == "LIGHTERAGE_BARGE"), std)
    std_draft = int(std["draft_loaded_cm"])
    lgt_draft = int(lgt["draft_loaded_cm"])

    if as_of_date is not None:
        try:
            as_of_dt = date.fromisoformat(str(as_of_date).strip())
        except ValueError as exc:
            raise ValueError(f"Некорректная дата as_of_date '{as_of_date}' (ожидается YYYY-MM-DD)") from exc
    else:
        as_of_dt = _default_as_of_date(region)

    bundle_sig = _file_sig(BUNDLE_PATH)
    if bundle_sig is None:
        raise FileNotFoundError(f"Нет бандла прогноза v3: {BUNDLE_PATH}")
    bundle, model_version = _load_bundle_cached(bundle_sig)
    metrics_report = load_v3_metrics_report()

    if not _region_uses_v3_points(region, bundle):
        unseen_res = _build_unseen_region_forecast(
            region=region,
            wd=wd,
            as_of_dt=as_of_dt,
            std_draft=std_draft,
            lgt_draft=lgt_draft,
            model_version=model_version,
            bundle=bundle,
            metrics_report=metrics_report,
        )
        if apply_dzz_assimilation:
            from ml.dzz_assimilation import assimilate_dzz_observations

            return assimilate_dzz_observations(
                unseen_res,
                region_id=str(region["region_id"]),
                horizon_days=H_DAYS,
                as_of_date=unseen_res.get("as_of_date") or as_of_dt.isoformat(),
            )
        return unseen_res

    as_of_str = as_of_dt.isoformat()
    forecast_year = as_of_dt.year
    # ML #11: проверка навигационного домена (обучение < TEST_YEAR; модель калибрована на открытую воду май–октябрь).
    if forecast_year < TEST_YEAR or (as_of_dt.month, as_of_dt.day) < (5, 1) or (as_of_dt.month, as_of_dt.day) > (10, 31):
        raise ValueError(
            f"Дата as_of_date={as_of_str} вне навигационного домена модели "
            f"({TEST_YEAR}-05-01..{TEST_YEAR}-10-31; годы < {TEST_YEAR} входят в обучающую выборку)"
        )
    bulletin = _get_bulletin_depths()
    bulletin_censored = _get_bulletin_censored()
    official_decade_map = _get_official_decade_forecasts()
    hydro_registry = _load_hydro_points_registry()
    hist = region.get("historical_2026") or {}
    constraints = region.get("navigation_constraints") or {}
    max_bul_age = int(constraints.get("max_bulletin_age_days", DEPTH_ANCHOR_MAX_AGE_DAYS))
    raw_nodes = region.get("nodes", [])
    sentinel_available = (
        bool(region["sentinel_available"])
        if "sentinel_available" in region
        else any("SENTINEL" in str(n.get("hydropost_status", "")).upper() for n in raw_nodes)
    )

    # Проверка попадания as_of_date в доступный диапазон рядов всех маршрутных точек (валидация для HTTP 422).
    unique_pids = {
        str(seg["point_id"]) for node in raw_nodes for seg in node.get("route", [])
    }
    point_series_map: dict[str, PointSeries] = {}
    point_sig_map: dict[str, tuple[str, int, int]] = {}
    for pid in sorted(unique_pids):
        path = POINTS_DIR / f"{pid}.csv"
        sig = _file_sig(path)
        if sig is None:
            raise FileNotFoundError(f"Нет ряда точки {pid}: {path}")
        meta = hydro_registry[pid]
        ps = _load_point_series_cached(pid, sig, str(meta["river"]), str(meta["role"]))
        try:
            idx = ps.index_for(as_of_str)
        except ValueError as exc:
            first_q_indices = np.flatnonzero(np.isfinite(ps.q) & (ps.q > 0))
            min_d = str(ps.dates[int(first_q_indices[0])]) if len(first_q_indices) else str(ps.dates[0])
            max_d = str(ps.dates[-1])
            raise ValueError(
                f"Дата as_of_date={as_of_str} вне диапазона рядов ({min_d}..{max_d})"
            ) from exc
        q_val = float(ps.q[idx])
        if not np.isfinite(q_val) or q_val <= 0.0:
            first_q_indices = np.flatnonzero(np.isfinite(ps.q) & (ps.q > 0))
            min_d = str(ps.dates[int(first_q_indices[0])]) if len(first_q_indices) else str(ps.dates[0])
            max_d = str(ps.dates[-1])
            raise ValueError(
                f"Для даты as_of_date={as_of_str} отсутствует положительный расход GloFAS "
                f"(доступно {min_d}..{max_d})"
            )
        point_series_map[pid] = ps
        point_sig_map[pid] = sig

    region_rivers = [str(n["river"]) for n in raw_nodes]
    freeze_by_river = _freeze_up_by_river(bundle, region_rivers, as_of_str)
    freeze_fc = _aggregate_freeze_up(bundle, region_rivers, as_of_str, hist)
    fact_freeze = hist.get("freeze_up_date")
    fact_winter = hist.get("winter_road_open_date")
    effective_freeze = str(fact_freeze or freeze_fc["p50"])
    effective_winter = str(fact_winter or f"{forecast_year + 1}-01-15")
    effective_gap = (
        int(hist["dead_gap_days"])
        if hist.get("dead_gap_days") is not None
        else max(1, (date.fromisoformat(effective_winter) - date.fromisoformat(effective_freeze)).days)
    )

    synth_bias, synth_bias_pairs = _synthetic_bias_ratio(bundle, raw_nodes, bulletin, point_series_map, as_of_dt)
    online_residuals = (
        _online_calibration_residuals(
            raw_nodes, as_of_dt, bundle, bundle_sig, bulletin, bulletin_censored,
            point_series_map, point_sig_map, max_bul_age, region=region,
        )
        if apply_online_calibration else {}
    )
    if not apply_online_calibration:
        _prefetch_multi_point_predictions(
            {pid: [as_of_str] for pid in point_series_map},
            point_series_map,
            point_sig_map,
            bundle,
            bundle_sig,
        )

    nodes_out: list[dict[str, Any]] = []
    online_shifts_cache: dict[tuple[str, str, str, str, str, str], tuple[Any, str]] = {}
    w_risk_num = 0.0
    w_risk_den = 0.0
    unweighted_risks: list[float] = []

    for node in raw_nodes:
        nrm = int(node["normal_depth_cm"])
        route_cfgs = list(node.get("route", []))
        route_out: list[dict[str, Any]] = []
        segment_meta_for_timeline: list[tuple[dict[str, Any], PointSeries, float]] = []
        seg_q_p50_mins: list[float] = []
        seg_q_p10_mins: list[float] = []

        for seg in route_cfgs:
            seg_id = str(seg["segment_id"])
            pid = str(seg["point_id"])
            ps = point_series_map[pid]
            ps_sig = point_sig_map[pid]
            idx = ps.index_for(as_of_str)
            q_today = float(ps.q[idx])
            region_kind = "evenkia" if ps.river == "Нижняя Тунгуска" else "yakutia"

            daily_q = _predict_point_cached(
                pid, as_of_str, ps_sig, bundle_sig, ps.river, ps.role
            )

            # Кривая по дате (prior до 01.08.2026, выбранный b с 01.08.2026 — F26/T05b).
            raw_rating_entry = bundle["ratings"].get(seg_id)
            if raw_rating_entry is not None:
                rt = rating_for_date(bundle, seg_id, as_of_str)
                prior_bundle = raw_rating_entry["prior"]
                is_calibrated_curve = rt is not prior_bundle and raw_rating_entry.get("available_from") is not None
            else:
                rt = {"b": RATING_B_PRIOR, "h_ref_cm": float(seg["normal_depth_cm"]), "q_ref_m3s": q_today, "provenance": "ASSUMPTION"}
                prior_bundle = rt
                is_calibrated_curve = False

            b_val = float(rt["b"])
            # F34: prior.q_ref_m3s в бандле уже рассчитан по открытой воде (< TEST_YEAR) через open_water_q_reference;
            # для исторических выпусков (< TEST_YEAR) пересчитываем причинно строго по годам < forecast_year.
            if forecast_year >= TEST_YEAR and raw_rating_entry is not None and prior_bundle.get("q_ref_window"):
                q_ow_ref = float(prior_bundle["q_ref_m3s"])
            else:
                q_ow_ref = _open_water_q_median(pid, ps_sig, ps.river, ps.role, min(TEST_YEAR, forecast_year))
            segment_meta_for_timeline.append((seg, ps, q_ow_ref))

            # Якорь (R2 #1): последний факт бюллетеня того же года (до ANCHOR_CARRY_MAX_AGE_DAYS) переносится на дату
            # выпуска с поправкой на изменение расхода по кривой участка; синтетика — только без факта.
            bul_hit = _latest_bulletin_anchor(
                bulletin,
                seg.get("bulletin_river"),
                seg.get("bulletin_section"),
                as_of_dt,
                max_age_days=max(max_bul_age, ANCHOR_CARRY_MAX_AGE_DAYS),
            )
            if bul_hit is not None and bul_hit[0].year != as_of_dt.year:
                bul_hit = None
            anchor_age_days: int | None = None
            if bul_hit is not None:
                anchor_date_iso = bul_hit[0].isoformat()
                anchor_age_days = (as_of_dt - bul_hit[0]).days
                anchor_depth = float(bul_hit[1])
                anchor_method = "bulletin" if anchor_age_days <= max_bul_age else "bulletin_carried"
                # R2 #6: изменение расхода Q(t)/Q(t−k), уже известное на дату t, учитывается при любой давности
                # (на бюллетенях 2026: MAE 28,4→24,6 см при k=3, 43,6→34,2 при k=7, 81,3→58,9 при k=30).
                if anchor_age_days > 0:
                    try:
                        q_fact = float(ps.q[ps.index_for(anchor_date_iso)])
                    except ValueError:
                        q_fact = float("nan")
                    if np.isfinite(q_fact) and q_fact > 0.0 and b_val > 1e-9:
                        anchor_depth *= (q_today / q_fact) ** b_val
                anchor_source = "FACT_2026"
            else:
                # Синтетика по кривой участка (R2 #1b, #2): откалиброванная с даты доступности, иначе prior
                # с опорной глубиной участка из бандла (одна на участок, а не на узел).
                anchor_date_iso = as_of_str
                anchor_method = "synthetic_rating"
                if is_calibrated_curve:
                    anchor_depth = float(rt["h_ref_cm"]) * (
                        max(q_today, 1e-6) / max(float(rt["q_ref_m3s"]), 1e-6)
                    ) ** b_val
                else:
                    anchor_depth = float(prior_bundle["h_ref_cm"]) * (
                        (q_today / max(1e-6, q_ow_ref)) ** RATING_B_PRIOR
                    ) * synth_bias
                    if synth_bias < 1.0:
                        anchor_method = "synthetic_rating_bias_corrected"
                anchor_source = "ASSUMPTION"

            # ML #7: если последнее наблюдение по секции — цензурированное '>N' (свежее точного или точного нет),
            # используем нижнюю границу max(anchor_depth, N) с anchor.method = "bulletin_censored".
            cen_hit = _latest_censored_bound(bulletin_censored, seg, as_of_dt, max_bul_age, bul_hit)
            if cen_hit is not None:
                anchor_depth = max(anchor_depth, cen_hit[1])
                anchor_date_iso = cen_hit[0].isoformat()
                anchor_age_days = (as_of_dt - cen_hit[0]).days
                anchor_method = "bulletin_censored"
                anchor_source = "FACT_2026"

            # ML #10: rating_out отражает параметры реально использованной кривой (prior vs fitted).
            used_fitted = is_calibrated_curve and str(rt.get("method", "")) != "prior" and str(rt.get("provenance", "")) != "ASSUMPTION"
            rating_out = {
                "b": round(b_val, 4),
                "h_ref_cm": round(float(rt["h_ref_cm"]) if used_fitted else float(prior_bundle["h_ref_cm"]), 2),
                "q_ref_m3s": round(float(rt["q_ref_m3s"]) if used_fitted else q_ow_ref, 2),
                "provenance": str(rt.get("provenance", "ASSUMPTION")) if used_fitted else "ASSUMPTION",
            }

            anchor_kind_today = anchor_kind_for_method(anchor_method)
            phase_today = hydrograph_phase_at_index(ps, idx)
            bar_causal_mean_cm: float | None = None
            if str(seg.get("kind", "")) == "bar":
                bar_obs = bulletin.get((seg.get("bulletin_river") or "", seg.get("bulletin_section") or ""), ())
                past_bar_vals = [v for dt_obs, v in bar_obs if dt_obs <= as_of_dt and dt_obs.year == as_of_dt.year]
                if len(past_bar_vals) >= BAR_MEAN_REVERSION_MIN_OBS:
                    bar_causal_mean_cm = float(np.mean(past_bar_vals[-BAR_MEAN_REVERSION_WINDOW_OBS:]))
            seg_days: list[dict[str, Any]] = []
            for h_idx in range(H_DAYS):
                h = h_idx + 1
                d_day = as_of_dt + timedelta(days=h)
                d_iso = d_day.isoformat()
                lq = daily_q[h_idx]
                q_p50 = float(q_today * np.exp(float(lq[_IDX_P50])))
                q_p10 = float(q_today * np.exp(float(lq[_IDX_P10])))
                seg_q_p50_mins.append(q_p50)
                seg_q_p10_mins.append(q_p10)

                if b_val <= 1e-9:
                    band_d = apply_persistence_band(
                        bundle, seg_id, anchor_depth, h, as_of_str, water_drop_cm=0.0
                    )
                    raw_d = band_d if band_d is not None else anchor_depth * np.exp(b_val * lq)
                else:
                    raw_d = anchor_depth * np.exp(b_val * lq)
                bkt = horizon_bucket_key(h)
                seg_kind_str = str(seg.get("kind", "shoal"))
                shift_key = (seg_id, seg_kind_str, ps.river, bkt, anchor_kind_today, phase_today)
                cached_shift = online_shifts_cache.get(shift_key)
                if cached_shift is None:
                    online_shifts, calibration_level, _ = compute_online_depth_shifts(
                        online_residuals, seg_id, seg_kind_str, ps.river, str(region["region_id"]),
                        bkt, anchor_kind_today, as_of_dt, phase=phase_today,
                    )
                    online_shifts_cache[shift_key] = (online_shifts, calibration_level)
                else:
                    online_shifts, calibration_level = cached_shift
                cal_d = apply_depth_calibration(
                    bundle, raw_d, h, as_of_str, region_kind, water_drop_cm=0.0
                )
                cal_d = apply_online_depth_calibration(cal_d, online_shifts, water_drop_cm=float(wd))
                official_cm = _latest_official_decade_depth(
                    official_decade_map, seg.get("bulletin_river"), seg.get("bulletin_section"), as_of_dt, d_day
                )
                if official_cm is not None:
                    delta_off = OFFICIAL_DECADE_BLEND_WEIGHT * ((official_cm - float(wd)) - float(cal_d[_IDX_P50]))
                    cal_d[_IDX_P25:] = np.maximum(0.0, cal_d[_IDX_P25:] + delta_off)
                if bar_causal_mean_cm is not None:
                    w_bar = BAR_MEAN_REVERSION_ALPHA ** h
                    bar_eq_cm = bar_causal_mean_cm - float(wd)
                    delta_bar = (w_bar * float(cal_d[_IDX_P50]) + (1.0 - w_bar) * bar_eq_cm) - float(cal_d[_IDX_P50])
                    cal_d[_IDX_P25:] = np.maximum(0.0, cal_d[_IDX_P25:] + delta_bar)
                cal_d = apply_depth_measurement_floor(cal_d, h)
                cal_d = _enforce_quantile_order(cal_d)

                p_std = cdf_below_depth_quantiles(cal_d, float(std_draft))
                p_lgt = cdf_below_depth_quantiles(cal_d, float(lgt_draft))
                if std_draft >= lgt_draft:
                    p_lgt = min(p_lgt, p_std)

                seg_days.append(
                    {
                        "date": d_iso,
                        "h": h,
                        "discharge_p50_m3s": round(q_p50, 1),
                        "depth_p75_cm": round(float(cal_d[_IDX_P75]), 1),
                        "depth_p50_cm": round(float(cal_d[_IDX_P50]), 1),
                        "depth_p25_cm": round(float(cal_d[_IDX_P25]), 1),
                        "depth_p10_cm": round(float(cal_d[_IDX_P10]), 1),
                        "depth_p05_cm": round(float(cal_d[_IDX_P05]), 1),
                        "depth_p02_cm": round(float(cal_d[_IDX_P02]), 1),
                        "depth_p01_cm": round(float(cal_d[_IDX_P01]), 1),
                        "p_below_std_draft": round(float(p_std), 4),
                        "p_below_lgt_draft": round(float(p_lgt), 4),
                        # segment — своя история участка; cold_start_pool — похожие участки; none — без калибровки.
                        "quantile_calibration": calibration_level if apply_online_calibration else "none",
                    }
                )

            route_out.append(
                {
                    "segment_id": seg_id,
                    "name_ru": str(seg.get("name_ru") or seg_id),
                    "kind": str(seg.get("kind", "shoal")),
                    "transit_offset_days": int(seg.get("transit_offset_days", 1)),
                    "bulletin_section": seg.get("bulletin_section"),
                    "anchor": {
                        "date": anchor_date_iso,
                        "depth_cm": round(anchor_depth, 1),
                        "source": anchor_source,
                        "method": anchor_method,
                        "age_days": anchor_age_days,
                    },
                    "rating": rating_out,
                    "days": seg_days,
                }
            )

        # Агрегация по узлу: min глубин и max вероятностей по участкам маршрута на ту же дату (§3).
        node_days: list[dict[str, Any]] = []
        for h_idx in range(H_DAYS):
            p50 = min(s["days"][h_idx]["depth_p50_cm"] for s in route_out)
            p10 = min(p50, min(s["days"][h_idx]["depth_p10_cm"] for s in route_out))
            p05 = min(p10, min(s["days"][h_idx]["depth_p05_cm"] for s in route_out))
            p02 = min(p05, min(s["days"][h_idx]["depth_p02_cm"] for s in route_out))
            p01 = min(p02, min(s["days"][h_idx]["depth_p01_cm"] for s in route_out))
            p_std = max(s["days"][h_idx]["p_below_std_draft"] for s in route_out)
            p_lgt = min(p_std, max(s["days"][h_idx]["p_below_lgt_draft"] for s in route_out))
            node_days.append(
                {
                    "date": route_out[0]["days"][h_idx]["date"],
                    "h": h_idx + 1,
                    "depth_p50_cm": round(p50, 1),
                    "depth_p10_cm": round(p10, 1),
                    "depth_p05_cm": round(p05, 1),
                    "depth_p02_cm": round(p02, 1),
                    "depth_p01_cm": round(p01, 1),
                    "p_below_std_draft": round(p_std, 4),
                    "p_below_lgt_draft": round(p_lgt, 4),
                    "passable_std_at_p05": bool(p05 >= std_draft),
                    "passable_lgt_at_p05": bool(p05 >= lgt_draft),
                }
            )

        eff_depth = int(round(min(d["depth_p50_cm"] for d in node_days)))
        eff_p10 = min(eff_depth, int(round(min(d["depth_p10_cm"] for d in node_days))))
        eff_p05 = min(eff_p10, int(round(min(d["depth_p05_cm"] for d in node_days))))
        eff_p02 = min(eff_p05, int(round(min(d["depth_p02_cm"] for d in node_days))))
        risk = round(max(d["p_below_std_draft"] for d in node_days), 4)
        nav_window = _compute_navigable_window_days(node_days, std_draft)

        # Лимитирующий участок по минимальному depth_p05_cm (для provenance якоря и station_id).
        limiting_idx = min(
            range(len(route_out)),
            key=lambda i: min(row["depth_p05_cm"] for row in route_out[i]["days"]),
        )
        lim_seg_cfg = route_cfgs[limiting_idx]
        lim_seg_out = route_out[limiting_idx]
        lim_pid = str(lim_seg_cfg["point_id"])
        lim_meta = hydro_registry.get(lim_pid) or {}
        dist_km = (
            _haversine_km(
                float(node["lat"]),
                float(node["lon"]),
                float(lim_meta["lat"]),
                float(lim_meta["lon"]),
            )
            if "lat" in lim_meta and "lon" in lim_meta
            else None
        )
        has_bul = any(s["anchor"]["source"] == "FACT_2026" for s in route_out)
        depth_prov = str(lim_seg_out["anchor"]["source"])

        timeline = _build_causal_timeline(
            as_of_dt=as_of_dt,
            forecast_year=forecast_year,
            node_days=node_days,
            segment_meta=segment_meta_for_timeline,
            bulletin=bulletin,
            eff_depth_cm=eff_depth,
            depth_p10_cm=eff_p10,
            depth_p05_cm=eff_p05,
            depth_p02_cm=eff_p02,
        )

        lim_ps = point_series_map[lim_pid]
        lim_as_of_idx = lim_ps.index_for(as_of_str)
        sensor_health = _build_sensor_health(node, lim_ps, lim_as_of_idx, has_bul, sentinel_available)

        demand = float(node.get("demand_cat1_tons", 0.0)) + float(node.get("demand_cat2_tons", 0.0))
        if demand > 0.0:
            w_risk_num += risk * demand
            w_risk_den += demand
        unweighted_risks.append(risk)

        nodes_out.append(
            {
                "node_id": node["id"],
                "node_name": node["name"],
                "river": node["river"],
                "lat": node["lat"],
                "lon": node["lon"],
                "limiting_shoal": node["limiting_shoal"],
                "hydropost_status": node["hydropost_status"],
                "normal_depth_cm": nrm,
                "forecast_min_depth_cm": eff_depth,
                "forecast_depth_p10_cm": eff_p10,
                "forecast_depth_p90_cm": None,
                "forecast_depth_p05_cm": eff_p05,
                "forecast_depth_p02_cm": eff_p02,
                "depth_p05_cm": eff_p05,
                "depth_p02_cm": eff_p02,
                "forecast_min_discharge_m3s": round(min(seg_q_p50_mins), 1) if seg_q_p50_mins else None,
                "forecast_discharge_p10_m3s": round(min(seg_q_p10_mins), 1) if seg_q_p10_mins else None,
                "forecast_discharge_p90_m3s": None,
                "station_id": lim_pid,
                "station_match_method": "route_segment_point",
                "station_distance_km": dist_km,
                "required_loaded_draft_cm": std_draft,
                "lighterage_draft_cm": lgt_draft,
                "depth_deficit_cm": max(0, std_draft - eff_depth),
                "navigable_window_days": nav_window,
                "disruption_probability": risk,
                "risk_level": _risk_level(risk),
                "timeline": timeline,
                "sensor_health": sensor_health,
                "depth_provenance": depth_prov,
                "provenance": "MODEL",
                "days": node_days,
                "route": route_out,
            }
        )

    if w_risk_den > 0.0:
        overall_prob = round(w_risk_num / w_risk_den, 4)
    elif unweighted_risks:
        overall_prob = round(sum(unweighted_risks) / len(unweighted_risks), 4)
    else:
        overall_prob = 0.0

    fact_dates_prov = (
        (hist.get("field_provenance") or {}).get("freeze_up_date")
        or ("FACT_2026" if fact_freeze else None)
    )

    # Strictly causal probabilistic ice-closure curve P(ice_closure <= t) per river via ml.ice_model
    river_ice_preds: list[dict[str, Any]] = []
    seen_ice_rivers: set[str] = set()
    for pid in sorted(point_series_map):
        ps_ice = point_series_map[pid]
        if ps_ice.river in seen_ice_rivers:
            continue
        seen_ice_rivers.add(ps_ice.river)
        meta_ice = hydro_registry[pid]
        st_series = _point_series_to_station_series_cached(
            pid, point_sig_map[pid], str(meta_ice["river"]), str(meta_ice["role"])
        )
        river_ice_preds.append(
            predict_probabilistic_ice_closure(
                st_series,
                as_of_date=as_of_dt,
                horizons=ICE_CLOSURE_HORIZONS,
            )
        )

    if river_ice_preds:
        prob_ice_agg = aggregate_region_ice_closure(river_ice_preds)
        prob_freeze_up_date = prob_ice_agg["expected_freeze_up_date"]
        ice_closure_prob = prob_ice_agg["ice_closure_prob"]
        ice_closure_curve = prob_ice_agg["ice_closure_curve"]
        ice_closure_thermal_drivers = prob_ice_agg["thermal_drivers_mean"]
        ice_closure_calibration = get_ice_calibration_summary()
        ice_cal_method = "PROBABILISTIC_ERA5_FDD_THERMAL_STEFAN"
    else:
        fb_ice = _fallback_probabilistic_ice_block(as_of_dt, effective_freeze, freeze_fc["p50"])
        prob_freeze_up_date = fb_ice["probabilistic_freeze_up_date"]
        ice_closure_prob = fb_ice["ice_closure_prob"]
        ice_closure_curve = fb_ice["ice_closure_curve"]
        ice_closure_thermal_drivers = fb_ice["ice_closure_thermal_drivers"]
        ice_closure_calibration = fb_ice["ice_closure_calibration"]
        ice_cal_method = freeze_fc["proxy"]

    # Строго причинные операционные модели: готовность автозимников (10/20/30 т) и штормовой риск лихтеровки.
    # ВАЖНО: в predict_ice_road_readiness передаётся строго причинный прогноз freeze_fc["p50"], а не фактический
    # historical_2026.freeze_up_date, чтобы исключить любую утечку будущего.
    ice_road_readiness: dict[str, Any] | None = None
    storm_downtime_risk: dict[str, Any] | None = None
    pred_winter_open: str | None = None
    pred_dead_gap: int | None = None
    if point_series_map:
        from ml.ice_road_model import predict_ice_road_readiness
        from ml.storm_risk import predict_storm_downtime_risk

        bar_pids: list[str] = []
        non_bar_pids: list[str] = []
        for _n in raw_nodes:
            for _s in _n.get("route", []):
                _pid = str(_s.get("point_id") or "")
                if _pid not in point_series_map:
                    continue
                if str(_s.get("kind", "")) == "bar":
                    if _pid not in bar_pids:
                        bar_pids.append(_pid)
                elif _pid not in non_bar_pids:
                    non_bar_pids.append(_pid)
        ice_pid = non_bar_pids[0] if non_bar_pids else sorted(point_series_map)[0]
        try:
            ice_road_readiness = predict_ice_road_readiness(
                ice_pid, as_of_dt, freeze_up_date=freeze_fc["p50"], ps=point_series_map[ice_pid]
            )
            o30 = (ice_road_readiness.get("opening_dates") or {}).get("30t") or {}
            pred_winter_open = o30.get("p50_date")
            pred_dead_gap = o30.get("gap_after_freeze_days")
        except ValueError:
            ice_road_readiness = None

        storm_pids = bar_pids or [ice_pid]
        storm_by_point: dict[str, dict[str, Any]] = {}
        for _spid in storm_pids:
            try:
                storm_by_point[_spid] = predict_storm_downtime_risk(
                    _spid, as_of_dt, horizon_days=H_DAYS, ps=point_series_map[_spid]
                )
            except ValueError:
                continue
        if storm_by_point:
            primary_storm_pid = max(
                storm_by_point,
                key=lambda k: (
                    float(storm_by_point[k].get("expected_storm_days_14d", 0.0)),
                    float(storm_by_point[k].get("max_storm_prob_14d", 0.0)),
                ),
            )
            storm_downtime_risk = dict(storm_by_point[primary_storm_pid])
            storm_downtime_risk["by_point"] = {
                k: {
                    "point_id": v["point_id"],
                    "river": v["river"],
                    "observed_wind_ms": v["observed_wind_ms"],
                    "observed_gust_ms": v["observed_gust_ms"],
                    "expected_storm_days_14d": v["expected_storm_days_14d"],
                    "max_storm_prob_14d": v["max_storm_prob_14d"],
                }
                for k, v in storm_by_point.items()
            }

    result: dict[str, Any] = {
        "region_id": region["region_id"],
        "region_name": region["name"],
        "as_of_date": as_of_str,
        "issued_at": as_of_str,
        "model_version": model_version,
        "horizon_days": H_DAYS,
        "freeze_up_date": effective_freeze,
        "freeze_up_forecast": freeze_fc,
        "freeze_up_by_river": freeze_by_river,
        "winter_road_open_date": effective_winter,
        "dead_gap_days": effective_gap,
        "predicted_breakup_date": None,
        "predicted_freeze_up_date": freeze_fc["p50"],
        "predicted_winter_road_open_date": pred_winter_open,
        "predicted_dead_gap_days": pred_dead_gap,
        "ice_road_readiness": ice_road_readiness,
        "storm_downtime_risk": storm_downtime_risk,
        "probabilistic_freeze_up_date": prob_freeze_up_date,
        "ice_closure_prob": ice_closure_prob,
        "ice_closure_curve": ice_closure_curve,
        "ice_closure_thermal_drivers": ice_closure_thermal_drivers,
        "ice_closure_calibration": ice_closure_calibration,
        "ice_calendar_method": ice_cal_method,
        "ice_forecast_provenance": freeze_fc["provenance"],
        "fact_freeze_up_date": fact_freeze,
        "fact_winter_road_open_date": fact_winter,
        "fact_dates_provenance": fact_dates_prov,
        "storm_date": hist.get("storm_date"),
        "disruption_type": hist.get("disruption_type"),
        "disruption_date": hist.get("disruption_date"),
        "disruption_label_ru": hist.get("disruption_label_ru"),
        "sentinel_available": sentinel_available,
        "alert_threshold": ALERT_THRESHOLD,
        "overall_disruption_probability": overall_prob,
        "overall_risk_level": _risk_level(overall_prob),
        "scenario": {"water_drop_cm": wd, "provenance": "ASSUMPTION"},
        "nodes": nodes_out,
        "metrics": _select_v3_metrics(region, bundle, metrics_report),
        "provenance": "MODEL",
    }

    if apply_dzz_assimilation:
        from ml.dzz_assimilation import assimilate_dzz_observations

        return assimilate_dzz_observations(
            result,
            region_id=str(region["region_id"]),
            horizon_days=H_DAYS,
            as_of_date=as_of_str,
        )

    return result
