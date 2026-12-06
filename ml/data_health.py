"""SensorHealthMonitor & two-sided Page CUSUM early-drop detector (100% region-agnostic, offline).

Provides deterministic telemetry health scoring for hydrological nodes:
- Classifies each node as ``LIVE_HYDROPOST``, ``ARCHIVED_USE_SENTINEL_AND_OPENMETEO``,
  or ``DEGRADED_FLATLINE`` (stuck gauge / zero-variance flatline window).
- Reports the active multi-source fallback chain (e.g., Sentinel-2 L2A STAC + GloFAS v4 + ERA5).
- Runs a causal two-sided Page CUSUM change-point detector on both daily log-discharge
  recession rates and DOY-standardized log-discharge anomalies (using strictly train-fitted
  climatology) to flag early hydrological drops before critical shoaling.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from ml.features import StationSeries, predict_ice_calendar_for_year

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

OPEN_WATER_MONTHS = (6, 7, 8, 9)

CUSUM_RECESSION_K = 0.03
CUSUM_RECESSION_H = 0.45
CUSUM_Z_K = 0.50
CUSUM_Z_H = 3.50
CUSUM_LOOKBACK_DAYS = 45
FLATLINE_WINDOW_DAYS = 30
FLATLINE_MIN_RUN = 5
FLATLINE_TOL = 1e-6


def detect_flatline(
    values: np.ndarray,
    min_run: int = FLATLINE_MIN_RUN,
    tol: float = FLATLINE_TOL,
) -> tuple[bool, int]:
    """Detect stuck/flatlined telemetry sequences (consecutive identical finite values)."""
    if values.size < min_run:
        return False, 0
    max_run = 1
    cur_run = 1
    for i in range(1, int(values.size)):
        if abs(float(values[i]) - float(values[i - 1])) <= tol:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1
    return max_run >= min_run, max_run


def compute_two_sided_cusum(
    series: StationSeries,
    clim: dict[str, Any],
    as_of_idx: int,
    lookback_days: int = CUSUM_LOOKBACK_DAYS,
    k_rec: float = CUSUM_RECESSION_K,
    h_rec: float = CUSUM_RECESSION_H,
    k_z: float = CUSUM_Z_K,
    h_z: float = CUSUM_Z_H,
) -> dict[str, Any]:
    """Causal two-sided Page CUSUM detector strictly using observations <= as_of_idx.

    Combines:
    1. Trailing ``lookback_days`` two-sided CUSUM on daily log-discharge increments
       ``dz_t = log(1 + Q_t) - log(1 + Q_{t-1})`` to detect abrupt multi-day drawdown.
    2. Open-water seasonal two-sided CUSUM on train-climatology DOY z-scores
       ``z_t = (log(1 + Q_t) - doy_mu) / (doy_sd + 0.1)`` to detect persistent drought.
    """
    n = len(series.dates)
    if n == 0 or as_of_idx < 1 or as_of_idx >= n:
        return {
            "cusum_early_drop_signal": False,
            "cusum_trigger_date": None,
            "cusum_drop_stat": 0.0,
            "cusum_rise_stat": 0.0,
            "cusum_z_low_stat": 0.0,
            "cusum_z_high_stat": 0.0,
        }

    # 1. Trailing-window two-sided recession CUSUM on daily log-discharge change
    start_rec = max(1, as_of_idx - lookback_days + 1)
    s_drop = 0.0
    s_rise = 0.0
    max_drop = 0.0
    max_rise = 0.0
    rec_trigger_date: str | None = None

    for i in range(start_rec, as_of_idx + 1):
        lq_curr = float(series.log_q[i])
        lq_prev = float(series.log_q[i - 1])
        if not (math.isfinite(lq_curr) and math.isfinite(lq_prev)):
            continue
        dz = lq_curr - lq_prev
        s_drop = max(0.0, s_drop - dz - k_rec)
        s_rise = max(0.0, s_rise + dz - k_rec)
        if s_drop > max_drop:
            max_drop = s_drop
        if s_rise > max_rise:
            max_rise = s_rise
        if rec_trigger_date is None and s_drop >= h_rec:
            rec_trigger_date = series.dates[i].isoformat()

    # 2. Seasonal DOY-standardized two-sided CUSUM (Jun..as_of_idx of same year)
    target_year = int(series.years[as_of_idx])
    doy_mu_map = clim.get("doy_mu", {})
    doy_sd_map = clim.get("doy_sd", {})
    raw_p50 = float(clim.get("log_q_p50_train", 0.0))
    log_q_p50 = raw_p50 if math.isfinite(raw_p50) else 0.0

    s_z_low = 0.0
    s_z_high = 0.0
    max_z_low = 0.0
    max_z_high = 0.0
    z_trigger_date: str | None = None

    for i in range(as_of_idx + 1):
        if int(series.years[i]) != target_year or int(series.months[i]) < 6:
            continue
        lq_i = float(series.log_q[i])
        if not math.isfinite(lq_i):
            continue
        d = int(series.doys[i])
        mu = float(doy_mu_map.get(d, log_q_p50))
        raw_sd = float(doy_sd_map.get(d, 1.0))
        if not math.isfinite(mu):
            mu = log_q_p50
        if not math.isfinite(raw_sd) or raw_sd < 0.0:
            raw_sd = 1.0
        sd = raw_sd + 0.1
        z = (lq_i - mu) / sd
        s_z_low = max(0.0, s_z_low - z - k_z)
        s_z_high = max(0.0, s_z_high + z - k_z)
        if s_z_low > max_z_low:
            max_z_low = s_z_low
        if s_z_high > max_z_high:
            max_z_high = s_z_high
        if z_trigger_date is None and s_z_low >= h_z:
            z_trigger_date = series.dates[i].isoformat()

    triggered_dates = [dt for dt in (rec_trigger_date, z_trigger_date) if dt is not None]
    trigger_date = min(triggered_dates) if triggered_dates else None
    early_drop_signal = bool((s_drop >= h_rec) or (s_z_low >= h_z) or (trigger_date is not None))

    return {
        "cusum_early_drop_signal": early_drop_signal,
        "cusum_trigger_date": trigger_date,
        "cusum_drop_stat": round(max(s_drop, max_drop), 3),
        "cusum_rise_stat": round(max(s_rise, max_rise), 3),
        "cusum_z_low_stat": round(max(s_z_low, max_z_low), 3),
        "cusum_z_high_stat": round(max(s_z_high, max_z_high), 3),
    }


def compute_cusum_at_climatology_checkpoint(
    series: StationSeries,
    clim: dict[str, Any],
    year: int,
    days_before_freeze: int = 30,
) -> dict[str, Any]:
    """Run causal Page CUSUM strictly anchored on train-climatology median freeze-up minus ``days_before_freeze``.

    Uses ZERO future/fact freeze-up dates from the evaluation year.
    """
    ice_cal = predict_ice_calendar_for_year(clim, target_year=year)
    clim_freeze_dt = date.fromisoformat(str(ice_cal["predicted_freeze_up_date"]))
    as_of_target = clim_freeze_dt - timedelta(days=days_before_freeze)

    year_indices = [
        i
        for i, d in enumerate(series.dates)
        if d.year == year and d <= as_of_target
    ]
    if not year_indices:
        return {
            "year": year,
            "checkpoint_date": as_of_target.isoformat(),
            "cusum_early_drop_signal": False,
            "cusum_trigger_date": None,
            "had_hydro_drought": False,
            "cusum_drop_stat": 0.0,
            "cusum_z_low_stat": 0.0,
        }

    as_of_idx = max(year_indices)
    res = compute_two_sided_cusum(series, clim, as_of_idx)

    # Check if station experienced actual open-water hydrological drought (Q < q_crit_train) that summer
    q_crit = float(clim.get("q_crit_train", 0.0))
    summer_qs = [
        float(series.q[i])
        for i in range(len(series.dates))
        if int(series.years[i]) == year and int(series.months[i]) in OPEN_WATER_MONTHS
    ]
    had_drought = bool(summer_qs and min(summer_qs) < q_crit)

    return {
        "year": year,
        "checkpoint_date": series.dates[as_of_idx].isoformat(),
        "cusum_early_drop_signal": bool(res["cusum_early_drop_signal"]),
        "cusum_trigger_date": res["cusum_trigger_date"],
        "had_hydro_drought": had_drought,
        "cusum_drop_stat": float(res["cusum_drop_stat"]),
        "cusum_z_low_stat": float(res["cusum_z_low_stat"]),
    }


def evaluate_cusum_historical_seasons(
    series: StationSeries,
    clim: dict[str, Any],
    years: range = range(2015, 2026),
    days_before_freeze: int = 30,
) -> dict[str, Any]:
    """Backtest Page CUSUM across historical summer seasons (default 2015..2025) on train-climatology anchor."""
    per_year: list[dict[str, Any]] = []
    available_years = set(int(y) for y in series.years)
    for y in years:
        if y not in available_years:
            continue
        per_year.append(
            compute_cusum_at_climatology_checkpoint(
                series=series,
                clim=clim,
                year=y,
                days_before_freeze=days_before_freeze,
            )
        )

    total = len(per_year)
    triggered = sum(1 for row in per_year if row["cusum_early_drop_signal"])
    non_drought = [row for row in per_year if not row["had_hydro_drought"]]
    non_drought_fp = sum(1 for row in non_drought if row["cusum_early_drop_signal"])

    return {
        "anchor_method": f"train_climatology_freeze_minus_{days_before_freeze}d",
        "years_evaluated": [row["year"] for row in per_year],
        "seasons_total": total,
        "seasons_triggered": triggered,
        "trigger_rate": round(triggered / max(1, total), 4),
        "non_drought_seasons": len(non_drought),
        "non_drought_false_triggers": non_drought_fp,
        "non_drought_far": round(non_drought_fp / len(non_drought), 4) if non_drought else None,
        "per_year": per_year,
    }


_SAFE_REGION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@lru_cache(maxsize=16)
def _load_sentinel_metadata_provenance(region_id: str) -> str | None:
    """Read sentinel provenance/source tag from data/sentinel_{region_id}.json if present."""
    if not region_id or not _SAFE_REGION_ID_RE.fullmatch(region_id):
        return None
    meta_path = DATA_DIR / f"sentinel_{region_id}.json"
    if not meta_path.is_file():
        return None
    try:
        doc = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    prov = str(doc.get("provenance") or "").strip().upper()
    if prov:
        return prov
    src = str(doc.get("source") or "").strip().upper()
    if "SENTINEL-1" in src or "SAR" in src:
        return "FACT_SENTINEL1_SAR"
    if "SENTINEL-2" in src:
        return "FACT_SENTINEL2_STAC"
    return None


def resolve_sentinel_source_tag(
    region: dict[str, Any] | None = None,
    *,
    sentinel_provenance: str | None = None,
) -> str:
    """Resolve the active DZZ sensor source tag from sentinel metadata/provenance (SAR vs Optical)."""
    prov = (sentinel_provenance or "").strip().upper()
    if not prov and isinstance(region, dict):
        explicit = str(region.get("sentinel_source") or "").strip().upper()
        if explicit:
            return explicit
        rid = str(region.get("region_id") or "").strip()
        if rid:
            meta_prov = _load_sentinel_metadata_provenance(rid)
            if meta_prov:
                prov = meta_prov
        if not prov and region.get("sentinel_optical_narrowing") is False:
            return "SENTINEL_1_SAR"

    if "SENTINEL1" in prov or "SENTINEL_1" in prov or "SAR" in prov:
        return "SENTINEL_1_SAR"
    return "SENTINEL_2_L2A_STAC"


def evaluate_node_sensor_health(
    node: dict[str, Any],
    series: StationSeries | None,
    clim: dict[str, Any] | None,
    as_of_idx: int | None,
    *,
    station_distance_km: float | None = None,
    sentinel_available: bool = False,
    sentinel_source: str | None = None,
    region: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate hydropost telemetry health, fallback source chain, flatline risk, and CUSUM."""
    raw_status = str(node.get("hydropost_status", "LIVE_HYDROPOST")).upper()
    is_archived = ("ARCHIVED" in raw_status) or ("SENTINEL" in raw_status) or ("OFFLINE" in raw_status)

    if sentinel_source:
        dzz_source_tag = str(sentinel_source).strip().upper()
    elif region is not None:
        dzz_source_tag = resolve_sentinel_source_tag(region)
    elif node.get("sentinel_source"):
        dzz_source_tag = str(node["sentinel_source"]).strip().upper()
    elif "SAR" in raw_status:
        dzz_source_tag = "SENTINEL_1_SAR"
    elif node.get("region_id"):
        dzz_source_tag = resolve_sentinel_source_tag({"region_id": str(node["region_id"])})
    else:
        dzz_source_tag = "SENTINEL_2_L2A_STAC"

    flatline_detected = False
    max_flatline_run = 0
    cusum_info: dict[str, Any] = {
        "cusum_early_drop_signal": False,
        "cusum_trigger_date": None,
        "cusum_drop_stat": 0.0,
        "cusum_rise_stat": 0.0,
        "cusum_z_low_stat": 0.0,
        "cusum_z_high_stat": 0.0,
    }

    if series is not None and clim is not None and as_of_idx is not None:
        win_start = max(0, as_of_idx - FLATLINE_WINDOW_DAYS + 1)
        trailing_q = series.q[win_start : as_of_idx + 1]
        flatline_detected, max_flatline_run = detect_flatline(trailing_q)
        cusum_info = compute_two_sided_cusum(series, clim, as_of_idx)

    if flatline_detected:
        status = "DEGRADED_FLATLINE"
    elif is_archived:
        status = "ARCHIVED_USE_SENTINEL_AND_OPENMETEO"
    else:
        status = "LIVE_HYDROPOST"

    if series is None:
        source_chain = ["REGION_CONFIG_PASSPORT"]
        if sentinel_available:
            source_chain.insert(0, dzz_source_tag)
    elif is_archived:
        source_chain = (
            [dzz_source_tag, "OPEN_METEO_GLOFAS_V4", "ERA5"]
            if sentinel_available
            else ["OPEN_METEO_GLOFAS_V4", "ERA5"]
        )
    else:
        source_chain = ["LIVE_HYDROPOST_ALLRIVERS", "OPEN_METEO_GLOFAS_V4", "ERA5"]
        if sentinel_available:
            source_chain.insert(1, dzz_source_tag)

    # Deterministic health score 0..100
    if series is None:
        score = 62 if sentinel_available else 55
    else:
        score = 100
        if is_archived:
            score -= 8 if sentinel_available else 22
        if flatline_detected:
            score -= 35
        if station_distance_km is not None and station_distance_km > 25.0:
            score -= min(12, int(round(station_distance_km / 40.0)))
    score = max(0, min(100, int(score)))

    if status == "DEGRADED_FLATLINE":
        summary_ru = (
            f"Обнаружен «залипший» ряд телеметрии ({max_flatline_run} сут без изменений) — "
            f"активирован резервный контур ({' + '.join(source_chain)})."
        )
    elif status == "ARCHIVED_USE_SENTINEL_AND_OPENMETEO":
        if sentinel_available:
            dzz_label_ru = (
                "Sentinel-1 SAR RTC (VV/VH)"
                if dzz_source_tag == "SENTINEL_1_SAR"
                else "Sentinel-2 L2A STAC (20 м MNDWI)"
            )
            summary_ru = (
                f"Гидропост в архиве: активен гибридный резервный контур "
                f"{dzz_label_ru} + Open-Meteo GloFAS v4 + ERA5."
            )
        else:
            summary_ru = "Гидропост в архиве: расчёт ведётся по Open-Meteo GloFAS v4 + ERA5."
    else:
        summary_ru = "Активный гидропост + ежедневная кросс-проверка Open-Meteo GloFAS v4 и ERA5."

    if cusum_info["cusum_early_drop_signal"] and cusum_info["cusum_trigger_date"]:
        summary_ru += f" CUSUM зафиксировал ускоренный спад воды с {cusum_info['cusum_trigger_date']}."

    return {
        "status": status,
        "data_health_score": score,
        "flatline_detected": flatline_detected,
        "flatline_max_run_days": int(max_flatline_run),
        "active_source_chain": source_chain,
        "cusum_early_drop_signal": bool(cusum_info["cusum_early_drop_signal"]),
        "cusum_trigger_date": cusum_info["cusum_trigger_date"],
        "cusum_drop_stat": float(cusum_info["cusum_drop_stat"]),
        "cusum_rise_stat": float(cusum_info["cusum_rise_stat"]),
        "summary_ru": summary_ru,
        "provenance": "MODEL",
    }
