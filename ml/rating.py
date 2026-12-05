"""Оценка связи модельного расхода и гарантированной глубины."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import numpy as np
from sklearn.linear_model import HuberRegressor

from ml.config import (ALL_QUANTILES, BULLETIN_DIR, DATA_DIR, DECADE_WINDOWS,
                       DEPTH_CALIBRATION_HORIZON_BUCKETS, DEPTH_CALIBRATION_MIN_PAIRS,
                       DEPTH_CALIBRATION_START, H_DAYS, OPEN_WATER_MMDD,
                       RATING_B_MAX, RATING_B_MIN, RATING_B_PRIOR,
                       RATING_HUBER_EPSILON, RATING_SHRINKAGE_OBSERVATIONS,
                       TEST_YEAR)
from ml.series import PointSeries


def open_water_q_reference(ps: PointSeries, cutoff_year: int = TEST_YEAR) -> float:
    """Причинная медиана расхода за открытую воду (май–октябрь) строго по годам < cutoff_year."""
    ow_start, ow_end = OPEN_WATER_MMDD
    month_day = np.array([str(value)[5:] for value in ps.dates])
    mask = (
        (ps.years >= 1997)
        & (ps.years < cutoff_year)
        & (month_day >= ow_start)
        & (month_day <= ow_end)
        & np.isfinite(ps.q)
        & (ps.q >= 1.0)
    )
    values = ps.q[mask]
    if len(values) == 0:
        fallback = ps.q[(ps.years >= 1997) & (ps.years < cutoff_year) & np.isfinite(ps.q) & (ps.q >= 1.0)]
        if len(fallback) == 0:
            fallback = ps.q[(ps.years < cutoff_year) & np.isfinite(ps.q) & (ps.q >= 1.0)]
        return float(np.median(fallback)) if len(fallback) else 100.0
    return float(np.median(values))


def fit_rating(depth_cm: np.ndarray, q_m3s: np.ndarray) -> dict[str, Any]:
    depth = np.asarray(depth_cm, dtype=float)
    q = np.asarray(q_m3s, dtype=float)
    valid = np.isfinite(depth) & np.isfinite(q) & (depth > 0) & (q >= 1)
    if np.count_nonzero(valid) < 5:
        raise ValueError("Для кривой расхода и глубины требуется минимум пять пар")
    depth, q = depth[valid], q[valid]
    q_ref = float(np.median(q))
    x = np.log(q / q_ref).reshape(-1, 1)
    y = np.log(depth)
    if float(np.std(x)) < 0.01:
        raw_b = RATING_B_PRIOR
    else:
        regression = HuberRegressor(alpha=0.0, epsilon=RATING_HUBER_EPSILON).fit(x, y)
        raw_b = float(regression.coef_[0])
    # ASSUMPTION: усадка по числу наблюдений уменьшает влияние сезонного замыва.
    weight = len(q) / (len(q) + RATING_SHRINKAGE_OBSERVATIONS)
    b = float(np.clip(weight * raw_b + (1 - weight) * RATING_B_PRIOR,
                      RATING_B_MIN, RATING_B_MAX))
    h_ref = float(np.exp(np.median(y - b * x[:, 0])))
    return {"b": b, "h_ref_cm": h_ref, "q_ref_m3s": q_ref, "n": int(len(q)),
            "fit_window": "2026-06-01..2026-07-31", "provenance": "ASSUMPTION"}


def depth_from_ratio(anchor_depth_cm: float, log_ratio: float | np.ndarray, b: float) -> float | np.ndarray:
    return np.asarray(anchor_depth_cm * np.exp(b * np.asarray(log_ratio))).item() if np.ndim(log_ratio) == 0 else anchor_depth_cm * np.exp(b * log_ratio)


def synthetic_depth(q_m3s: float | np.ndarray, rating: dict[str, Any]) -> float | np.ndarray:
    q = np.asarray(q_m3s)
    result = float(rating["h_ref_cm"]) * (np.maximum(q, 0) / float(rating["q_ref_m3s"])) ** float(rating["b"])
    return result.item() if np.ndim(q_m3s) == 0 else result


def load_bulletin_depths() -> dict[tuple[str, str, str], float]:
    path = BULLETIN_DIR / "depths_2026.csv"
    grouped: dict[tuple[str, str, str], list[tuple[float, bool]]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("depth_cm") and not row.get("qc_flag"):
                grouped[(row["date"], row["river"], row["section"])].append(
                    (float(row["depth_cm"]), row.get("censored") == "gt"))
    result: dict[tuple[str, str, str], float] = {}
    for key, values in grouped.items():
        exact = [depth for depth, censored in values if not censored]
        if not exact:
            continue
        minimum_exact = min(exact)
        # Нижняя граница «свыше N» не является точным измерением.
        if any(depth < minimum_exact for depth, censored in values if censored):
            continue
        result[key] = minimum_exact
    return result


def check_segment_normals_consistent(regions: list[dict[str, Any]]) -> None:
    """Опорная глубина — свойство участка: один segment_id во всех узлах обязан иметь одну normal_depth_cm."""
    seen: dict[str, tuple[float, str]] = {}
    for region in regions:
        for node in region.get("nodes", []):
            for route in node.get("route", []):
                seg_id = str(route["segment_id"])
                value = float(route["normal_depth_cm"])
                if seg_id in seen and seen[seg_id][0] != value:
                    raise ValueError(
                        f"Участок {seg_id}: normal_depth_cm={value} в узле {node.get('id')} "
                        f"≠ {seen[seg_id][0]} в узле {seen[seg_id][1]}"
                    )
                seen.setdefault(seg_id, (value, str(node.get("id"))))


def fit_route_ratings(
    series: dict[str, PointSeries],
    cutoff_year: int = TEST_YEAR,
) -> dict[str, dict[str, Any]]:
    regions = json.loads((DATA_DIR / "regions_2026.json").read_text(encoding="utf-8"))["regions"]
    depths = load_bulletin_depths()
    routes = {route["segment_id"]: route for region in regions for node in region["nodes"] for route in node["route"]}
    check_segment_normals_consistent(regions)
    result: dict[str, dict[str, Any]] = {}
    for segment_id, route in sorted(routes.items()):
        ps = series[route["point_id"]]
        # F34: опорный расход prior вычисляется строго по открытой воде (май–октябрь) за годы < cutoff_year.
        q_ref_ow = open_water_q_reference(ps, cutoff_year=cutoff_year)
        prior = {
            "b": RATING_B_PRIOR,
            "h_ref_cm": float(route["normal_depth_cm"]),
            "q_ref_m3s": q_ref_ow,
            "q_ref_window": f"{OPEN_WATER_MMDD[0]}..{OPEN_WATER_MMDD[1]}",
            "provenance": "ASSUMPTION",
        }
        section = route.get("bulletin_section")
        pairs: list[tuple[str, float, float]] = []
        if section:
            for (day, river, observed_section), depth in depths.items():
                if river == ps.river and observed_section == section:
                    idx = ps.index_for(day)
                    if np.isfinite(ps.q[idx]) and ps.q[idx] >= 1:
                        pairs.append((day, depth, float(ps.q[idx])))
        train = [(h, q) for day, h, q in pairs if "2026-06-01" <= day <= "2026-07-31"]
        if len(train) >= 5:
            rating = fit_rating(np.array([h for h, _ in train]), np.array([q for _, q in train]))
        else:
            rating = {**prior, "n": 0,
                      "fit_window": None, "provenance": "ASSUMPTION"}
        rating["prior"] = prior
        rating["available_from"] = DEPTH_CALIBRATION_START if len(train) >= 5 else None
        rating["point_id"] = ps.point_id
        rating["river"] = ps.river
        rating["bulletin_section"] = section
        result[segment_id] = rating
    return result


def _centered_monotone_quantiles(diffs: np.ndarray) -> list[float]:
    """Квантили приращения глубины, центрированные на p50=0 (не смещают якорь persistence), монотонно по tau."""
    raw = np.array([float(np.quantile(diffs, tau)) for tau in ALL_QUANTILES], dtype=float)
    # ASSUMPTION: центрирование на медиане убирает локальный июльский тренд дноуглубления,
    # сохраняя эмпирическую ширину полосы вокруг якоря persistence (p50 = anchor).
    centered = raw - raw[ALL_QUANTILES.index(0.50)]
    return np.maximum.accumulate(centered).tolist()


def _collect_section_persistence_diffs(
    section_depths: dict[str, float],
    start_date: str = "2026-06-01",
    end_date: str = "2026-07-31",
) -> tuple[dict[int, list[float]], dict[tuple[int, int], list[float]]]:
    """Собирает точные пары depth(t+h) - depth(t) и минимумы декад строго внутри [start_date, end_date]."""
    daily_by_h: dict[int, list[float]] = defaultdict(list)
    decade_by_w: dict[tuple[int, int], list[float]] = defaultdict(list)
    cur = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    while cur <= end:
        iso = cur.isoformat()
        base = section_depths.get(iso)
        if base is not None:
            for h in range(1, H_DAYS + 1):
                target_iso = (cur + timedelta(days=h)).isoformat()
                if target_iso <= end_date and target_iso in section_depths:
                    daily_by_h[h].append(float(section_depths[target_iso] - base))
            for window in DECADE_WINDOWS:
                target_days = [(cur + timedelta(days=offset)).isoformat() for offset in range(window[0], window[1] + 1)]
                if target_days[-1] <= end_date and all(day in section_depths for day in target_days):
                    decade_by_w[window].append(float(min(section_depths[day] for day in target_days) - base))
        cur += timedelta(days=1)
    return daily_by_h, decade_by_w


def fit_persistence_bands(
    ratings: dict[str, dict[str, Any]],
    bulletin: dict[tuple[str, str, str], float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Эмпирическая полоса persistence-ошибки для участков с b=0, обученная строго на 01.06–31.07.2026 (F37)."""
    depths = load_bulletin_depths() if bulletin is None else bulletin
    by_section: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for (day, river, section), value in depths.items():
        if "2026-06-01" <= day <= "2026-07-31":
            by_section[(river, section)][day] = float(value)

    yakutia_daily_by_section: dict[tuple[str, str], dict[int, list[float]]] = {}
    for (river, section), sec_map in by_section.items():
        if river in {"Яна", "Индигирка"}:
            d_h, _ = _collect_section_persistence_diffs(sec_map)
            yakutia_daily_by_section[(river, section)] = d_h

    bands: dict[str, dict[str, Any]] = {}
    for segment_id, rating in sorted(ratings.items()):
        if float(rating.get("b", RATING_B_PRIOR)) > 1e-9:
            continue
        section = rating.get("bulletin_section")
        river = rating.get("river")
        sec_key = (str(river), str(section)) if (river and section) else None
        sec_map = by_section.get(sec_key, {}) if sec_key is not None else {}
        own_daily, own_decade = _collect_section_persistence_diffs(sec_map)
        own_all = [val for vals in own_daily.values() for val in vals]

        # Запасной пул по другим участкам Якутии за 01.06–31.07.2026 (ASSUMPTION, если у участка нет пар).
        other_by_h: dict[int, list[float]] = defaultdict(list)
        for key, d_h in yakutia_daily_by_section.items():
            if key == sec_key:
                continue
            for h, vals in d_h.items():
                other_by_h[h].extend(vals)
        other_all = [val for vals in other_by_h.values() for val in vals]

        daily_buckets: dict[str, dict[str, Any]] = {}
        for start, end in DEPTH_CALIBRATION_HORIZON_BUCKETS:
            key = f"{start}-{end}"
            bucket_vals = [val for h in range(start, end + 1) for val in own_daily.get(h, [])]
            if len(bucket_vals) >= DEPTH_CALIBRATION_MIN_PAIRS:
                used = np.asarray(bucket_vals, dtype=float)
                src, prov = "own_bucket", "MODEL"
            elif len(own_all) >= DEPTH_CALIBRATION_MIN_PAIRS:
                used = np.asarray(own_all, dtype=float)
                src, prov = "own_pooled_daily", "MODEL"
            else:
                other_bucket = [val for h in range(start, end + 1) for val in other_by_h.get(h, [])]
                if len(other_bucket) >= DEPTH_CALIBRATION_MIN_PAIRS:
                    used = np.asarray(other_bucket, dtype=float)
                    src, prov = "yakutia_other_sections_bucket", "ASSUMPTION"
                elif other_all:
                    used = np.asarray(other_all, dtype=float)
                    src, prov = "yakutia_other_sections_pooled", "ASSUMPTION"
                elif own_all:
                    used = np.asarray(own_all, dtype=float)
                    src, prov = "own_small_sample", "ASSUMPTION"
                else:
                    used = np.zeros(1, dtype=float)
                    src, prov = "empty_fallback", "ASSUMPTION"
            daily_buckets[key] = {
                "offsets_cm": _centered_monotone_quantiles(used),
                "n": int(len(used)),
                "own_bucket_n": int(len(bucket_vals)),
                "source": src,
                "provenance": prov,
            }

        decade_buckets: dict[str, dict[str, Any]] = {}
        for window in DECADE_WINDOWS:
            key = f"{window[0]}-{window[1]}"
            vals = own_decade.get(window, [])
            if len(vals) >= DEPTH_CALIBRATION_MIN_PAIRS:
                decade_buckets[key] = {
                    "offsets_cm": _centered_monotone_quantiles(np.asarray(vals, dtype=float)),
                    "n": int(len(vals)),
                    "source": "own_window",
                    "provenance": "MODEL",
                }
            else:
                decade_buckets[key] = {
                    **daily_buckets["8-14"],
                    "own_window_n": int(len(vals)),
                    "source": "daily_8-14_fallback",
                }

        bands[segment_id] = {
            "available_from": DEPTH_CALIBRATION_START,
            "fit_window": "2026-06-01..2026-07-31",
            "centering": "median_zero_drift",
            "daily": daily_buckets,
            "decade": decade_buckets,
        }
    return bands


# ASSUMPTION: поправка смещения синтетики — окно 30 сут, ≥5 пар, сжатие 0,5 (подобрано leave-one-segment-out 2026).
SYNTH_BIAS_WINDOW_DAYS = 30
SYNTH_BIAS_MIN_PAIRS = 5
SYNTH_BIAS_SHRINK = 0.5


def compute_synthetic_bias_ratio(
    segment_specs: list[tuple[str, str | None, str | None, str, float, float]],
    bulletin: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    discharge_fn: Any,
    as_of_dt: date,
) -> tuple[float, int]:
    """Причинная поправка смещения prior-синтетики по фактам бюллетеней региона за [t−30, t].

    ``segment_specs``: список кортежей ``(segment_id, river, section, point_id, h_ref_cm, q_ref_m3s)``.
    Множитель = (медиана fact/синтетика)^SYNTH_BIAS_SHRINK, ограничен [0.5, 1.0] (только вниз).
    Leave-one-segment-out на Якутии 2026: смещение +41 → +6 см, MAE 70 → 55 см.
    """
    if as_of_dt.year < TEST_YEAR:
        return 1.0, 0
    ratios: list[float] = []
    seen: set[str] = set()
    earliest = as_of_dt - timedelta(days=SYNTH_BIAS_WINDOW_DAYS)
    for seg_id, river, section, point_id, h_ref_cm, q_ref_m3s in segment_specs:
        if seg_id in seen or not river or not section:
            continue
        seen.add(seg_id)
        series = bulletin.get((river, section))
        if not series:
            continue
        for obs_d, depth in series:
            if obs_d > as_of_dt:
                break
            if obs_d < earliest or obs_d.year != as_of_dt.year:
                continue
            q = discharge_fn(point_id, obs_d)
            if q is None or not np.isfinite(q) or q <= 0.0:
                continue
            synth = float(h_ref_cm) * (float(q) / max(1e-6, float(q_ref_m3s))) ** RATING_B_PRIOR
            if synth > 0.0:
                ratios.append(float(depth) / synth)
    if len(ratios) < SYNTH_BIAS_MIN_PAIRS:
        return 1.0, len(ratios)
    ratio = float(np.clip(np.median(ratios), 0.5, 1.0)) ** SYNTH_BIAS_SHRINK
    return ratio, len(ratios)
