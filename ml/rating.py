"""Оценка связи модельного расхода и гарантированной глубины."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import date
from typing import Any

import numpy as np
from sklearn.linear_model import HuberRegressor

from ml.config import (BULLETIN_DIR, DATA_DIR, RATING_B_MAX, RATING_B_MIN,
                       RATING_B_PRIOR, RATING_HUBER_EPSILON,
                       RATING_SHRINKAGE_OBSERVATIONS)
from ml.series import PointSeries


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


def fit_route_ratings(series: dict[str, PointSeries]) -> dict[str, dict[str, Any]]:
    regions = json.loads((DATA_DIR / "regions_2026.json").read_text(encoding="utf-8"))["regions"]
    depths = load_bulletin_depths()
    routes = {route["segment_id"]: route for region in regions for node in region["nodes"] for route in node["route"]}
    result: dict[str, dict[str, Any]] = {}
    for segment_id, route in sorted(routes.items()):
        ps = series[route["point_id"]]
        historical = ps.q[(ps.years >= 1997) & (ps.years <= 2025) & np.isfinite(ps.q) & (ps.q >= 1)]
        prior = {"b": RATING_B_PRIOR, "h_ref_cm": float(route["normal_depth_cm"]),
                 "q_ref_m3s": float(np.median(historical)), "provenance": "ASSUMPTION"}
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
            validation = [(h, q) for day, h, q in pairs if day >= "2026-08-01"]
            rating["validation_mae_cm"] = float(np.mean([abs(synthetic_depth(q, rating) - h) for h, q in validation])) if validation else None
            rating["validation_n"] = len(validation)
        else:
            rating = {**prior, "n": 0,
                      "fit_window": None, "provenance": "ASSUMPTION", "validation_mae_cm": None,
                      "validation_n": 0}
        rating["prior"] = prior
        rating["available_from"] = "2026-08-01" if len(train) >= 5 else None
        rating["point_id"] = ps.point_id
        rating["bulletin_section"] = section
        result[segment_id] = rating
    return result
