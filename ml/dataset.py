"""Причинные обучающие строки дневного и декадного слоёв."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.config import DECADE_WINDOWS, H_DAYS, OPEN_WATER_MMDD, TRAIN_START
from ml.features import build_feature_matrix
from ml.series import PointSeries


@dataclass
class TrainingRows:
    X: np.ndarray
    y: np.ndarray
    years: np.ndarray
    point_ids: np.ndarray
    rivers: np.ndarray
    issue_indices: np.ndarray
    horizons: np.ndarray


def build_training_rows(
    series: dict[str, PointSeries], contexts: dict[str, dict],
    layer: str = "daily", date_step: int = 1,
) -> TrainingRows:
    if layer not in {"daily", "decade"}:
        raise ValueError(f"Неизвестный слой: {layer}")
    if date_step < 1:
        raise ValueError("date_step должен быть положительным")
    arrays: dict[str, list[np.ndarray]] = {name: [] for name in (
        "X", "y", "years", "point_ids", "rivers", "issue_indices", "horizons")}
    windows = [(h, h) for h in range(1, H_DAYS + 1)] if layer == "daily" else list(DECADE_WINDOWS)
    for point_id, ps in sorted(series.items()):
        if ps.role != "segment":
            continue
        month_day = np.array([str(value)[5:] for value in ps.dates])
        valid_issue = (
            (ps.years >= int(TRAIN_START[:4])) &
            (month_day >= OPEN_WATER_MMDD[0]) & (month_day <= OPEN_WATER_MMDD[1]) &
            np.isfinite(ps.q) & (ps.q >= 1)
        )
        issue = np.flatnonzero(valid_issue & (np.arange(len(ps.q)) >= 30))[::date_step]
        base_features = build_feature_matrix(ps, issue, contexts[point_id])
        for horizon, (start, end) in enumerate(windows, start=1):
            if layer == "daily":
                horizon = start
            future_idx = issue[:, None] + np.arange(start, end + 1)[None, :]
            in_bounds = np.all(future_idx < len(ps.q), axis=1)
            candidate = np.flatnonzero(in_bounds)
            future_idx = future_idx[in_bounds]
            issue_valid = issue[in_bounds]
            same_season = (
                (ps.years[future_idx[:, -1]] == ps.years[issue_valid]) &
                (month_day[future_idx[:, -1]] <= OPEN_WATER_MMDD[1]) &
                np.all(np.isfinite(ps.q[future_idx]) & (ps.q[future_idx] >= 1), axis=1)
            )
            issue_valid = issue_valid[same_season]
            if len(issue_valid) == 0:
                continue
            target = np.min(np.log(ps.q[future_idx[same_season]]), axis=1) - np.log(ps.q[issue_valid])
            X = base_features[candidate[same_season]].copy()
            X[:, -1] = horizon
            count = len(issue_valid)
            arrays["X"].append(X)
            arrays["y"].append(target)
            arrays["years"].append(ps.years[issue_valid])
            arrays["point_ids"].append(np.repeat(point_id, count))
            arrays["rivers"].append(np.repeat(ps.river, count))
            arrays["issue_indices"].append(issue_valid)
            arrays["horizons"].append(np.repeat(horizon, count))
    if not arrays["X"]:
        raise ValueError("Нет обучающих строк для открытой воды")
    return TrainingRows(**{key: np.concatenate(value) for key, value in arrays.items()})
