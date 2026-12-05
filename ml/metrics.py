"""Метрики квантильного прогноза и проходимости."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def pinball(y: np.ndarray, prediction: np.ndarray, tau: float) -> float:
    error = np.asarray(y) - np.asarray(prediction)
    return float(np.mean(np.maximum(tau * error, (tau - 1) * error)))


def coverage(y: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(np.asarray(y) <= np.asarray(prediction)))


def mae_p50(y: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(prediction))))


def dangerous_miss(actual_cm: np.ndarray, p05_cm: np.ndarray, draft_cm: float) -> float:
    return float(np.mean((np.asarray(p05_cm) >= draft_cm) & (np.asarray(actual_cm) < draft_cm)))


def false_alarm(actual_cm: np.ndarray, p05_cm: np.ndarray, draft_cm: float) -> float:
    return float(np.mean((np.asarray(p05_cm) < draft_cm) & (np.asarray(actual_cm) >= draft_cm)))


def classification_metrics(actual: np.ndarray, probability: np.ndarray) -> dict[str, float | None]:
    actual, probability = np.asarray(actual), np.asarray(probability)
    if len(actual) == 0:
        return {"brier": None, "roc_auc": None, "pr_auc": None}
    return {
        "brier": float(brier_score_loss(actual, probability)),
        "roc_auc": float(roc_auc_score(actual, probability)) if len(np.unique(actual)) > 1 else None,
        "pr_auc": float(average_precision_score(actual, probability)) if len(np.unique(actual)) > 1 else None,
    }


def skill_by_h(y: np.ndarray, model: np.ndarray, climate: np.ndarray, persistence: np.ndarray,
               horizons: np.ndarray, tau: float = 0.5) -> list[dict[str, float | int]]:
    result: list[dict[str, float | int]] = []
    for horizon in sorted(np.unique(horizons)):
        selected = horizons == horizon
        model_loss = pinball(y[selected], model[selected], tau)
        climate_loss = pinball(y[selected], climate[selected], tau)
        persistence_loss = pinball(y[selected], persistence[selected], tau)
        result.append({"h": int(horizon), "pinball": model_loss,
                       "skill_vs_climatology": 1 - model_loss / climate_loss if climate_loss else 0.0,
                       "skill_vs_persistence": 1 - model_loss / persistence_loss if persistence_loss else 0.0})
    return result


def freeze_date_error(predicted_day: np.ndarray, observed_day: np.ndarray) -> float:
    return mae_p50(predicted_day, observed_day)


def independent_tail_episodes(y: np.ndarray, prediction: np.ndarray,
                              point_ids: np.ndarray, years: np.ndarray,
                              issue_indices: np.ndarray, horizons: np.ndarray,
                              separation_days: int = 14) -> int:
    """Считает редкие эпизоды, объединяя горизонты и общую ячейку бара Яны."""
    from collections import defaultdict

    groups: dict[tuple[str, int], set[int]] = defaultdict(set)
    for i in np.flatnonzero(np.asarray(y) <= np.asarray(prediction)):
        point_id = str(point_ids[i])
        if point_id == "yana_uedey":
            point_id = "yana_bar"
        groups[(point_id, int(years[i]))].add(int(issue_indices[i]))
    return sum(1 + int(np.count_nonzero(np.diff(sorted(days)) > separation_days))
               for days in groups.values())
