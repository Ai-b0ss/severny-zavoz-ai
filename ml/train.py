"""Обучение прогноза изменения расхода для открытой воды."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.bundle import (apply_depth_calibration, calibrated_quantiles, cdf_below,
                       predict_freeze_up)
from ml.config import (
    ALL_QUANTILES, ARTIFACTS_DIR, CV_TEST_YEARS, DATA_DIR, DECADE_WINDOWS,
    CLASSIFIER_LEARNING_RATE, CLASSIFIER_MAX_DEPTH, CLASSIFIER_TREES,
    DEFAULT_MODEL_THREADS, FAST_MODEL_TREES, FREEZE_FDD_THRESHOLD, H_DAYS,
    DEPTH_ANCHOR_MAX_AGE_DAYS, DEPTH_CALIBRATION_START,
    LIGHTGBM_MIN_CHILD_SAMPLES, LIGHTGBM_NUM_LEAVES,
    MAX_TUNING_TRIALS, MIN_SEASONAL_SKILL, MIN_TUNED_RELATIVE_IMPROVEMENT,
    OPTUNA_TOTAL_TIMEOUT_SECONDS,
    MODEL_TREES, POINTS_DIR,
    QUANTILES, RATING_B_PRIOR, SEASON_RIDGE_ALPHA, SEED, TEST_YEAR,
    TRAIN_DATE_STEP, TUNING_DATE_STEP, FREEZE_RIDGE_ALPHA,
)
from ml.dataset import TrainingRows, build_training_rows
from ml.features import feature_names, fit_context
from ml.metrics import (classification_metrics, coverage, dangerous_miss,
                        fit_depth_corrections, independent_tail_episodes,
                        false_alarm, mae_p50, pinball, skill_by_h)
from ml.models import QuantileModel
from ml.rating import fit_rating, fit_route_ratings, load_bulletin_depths
from ml.series import PointSeries, load_point_series


LOGGER = logging.getLogger(__name__)
TRAIN_JOBS = DEFAULT_MODEL_THREADS
RIVERS = ("Яна", "Индигирка", "Нижняя Тунгуска")
CANDIDATES = ("climatology", "persistence", "linear", "histgbr", "lightgbm", "xgboost", "catboost")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _series() -> dict[str, PointSeries]:
    points = json.loads((DATA_DIR / "hydro_points.json").read_text(encoding="utf-8"))["points"]
    return {point["point_id"]: load_point_series(point["point_id"])
            for point in points if point["role"] in {"segment", "basin"}}


def _contexts(series: dict[str, PointSeries], last_year: int) -> dict[str, dict[str, Any]]:
    return {point_id: fit_context(ps, last_year) for point_id, ps in series.items() if ps.role == "segment"}


def _fit(name: str, rows: TrainingRows, mask: np.ndarray, trees: int,
         params: dict[str, Any] | None = None) -> QuantileModel:
    model = QuantileModel(name, trees=trees, jobs=TRAIN_JOBS, **(params or {}))
    return model.fit(rows.X[mask], rows.y[mask], rows.years[mask])


def _loss(y: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean([pinball(y, prediction[:, i], tau) for i, tau in enumerate(ALL_QUANTILES)]))


def _candidate_validation(series: dict[str, PointSeries], layer: str, step: int,
                          name: str, mode: str, river: str | None,
                          trees: int, params: dict[str, Any] | None = None
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    rivers: list[np.ndarray] = []
    horizons: list[np.ndarray] = []
    for year in (2024, 2025):
        rows = build_training_rows(series, _contexts(series, year - 1), layer, step)
        train = rows.years < year
        validation = rows.years == year
        if river is not None:
            train &= rows.rivers == river
            validation &= rows.rivers == river
        model = _fit(name, rows, train, trees, params)
        predictions.append(model.predict_quantiles(rows.X[validation]))
        targets.append(rows.y[validation])
        rivers.append(rows.rivers[validation])
        horizons.append(rows.horizons[validation])
    return (np.concatenate(predictions), np.concatenate(targets),
            np.concatenate(rivers), np.concatenate(horizons))


def _evaluate_candidates(series: dict[str, PointSeries], trees: int, layer: str,
                         step: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    report: list[dict[str, Any]] = []
    selected: dict[str, dict[str, str]] = {}
    for mode in ("pooled", "by_river"):
        for name in CANDIDATES:
            LOGGER.info("%s candidate=%s mode=%s", layer, name, mode)
            for river in ((None,) if mode == "pooled" else RIVERS):
                try:
                    prediction, all_y, all_rivers, all_horizons = _candidate_validation(
                        series, layer, step, name, mode, river, trees)
                except Exception as error:
                    LOGGER.warning("Не удалось обучить %s: %s", name, error)
                    report.append({"layer": layer, "candidate": name, "mode": mode,
                                   "river": river or "ALL", "error": str(error)})
                    continue
                for target_river in (RIVERS if river is None else (river,)):
                    local = all_rivers == target_river
                    y = all_y[local]
                    pred = prediction[local]
                    report.append({
                        "layer": layer, "candidate": name, "mode": mode, "river": target_river,
                        "n": len(y), "pinball_mean": _loss(y, pred),
                        "pinball_by_quantile": {str(tau): pinball(y, pred[:, i], tau)
                                                for i, tau in enumerate(ALL_QUANTILES)},
                        "coverage": {str(tau): coverage(y, pred[:, i]) for i, tau in enumerate(ALL_QUANTILES)},
                        "pinball_by_h": {str(h): _loss(y[all_horizons[local] == h],
                                                         pred[all_horizons[local] == h])
                                         for h in np.unique(all_horizons[local])},
                    })
    for river in RIVERS:
        candidates = [item for item in report if item.get("river") == river and "pinball_mean" in item]
        best = min(candidates, key=lambda item: item["pinball_mean"])
        climate = next(item for item in candidates if item["candidate"] == "climatology" and item["mode"] == "pooled")
        if layer == "decade" and best["pinball_mean"] >= climate["pinball_mean"]:
            best = climate
        selected[river] = {"name": best["candidate"], "mode": best["mode"]}
    return report, selected


def _tune(series: dict[str, PointSeries], report: list[dict[str, Any]],
          trials: int, trees: int) -> dict[str, Any]:
    if trials <= 0:
        return {"status": "skipped", "trials": []}
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    choices = sorted({item["candidate"] for item in report
                      if item.get("candidate") in {"lightgbm", "xgboost", "catboost", "histgbr"}
                      and "pinball_mean" in item},
                     key=lambda name: min(item["pinball_mean"] for item in report if item.get("candidate") == name))[:2]
    summaries: dict[str, Any] = {}
    deadline = time.monotonic() + OPTUNA_TOTAL_TIMEOUT_SECONDS
    LOGGER.info("Подготовка восьми временных фолдов для Optuna")
    folds: list[tuple[TrainingRows, np.ndarray, np.ndarray]] = []
    for year in range(2016, 2024):
        rows = build_training_rows(series, _contexts(series, year - 1), "daily", 14)
        folds.append((rows, rows.years < year, rows.years == year))
    for name in choices:
        LOGGER.info("Optuna %s, %d trials", name, trials)
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                   pruner=optuna.pruners.MedianPruner(n_startup_trials=1))

        def objective(trial: optuna.Trial) -> float:
            params = {"max_depth": trial.suggest_int("max_depth", 3, 5),
                      "learning_rate": trial.suggest_float("learning_rate", 0.035, 0.12, log=True)}
            losses: list[float] = []
            for fold_index, (rows, train, validation) in enumerate(folds):
                # ASSUMPTION: один поток на trial оставляет 15 ядрам независимые попытки.
                model = QuantileModel(name, trees=min(trees, 30), jobs=1, **params).fit(
                    rows.X[train], rows.y[train], rows.years[train])
                losses.append(_loss(rows.y[validation], model.predict_quantiles(rows.X[validation])))
                trial.report(float(np.mean(losses)), fold_index)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(losses))

        study.optimize(objective, n_trials=trials, n_jobs=min(15, trials),
                       timeout=max(1, deadline - time.monotonic()))
        summaries[name] = {"best_params": study.best_params, "best_value": study.best_value,
                           "trials": [{"number": trial.number, "value": trial.value,
                                       "state": str(trial.state)} for trial in study.trials]}
    return {"status": "complete", "studies": summaries}


def _apply_tuned_selection(series: dict[str, PointSeries], report: list[dict[str, Any]],
                           selected: dict[str, dict[str, Any]], tuned: dict[str, dict[str, Any]],
                           trees: int, layer: str, step: int) -> None:
    for name, params in tuned.items():
        for mode in ("pooled", "by_river"):
            for river in ((None,) if mode == "pooled" else RIVERS):
                prediction, all_y, all_rivers, all_horizons = _candidate_validation(
                    series, layer, step, name, mode, river, trees, params)
                for target_river in (RIVERS if river is None else (river,)):
                    local = all_rivers == target_river
                    score = _loss(all_y[local], prediction[local])
                    report.append({"layer": layer, "candidate": name, "mode": mode,
                                   "river": target_river, "params": params,
                                   "n": int(np.count_nonzero(local)), "pinball_mean": score,
                                   "pinball_by_h": {str(h): _loss(all_y[local & (all_horizons == h)],
                                                                  prediction[local & (all_horizons == h)])
                                                    for h in np.unique(all_horizons[local])}})
                    current = next(item for item in report if item.get("layer") == layer and
                                   item.get("candidate") == selected[target_river]["name"] and
                                   item.get("mode") == selected[target_river]["mode"] and
                                   item.get("river") == target_river and
                                   item.get("params", {}) == selected[target_river].get("params", {}))
                    if score < (1 - MIN_TUNED_RELATIVE_IMPROVEMENT) * current["pinball_mean"]:
                        selected[target_river] = {"name": name, "mode": mode, "params": params}


def _decade_sources(report: list[dict[str, Any]], selected: dict[str, dict[str, Any]]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for river in RIVERS:
        choice = selected[river]
        best = next(item for item in report if item.get("layer") == "decade" and
                    item.get("candidate") == choice["name"] and item.get("mode") == choice["mode"] and
                    item.get("river") == river and item.get("params", {}) == choice.get("params", {}))
        climate = next(item for item in report if item.get("layer") == "decade" and
                       item.get("candidate") == "climatology" and item.get("mode") == "pooled" and
                       item.get("river") == river)
        result[river] = {str(h): "MODEL" if best["pinball_by_h"][str(h)] < climate["pinball_by_h"][str(h)]
                         else "CLIMATOLOGY" for h in range(1, len(DECADE_WINDOWS) + 1)}
    return result


def _candidate_skills(report: list[dict[str, Any]]) -> None:
    for item in report:
        if "pinball_mean" not in item:
            continue
        benchmarks = {}
        for name in ("climatology", "persistence"):
            benchmark = next(row for row in report if row.get("layer") == item["layer"] and
                             row.get("river") == item["river"] and row.get("candidate") == name and
                             row.get("mode") == "pooled" and not row.get("params"))
            benchmarks[name] = 1 - item["pinball_mean"] / benchmark["pinball_mean"]
        item["skill_vs_climatology"] = benchmarks["climatology"]
        item["skill_vs_persistence"] = benchmarks["persistence"]


def _oof(series: dict[str, PointSeries], layer: str, selected: dict[str, dict[str, str]],
         trees: int, step: int, decade_source: dict[str, dict[str, str]] | None = None
         ) -> dict[str, np.ndarray]:
    collected: dict[str, list[np.ndarray]] = defaultdict(list)
    for year in CV_TEST_YEARS:
        LOGGER.info("%s OOF год %d", layer, year)
        rows = build_training_rows(series, _contexts(series, year - 1), layer, step)
        train = rows.years < year
        test = rows.years == year
        cache: dict[tuple[str, str], QuantileModel] = {}
        predictions = np.empty((np.count_nonzero(test), len(ALL_QUANTILES)))
        test_rivers = rows.rivers[test]
        for river in RIVERS:
            choice = selected[river]
            key = (choice["name"], choice["mode"], tuple(sorted(choice.get("params", {}).items())))
            if key not in cache:
                mask = train if choice["mode"] == "pooled" else train & (rows.rivers == river)
                cache[key] = _fit(choice["name"], rows, mask, trees, choice.get("params"))
            local = test_rivers == river
            predictions[local] = cache[key].predict_quantiles(rows.X[test][local])
        if decade_source is not None:
            climate = _fit("climatology", rows, train, trees)
            test_horizons = rows.horizons[test]
            for river in RIVERS:
                for horizon in range(1, len(DECADE_WINDOWS) + 1):
                    if decade_source[river][str(horizon)] == "CLIMATOLOGY":
                        local = (test_rivers == river) & (test_horizons == horizon)
                        predictions[local] = climate.predict_quantiles(rows.X[test][local])
        for key, value in {
            "X": rows.X[test], "y": rows.y[test], "prediction": predictions,
            "years": rows.years[test], "rivers": test_rivers, "point_ids": rows.point_ids[test],
            "issue_indices": rows.issue_indices[test], "horizons": rows.horizons[test],
        }.items():
            collected[key].append(value)
    return {key: np.concatenate(value) for key, value in collected.items()}


def _conformal(oof: dict[str, np.ndarray], layer: str) -> dict[str, dict[str, list[float]]]:
    result: dict[str, dict[str, list[float]]] = {}
    for river in RIVERS:
        result[river] = {}
        for horizon in np.unique(oof["horizons"]):
            mask = (oof["rivers"] == river) & (oof["horizons"] == horizon)
            if not np.any(mask):
                continue
            residual = oof["y"][mask, None] - oof["prediction"][mask]
            result[river][str(int(horizon))] = [float(np.quantile(residual[:, i], tau, method="higher"))
                                                  for i, tau in enumerate(ALL_QUANTILES)]
    return result


def _apply_conformal(data: dict[str, np.ndarray], corrections: dict[str, dict[str, list[float]]]) -> np.ndarray:
    correction = np.array([corrections[river][str(int(h))]
                           for river, h in zip(data["rivers"], data["horizons"])])
    return calibrated_quantiles(data["prediction"], correction)


def _fit_final(rows: TrainingRows, selected: dict[str, dict[str, str]], trees: int) -> dict[str, QuantileModel]:
    result: dict[str, QuantileModel] = {}
    cache: dict[tuple[str, str], QuantileModel] = {}
    train = rows.years <= 2025
    for river in RIVERS:
        choice = selected[river]
        key = (choice["name"], choice["mode"], tuple(sorted(choice.get("params", {}).items())))
        if key not in cache:
            mask = train if choice["mode"] == "pooled" else train & (rows.rivers == river)
            cache[key] = _fit(choice["name"], rows, mask, trees, choice.get("params"))
        result[river] = cache[key]
    return result


def _predict_rows(rows: TrainingRows, models: dict[str, QuantileModel], year_mask: np.ndarray,
                  climate_model: QuantileModel | None = None,
                  decade_source: dict[str, dict[str, str]] | None = None) -> dict[str, np.ndarray]:
    prediction = np.empty((np.count_nonzero(year_mask), len(ALL_QUANTILES)))
    rivers = rows.rivers[year_mask]
    for river in RIVERS:
        local = rivers == river
        prediction[local] = models[river].predict_quantiles(rows.X[year_mask][local])
    if climate_model is not None and decade_source is not None:
        horizons = rows.horizons[year_mask]
        for river in RIVERS:
            for horizon in range(1, len(DECADE_WINDOWS) + 1):
                if decade_source[river][str(horizon)] == "CLIMATOLOGY":
                    local = (rivers == river) & (horizons == horizon)
                    prediction[local] = climate_model.predict_quantiles(rows.X[year_mask][local])
    return {"X": rows.X[year_mask], "y": rows.y[year_mask], "prediction": prediction,
            "years": rows.years[year_mask], "rivers": rivers,
            "point_ids": rows.point_ids[year_mask], "issue_indices": rows.issue_indices[year_mask],
            "horizons": rows.horizons[year_mask]}


def _quantile_metrics(data: dict[str, np.ndarray], prediction: np.ndarray) -> dict[str, Any]:
    y = data["y"]
    return {"n": len(y), "pinball_mean": _loss(y, prediction),
            "pinball_by_quantile": {str(tau): pinball(y, prediction[:, i], tau)
                                    for i, tau in enumerate(ALL_QUANTILES)},
            "coverage": {str(tau): coverage(y, prediction[:, i]) for i, tau in enumerate(ALL_QUANTILES)},
            "mae_p50": mae_p50(y, prediction[:, ALL_QUANTILES.index(0.5)]),
            "independent_tail_episodes": {str(tau): independent_tail_episodes(
                y, prediction[:, ALL_QUANTILES.index(tau)], data["point_ids"],
                data["years"], data["issue_indices"], data["horizons"])
                for tau in (0.01, 0.02)}}


def _metrics_by_river(data: dict[str, np.ndarray], prediction: np.ndarray) -> dict[str, Any]:
    return {river: _quantile_metrics({key: value[data["rivers"] == river]
                                      for key, value in data.items()}, prediction[data["rivers"] == river])
            for river in RIVERS}


def _probability_models(oof: dict[str, np.ndarray], calibrated_oof: np.ndarray,
                        final_rows: TrainingRows) -> tuple[dict[str, Any], dict[str, Any]]:
    from lightgbm import LGBMClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import brier_score_loss

    regions = json.loads((DATA_DIR / "regions_2026.json").read_text())["regions"]
    point_depth = {route["point_id"]: float(route["normal_depth_cm"])
                   for region in regions for node in region["nodes"] for route in node["route"]}

    def expanded(X: np.ndarray, point_ids: np.ndarray, targets: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        normal = np.array([point_depth[point_id] for point_id in point_ids])
        threshold = np.column_stack([np.log(draft / normal) / RATING_B_PRIOR - X[:, 0] for draft in (290, 190)])
        expanded_x = np.repeat(X, 2, axis=0)
        expanded_threshold = threshold.reshape(-1)
        expanded_x = np.column_stack([expanded_x, expanded_threshold])
        label = (np.repeat(targets, 2) < expanded_threshold).astype(int) if targets is not None else None
        return expanded_x, label, expanded_threshold

    X, labels, thresholds = expanded(oof["X"], oof["point_ids"], oof["y"])
    assert labels is not None
    years = np.repeat(oof["years"], 2)
    cdf = np.array([cdf_below(calibrated_oof[i], threshold) for i, threshold in
                    zip(np.repeat(np.arange(len(oof["y"])), 2), thresholds)])
    classifier_oof = np.full(len(labels), np.nan)
    for year in range(2016, 2026):
        LOGGER.info("Вероятность ниже осадки, OOF %d", year)
        train_mask, test_mask = years < year, years == year
        classifier = LGBMClassifier(n_estimators=CLASSIFIER_TREES,
                                    max_depth=CLASSIFIER_MAX_DEPTH, num_leaves=LIGHTGBM_NUM_LEAVES,
                                    learning_rate=CLASSIFIER_LEARNING_RATE,
                                    min_child_samples=LIGHTGBM_MIN_CHILD_SAMPLES,
                                    verbosity=-1, random_state=SEED, n_jobs=TRAIN_JOBS)
        classifier.fit(X[train_mask], labels[train_mask])
        classifier_oof[test_mask] = classifier.predict_proba(X[test_mask])[:, 1]
    fit_mask = (years >= 2016) & (years <= 2023) & np.isfinite(classifier_oof)
    evaluation_mask = (years >= 2024) & (years <= 2025) & np.isfinite(classifier_oof)
    calibrator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    calibrator.fit(classifier_oof[fit_mask], labels[fit_mask])
    calibrated_classifier = calibrator.predict(classifier_oof[evaluation_mask])
    cdf_brier = float(brier_score_loss(labels[evaluation_mask], cdf[evaluation_mask]))
    classifier_brier = float(brier_score_loss(labels[evaluation_mask], calibrated_classifier))
    method = "lightgbm_classifier" if classifier_brier < cdf_brier else "quantile_cdf"
    final_mask = final_rows.years <= 2025
    final_X, final_y, _ = expanded(final_rows.X[final_mask], final_rows.point_ids[final_mask], final_rows.y[final_mask])
    assert final_y is not None
    final_classifier = LGBMClassifier(n_estimators=CLASSIFIER_TREES,
                                      max_depth=CLASSIFIER_MAX_DEPTH, num_leaves=LIGHTGBM_NUM_LEAVES,
                                      learning_rate=CLASSIFIER_LEARNING_RATE,
                                      min_child_samples=LIGHTGBM_MIN_CHILD_SAMPLES,
                                      verbosity=-1, random_state=SEED, n_jobs=TRAIN_JOBS)
    final_classifier.fit(final_X, final_y)
    return {"method": method, "cdf_brier_2024_2025": cdf_brier,
            "classifier_brier_2024_2025": classifier_brier,
            "cdf_metrics_2024_2025": classification_metrics(labels[evaluation_mask], cdf[evaluation_mask]),
            "classifier_metrics_2024_2025": classification_metrics(labels[evaluation_mask], calibrated_classifier),
            "event_rate_2024_2025": float(np.mean(labels[evaluation_mask])),
            "n": int(np.count_nonzero(evaluation_mask))}, {
                "classifier": final_classifier, "isotonic": calibrator, "normal_depth_by_point": point_depth}


def _bulletin_records(data: dict[str, np.ndarray], prediction: np.ndarray,
                      series: dict[str, PointSeries], ratings: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    bulletin = load_bulletin_depths()
    routes = {route["segment_id"]: route for region in json.loads((DATA_DIR / "regions_2026.json").read_text())["regions"]
              for node in region["nodes"] for route in node["route"]}
    by_point = {route["point_id"]: (segment_id, route) for segment_id, route in routes.items()
                if route.get("bulletin_section")}
    official: dict[tuple[str, str], list[tuple[str, str, str, float]]] = defaultdict(list)
    with (DATA_DIR / "raw_cache" / "lena_bulletins" / "decade_forecast_2026.csv").open(encoding="utf-8") as handle:
        import csv
        for row in csv.DictReader(handle):
            if row["kind"] == "depth" and row.get("value_cm"):
                official[(row["river"], row["post_or_section"])].append(
                    (row["issue_date"], row["decade_start"], row["decade_end"], float(row["value_cm"])))
    records: list[dict[str, Any]] = []
    for i, point_id in enumerate(data["point_ids"]):
        if point_id not in by_point:
            continue
        segment_id, route = by_point[point_id]
        ps = series[point_id]
        issue_idx, horizon = int(data["issue_indices"][i]), int(data["horizons"][i])
        issue_day = str(ps.dates[issue_idx])
        if issue_day < "2026-06-01" or issue_day > "2026-09-30":
            continue
        target_day = str(ps.dates[issue_idx + horizon])
        key = (target_day, ps.river, route["bulletin_section"])
        if key not in bulletin:
            continue
        anchor = next((bulletin[(str(ps.dates[j]), ps.river, route["bulletin_section"])]
                       for j in range(issue_idx, max(-1, issue_idx - DEPTH_ANCHOR_MAX_AGE_DAYS - 1), -1)
                       if (str(ps.dates[j]), ps.river, route["bulletin_section"]) in bulletin), None)
        if anchor is None:
            continue
        rating = ratings[segment_id]
        effective_rating = rating["prior"] if rating["available_from"] and issue_day < rating["available_from"] else rating
        predicted = anchor * np.exp(effective_rating["b"] * prediction[i])
        official_values = [(released, start, end, value)
                           for released, start, end, value in official.get((ps.river, route["bulletin_section"]), [])
                           if released <= issue_day and start <= target_day <= end]
        latest_official = max(official_values, key=lambda value: value[0]) if official_values else None
        records.append({"point_id": point_id, "segment_id": segment_id, "horizon": horizon,
                        "issue_date": issue_day, "target_date": target_day,
                        "actual_cm": bulletin[key], "predicted_cm": predicted,
                        "anchor_cm": anchor, "log_ratio_quantiles": prediction[i],
                        "official_cm": latest_official[3] if latest_official else None,
                        "official_window": latest_official[1:3] if latest_official else None})
    return records


def _bulletin_test(records: list[dict[str, Any]],
                   calibration: dict[str, Any] | None = None) -> dict[str, Any]:
    if not records:
        return {"n": 0, "error": "Нет пар прогноза и бюллетеня"}
    actual = np.array([record["actual_cm"] for record in records])
    baseline = np.stack([record["predicted_cm"] for record in records])
    if calibration is not None:
        calibrated = np.stack([apply_depth_calibration(
            {"depth_calibration_enabled": True, "depth_calibration": calibration}, record["predicted_cm"], record["horizon"],
            record["issue_date"], "yakutia") for record in records])
    else:
        calibrated = baseline.copy()
    records = [{**record, "predicted_cm": calibrated[i], "baseline_predicted_cm": baseline[i]}
               for i, record in enumerate(records)]
    predicted = calibrated
    anchor = np.array([record["anchor_cm"] for record in records])
    result = {"n": len(records), **_depth_metric_set(actual, predicted, anchor)}
    holdout = np.array([record["issue_date"] >= "2026-08-01" for record in records])
    train_mask = ~holdout & np.array([record["target_date"] <= "2026-07-31" for record in records])
    result["calibration_june_july"] = {"n": int(np.count_nonzero(train_mask)),
        **_depth_metric_set(actual[train_mask], predicted[train_mask], anchor[train_mask])}
    result["holdout_august_september"] = {"n": int(np.count_nonzero(holdout)),
        **_depth_metric_set(actual[holdout], predicted[holdout], anchor[holdout])}
    result["holdout_before"] = {"n": int(np.count_nonzero(holdout)),
        **_depth_metric_set(actual[holdout], baseline[holdout], anchor[holdout])}
    official_groups: dict[tuple[str, str, str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["official_window"]:
            start_day, end_day = record["official_window"]
            official_groups[(record["point_id"], record["issue_date"], start_day,
                             end_day, record["official_cm"])].append(record)
    comparable_windows: list[tuple[float, float, float, float]] = []
    for (point_id, issue_day, start_day, end_day, official_cm), observations in official_groups.items():
        first_future_day = max(date.fromisoformat(start_day), date.fromisoformat(issue_day) + timedelta(days=1))
        expected_days = (date.fromisoformat(end_day) - first_future_day).days + 1
        if expected_days <= 0 or len({record["target_date"] for record in observations}) != expected_days:
            continue
        comparable_windows.append((min(record["actual_cm"] for record in observations),
                                   min(record["predicted_cm"][ALL_QUANTILES.index(0.5)] for record in observations),
                                   min(record["baseline_predicted_cm"][ALL_QUANTILES.index(0.5)] for record in observations),
                                   official_cm))
    result["official_decade"] = {"n_windows": len(comparable_windows),
                                  "model_mae_cm": float(np.mean([abs(actual_min - model_min)
                                                                 for actual_min, model_min, _, _ in comparable_windows]))
                                  if comparable_windows else None,
                                  "before_mae_cm": float(np.mean([abs(actual_min - before_min)
                                                                   for actual_min, _, before_min, _ in comparable_windows]))
                                  if comparable_windows else None,
                                  "official_mae_cm": float(np.mean([abs(actual_min - official_min)
                                                                    for actual_min, _, _, official_min in comparable_windows]))
                                  if comparable_windows else None,
                                  "comparison": "минимум по полным наблюдаемым оставшимся дням декады"}
    storm = [record for record in records if record["point_id"] == "yana_bar"
             and "2026-08-25" <= record["target_date"] <= "2026-09-10"]
    if storm:
        storm_actual = np.array([record["actual_cm"] for record in storm])
        storm_anchor = np.array([record["anchor_cm"] for record in storm])
        result["yana_bar_storm"] = {"n": len(storm),
            "after": _depth_metric_set(storm_actual, np.stack([record["predicted_cm"] for record in storm]), storm_anchor),
            "before": _depth_metric_set(storm_actual, np.stack([record["baseline_predicted_cm"] for record in storm]), storm_anchor)}
    else:
        result["yana_bar_storm"] = {"n": 0}
    return result


def _depth_metric_set(actual: np.ndarray, predicted: np.ndarray, anchor: np.ndarray) -> dict[str, Any]:
    if not len(actual):
        return {"mae_p50_cm": None, "persistence_mae_cm": None, "pinball": {}, "coverage": {}, "drafts": {}}
    p05 = predicted[:, ALL_QUANTILES.index(0.05)]
    return {"mae_p50_cm": mae_p50(actual, predicted[:, ALL_QUANTILES.index(0.5)]),
            "persistence_mae_cm": mae_p50(actual, anchor),
            "pinball": {str(tau): pinball(actual, predicted[:, ALL_QUANTILES.index(tau)], tau) for tau in QUANTILES},
            "coverage": {str(tau): coverage(actual, predicted[:, ALL_QUANTILES.index(tau)]) for tau in QUANTILES},
            "drafts": {str(draft): {"dangerous_miss_rate": dangerous_miss(actual, p05, draft),
                                     "false_alarm_rate": false_alarm(actual, p05, draft)} for draft in (290, 190)}}


def _select_rating_exponents(ratings: dict[str, dict[str, Any]], records: list[dict[str, Any]],
                             series: dict[str, PointSeries]) -> None:
    bulletin = load_bulletin_depths()
    for segment_id, rating in ratings.items():
        calibration = [record for record in records if record["segment_id"] == segment_id
                       and record["target_date"] <= "2026-07-31"]
        fitted_b = float(rating["b"])
        prior_b = float(rating["prior"]["b"])
        scores: dict[str, float] = {}
        if calibration:
            candidate_errors: dict[str, list[float]] = {"anchor": [], "prior": []}
            if rating["n"] >= 5:
                candidate_errors["rolling_fit"] = []
            ps = series[rating["point_id"]]
            for record in calibration:
                issue_day = record["issue_date"]
                earlier = [(day, depth) for (day, river, section), depth in bulletin.items()
                           if river == ps.river and section == rating["bulletin_section"]
                           and "2026-06-01" <= day <= issue_day]
                earlier.sort()
                valid = [(depth, float(ps.q[ps.index_for(day)])) for day, depth in earlier
                         if np.isfinite(ps.q[ps.index_for(day)]) and ps.q[ps.index_for(day)] >= 1]
                rolling_b = (fit_rating(np.array([depth for depth, _ in valid]),
                                        np.array([q for _, q in valid]))["b"]
                             if len(valid) >= 5 else prior_b)
                candidates = {"anchor": 0.0, "prior": prior_b}
                if "rolling_fit" in candidate_errors:
                    candidates["rolling_fit"] = float(rolling_b)
                for name, b in candidates.items():
                    predicted = record["anchor_cm"] * np.exp(b * record["log_ratio_quantiles"])
                    candidate_errors[name].append(float(np.mean([
                        max(tau * (record["actual_cm"] - predicted[ALL_QUANTILES.index(tau)]),
                            (tau - 1) * (record["actual_cm"] - predicted[ALL_QUANTILES.index(tau)]))
                        for tau in QUANTILES])))
            scores = {name: float(np.mean(errors)) for name, errors in candidate_errors.items()}
            selected = min(scores, key=scores.get)
            rating["b"] = {"anchor": 0.0, "rolling_fit": fitted_b, "prior": prior_b}[selected]
            rating["available_from"] = DEPTH_CALIBRATION_START
            reason = "minimum_rolling_origin_pinball_june_july"
        else:
            selected = "prior"
            reason = "no_exact_calibration_pairs"
        rating["b_selection"] = {"selected": selected, "scores": scores, "n": len(calibration),
                                  "b_fit_full_june_july": fitted_b if rating["n"] >= 5 else None,
                                  "reason": reason}


def _decade_calibration_residuals(data: dict[str, np.ndarray], prediction: np.ndarray,
                                  series: dict[str, PointSeries], ratings: dict[str, dict[str, Any]]
                                  ) -> dict[tuple[int, int], np.ndarray]:
    bulletin = load_bulletin_depths()
    by_point = {rating["point_id"]: rating for rating in ratings.values() if rating["bulletin_section"]}
    residuals: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    for i, point_id in enumerate(data["point_ids"]):
        rating = by_point.get(point_id)
        if rating is None:
            continue
        ps = series[point_id]
        issue_idx = int(data["issue_indices"][i])
        issue_day = str(ps.dates[issue_idx])
        window = DECADE_WINDOWS[int(data["horizons"][i]) - 1]
        if not "2026-06-01" <= issue_day <= "2026-07-31" or str(ps.dates[issue_idx + window[1]]) > "2026-07-31":
            continue
        section = rating["bulletin_section"]
        anchor = next((bulletin[(str(ps.dates[j]), ps.river, section)]
                       for j in range(issue_idx, max(-1, issue_idx - DEPTH_ANCHOR_MAX_AGE_DAYS - 1), -1)
                       if (str(ps.dates[j]), ps.river, section) in bulletin), None)
        if anchor is None:
            continue
        target_days = [str(ps.dates[issue_idx + offset]) for offset in range(window[0], window[1] + 1)]
        if any((day, ps.river, section) not in bulletin for day in target_days):
            continue
        observed_min = min(bulletin[(day, ps.river, section)] for day in target_days)
        predicted = anchor * np.exp(float(rating["prior"]["b"]) * prediction[i])
        residuals[window].append(np.log(observed_min) - np.log(predicted))
    return {window: np.stack(values) for window, values in residuals.items()}


def _freeze_and_season(series: dict[str, PointSeries]) -> tuple[dict[str, Any], dict[str, Any]]:
    from sklearn.linear_model import Ridge

    freeze: dict[str, Any] = {}
    seasonal: dict[str, Any] = {}
    proxy_points = {"Яна": "yana_kuyginsky", "Индигирка": "indigirka_sypnoy",
                    "Нижняя Тунгуска": "evenkia_tura_reach"}
    for river in RIVERS:
        ps = series[proxy_points[river]]
        freeze_dates: dict[int, int] = {}
        freeze_calendar_doy: dict[int, int] = {}
        annual_volume: dict[int, float] = {}
        freeze_features: dict[int, list[float]] = {}
        for year in range(1997, 2027):
            days = np.flatnonzero((ps.years == year) & (ps.dates.astype(str) >= f"{year}-09-01") &
                                  (ps.dates.astype(str) <= f"{year}-11-30"))
            if len(days):
                fdd = np.cumsum(np.maximum(-np.nan_to_num(ps.temperature[days]), 0))
                reached = np.flatnonzero(fdd >= FREEZE_FDD_THRESHOLD)
                if len(reached):
                    freeze_idx = int(days[reached[0]])
                    freeze_dates[year] = int(ps.day_of_year[freeze_idx])
                    observed = date.fromisoformat(str(ps.dates[freeze_idx]))
                    freeze_calendar_doy[year] = date(2026, observed.month, observed.day).timetuple().tm_yday
            summer = (ps.years == year) & (ps.dates.astype(str) >= f"{year}-05-01") & (ps.dates.astype(str) <= f"{year}-07-31")
            if np.any(summer):
                annual_volume[year] = float(np.nansum(ps.q[summer]))
            july = (ps.years == year) & (ps.dates.astype(str) >= f"{year}-07-01") & (ps.dates.astype(str) <= f"{year}-07-31")
            if np.any(july):
                freeze_features[year] = [float(np.nanmean(ps.temperature[july])),
                                         float(np.nanmean(np.log(np.maximum(ps.q[july], 1))))]
        years = np.array([year for year in freeze_dates if year <= 2025])
        values = np.array([freeze_dates[year] for year in years])
        loyo = [abs(freeze_dates[year] - np.median([freeze_dates[other] for other in years if other != year])) for year in years]
        X = np.array([freeze_features[year] for year in years])
        model_errors = []
        for i in range(len(years)):
            train = np.arange(len(years)) != i
            model = Ridge(alpha=FREEZE_RIDGE_ALPHA).fit(X[train], values[train])
            model_errors.append(abs(float(model.predict(X[i:i + 1])[0]) - values[i]))
        selected_model = Ridge(alpha=FREEZE_RIDGE_ALPHA).fit(X, values)
        model_mae, climate_mae = float(np.mean(model_errors)), float(np.mean(loyo))
        source = "MODEL" if model_mae < climate_mae else "CLIMATOLOGY"
        prediction_2026 = float(selected_model.predict([freeze_features[2026]])[0]) if source == "MODEL" else float(np.median(values))
        freeze[river] = {"source": source, "proxy": f"FDD_since_September_{FREEZE_FDD_THRESHOLD:g}",
                         "fdd_threshold": FREEZE_FDD_THRESHOLD,
                         "historical_freeze_doy": [freeze_calendar_doy[year] for year in years],
                         "historical_years": years.tolist(),
                         "proxy_point_id": ps.point_id, "median_doy": float(np.median(values)),
                         "loyo_mae_days": climate_mae, "model_loyo_mae_days": model_mae,
                         "model_coefficients": selected_model.coef_.tolist(),
                         "model_intercept": float(selected_model.intercept_),
                         "forecast_2026_doy": prediction_2026,
                         "observed_2026_doy": freeze_dates.get(2026),
                         "test_2026_error_days": abs(freeze_dates[2026] - prediction_2026) if 2026 in freeze_dates else None}
        train_volumes = np.array([annual_volume[year] for year in range(1997, 2026)])
        lower, upper = np.quantile(train_volumes, [1 / 3, 2 / 3])
        value_2026 = annual_volume.get(2026)
        basins = [point for point in series.values() if point.role == "basin" and point.river == river]
        annual_features: dict[int, list[float]] = {}
        for year in range(1998, 2027):
            snow_values: list[float] = []
            precipitation_values: list[float] = []
            temperature_values: list[float] = []
            for basin in basins:
                spring = (basin.dates.astype(str) >= f"{year}-04-10") & (basin.dates.astype(str) <= f"{year}-04-15")
                winter = (basin.dates.astype(str) >= f"{year - 1}-11-01") & (basin.dates.astype(str) <= f"{year}-03-31")
                march_april = (basin.dates.astype(str) >= f"{year}-03-01") & (basin.dates.astype(str) <= f"{year}-04-15")
                snow_values.extend(basin.snow_depth[spring & np.isfinite(basin.snow_depth)].tolist())
                precipitation_values.append(float(np.nansum(basin.precipitation[winter])))
                temperature_values.append(float(np.nanmean(basin.temperature[march_april])))
            previous_autumn = (ps.dates.astype(str) >= f"{year - 1}-09-01") & (ps.dates.astype(str) <= f"{year - 1}-10-31")
            annual_features[year] = [float(np.mean(snow_values)) if snow_values else 0.0,
                                     float(np.mean(precipitation_values)), float(np.mean(temperature_values)),
                                     float(np.nanmedian(np.log(np.maximum(ps.q[previous_autumn], 1))))]
        season_years = np.arange(1998, 2026)
        season_X = np.array([annual_features[year] for year in season_years])
        season_y = np.array([annual_volume[year] for year in season_years])
        feature_mean = season_X.mean(axis=0)
        feature_std = np.maximum(season_X.std(axis=0), 0.01)
        season_X = (season_X - feature_mean) / feature_std
        season_model_errors: list[float] = []
        season_climate_errors: list[float] = []
        for i in range(len(season_years)):
            train = np.arange(len(season_years)) != i
            model = Ridge(alpha=SEASON_RIDGE_ALPHA).fit(season_X[train], season_y[train])
            season_model_errors.append(abs(float(model.predict(season_X[i:i + 1])[0]) - season_y[i]))
            season_climate_errors.append(abs(float(np.median(season_y[train])) - season_y[i]))
        selected_season = Ridge(alpha=SEASON_RIDGE_ALPHA).fit(season_X, season_y)
        seasonal_model_mae = float(np.mean(season_model_errors))
        seasonal_climate_mae = float(np.mean(season_climate_errors))
        season_source = "MODEL" if seasonal_model_mae < (1 - MIN_SEASONAL_SKILL) * seasonal_climate_mae else "CLIMATOLOGY"
        forecast_2026 = (float(selected_season.predict([(np.array(annual_features[2026]) - feature_mean) / feature_std])[0])
                         if season_source == "MODEL" else float(np.median(season_y)))
        q_reference = float(np.nanmedian(ps.q[(ps.years >= 1997) & (ps.years <= 2025) &
                                               (ps.dates.astype(str) >= "1997-05-01")]))
        normal_depth = next(float(route["normal_depth_cm"]) for region in json.loads(
            (DATA_DIR / "regions_2026.json").read_text())["regions"] for node in region["nodes"]
            for route in node["route"] if route["point_id"] == ps.point_id)
        navigable: dict[int, dict[str, int]] = {}
        recession_days: dict[int, int] = {}
        for year in range(1997, 2027):
            season_mask = (ps.dates.astype(str) >= f"{year}-05-01") & (ps.dates.astype(str) <= f"{year}-10-31")
            depth = normal_depth * (np.maximum(ps.q[season_mask], 0) / q_reference) ** RATING_B_PRIOR
            navigable[year] = {"std": int(np.count_nonzero(depth >= 290)),
                               "lighter": int(np.count_nonzero(depth >= 190))}
            peak = int(np.nanargmax(depth))
            recession = next((index for index in range(peak + 1, max(peak + 1, len(depth) - 6))
                              if np.all(depth[index:index + 7] < 290)), len(depth) - 1)
            recession_days[year] = int(ps.day_of_year[np.flatnonzero(season_mask)[recession]])
        seasonal[river] = {"source": season_source, "issue_mmdd": "04-15",
                           "volume_tercile_thresholds": [lower, upper], "volume_2026": value_2026,
                           "forecast_volume_2026": forecast_2026,
                           "class_2026": "low" if forecast_2026 < lower else "high" if forecast_2026 > upper else "normal",
                           "model_loyo_mae_volume": seasonal_model_mae,
                           "climatology_loyo_mae_volume": seasonal_climate_mae,
                           "model_coefficients": selected_season.coef_.tolist(),
                           "model_intercept": float(selected_season.intercept_),
                           "feature_mean": feature_mean.tolist(), "feature_std": feature_std.tolist(),
                           "navigable_days_std": {str(tau): float(np.quantile([navigable[year]["std"] for year in range(1997, 2026)], tau))
                                                  for tau in (0.1, 0.5, 0.9)},
                           "navigable_days_lighter": {str(tau): float(np.quantile([navigable[year]["lighter"] for year in range(1997, 2026)], tau))
                                                      for tau in (0.1, 0.5, 0.9)},
                           "actual_navigable_days_2026": navigable[2026],
                           "navigable_days_source": "CLIMATOLOGY",
                           "recession_date_doy": {str(tau): float(np.quantile([recession_days[year] for year in range(1997, 2026)], tau))
                                                  for tau in (0.1, 0.5, 0.9)},
                           "recession_source": "CLIMATOLOGY",
                           "actual_recession_doy_2026": recession_days[2026]}
    return freeze, seasonal


def _bar_wind_check(series: dict[str, PointSeries], ratings: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from scipy.stats import pearsonr

    depths = load_bulletin_depths()
    bars = {"yana_bar_cut": ("yana_bar", "Яна", "Уэдей – залив Янский"),
            "indigirka_bar_cut": ("indigirka_bar", "Индигирка", "в/п Немков – Восточно-Сибирское море")}
    report: dict[str, Any] = {}
    for segment_id, (point_id, river, section) in bars.items():
        ps = series[point_id]
        wind: list[float] = []
        residual: list[float] = []
        for (day, observed_river, observed_section), anchor in depths.items():
            if observed_river != river or observed_section != section or not "2026-06-01" <= day <= "2026-07-30":
                continue
            idx = ps.index_for(day)
            actual = depths.get((str(ps.dates[idx + 1]), river, section))
            if actual is None or not np.isfinite(ps.wind[idx]) or not np.isfinite(ps.wind_direction[idx]):
                continue
            log_ratio = float(np.log(ps.q[idx + 1] / ps.q[idx]))
            baseline = anchor * np.exp(ratings[segment_id]["b"] * log_ratio)
            wind.append(float(ps.wind[idx] * np.cos(np.deg2rad(ps.wind_direction[idx]))))
            residual.append(float(actual - baseline))
        if len(wind) >= 5 and np.std(wind) > 0:
            correlation, p_value = pearsonr(wind, residual)
            report[segment_id] = {"n": len(wind), "correlation": float(correlation),
                                  "p_value": float(p_value),
                                  "wind_correction_applied": bool(p_value < 0.05)}
        else:
            report[segment_id] = {"n": len(wind), "correlation": None,
                                  "p_value": None, "wind_correction_applied": False}
    return report


def _depth_climatology(series: dict[str, PointSeries], ratings: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_point: dict[str, dict[str, Any]] = {}
    for rating in ratings.values():
        point_id = rating["point_id"]
        if point_id in by_point:
            continue
        ps = series[point_id]
        prior = rating["prior"]
        train = (ps.years >= 1997) & (ps.years <= 2025) & np.isfinite(ps.q) & (ps.q >= 1)
        depth = prior["h_ref_cm"] * (ps.q / prior["q_ref_m3s"]) ** prior["b"]
        curves: dict[str, dict[str, float]] = {}
        for day_of_year in range(1, 367):
            distance = np.minimum(abs(ps.day_of_year - day_of_year),
                                  366 - abs(ps.day_of_year - day_of_year))
            values = depth[train & (distance <= 15)]
            if len(values) == 0:
                values = depth[train]
            curves[str(day_of_year)] = {str(tau): float(np.quantile(values, tau))
                                        for tau in (0.05, 0.5)}
        by_point[point_id] = curves
    return by_point


def main() -> None:
    global TRAIN_JOBS
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--optuna-trials", type=int, default=4)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    TRAIN_JOBS = DEFAULT_MODEL_THREADS if args.jobs == -1 else max(1, args.jobs)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = time.monotonic()
    np.random.seed(SEED)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    series = _series()
    LOGGER.info("Загружено %d рядов", len(series))
    ratings = fit_route_ratings(series)
    trees = FAST_MODEL_TREES if args.fast else MODEL_TREES
    step = TUNING_DATE_STEP if not args.fast else 14
    contexts_2025 = _contexts(series, 2025)
    selected: dict[str, dict[str, dict[str, str]]] = {}
    candidate_reports: list[dict[str, Any]] = []
    for layer in ("daily", "decade"):
        LOGGER.info("Сравнение кандидатов: %s", layer)
        report, selected[layer] = _evaluate_candidates(series, trees, layer, step)
        candidate_reports.extend(report)
    tuning = _tune(series, candidate_reports, 0 if args.fast else min(args.optuna_trials, MAX_TUNING_TRIALS), trees)
    _write_json(ARTIFACTS_DIR / "optuna_study_summary.json", tuning)
    untuned_selected = copy.deepcopy(selected)
    if tuning.get("status") == "complete":
        tuning_dir = ARTIFACTS_DIR / "optuna_tuning"
        tuning_dir.mkdir(exist_ok=True)
        tuned = {name: result["best_params"] for name, result in tuning["studies"].items()}
        _write_json(tuning_dir / "best_params.json", tuned)
        _apply_tuned_selection(series, candidate_reports,
                               selected["daily"], tuned, trees, "daily", step)
        _apply_tuned_selection(series, candidate_reports,
                               selected["decade"], tuned, trees, "decade", step)
    decade_source = _decade_sources(candidate_reports, selected["decade"])
    untuned_decade_source = _decade_sources(candidate_reports, untuned_selected["decade"])
    _candidate_skills(candidate_reports)
    selection_guard: dict[str, Any] = {}
    models: dict[str, dict[str, QuantileModel]] = {}
    conformal: dict[str, Any] = {}
    evaluation: dict[str, Any] = {}
    saved_predictions: dict[str, np.ndarray] = {}
    test_data_by_layer: dict[str, dict[str, np.ndarray]] = {}
    test_predictions_by_layer: dict[str, np.ndarray] = {}
    probability_model: dict[str, Any] = {}
    decade_climate_model: QuantileModel | None = None
    for layer in ("daily", "decade"):
        LOGGER.info("OOF и финальное обучение: %s", layer)
        source = decade_source if layer == "decade" else None
        oof_step = TRAIN_DATE_STEP if not args.fast else 7
        oof = _oof(series, layer, selected[layer], trees, oof_step, source)
        if selected[layer] != untuned_selected[layer]:
            # Принятие параметров Optuna по 2024–2025 переобучалось (T05b): проверяем по всему OOF 2012–2025
            # (сырой pinball до conformal; 2026 не используется) и оставляем лучшее по каждой реке.
            untuned_source = untuned_decade_source if layer == "decade" else None
            oof_untuned = _oof(series, layer, untuned_selected[layer], trees, oof_step, untuned_source)
            guard: dict[str, Any] = {}
            for river in RIVERS:
                local = oof["rivers"] == river
                tuned_loss = _loss(oof["y"][local], oof["prediction"][local])
                untuned_loss = _loss(oof_untuned["y"][local], oof_untuned["prediction"][local])
                keep_tuned = tuned_loss < untuned_loss
                guard[river] = {"tuned": selected[layer][river], "untuned": untuned_selected[layer][river],
                                "oof_2012_2025_raw_pinball_tuned": tuned_loss,
                                "oof_2012_2025_raw_pinball_untuned": untuned_loss,
                                "chosen": "tuned" if keep_tuned else "untuned"}
                if not keep_tuned:
                    oof["prediction"][local] = oof_untuned["prediction"][local]
                    selected[layer][river] = untuned_selected[layer][river]
                    if layer == "decade":
                        decade_source[river] = untuned_decade_source[river]
            selection_guard[layer] = guard
            LOGGER.info("Проверка выбора по OOF 2012–2025 (%s): %s", layer,
                        {river: item["chosen"] for river, item in guard.items()})
        corrections = _conformal(oof, layer)
        conformal[layer] = corrections
        calibrated_oof = _apply_conformal(oof, corrections)
        final_rows = build_training_rows(series, contexts_2025, layer, TRAIN_DATE_STEP if not args.fast else 7)
        models[layer] = _fit_final(final_rows, selected[layer], trees)
        if layer == "decade":
            decade_climate_model = _fit("climatology", final_rows, final_rows.years <= 2025, trees)
        train = _predict_rows(final_rows, models[layer], final_rows.years <= 2025,
                              decade_climate_model if layer == "decade" else None, source)
        test_rows = build_training_rows(series, contexts_2025, layer, 1)
        test = _predict_rows(test_rows, models[layer], test_rows.years == TEST_YEAR,
                             decade_climate_model if layer == "decade" else None, source)
        calibrated_test = _apply_conformal(test, corrections)
        test_data_by_layer[layer] = test
        test_predictions_by_layer[layer] = calibrated_test
        evaluation[layer] = {"cv_2012_2025": _quantile_metrics(oof, calibrated_oof),
                             "test_2026_glofas": _quantile_metrics(test, calibrated_test),
                             "train": _quantile_metrics(train, _apply_conformal(train, corrections)),
                             "cv_by_river": _metrics_by_river(oof, calibrated_oof),
                             "test_2026_by_river": _metrics_by_river(test, calibrated_test)}
        saved_predictions[f"{layer}_train_y"] = train["y"].astype("float32")
        saved_predictions[f"{layer}_train_pred"] = _apply_conformal(train, corrections).astype("float32")
        saved_predictions[f"{layer}_test_y"] = test["y"].astype("float32")
        saved_predictions[f"{layer}_test_pred"] = calibrated_test.astype("float32")
        for split_name, split_data in (("train", train), ("test", test)):
            for metadata_name in ("point_ids", "issue_indices", "horizons", "years"):
                saved_predictions[f"{layer}_{split_name}_{metadata_name}"] = split_data[metadata_name]
        if layer == "daily":
            probability_report, probability_model = _probability_models(oof, calibrated_oof, final_rows)
            evaluation[layer]["probability"] = probability_report
            p50 = ALL_QUANTILES.index(0.5)
            climate = QuantileModel("climatology").fit(final_rows.X[final_rows.years <= 2025], final_rows.y[final_rows.years <= 2025])
            persistence = QuantileModel("persistence").fit(final_rows.X[final_rows.years <= 2025], final_rows.y[final_rows.years <= 2025])
            evaluation[layer]["skill_by_h"] = skill_by_h(test["y"], calibrated_test[:, p50],
                climate.predict_quantiles(test["X"])[:, p50], persistence.predict_quantiles(test["X"])[:, p50], test["horizons"])
    LOGGER.info("Выбор показателей кривых и калибровка глубины по июню–июлю 2026")
    daily_records = _bulletin_records(test_data_by_layer["daily"], test_predictions_by_layer["daily"], series, ratings)
    _select_rating_exponents(ratings, daily_records, series)
    _write_json(ARTIFACTS_DIR / "rating_curves.json", ratings)
    daily_records = _bulletin_records(test_data_by_layer["daily"], test_predictions_by_layer["daily"], series, ratings)
    calibration_records = [record for record in daily_records if "2026-06-01" <= record["issue_date"] <= "2026-07-31"
                           and record["target_date"] <= "2026-07-31"]
    decade_residuals = _decade_calibration_residuals(
        test_data_by_layer["decade"], test_predictions_by_layer["decade"], series, ratings)
    depth_calibration = fit_depth_corrections(
        np.array([record["actual_cm"] for record in calibration_records]),
        np.stack([record["predicted_cm"] for record in calibration_records]),
        np.array([record["horizon"] for record in calibration_records]), decade_residuals)
    LOGGER.info("Независимая проверка глубины на августе–сентябре 2026")
    # Рабочий бандл калибровку глубины не применяет (F28) → главная метрика — без неё;
    # вариант с калибровкой сохраняется как отрицательный эксперимент.
    evaluation["daily"]["bulletin_2026"] = _bulletin_test(daily_records, None)
    evaluation["daily"]["bulletin_2026_depth_calibration_experiment"] = _bulletin_test(daily_records, depth_calibration)
    np.savez_compressed(ARTIFACTS_DIR / "predictions_train_test_v3.npz", **saved_predictions)
    freeze, seasonal = _freeze_and_season(series)
    freeze_checks: dict[str, Any] = {}
    for river, details in freeze.items():
        ps = series[details["proxy_point_id"]]
        freeze_checks[river] = {day: predict_freeze_up({"freeze": freeze}, ps.point_id,
                            ps.index_for(day), ps) for day in ("2026-09-01", "2026-09-15", "2026-10-01")}
    wind_check = _bar_wind_check(series, ratings)
    depth_climatology = _depth_climatology(series, ratings)
    import sklearn, lightgbm, xgboost, catboost, optuna
    library_versions = {"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                        "xgboost": xgboost.__version__, "catboost": catboost.__version__,
                        "optuna": optuna.__version__}
    bundle = {"schema_version": "3.0", "seed": SEED, "all_quantiles": ALL_QUANTILES,
              "feature_names": feature_names(), "contexts": contexts_2025,
              "models": models, "conformal": conformal, "selected": selected,
              "decade_source": decade_source, "decade_climatology_model": decade_climate_model,
              "ratings": ratings, "freeze": freeze, "seasonal": seasonal,
              "depth_calibration": depth_calibration,
              "depth_calibration_enabled": False,
              "depth_calibration_source": "yakutia_bulletins_transfer",
              "metadata": {"depth_calibration": "disabled: failed independent Aug-Sep 2026 validation (T05b)",
                           "depth_calibration_source": "yakutia_bulletins_transfer"},
              "depth_climatology": depth_climatology,
              "library_versions": library_versions,
              "probability_method": evaluation["daily"]["probability"]["method"],
              "probability_model": probability_model}
    bundle_path = ARTIFACTS_DIR / "forecast_bundle_v3.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    manifest = {"seed": SEED, "training_seconds": time.monotonic() - start,
                "bundle_bytes": bundle_path.stat().st_size, "selected": selected,
                "versions": library_versions,
                "data_sha256": {str(path.relative_to(DATA_DIR)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in (sorted(POINTS_DIR.glob("*.csv")) +
                                             sorted((DATA_DIR / "raw_cache" / "lena_bulletins").glob("*.csv")) +
                                             [DATA_DIR / "hydro_points.json", DATA_DIR / "regions_2026.json"])}}
    _write_json(ARTIFACTS_DIR / "manifest.json", manifest)
    _write_json(ARTIFACTS_DIR / "metrics_report.json", {
        "candidate_comparison": candidate_reports, "selected": selected,
        "decade_source": decade_source, "layers": evaluation,
        "freeze": freeze, "freeze_checks_2026": freeze_checks,
        "depth_calibration_experiment": {"enabled_in_bundle": False,
                                         "reason": "failed independent Aug-Sep 2026 validation (T05b, F28)",
                                         "corrections": depth_calibration},
        "selection_guard_oof_2012_2025": selection_guard,
        "seasonal": seasonal, "bar_wind_check": wind_check,
        "training_seconds": manifest["training_seconds"],
    })
    LOGGER.info("Обучение завершено за %.1f с; бандл %.1f МБ", manifest["training_seconds"],
                manifest["bundle_bytes"] / 1e6)
    if manifest["bundle_bytes"] >= 10_000_000:
        raise RuntimeError("Бандл превышает 10 МБ")


if __name__ == "__main__":
    main()
