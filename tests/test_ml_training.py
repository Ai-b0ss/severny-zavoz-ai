"""Проверки причинности, сезонного окна и калибровки ML v3."""

from __future__ import annotations

import numpy as np
import pytest

from ml.bundle import (apply_depth_calibration, calibrated_quantiles,
                       predict_freeze_up, rating_for_date)
from ml.config import ALL_QUANTILES
from ml.dataset import build_training_rows
from ml.features import build_feature_matrix, fit_context
from ml.metrics import fit_depth_corrections, independent_tail_episodes
from ml.rating import fit_rating, load_bulletin_depths
from ml.series import PointSeries, load_point_series
from ml.train import _conformal, _select_rating_exponents


def test_future_changes_do_not_change_features() -> None:
    ps = load_point_series("yana_bar")
    idx = ps.index_for("2024-07-10")
    context = fit_context(ps, 2023)
    before = build_feature_matrix(ps, np.array([idx]), context)
    changed = PointSeries(**{**vars(ps), "q": ps.q.copy(), "temperature": ps.temperature.copy()})
    changed.q[idx + 1:] = 1e9
    changed.temperature[idx + 1:] = -100
    after = build_feature_matrix(changed, np.array([idx]), context)
    np.testing.assert_array_equal(before, after)


def test_targets_stay_inside_open_water_year() -> None:
    ps = load_point_series("yana_bar")
    context = fit_context(ps, 2023)
    rows = build_training_rows({ps.point_id: ps}, {ps.point_id: context}, "daily", 19)
    future = rows.issue_indices + rows.horizons
    assert np.all(ps.years[future] == rows.years)
    assert all(str(day)[5:] <= "10-31" for day in ps.dates[future])
    assert np.all(ps.q[rows.issue_indices] >= 1)


def test_calibrated_quantiles_are_monotone() -> None:
    raw = np.array([[0.2, 0.1, 0.4, 0.3, 0.7]])
    correction = np.array([0.0, -0.2, 0.0, -0.2, 0.0])
    prediction = calibrated_quantiles(raw, correction)
    assert np.all(np.diff(prediction, axis=1) >= 0)


def test_conformal_reaches_target_coverage_on_synthetic_data() -> None:
    rng = np.random.default_rng(42)
    y = rng.normal(size=10000)
    raw = np.zeros((len(y), len(ALL_QUANTILES)))
    oof = {"y": y, "prediction": raw, "rivers": np.repeat("Яна", len(y)),
           "horizons": np.ones(len(y), dtype=int)}
    corrections = _conformal(oof, "daily")["Яна"]["1"]
    for i, tau in enumerate(ALL_QUANTILES):
        observed = np.mean(y <= corrections[i])
        assert abs(observed - tau) < 0.002


def test_rating_fit_recovers_known_exponent() -> None:
    q = np.geomspace(100, 10000, 200)
    true_b = 0.45
    depth = 250 * (q / 1000) ** true_b
    rating = fit_rating(depth, q)
    assert abs(rating["b"] - true_b) < 0.02


def test_censored_bulletin_depth_is_not_treated_as_exact() -> None:
    depths = load_bulletin_depths()
    assert ("2026-05-27", "Колыма", "Ороек – Зырянка") not in depths


def test_rating_calibration_is_unavailable_before_august() -> None:
    bundle = {"ratings": {"segment": {"b": 0.2, "prior": {"b": 0.4},
                                      "available_from": "2026-08-01"}}}
    assert rating_for_date(bundle, "segment", "2026-07-31")["b"] == 0.4
    assert rating_for_date(bundle, "segment", "2026-08-01")["b"] == 0.2


def test_tail_episodes_merge_shared_cell_and_horizons() -> None:
    count = independent_tail_episodes(
        y=np.zeros(4), prediction=np.ones(4),
        point_ids=np.array(["yana_bar", "yana_uedey", "yana_bar", "yana_uedey"]),
        years=np.array([2026, 2026, 2026, 2026]),
        issue_indices=np.array([100, 100, 102, 102]),
        horizons=np.array([1, 2, 1, 2]),
    )
    assert count == 1


def test_depth_calibration_coverage_and_monotonicity() -> None:
    rng = np.random.default_rng(42)
    training_actual = 250 * np.exp(rng.normal(0, 0.18, 140000))
    training_prediction = np.full((len(training_actual), len(ALL_QUANTILES)), 250.0)
    horizons = np.arange(len(training_actual)) % 14 + 1
    corrections = fit_depth_corrections(training_actual, training_prediction, horizons)
    test_actual = 250 * np.exp(rng.normal(0, 0.18, 140000))
    for horizon in (2, 5, 11):
        prediction = apply_depth_calibration(
            {"depth_calibration_enabled": True, "depth_calibration": corrections}, np.full(len(ALL_QUANTILES), 250.0),
            horizon, "2026-08-01", "yakutia")
        assert np.all(np.diff(prediction) >= 0)
        for i, tau in enumerate(ALL_QUANTILES):
            assert abs(np.mean(test_actual <= prediction[i]) - tau) < 0.015


def test_depth_calibration_is_unavailable_before_august_and_transfers_to_evenkia() -> None:
    correction = {"correction_log": [np.log(0.7)] * len(ALL_QUANTILES)}
    calibration = {"daily": {"1-3": correction}, "decade": {}}
    original = np.full(len(ALL_QUANTILES), 200.0)
    before = apply_depth_calibration({"depth_calibration_enabled": True, "depth_calibration": calibration}, original, 2,
                                     "2026-07-31", "yakutia", water_drop_cm=10)
    after = apply_depth_calibration({"depth_calibration_enabled": True, "depth_calibration": calibration}, original, 2,
                                    "2026-08-01", "evenkia", water_drop_cm=10)
    np.testing.assert_allclose(before, 190)
    np.testing.assert_allclose(after, 130)


def test_freeze_up_is_causal_and_returns_crossing_date() -> None:
    ps = load_point_series("evenkia_tura_reach")
    freeze = {ps.river: {"fdd_threshold": 40.0, "proxy": "FDD_since_September_40",
                         "historical_freeze_doy": [290, 292, 295, 297, 300]}}
    bundle = {"freeze": freeze}
    issue_idx = ps.index_for("2026-09-15")
    before = predict_freeze_up(bundle, ps.point_id, issue_idx, ps)
    changed = PointSeries(**{**vars(ps), "fdd": ps.fdd.copy(), "temperature": ps.temperature.copy()})
    changed.fdd[issue_idx + 1:] = 1e6
    changed.temperature[issue_idx + 1:] = -100
    assert predict_freeze_up(bundle, ps.point_id, issue_idx, changed) == before
    assert before["source"] == "CLIMATOLOGY_CONDITIONAL"
    crossing_idx = int(np.flatnonzero((ps.dates >= np.datetime64("2026-09-01")) & (ps.fdd >= 40))[0])
    after = predict_freeze_up(bundle, ps.point_id, crossing_idx, ps)
    assert after["source"] == "FDD_OBSERVED"
    assert after["p10"] == after["p50"] == after["p90"] == str(ps.dates[crossing_idx])


def test_rating_selection_can_choose_anchor(monkeypatch: pytest.MonkeyPatch) -> None:
    ps = load_point_series("yana_bar")
    bulletin = {(f"2026-06-{day:02d}", "Яна", "section"): 250.0 for day in range(1, 6)}
    def fake_bulletin() -> dict[tuple[str, str, str], float]:
        return bulletin

    monkeypatch.setattr("ml.train.load_bulletin_depths", fake_bulletin)
    rating = {"segment": {"point_id": ps.point_id, "bulletin_section": "section", "n": 5,
                          "b": 0.3, "prior": {"b": 0.4}, "available_from": "2026-08-01"}}
    records = [{"segment_id": "segment", "issue_date": "2026-06-10", "target_date": "2026-06-11",
                "anchor_cm": 250.0, "actual_cm": 250.0,
                "log_ratio_quantiles": np.linspace(0.1, 0.3, len(ALL_QUANTILES))}]
    _select_rating_exponents(rating, records, {ps.point_id: ps})
    assert rating["segment"]["b"] == 0.0
    assert rating["segment"]["b_selection"]["selected"] == "anchor"


def test_depth_calibration_disabled_bundle_leaves_depths() -> None:
    depths = np.linspace(100.0, 300.0, len(ALL_QUANTILES))
    bundle = {"depth_calibration_enabled": False,
              "depth_calibration": {"daily": {"1-3": {"correction_log": [1.0] * len(ALL_QUANTILES)}}}}
    out = apply_depth_calibration(bundle, depths, 2, "2026-08-20", "yakutia")
    assert np.allclose(out, depths)
