"""Проверки причинности, сезонного окна и калибровки ML v3."""

from __future__ import annotations

import numpy as np

from ml.bundle import calibrated_quantiles, rating_for_date
from ml.config import ALL_QUANTILES
from ml.dataset import build_training_rows
from ml.features import build_feature_matrix, fit_context
from ml.metrics import independent_tail_episodes
from ml.rating import fit_rating, load_bulletin_depths
from ml.series import PointSeries, load_point_series
from ml.train import _conformal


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
