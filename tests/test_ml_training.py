"""Проверки причинности, сезонного окна и калибровки ML v3."""

from __future__ import annotations

import numpy as np
import pytest
import subprocess
import sys
from pathlib import Path

from ml.bundle import (apply_depth_calibration, apply_persistence_band,
                       calibrated_quantiles,
                       predict_below_probability_from_quantiles,
                       predict_freeze_up, rating_for_date)
from ml.config import ALL_QUANTILES, DECADE_WINDOWS
from ml.dataset import build_training_rows
from ml.features import build_feature_matrix, fit_context
from ml.metrics import fit_depth_corrections, independent_tail_episodes
from ml.rating import (fit_persistence_bands, fit_rating, fit_route_ratings,
                       load_bulletin_depths, open_water_q_reference)
from ml.series import PointSeries, load_point_series
from ml.train import (_conformal, _fit_final, _freeze_and_season,
                      _select_rating_exponents, _series)


def test_bundle_loads_without_boosters() -> None:
    script = """
import json
import sys
from pathlib import Path
for name in ('catboost', 'lightgbm', 'xgboost'):
    sys.modules[name] = None
from ml.bundle import load_bundle, predict_daily_quantiles, predict_decade_quantiles
from ml.config import SERVING_CANDIDATES
from ml.forecast_model import build_region_forecast
from ml.series import load_point_series
bundle = load_bundle()
for layer in bundle['models'].values():
    assert all(model.name in SERVING_CANDIDATES for model in layer.values())
assert bundle['probability_model']['classifier'].__class__.__module__.startswith('sklearn.')
point = load_point_series('yana_bar')
index = point.index_for('2026-08-14')
assert predict_daily_quantiles(bundle, point.point_id, index, point).shape[0] == 14
assert predict_decade_quantiles(bundle, point.point_id, index, point).shape[0] == 5
regions = json.loads(Path('data/regions_2026.json').read_text(encoding='utf-8'))['regions']
for region in regions:
    forecast = build_region_forecast(region, as_of_date='2026-08-14')
    assert forecast['nodes']
"""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c", script], cwd=root,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr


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


def test_open_water_q_reference_excludes_winter_and_future_years() -> None:
    """F34: prior.q_ref_m3s считается только по открытой воде (май–октябрь) строго за годы < cutoff_year."""
    ps = load_point_series("indigirka_bar")
    q_ow = open_water_q_reference(ps, cutoff_year=2026)
    all_days = float(np.median(ps.q[(ps.years >= 1997) & (ps.years <= 2025) & np.isfinite(ps.q) & (ps.q >= 1)]))
    assert q_ow > 1500.0, f"Ожидался открытоводный расход Индигирки (>1500), получено {q_ow}"
    assert q_ow > all_days * 5.0

    # Изменение расхода в 2026 и зимой (январь–апрель, ноябрь–декабрь) не должно менять q_ref.
    mutated = PointSeries(**{**vars(ps), "q": ps.q.copy()})
    mmdd = np.array([str(d)[5:] for d in mutated.dates])
    mutated.q[(mutated.years >= 2026) | (mmdd < "05-01") | (mmdd > "10-31")] = 99999.0
    assert open_water_q_reference(mutated, cutoff_year=2026) == pytest.approx(q_ow, rel=1e-12)

    series = _series()
    ratings = fit_route_ratings(series, cutoff_year=2026)
    assert ratings["indigirka_bar_cut"]["prior"]["q_ref_m3s"] == pytest.approx(q_ow, rel=1e-12)
    assert ratings["evenkia_tura_reach"]["prior"]["q_ref_m3s"] > 1500.0


def test_seasonal_window_excludes_frozen_days_and_recession_inside_window() -> None:
    """F36: сезонное окно ограничено безлёдным периодом (вскрытие..ледостав FDD), спад строго внутри окна."""
    series = _series()
    freeze, seasonal = _freeze_and_season(series)
    for river in ("Яна", "Индигирка", "Нижняя Тунгуска"):
        s = seasonal[river]
        f = freeze[river]
        win = s["ice_free_window_days"]
        assert win["actual_2026"] < 170, f"{river}: безлёдное окно включает лёд ({win['actual_2026']} сут)"
        assert win["0.9"] < 175
        assert s["actual_navigable_days_2026"]["std"] <= win["actual_2026"]
        assert s["actual_navigable_days_2026"]["lighter"] <= win["actual_2026"]
        assert s["navigable_days_std"]["0.9"] <= win["0.9"] + 1e-6
        assert s["actual_recession_doy_2026"] < f["observed_2026_doy"], (
            f"{river}: спад 2026 (DOY {s['actual_recession_doy_2026']}) не раньше ледостава (DOY {f['observed_2026_doy']})"
        )
        assert s["recession_date_doy"]["0.5"] < f["median_doy"]


def test_b0_persistence_band_nonzero_monotone_and_causal() -> None:
    """F37: полоса persistence для b=0 обучается строго на 01.06–31.07.2026, не нулевая и монотонная."""
    depths = load_bulletin_depths()
    ratings = {
        "yana_bar_cut": {
            "b": 0.0,
            "point_id": "yana_bar",
            "river": "Яна",
            "bulletin_section": "Уэдей – залив Янский",
            "available_from": "2026-08-01",
        }
    }
    bands_clean = fit_persistence_bands(ratings, bulletin=depths)
    # Подмена всех глубин после 31.07 не должна менять обученную полосу ни на бит.
    mutated_depths = dict(depths)
    for key in list(mutated_depths):
        if key[0] >= "2026-08-01":
            mutated_depths[key] = 50.0
    mutated_depths[("2026-08-15", "Яна", "Уэдей – залив Янский")] = 10.0
    bands_mutated = fit_persistence_bands(ratings, bulletin=mutated_depths)
    assert bands_mutated == bands_clean

    bundle = {"persistence_band_enabled": True, "persistence_bands": bands_clean}
    # До 01.08.2026 полоса недоступна (gate причинности).
    assert apply_persistence_band(bundle, "yana_bar_cut", 290.0, 3, "2026-07-31") is None
    for h in (1, 3, 5, 10, 14):
        q = apply_persistence_band(bundle, "yana_bar_cut", 290.0, h, "2026-08-14", water_drop_cm=0.0)
        assert q is not None
        assert np.all(np.diff(q) >= 0.0)
        assert q[ALL_QUANTILES.index(0.50)] == pytest.approx(290.0, abs=1e-6)
        assert q[ALL_QUANTILES.index(0.05)] < q[ALL_QUANTILES.index(0.50)]
        assert q[ALL_QUANTILES.index(0.01)] < q[ALL_QUANTILES.index(0.05)]
        prob = predict_below_probability_from_quantiles(
            bundle, np.zeros(len(ALL_QUANTILES)), 0.0, 290.0, 290.0, h, "2026-08-14", segment_id="yana_bar_cut"
        )
        assert 0.001 < prob < 0.999
    for w in DECADE_WINDOWS:
        qd = apply_persistence_band(bundle, "yana_bar_cut", 290.0, w, "2026-08-14", water_drop_cm=0.0)
        assert qd is not None
        assert np.all(np.diff(qd) >= 0.0)
        assert qd[ALL_QUANTILES.index(0.05)] < qd[ALL_QUANTILES.index(0.50)]


def test_fit_final_by_river_cache_key_isolates_rivers() -> None:
    """F38: режим by_river не должен переиспользовать модель первой реки для других рек."""
    series = _series()
    contexts = {pid: fit_context(ps, 2025) for pid, ps in series.items() if ps.role == "segment"}
    rows = build_training_rows(series, contexts, "daily", date_step=30)
    selected = {river: {"name": "climatology", "mode": "by_river"} for river in ("Яна", "Индигирка", "Нижняя Тунгуска")}
    models = _fit_final(rows, selected, trees=5)
    assert models["Яна"] is not models["Индигирка"]
    assert models["Индигирка"] is not models["Нижняя Тунгуска"]
    assert models["Яна"] is not models["Нижняя Тунгуска"]
