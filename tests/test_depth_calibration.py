"""Калибровка квантилей глубины по участку и проверка прохода по p10."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from ml.bundle import (
    ALL_QUANTILES,
    ONLINE_CALIBRATION_MIN_DAYS,
    anchor_kind_for_method,
    apply_online_depth_calibration,
    compute_online_depth_shifts,
)

ROOT = Path(__file__).resolve().parent.parent
REGIONS = {r["region_id"]: r for r in json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))["regions"]}
I10 = ALL_QUANTILES.index(0.10)
I05 = ALL_QUANTILES.index(0.05)
I50 = ALL_QUANTILES.index(0.50)
AS_OF = date(2026, 9, 1)


def _rows(n_days: int, err: float) -> list:
    return [(AS_OF - timedelta(days=d + 1), (err, err, err, err)) for d in range(n_days) for _ in range(3)]


def test_shift_is_two_sided_and_follows_own_history() -> None:
    """Перестраховывающийся прогноз сужается (сдвиг вверх), слишком смелый — расширяется."""
    up = {("seg", "fresh", "s1", "1-3"): _rows(ONLINE_CALIBRATION_MIN_DAYS + 5, 30.0)}
    down = {("seg", "fresh", "s1", "1-3"): _rows(ONLINE_CALIBRATION_MIN_DAYS + 5, -40.0)}
    s_up, lvl, _ = compute_online_depth_shifts(up, "s1", "shoal", "r", "reg", "1-3", "fresh", AS_OF)
    s_dn, _, _ = compute_online_depth_shifts(down, "s1", "shoal", "r", "reg", "1-3", "fresh", AS_OF)
    assert lvl == "segment"
    assert s_up[I10] == pytest.approx(30.0) and s_dn[I10] == pytest.approx(-40.0)


def test_cold_start_uses_nearest_pool_level_and_needs_distinct_days() -> None:
    """Пока у участка мало разных дней с замерами, берётся ближайший уровень иерархии (тип участка)."""
    res = {
        ("seg", "fresh", "s1", "4-7"): _rows(ONLINE_CALIBRATION_MIN_DAYS - 1, 50.0),
        ("kind", "bar", "4-7"): _rows(30, -10.0),
        ("river", "fresh", "r", "4-7"): _rows(30, -60.0),
    }
    shifts, lvl, _ = compute_online_depth_shifts(res, "s1", "bar", "r", "reg", "4-7", "fresh", AS_OF)
    assert lvl == "cold_start_pool"
    assert shifts[I10] == pytest.approx(-10.0)


def test_shift_never_lifts_lower_quantile_above_median() -> None:
    raw = np.array([100.0, 110.0, 120.0, 130.0, 200.0, 230.0, 260.0, 300.0])
    shifts = np.zeros(len(ALL_QUANTILES))
    shifts[I10] = 500.0
    shifts[I05] = 500.0
    out = apply_online_depth_calibration(raw, shifts)
    assert out[I10] <= out[I50] and out[I05] <= out[I10]
    assert all(np.diff(out) >= -1e-9)


def test_anchor_kind_mapping() -> None:
    assert anchor_kind_for_method("bulletin") == "fresh"
    assert anchor_kind_for_method("bulletin_censored") == "fresh"
    assert anchor_kind_for_method("bulletin_carried") == "carried"
    assert anchor_kind_for_method("synthetic_rating") == "synthetic"


def test_serving_eval_quantiles_are_calibrated_both_ways() -> None:
    """Бюллетени 2026: доля фактов ниже p05/p10 совпадает с заявленной в обе стороны (90%-интервал, бутстрап недель).

    При 90%-интервалах и двух квантилях на участок даже идеально откалиброванный прогноз выходит за интервал
    примерно на одном-двух участках из семи, поэтому за сезон допускается один такой участок.
    """
    report = json.loads((ROOT / "ml" / "artifacts" / "serving_eval_2026.json").read_text(encoding="utf-8"))

    def consistent(blk: dict) -> bool:
        return all(blk["coverage_check"][q]["consistent"] for q in ("p05", "p10"))

    aug_sep = report["aug_sep_by_segment"]
    assert all(consistent(b) for b in aug_sep.values()), {s: b["coverage"] for s, b in aug_sep.items()}
    season = report["calibrated_by_segment"]
    assert sum(consistent(b) for b in season.values()) >= len(season) - 1
    for name in ("p05", "p10"):
        assert report["calibrated_aug_sep"]["coverage_check"][name]["consistent"]
    # Прогнозы без калибровки (июнь, ещё нет ни одного замера) явно помечены, а не выдаются за откалиброванные.
    assert set(report["by_calibration"]) <= {"segment", "cold_start_pool", "none"}


def test_passage_checks_use_p10_gate() -> None:
    from solver.lp_engine import optimize
    from solver.rolling import _rolling_forecast

    region = REGIONS["yakutia_2026"]
    fc = _rolling_forecast(region, "2026-08-14")
    res = optimize(region, fc, date(2026, 8, 14))
    river = [s for s in res.shipments if s.mode in ("RIVER_STANDARD", "LIGHTERAGE_BARGE")]
    assert river
    for sh in river:
        for check in sh.passage_checks:
            assert check["gate_quantile"] == "p10"
            if check["binding"]:
                assert check["depth_cm"] + 1e-6 >= check["required_cm"]


def test_season_simulation_never_defers() -> None:
    """В ежедневном расчёте сезона «Отложено» не используется: план пересчитывается каждый день."""
    from solver import rolling

    region = REGIONS["evenkia_2026"]
    out = rolling.scenario_outcome(region, 14)
    assert not any(s.mode == "DEFERRED" for s in out.result.shipments)
    sq = rolling.status_quo_outcome(region)
    assert not any(s.mode == "DEFERRED" for s in sq.result.shipments)
