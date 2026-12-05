"""Регрессии на исправления ревью ML-сервинга и солвера (docs/review/R2_ml_serving.md, R4_rolling_explain_api.md)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.bundle import cdf_below
from ml.config import ALL_QUANTILES
from ml.forecast_model import build_region_forecast, load_v3_bundle
from ml.rating import check_segment_normals_consistent
from solver.optimizer import _apply_calm_to_route_forecast

ROOT = Path(__file__).resolve().parent.parent
REGIONS = {r["region_id"]: r for r in json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))["regions"]}


def _segment(fc: dict, node_id: str, seg_id: str) -> dict:
    node = next(n for n in fc["nodes"] if n["node_id"] == node_id)
    return next(s for s in node["route"] if s["segment_id"] == seg_id)


def test_r2_3_cdf_below_takes_largest_tau_for_tied_quantiles():
    # p01..p10 совпадают (атом на 180 см): P(глубина ≤ 180) = 0.10, а не 0.01.
    depths = np.array([180, 180, 180, 180, 190, 200, 220, 240], dtype=float)
    assert len(depths) == len(ALL_QUANTILES)
    q = np.log(depths / 200.0)
    assert cdf_below(q, float(np.log(180 / 200.0))) == pytest.approx(0.10)


def test_r2_2_one_reference_depth_per_segment_in_data_and_bundle():
    regions = list(REGIONS.values())
    check_segment_normals_consistent(regions)
    bundle, _ = load_v3_bundle()
    for region in regions:
        for node in region["nodes"]:
            for seg in node["route"]:
                prior = bundle["ratings"][seg["segment_id"]]["prior"]
                assert prior["h_ref_cm"] == pytest.approx(float(seg["normal_depth_cm"])), seg["segment_id"]


def test_r2_2_consistency_check_rejects_divergent_normals():
    bad = json.loads(json.dumps(REGIONS["evenkia_2026"]))
    bad["nodes"][1]["route"][0]["normal_depth_cm"] = 111
    with pytest.raises(ValueError, match="evenkia_bolshoy_porog"):
        check_segment_normals_consistent([bad])


@pytest.mark.parametrize("as_of", ["2026-07-17", "2026-10-04"])
def test_r2_1_stale_bulletin_is_carried_not_replaced_by_synthetic(as_of):
    # 16.07→17.07 и 03.10→04.10 раньше переключали якорь с факта на завышенную синтетику.
    fc = build_region_forecast(REGIONS["yakutia_2026"], as_of_date=as_of)
    anchor = _segment(fc, "yana_ust_kuyga", "yana_severny_nizhneyansk")["anchor"]
    assert anchor["source"] == "FACT_2026"
    assert anchor["method"] == "bulletin_carried"
    assert anchor["age_days"] >= 4


def test_r2_2_same_segment_same_anchor_in_every_node():
    for region_id, node_a, node_b, seg_id in (
        ("yakutia_2026", "yana_bar", "yana_ust_kuyga", "yana_bar_cut"),
        ("evenkia_2026", "evenkia_tura", "evenkia_ilimpiya_north", "evenkia_bolshoy_porog"),
    ):
        fc = build_region_forecast(REGIONS[region_id], as_of_date="2026-07-01")
        a, b = _segment(fc, node_a, seg_id), _segment(fc, node_b, seg_id)
        assert a["anchor"]["depth_cm"] == b["anchor"]["depth_cm"]
        assert a["season_curve"] == b["season_curve"]


def test_r2_4_season_curve_continues_last_decade():
    fc = build_region_forecast(REGIONS["evenkia_2026"], as_of_date="2026-07-17")
    seg = _segment(fc, "evenkia_ilimpiya_north", "evenkia_bolshoy_porog")
    assert seg["season_curve"], "season curve expected for July issue"
    assert seg["season_curve"][0]["depth_p05_cm"] == pytest.approx(seg["decades"][-1]["min_depth_p05_cm"], abs=0.2)
    assert seg["season_curve"][0]["depth_p50_cm"] == pytest.approx(seg["decades"][-1]["min_depth_p50_cm"], abs=0.2)


def test_r4_1_calm_recovery_is_idempotent():
    region = REGIONS["yakutia_2026"]
    fc = build_region_forecast(region, as_of_date="2026-08-14")
    once = _apply_calm_to_route_forecast(region, fc)
    twice = _apply_calm_to_route_forecast(region, once)
    assert once["calm_applied"] is True
    assert twice == once
    assert once != fc


def test_step_3_2_actual_depth_carries_bulletin_in_36_day_gap():
    from datetime import date
    from solver import rolling

    region = REGIONS["yakutia_2026"]
    seg = next(
        s
        for n in region["nodes"]
        for s in n["route"]
        if s["segment_id"] == "yana_ust_kuyga_severny"
    )
    bulletin = rolling._bulletin_depths()
    # Внутри 36-суточного пропуска 2026-07-08..2026-08-13 по секции «Усть-Куйга – Северный».
    depth, src = rolling._actual_depth(seg, date(2026, 7, 25), bulletin, 3)
    assert src == "FACT_2026_CARRIED"
    assert 50.0 < depth < 600.0
