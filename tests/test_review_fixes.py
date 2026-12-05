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
def test_r2_1_stale_bulletin_is_carried_not_replaced_by_synthetic(as_of: str) -> None:
    # 17 июля есть более свежая нижняя граница. 4 октября переносится точный замер.
    fc = build_region_forecast(REGIONS["yakutia_2026"], as_of_date=as_of)
    anchor = _segment(fc, "yana_ust_kuyga", "yana_severny_nizhneyansk")["anchor"]
    assert anchor["source"] == "FACT_2026"
    if as_of == "2026-07-17":
        assert anchor["method"] == "bulletin_censored"
    else:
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


def test_rolling_cache_refreshes_after_bulletin_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from solver import rolling

    monkeypatch.setattr(rolling, "BULLETIN_DIR", tmp_path)
    bulletin = tmp_path / "depths_2026.csv"
    header = "date,river,section,depth_cm,censored,qc_flag\n"
    bulletin.write_text(header, encoding="utf-8")
    region = REGIONS["yakutia_2026"]
    context, first = rolling._status_quo_run(region)
    assert not context.bulletin
    assert rolling._status_quo_run(region)[1] is first

    bulletin.write_text(header + "2026-08-14,Яна,Усть-Куйга – Северный,250,,\n", encoding="utf-8")
    context, second = rolling._status_quo_run(region)
    assert context.bulletin[("Яна", "Усть-Куйга – Северный")]
    assert second is not first


def test_step_3_3_strict_causality_under_future_mutation(tmp_path, monkeypatch):
    """Подмена всех бюллетеней (+111 см) и рядов расхода (×0.3 − 7) после t не должна менять прогноз на дату t."""
    import csv
    import json
    from ml import config as ml_config
    from ml import forecast_model as fm
    from ml import series as ml_series

    as_of = "2026-08-14"
    region = REGIONS["yakutia_2026"]

    fm.clear_forecast_caches()
    baseline = build_region_forecast(region, water_drop_cm=0, as_of_date=as_of)

    # Копируем и мутируем ряды расхода строго после as_of
    mut_points = tmp_path / "points"
    mut_points.mkdir()
    changed_discharge_rows = 0
    for src in sorted(ml_config.POINTS_DIR.glob("*.csv")):
        dst = mut_points / src.name
        with src.open(encoding="utf-8", newline="") as fin, dst.open("w", encoding="utf-8", newline="") as fout:
            reader = csv.DictReader(fin)
            writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row["date"] > as_of:
                    for column, value in row.items():
                        if column != "date" and value:
                            row[column] = str(float(value) * 0.3 - 7.0)
                            if column == "river_discharge_m3s":
                                changed_discharge_rows += 1
                writer.writerow(row)
    assert changed_discharge_rows > 0

    # Копируем и мутируем бюллетень строго после as_of
    mut_bul = tmp_path / "bulletins"
    mut_bul.mkdir()
    src_bul = ml_config.BULLETIN_DIR / "depths_2026.csv"
    dst_bul = mut_bul / "depths_2026.csv"
    changed_bulletin_rows = 0
    with src_bul.open(encoding="utf-8", newline="") as fin, dst_bul.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if row["date"] > as_of and row.get("depth_cm"):
                row["depth_cm"] = f"{float(row['depth_cm']) + 111.0:.1f}"
                changed_bulletin_rows += 1
            writer.writerow(row)
    assert changed_bulletin_rows > 0

    monkeypatch.setattr(fm, "POINTS_DIR", mut_points)
    monkeypatch.setattr(fm, "BULLETIN_DIR", mut_bul)
    monkeypatch.setattr(ml_series, "POINTS_DIR", mut_points)
    fm.clear_forecast_caches()
    try:
        mutated = build_region_forecast(region, water_drop_cm=0, as_of_date=as_of)
    finally:
        fm.clear_forecast_caches()

    # issued_at — wall-clock timestamp; остальные поля обязаны совпасть побайтно.
    baseline_cmp = {k: v for k, v in baseline.items() if k != "issued_at"}
    mutated_cmp = {k: v for k, v in mutated.items() if k != "issued_at"}
    assert json.dumps(baseline_cmp, sort_keys=True, ensure_ascii=False) == json.dumps(
        mutated_cmp, sort_keys=True, ensure_ascii=False
    )


def test_step_3_3_online_calibration_p_below_consistent():
    """Вероятности p_below_* согласованы с откалиброванными квантилями глубины."""
    region = REGIONS["yakutia_2026"]
    std_draft = next(f["draft_loaded_cm"] for f in region["fleet"] if f["type"] == "RIVER_STANDARD")
    lgt_draft = next(f["draft_loaded_cm"] for f in region["fleet"] if f["type"] == "LIGHTERAGE_BARGE")
    fc = build_region_forecast(region, water_drop_cm=0, as_of_date="2026-08-14")
    for node in fc["nodes"]:
        for seg in node["route"]:
            for day in seg["days"]:
                assert day["depth_p01_cm"] <= day["depth_p02_cm"] <= day["depth_p05_cm"] <= day["depth_p10_cm"] <= day["depth_p50_cm"]
                if day["depth_p05_cm"] < std_draft - 1.0:
                    assert day["p_below_std_draft"] >= 0.05
                if day["depth_p05_cm"] < lgt_draft - 1.0:
                    assert day["p_below_lgt_draft"] >= 0.05
                assert day["p_below_lgt_draft"] <= day["p_below_std_draft"] + 1e-6


def test_ml_5_b0_decades_widen_with_horizon():
    """ML #5: для b=0 (бар Яны) декады расширяются с горизонтом и не превышают day14.p05."""
    fc = build_region_forecast(REGIONS["yakutia_2026"], water_drop_cm=0, as_of_date="2026-08-14")
    bar = next(
        s for n in fc["nodes"] for s in n["route"] if s["segment_id"] == "yana_bar_cut"
    )
    day14_p05 = bar["days"][-1]["depth_p05_cm"]
    dec_p05 = [d["min_depth_p05_cm"] for d in bar["decades"]]
    assert len(dec_p05) >= 3
    for val in dec_p05:
        assert val <= day14_p05 + 1e-6
    for a, b in zip(dec_p05, dec_p05[1:]):
        assert b <= a + 1e-6
    assert dec_p05[-1] < dec_p05[0]
    assert len({decade["min_depth_p50_cm"] for decade in bar["decades"]}) > 1


def test_ml_7_censored_bulletin_gt_floor():
    """ML #7: цензурированные '>N' наблюдения используются как нижняя граница якоря."""
    fc = build_region_forecast(REGIONS["yakutia_2026"], water_drop_cm=0, as_of_date="2026-08-14")
    nemkov = next(
        s for n in fc["nodes"] for s in n["route"] if s["segment_id"] == "indigirka_chokurdakh_nemkov"
    )
    assert nemkov["anchor"]["method"] == "bulletin_censored"
    assert nemkov["anchor"]["depth_cm"] >= 400.0
    assert nemkov["anchor"]["source"] == "FACT_2026"


def test_ml_7_newer_censored_bulletin_is_used_even_below_carried_depth(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date

    from ml import forecast_model as forecast

    section = ("Яна", "Уэдей – залив Янский")
    exact = {**forecast._get_bulletin_depths(), section: ((date(2026, 8, 13), 290.0),)}
    censored = {**forecast._get_bulletin_censored(), section: ((date(2026, 8, 14), 200.0),)}
    monkeypatch.setattr(forecast, "_get_bulletin_depths", lambda: exact)
    monkeypatch.setattr(forecast, "_get_bulletin_censored", lambda: censored)
    forecast.clear_forecast_caches()
    try:
        result = build_region_forecast(REGIONS["yakutia_2026"], as_of_date="2026-08-14")
    finally:
        forecast.clear_forecast_caches()
    bar = next(seg for node in result["nodes"] for seg in node["route"] if seg["segment_id"] == "yana_bar_cut")
    assert bar["anchor"]["depth_cm"] == 290.0
    assert bar["anchor"]["method"] == "bulletin_censored"
    assert bar["anchor"]["date"] == "2026-08-14"


def test_forecast_api_preserves_anchor_age_and_freeze_by_river() -> None:
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app) as client:
        response = client.get("/api/regions/yakutia_2026/forecast", params={"as_of_date": "2026-10-04"})
    assert response.status_code == 200
    forecast = response.json()
    bar = next(seg for node in forecast["nodes"] for seg in node["route"] if seg["segment_id"] == "yana_bar_cut")
    assert bar["anchor"]["method"] == "bulletin_carried"
    assert bar["anchor"]["age_days"] == 4
    assert forecast["freeze_up_forecast"]["p10"] == min(
        item["p10"] for item in forecast["freeze_up_by_river"].values()
    )


def test_stress_shift_reaches_each_rivers_freeze_quantiles() -> None:
    from datetime import date, timedelta

    from backend.stress_test import StressTestRequest, _apply_perturbations

    region = REGIONS["yakutia_2026"]
    forecast = build_region_forecast(region)
    stress = StressTestRequest(region_id=region["region_id"], freeze_shift_days=-14)
    _, perturbed, _, _, _ = _apply_perturbations(region, forecast, stress)
    for river, before in forecast["freeze_up_by_river"].items():
        for quantile in ("p10", "p50", "p90"):
            expected = date.fromisoformat(before[quantile]) - timedelta(days=14)
            assert perturbed["freeze_up_by_river"][river][quantile] == expected.isoformat()


def test_ml_9_freeze_up_by_river_and_fallback():
    """ML #9: в прогнозе есть freeze_up_by_river; fallback возвращает климатологию, а не as_of_date."""
    from ml.bundle import predict_freeze_up_for_river
    from ml.forecast_model import load_v3_bundle

    fc = build_region_forecast(REGIONS["yakutia_2026"], water_drop_cm=0, as_of_date="2026-08-14")
    by_river = fc.get("freeze_up_by_river") or {}
    assert "Яна" in by_river and "Индигирка" in by_river
    assert fc["freeze_up_forecast"]["p10"] <= by_river["Яна"]["p10"]
    assert fc["freeze_up_forecast"]["p10"] <= by_river["Индигирка"]["p10"]

    bundle, _ = load_v3_bundle()
    # Поздняя дата после всех исторических дат прокси (если порог FDD не достигнут — проверяем ветку fallback)
    res = predict_freeze_up_for_river(bundle, "Яна", "2026-10-31")
    assert res["source"] in {"FDD_OBSERVED", "CLIMATOLOGY_CONDITIONAL", "CLIMATOLOGY_FALLBACK"}
    if res["source"] == "CLIMATOLOGY_FALLBACK":
        assert res["p50"] != "2026-10-31"


def test_ml_10_provenance_and_early_flood_volume():
    """ML #10: разделение volume_source/window_source и None для flood_volume_class до 15.04."""
    from ml.forecast_model import _seasonal_outlook_for_river, load_v3_bundle

    bundle, _ = load_v3_bundle()
    early = _seasonal_outlook_for_river(bundle, "Яна", 2026, as_of_str="2026-04-01")
    assert early is not None
    assert early["flood_volume_class"] is None
    assert early["window_source"] == "CLIMATOLOGY"
    assert "volume_source" in early

    late = _seasonal_outlook_for_river(bundle, "Яна", 2026, as_of_str="2026-08-14")
    assert late is not None
    assert late["flood_volume_class"] is not None


def test_ml_11_as_of_date_domain_guard():
    """ML #11: даты вне навигационного домена (>= 2026, май–октябрь) отклоняются ValueError."""
    import pytest

    region = REGIONS["yakutia_2026"]
    with pytest.raises(ValueError):
        build_region_forecast(region, water_drop_cm=0, as_of_date="2020-08-01")
    with pytest.raises(ValueError):
        build_region_forecast(region, water_drop_cm=0, as_of_date="2026-02-01")


def test_ml_12_depth_measurement_floor_prevents_collapse():
    """ML #12: на h=1 нижние квантили глубины не схлопываются к p50."""
    for rid, as_of in (("yakutia_2026", "2026-08-14"), ("evenkia_2026", "2026-07-17")):
        fc = build_region_forecast(REGIONS[rid], water_drop_cm=0, as_of_date=as_of)
        for node in fc["nodes"]:
            for seg in node["route"]:
                d1 = seg["days"][0]
                if d1["depth_p50_cm"] >= 30.0:
                    assert d1["depth_p01_cm"] < d1["depth_p05_cm"] < d1["depth_p10_cm"] < d1["depth_p50_cm"]


def test_r4_8_lighterage_cap_accounts_for_pre_decision_usage():
    """R4 #8: разовый план вычитает уже израсходованный до даты решения пул лихтеров."""
    from datetime import date
    from solver.models import RerouteRequest
    from solver.optimizer import _compute_plan_core
    from solver.rolling import get_already_used_lighterage_tons

    region = REGIONS["yakutia_2026"]
    used = get_already_used_lighterage_tons(region, date(2026, 8, 14))
    assert used > 0.0
    lgt_cap = float(next(f["max_seasonal_capacity_tons"] for f in region["fleet"] if f["type"] == "LIGHTERAGE_BARGE"))
    plan = _compute_plan_core(region, RerouteRequest(early_warning_days=14), include_explain=False)
    assert plan.summary.lighterage_tons + used <= lgt_cap + 1.0
    assert not any("lighterage_cap_exceeded" in b for b in plan.solver_diagnostics.mandate_guard_breaches)


def test_r4_9_counterfactuals_honest_sign_no_negative_saving_phrase():
    """R4 #9: контрфактуалы не пишут 'экономит -X' и честны по знаку."""
    from solver.models import RerouteRequest
    from solver.optimizer import solve_reroute

    for rid in ("yakutia_2026", "evenkia_2026"):
        plan = solve_reroute(REGIONS[rid], RerouteRequest(early_warning_days=14), with_counterfactuals=True)
        for cf in plan.counterfactuals:
            assert "экономит -" not in cf.explanation_ru
            assert "экономит −" not in cf.explanation_ru


def test_zone_a_1_depth_measurement_floor_uses_p50_not_p25():
    """Zone A #1 [CRITICAL]: apply_depth_measurement_floor отсчитывает зазор от p50 (индекс 5), а не p25 (индекс 4)."""
    import numpy as np
    from ml.bundle import apply_depth_measurement_floor
    from ml.config import ALL_QUANTILES

    # p01=295, p02=295, p05=295, p10=295, p25=200, p50=300, p75=320, p90=340
    arr = np.array([295.0, 295.0, 295.0, 295.0, 200.0, 300.0, 320.0, 340.0])
    out = apply_depth_measurement_floor(arr, h=1)
    assert out[ALL_QUANTILES.index(0.50)] == 300.0
    # От p50=300: p10 <= 295, p05 <= 290, p02 <= 287, p01 <= 285 (а не от p25=200 -> 190!).
    assert out[ALL_QUANTILES.index(0.05)] == 290.0
    assert out[ALL_QUANTILES.index(0.01)] == 285.0


def test_zone_a_oof_calibration_uses_only_prior_years() -> None:
    from ml.train import _apply_prior_year_conformal

    data = {
        "years": np.array([2022, 2023, 2024]),
        "rivers": np.array(["Яна"] * 3),
        "horizons": np.array([1] * 3),
        "y": np.array([10.0, 20.0, 30.0]),
        "prediction": np.zeros((3, len(ALL_QUANTILES))),
    }
    baseline = _apply_prior_year_conformal(data, "daily")
    data["y"][2] = 999.0
    np.testing.assert_array_equal(baseline, _apply_prior_year_conformal(data, "daily"))
    np.testing.assert_array_equal(baseline[1], np.full(len(ALL_QUANTILES), 10.0))


def test_zone_b_4_lp_engine_rejects_invalid_fleet_and_constraints():
    """Zone B #4 [MAJOR]: optimize() отклоняет capacity_tons<=0 и perishable_share>1 с ValueError."""
    import copy
    from datetime import date
    import pytest
    from solver.lp_engine import optimize

    reg = copy.deepcopy(REGIONS["evenkia_2026"])
    fc = build_region_forecast(reg, water_drop_cm=0, as_of_date="2026-07-17")

    bad_cap = copy.deepcopy(reg)
    bad_cap["fleet"][0]["capacity_tons"] = 0
    with pytest.raises(ValueError, match="capacity_tons"):
        optimize(bad_cap, fc, date(2026, 7, 17))

    bad_share = copy.deepcopy(reg)
    bad_share["navigation_constraints"]["cat1_perishable_aviation_share"] = 1.5
    with pytest.raises(ValueError, match="cat1_perishable_aviation_share"):
        optimize(bad_share, fc, date(2026, 7, 17))
