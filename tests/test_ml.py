"""Тесты сервинга прогноза ML v3, причинности, квантилей, скорости и API (T07)."""

from __future__ import annotations

import ast
import csv
import json
import shutil
import time
import warnings
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import ml.forecast_model as fm
import solver.optimizer as solver_optimizer
from backend.main import app
from ml.config import BULLETIN_DIR, DECADE_WINDOWS, H_DAYS, POINTS_DIR
from ml.forecast_model import build_region_forecast, clear_forecast_caches, load_v3_bundle
from solver.models import RerouteRequest
from solver.optimizer import compare_2026_retrospective, solve_reroute
from solver.rolling import status_quo_outcome

ROOT = Path(__file__).resolve().parent.parent
REGIONS_DATA = json.loads((ROOT / "data" / "regions_2026.json").read_text(encoding="utf-8"))
REGIONS = {r["region_id"]: r for r in REGIONS_DATA["regions"]}


def test_forecast_model_has_no_heavy_training_imports() -> None:
    """ml/forecast_model.py не должен импортировать pandas/optuna/catboost/xgboost/lightgbm и legacy v2."""
    tree = ast.parse((ROOT / "ml" / "forecast_model.py").read_text(encoding="utf-8"))
    forbidden = {"pandas", "optuna", "catboost", "xgboost", "lightgbm", "ml.data_health", "ml.train_forecast"}
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name == f or alias.name.startswith(f + ".") for f in forbidden):
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if any(node.module == f or node.module.startswith(f + ".") for f in forbidden):
                found.append(node.module)
    assert found == [], f"Запрещённые импорты в ml/forecast_model.py: {found}"


def test_v3_contract_structure_and_compatibility() -> None:
    """Контракт §3: все новые и старые поля присутствуют и согласованы на обоих регионах."""
    for rid, region in REGIONS.items():
        fc = build_region_forecast(region, water_drop_cm=0)
        assert fc["region_id"] == rid
        assert fc["as_of_date"] == fc["issued_at"]
        assert str(fc["model_version"]).startswith("v3-")
        assert fc["horizon_days"] == H_DAYS
        assert fc["scenario"] == {"water_drop_cm": 0, "provenance": "ASSUMPTION"}
        assert fc["provenance"] == "MODEL"

        frz = fc["freeze_up_forecast"]
        assert frz["p10"] <= frz["p50"] <= frz["p90"]
        assert frz["proxy"] == "FDD_since_September_40"
        assert frz["provenance"] == "MODEL"

        metrics = fc["metrics"]
        assert metrics["depth_calibration_enabled"] is False
        assert "test_2026_bulletin" in metrics
        assert "test_2026_glofas" in metrics
        assert "cv_2012_2025" in metrics
        assert len(metrics["skill_by_h"]) == H_DAYS
        assert "coverage_by_quantile" in metrics
        assert 0.0 <= metrics["dangerous_miss_rate"] <= 1.0
        assert 0.0 <= metrics["false_alarm_rate"] <= 1.0

        for node in fc["nodes"]:
            assert node["forecast_depth_p90_cm"] is None
            assert node["forecast_discharge_p90_m3s"] is None
            assert len(node["days"]) == H_DAYS
            assert len(node["decades"]) == len(DECADE_WINDOWS)
            assert len(node["timeline"]) == 6
            assert node["seasonal_outlook"] is not None
            assert node["seasonal_outlook"]["flood_volume_class"] in {"low", "normal", "high"}
            assert len(node["route"]) >= 1
            assert 0 <= node["navigable_window_days"] <= 60
            assert node["depth_provenance"] in {"FACT_2026", "ASSUMPTION"}
            for seg in node["route"]:
                assert seg["anchor"]["source"] in {"FACT_2026", "ASSUMPTION"}
                assert seg["anchor"]["depth_cm"] > 0
                assert len(seg["days"]) == H_DAYS
                assert len(seg["decades"]) == len(DECADE_WINDOWS)
                assert isinstance(seg["season_curve"], list)


def test_anchoring_and_rating_date_gate() -> None:
    """Якорение к бюллетеням РЕЧ-22 в [t-3, t] и запрет калиброванной кривой до 01.08.2026."""
    yak = REGIONS["yakutia_2026"]
    fc_july = build_region_forecast(yak, water_drop_cm=0, as_of_date="2026-07-15")
    yana_bar_july = next(n for n in fc_july["nodes"] if n["node_id"] == "yana_bar")
    bar_seg_july = next(s for s in yana_bar_july["route"] if s["segment_id"] == "yana_bar_cut")
    assert bar_seg_july["rating"]["b"] == pytest.approx(0.4, abs=1e-4)

    fc_aug = build_region_forecast(yak, water_drop_cm=0, as_of_date="2026-08-14")
    yana_bar_aug = next(n for n in fc_aug["nodes"] if n["node_id"] == "yana_bar")
    bar_seg_aug = next(s for s in yana_bar_aug["route"] if s["segment_id"] == "yana_bar_cut")
    assert bar_seg_aug["rating"]["b"] == pytest.approx(0.0, abs=1e-4)
    assert bar_seg_aug["anchor"]["source"] == "FACT_2026"
    delta_days = (date.fromisoformat("2026-08-14") - date.fromisoformat(bar_seg_aug["anchor"]["date"])).days
    assert 0 <= delta_days <= 3

    evk = REGIONS["evenkia_2026"]
    fc_evk = build_region_forecast(evk, water_drop_cm=0, as_of_date="2026-07-17")
    for nd in fc_evk["nodes"]:
        assert nd["depth_provenance"] == "ASSUMPTION"
        # Открытоводная медиана даёт реалистичную глубину, а не артефакт зимней медианы (> 500 см).
        assert 50 <= nd["forecast_min_depth_cm"] <= 400
        for seg in nd["route"]:
            assert seg["anchor"]["source"] == "ASSUMPTION"


def test_strict_causality_mutating_future_series_and_bulletins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Подмена всех рядов и бюллетеней строго после as_of_date не меняет прогноз ни на бит."""
    tmp_points = tmp_path / "points"
    tmp_bul = tmp_path / "lena_bulletins"
    shutil.copytree(POINTS_DIR, tmp_points)
    shutil.copytree(BULLETIN_DIR, tmp_bul)

    request.addfinalizer(clear_forecast_caches)
    monkeypatch.setattr(fm, "POINTS_DIR", tmp_points)
    monkeypatch.setattr(fm, "BULLETIN_DIR", tmp_bul)
    clear_forecast_caches()

    cases = [
        ("yakutia_2026", "2026-08-14"),
        ("yakutia_2026", "2026-09-15"),
        ("evenkia_2026", "2026-07-17"),
    ]
    baselines: dict[tuple[str, str], dict] = {}
    for rid, as_of in cases:
        baselines[(rid, as_of)] = build_region_forecast(REGIONS[rid], water_drop_cm=15, as_of_date=as_of)

    for rid, as_of in cases:
        # Восстанавливаем чистые копии и портим ТОЛЬКО строки > as_of.
        shutil.rmtree(tmp_points)
        shutil.rmtree(tmp_bul)
        shutil.copytree(POINTS_DIR, tmp_points)
        shutil.copytree(BULLETIN_DIR, tmp_bul)

        for csv_path in tmp_points.glob("*.csv"):
            with csv_path.open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                fieldnames = list(reader.fieldnames or [])
                rows = list(reader)
            for row in rows:
                if row["date"] > as_of:
                    if row.get("river_discharge_m3s"):
                        row["river_discharge_m3s"] = "99999.0"
                    if row.get("temperature_2m_mean_c"):
                        row["temperature_2m_mean_c"] = "-95.0"
                    if row.get("wind_speed_10m_max_ms"):
                        row["wind_speed_10m_max_ms"] = "85.0"
            with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

        depths_csv = tmp_bul / "depths_2026.csv"
        with depths_csv.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        for row in rows:
            if row["date"] > as_of and row.get("depth_cm"):
                row["depth_cm"] = "10"
        next_day = (date.fromisoformat(as_of) + timedelta(days=1)).isoformat()
        rows.append(
            {
                **{k: "" for k in fieldnames},
                "date": next_day,
                "river": "Яна",
                "section": "Уэдей – залив Янский",
                "depth_cm": "15",
            }
        )
        with depths_csv.open("w", encoding="utf-8", newline="\n") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        clear_forecast_caches()
        after = build_region_forecast(REGIONS[rid], water_drop_cm=15, as_of_date=as_of)
        assert after == baselines[(rid, as_of)], f"Нарушена причинность для {rid} на {as_of}"


def test_quantiles_monotonicity_nonnegativity_and_probability_bounds() -> None:
    """Квантили не пересекаются (включая water_drop_cm > 0), глубины >= 0, вероятности в [0, 1]."""
    for rid, region in REGIONS.items():
        prev_fc: dict | None = None
        for wd in (0, 15, 30, 60, 120):
            fc = build_region_forecast(region, water_drop_cm=wd)
            assert 0.0 <= fc["overall_disruption_probability"] <= 1.0
            if prev_fc is not None:
                assert fc["overall_disruption_probability"] >= prev_fc["overall_disruption_probability"] - 1e-6

            for idx_n, node in enumerate(fc["nodes"]):
                assert 0.0 <= node["disruption_probability"] <= 1.0
                assert 0 <= node["forecast_depth_p02_cm"] <= node["forecast_depth_p05_cm"]
                assert node["forecast_depth_p05_cm"] <= node["forecast_depth_p10_cm"] <= node["forecast_min_depth_cm"]
                assert 0 <= node["navigable_window_days"] <= 60

                if prev_fc is not None:
                    prev_node = prev_fc["nodes"][idx_n]
                    assert node["forecast_min_depth_cm"] <= prev_node["forecast_min_depth_cm"]
                    assert node["navigable_window_days"] <= prev_node["navigable_window_days"]
                    assert node["disruption_probability"] >= prev_node["disruption_probability"] - 1e-6

                for day in node["days"]:
                    assert 0.0 <= day["depth_p01_cm"] <= day["depth_p02_cm"] <= day["depth_p05_cm"]
                    assert day["depth_p05_cm"] <= day["depth_p10_cm"] <= day["depth_p50_cm"]
                    assert 0.0 <= day["p_below_lgt_draft"] <= day["p_below_std_draft"] <= 1.0

                for dec in node["decades"]:
                    assert 0.0 <= dec["min_depth_p05_cm"] <= dec["min_depth_p10_cm"] <= dec["min_depth_p50_cm"]
                    assert 0.0 <= dec["p_below_lgt_draft"] <= dec["p_below_std_draft"] <= 1.0

                for seg in node["route"]:
                    for day in seg["days"]:
                        assert 0.0 <= day["depth_p01_cm"] <= day["depth_p02_cm"] <= day["depth_p05_cm"]
                        assert day["depth_p05_cm"] <= day["depth_p10_cm"] <= day["depth_p50_cm"]
                        assert 0.0 <= day["p_below_lgt_draft"] <= day["p_below_std_draft"] <= 1.0
                    for dec in seg["decades"]:
                        assert 0.0 <= dec["min_depth_p05_cm"] <= dec["min_depth_p10_cm"] <= dec["min_depth_p50_cm"]
                        assert 0.0 <= dec["p_below_lgt_draft"] <= dec["p_below_std_draft"] <= 1.0
                    for pt in seg["season_curve"]:
                        assert 0.0 <= pt["depth_p05_cm"] <= pt["depth_p50_cm"]

            prev_fc = fc


def test_forecast_speed_under_1s_per_region() -> None:
    """После загрузки бандла вызов build_region_forecast на новую дату занимает < 1 с на регион."""
    load_v3_bundle()
    for rid, region in REGIONS.items():
        # Прогрев чтения CSV, затем чистая дата без кэша предсказаний.
        build_region_forecast(region, water_drop_cm=0, as_of_date="2026-08-05")
        t0 = time.perf_counter()
        fc = build_region_forecast(region, water_drop_cm=0, as_of_date="2026-08-22")
        elapsed = time.perf_counter() - t0
        assert fc["as_of_date"] == "2026-08-22"
        assert elapsed < 1.0, f"{rid}: build_region_forecast занял {elapsed:.3f} с (>= 1.0 с)"


def test_api_as_of_date_validation_and_scrubber_endpoint() -> None:
    """GET /forecast?as_of_date= валидирует границы рядов (422), /forecast-scrubber отдаёт скраббер."""
    with TestClient(app) as client:
        r_ok = client.get("/api/regions/yakutia_2026/forecast?as_of_date=2026-08-20&water_drop_cm=10")
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["as_of_date"] == "2026-08-20"
        assert body["issued_at"] == "2026-08-20"
        assert body["scenario"]["water_drop_cm"] == 10
        assert len(body["nodes"][0]["days"]) == H_DAYS
        assert len(body["nodes"][0]["decades"]) == len(DECADE_WINDOWS)

        for bad_date in ("not-a-date", "1900-01-01", "1996-06-01", "2099-08-15"):
            r_bad = client.get(f"/api/regions/yakutia_2026/forecast?as_of_date={bad_date}")
            assert r_bad.status_code == 422, f"Ожидался 422 для as_of_date={bad_date}, получено {r_bad.status_code}"

        r_rr_ok = client.post(
            "/api/regions/yakutia_2026/reroute",
            json={"as_of_date": "2026-08-20", "water_drop_cm": 0},
        )
        assert r_rr_ok.status_code == 200
        assert r_rr_ok.json()["summary"]["groundings_count"] == 0

        r_rr_bad = client.post(
            "/api/regions/yakutia_2026/reroute",
            json={"as_of_date": "1900-01-01", "water_drop_cm": 0},
        )
        assert r_rr_bad.status_code == 422

        scrubber_path = ROOT / "data" / "forecast_scrubber_2026.json"
        assert scrubber_path.is_file()
        assert scrubber_path.stat().st_size < 3 * 1024 * 1024

        for rid in ("yakutia_2026", "evenkia_2026"):
            r_scr = client.get(f"/api/regions/{rid}/forecast-scrubber")
            assert r_scr.status_code == 200
            scr = r_scr.json()
            assert scr["region_id"] == rid
            assert scr["date_from"] == "2026-06-01"
            assert scr["date_to"] == "2026-10-15"
            assert len(scr["dates"]) == 137
            first_node = next(iter(scr["dates"][0]["nodes"].values()))
            assert "route" not in first_node
            assert len(first_node["days"]) == H_DAYS
            assert len(first_node["decades"]) == len(DECADE_WINDOWS)

        assert client.get("/api/regions/nonexistent_region/forecast-scrubber").status_code == 404


def test_solver_uses_real_v3_forecast_without_stub_warning_and_remaining_demand_monotonic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Солвер на встроенных регионах не падает в forecast_stub, а остаток спроса монотонно не растёт."""
    # Сбрасываем глобальный флаг предупреждения, чтобы ранние тесты с legacy-прогнозами не скрывали fallback.
    monkeypatch.setattr(solver_optimizer, "_STUB_WARNING_EMITTED", False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for rid, region in REGIONS.items():
            nav_start = region["historical_2026"]["navigation_start_date"]
            p_start = solve_reroute(region, RerouteRequest(as_of_date=nav_start), with_counterfactuals=False)
            for node in region["nodes"]:
                nid = node["id"]
                total_d = float(node["demand_cat1_tons"]) + float(node["demand_cat2_tons"])
                assert p_start.already_delivered_tons[nid] == 0.0
                assert p_start.remaining_demand_tons[nid] == pytest.approx(total_d, abs=1e-3)

            prev_rem_sum = sum(p_start.remaining_demand_tons.values())
            total_demand = prev_rem_sum
            prev_date = nav_start
            # Остаток может вырасти только на груз рейсов, сорванных на мели с грузом: он возвращается в пул
            # в дату back_in_pool_date (журнал отказов статус-кво, по которому считается F19).
            failure_log = status_quo_outcome(region).failure_log
            for probe_date in ("2026-06-20", "2026-07-17", "2026-08-14"):
                p = solve_reroute(region, RerouteRequest(as_of_date=probe_date), with_counterfactuals=False)
                rem_sum = sum(p.remaining_demand_tons.values())
                assert all(v >= 0.0 for v in p.remaining_demand_tons.values())
                assert 0.0 <= rem_sum <= total_demand + 1e-3
                back_in_pool = sum(
                    float(f["tons"])
                    for f in failure_log
                    if f["leg"] == "LOADED" and prev_date <= f["back_in_pool_date"] <= probe_date
                )
                assert rem_sum <= prev_rem_sum + back_in_pool + 1e-3, f"{rid}: остаток вырос на {probe_date}"
                prev_rem_sum = rem_sum
                prev_date = probe_date

            # На поздней дате (после шторма) сорванный в пути рейс может вернуться в пул спроса;
            # проверяем неотрицательность и баланс с полным спросом.
            p_late = solve_reroute(region, RerouteRequest(as_of_date="2026-09-10"), with_counterfactuals=False)
            assert all(v >= 0.0 for v in p_late.remaining_demand_tons.values())
            assert 0.0 <= sum(p_late.remaining_demand_tons.values()) <= total_demand + 1e-3

            t0 = time.perf_counter()
            cmp = compare_2026_retrospective(region)
            elapsed = time.perf_counter() - t0
            assert elapsed <= 60.0, f"{rid}: ретроспектива заняла {elapsed:.1f} с (> 60 с)"
            assert cmp["rolling_days"] > 0

    stub_warnings = [w for w in caught if "forecast_stub" in str(w.message)]
    assert stub_warnings == [], f"Обнаружен нежелательный fallback в forecast_stub: {stub_warnings}"


def test_b0_segment_persistence_band_and_ice_free_seasonal_outlook() -> None:
    """F36 + F37: при b=0 полоса не плоская и монотонная; сезонное окно не включает дни подо льдом."""
    yak = REGIONS["yakutia_2026"]
    fc_yak = build_region_forecast(yak, water_drop_cm=0, as_of_date="2026-08-14")
    bundle, _ = load_v3_bundle()
    yana_bar = next(n for n in fc_yak["nodes"] if n["node_id"] == "yana_bar")
    bar_seg = next(s for s in yana_bar["route"] if s["segment_id"] == "yana_bar_cut")
    assert bar_seg["rating"]["b"] == pytest.approx(0.0, abs=1e-4)
    for day in bar_seg["days"]:
        assert day["depth_p01_cm"] <= day["depth_p02_cm"] <= day["depth_p05_cm"] <= day["depth_p10_cm"] <= day["depth_p50_cm"]
        if bundle.get("persistence_band_enabled", False):
            assert day["depth_p05_cm"] < day["depth_p50_cm"], f"Плоская полоса на баре Яны при h={day['h']}"
            assert day["depth_p01_cm"] < day["depth_p05_cm"], f"Вырожденный хвост p01 при h={day['h']}"
            assert 0.001 < day["p_below_std_draft"] < 0.999
    for dec in bar_seg["decades"]:
        assert dec["min_depth_p05_cm"] <= dec["min_depth_p10_cm"] <= dec["min_depth_p50_cm"]
        if bundle.get("persistence_band_enabled", False):
            assert dec["min_depth_p05_cm"] < dec["min_depth_p50_cm"], f"Плоская декада на баре Яны: {dec}"

    for rid, region in REGIONS.items():
        fc = build_region_forecast(region, water_drop_cm=0)
        freeze_p50 = fc["freeze_up_forecast"]["p50"]
        for node in fc["nodes"]:
            so = node["seasonal_outlook"]
            assert so is not None
            # Безлёдное окно (01.06/20.05..ледостав) строго короче 184 сут (01.05..31.10).
            assert so["navigable_days_std"]["p10"] <= so["navigable_days_std"]["p50"] <= so["navigable_days_std"]["p90"]
            assert so["navigable_days_std"]["p90"] < 184, f"{rid}/{node['node_id']}: слишком много судоходных дней"
            assert so["recession_date"]["p10"] <= so["recession_date"]["p50"] <= so["recession_date"]["p90"]
            assert so["recession_date"]["p50"] < freeze_p50, (
                f"{rid}/{node['node_id']}: спад {so['recession_date']['p50']} не раньше ледостава {freeze_p50}"
            )
