"""Тесты операционных моделей: готовность автозимников (ice_road_model) и штормовые простои (storm_risk)."""

from __future__ import annotations

import copy
from datetime import date

import numpy as np
import pytest

from ml.ice_road_model import predict_ice_road_readiness
from ml.series import PointSeries, load_point_series
from ml.storm_risk import predict_storm_downtime_risk


def _mutate_future_series(ps: PointSeries, as_of: str) -> PointSeries:
    """Возвращает копию PointSeries с мутированными температурой/снегом/ветром строго после as_of."""
    mut = copy.deepcopy(ps)
    future_mask = mut.dates > np.datetime64(as_of)
    assert np.any(future_mask)
    mut.temperature = mut.temperature.copy()
    mut.snowfall = mut.snowfall.copy()
    mut.wind = mut.wind.copy()
    mut.gust = mut.gust.copy()
    mut.temperature[future_mask] = 25.0
    mut.snowfall[future_mask] = 50.0
    mut.wind[future_mask] = 35.0
    mut.gust[future_mask] = 45.0
    return mut


@pytest.mark.parametrize("point_id", ["yana_kuyginsky", "indigirka_sypnoy", "evenkia_tura_reach"])
def test_ice_road_readiness_monotonic_and_causal(point_id: str) -> None:
    as_of = "2026-11-15"
    ps = load_point_series(point_id)
    base = predict_ice_road_readiness(point_id, as_of, freeze_up_date="2026-10-10", ps=ps)
    mut = predict_ice_road_readiness(point_id, as_of, freeze_up_date="2026-10-10", ps=_mutate_future_series(ps, as_of))

    # Строгая причинность: мутация погоды после as_of не влияет на прогноз
    assert base == mut
    assert base["climatology_years"] >= 25
    assert base["observed_fdd"] > 0.0
    assert base["observed_ice_cm"] > 0.0

    # Монотонность по квантилям (p10 <= p50 <= p90) и по классам нагрузки (10t <= 20t <= 30t)
    od = base["opening_dates"]
    for cls in ("10t", "20t", "30t"):
        e = od[cls]
        assert date.fromisoformat(e["p10_date"]) <= date.fromisoformat(e["p50_date"]) <= date.fromisoformat(e["p90_date"])
        assert 0.0 <= e["prob_ready_by_dec15"] <= e["prob_ready_by_jan01"] <= 1.0
        assert e["gap_after_freeze_days"] >= 0
    assert date.fromisoformat(od["10t"]["p50_date"]) <= date.fromisoformat(od["20t"]["p50_date"]) <= date.fromisoformat(od["30t"]["p50_date"])


@pytest.mark.parametrize("point_id", ["yana_bar", "indigirka_bar"])
def test_storm_downtime_risk_bounds_and_causality(point_id: str) -> None:
    as_of = "2026-08-20"
    ps = load_point_series(point_id)
    base = predict_storm_downtime_risk(point_id, as_of, ps=ps)
    mut = predict_storm_downtime_risk(point_id, as_of, ps=_mutate_future_series(ps, as_of))

    assert base == mut
    assert len(base["days"]) == 14
    assert 0.0 <= base["expected_storm_days_14d"] <= 14.0
    assert 0.0 <= base["max_storm_prob_14d"] <= 1.0
    for day in base["days"]:
        assert 0.0 <= day["prob_storm_downtime"] <= 1.0
        assert 0.0 <= day["climatology_prob"] <= 1.0


def test_forecast_ice_road_does_not_leak_future_freeze_up_date() -> None:
    """Мутация будущего historical_2026.freeze_up_date не должна менять ice_road_readiness и predicted_dead_gap_days."""
    import json
    from pathlib import Path
    from ml.forecast_model import build_region_forecast

    root = Path(__file__).resolve().parents[1]
    regions = {
        r["region_id"]: r for r in json.loads((root / "data" / "regions_2026.json").read_text(encoding="utf-8"))["regions"]
    }
    yak = regions["yakutia_2026"]
    yak_mut = copy.deepcopy(yak)
    yak_mut["historical_2026"]["freeze_up_date"] = "2026-10-25"

    fc_base = build_region_forecast(yak, water_drop_cm=0, as_of_date="2026-08-20")
    fc_mut = build_region_forecast(yak_mut, water_drop_cm=0, as_of_date="2026-08-20")
    assert fc_base["ice_road_readiness"] == fc_mut["ice_road_readiness"]
    assert fc_base["predicted_winter_road_open_date"] == fc_mut["predicted_winter_road_open_date"]
    assert fc_base["predicted_dead_gap_days"] == fc_mut["predicted_dead_gap_days"]


def test_operational_risk_endpoint_returns_causal_gap_after_freeze() -> None:
    """GET /api/regions/{id}/operational-risk возвращает непустой причинный gap_after_freeze_days."""
    from backend.main import get_region_operational_risk

    res = get_region_operational_risk("yakutia_2026", as_of_date="2026-08-20")
    assert res["provenance"] == "MODEL"
    od30 = (res["ice_road_readiness"] or {}).get("opening_dates", {}).get("30t", {})
    assert isinstance(od30.get("gap_after_freeze_days"), int)
    assert od30["gap_after_freeze_days"] > 0
    assert (res["storm_downtime_risk"] or {}).get("expected_storm_days_14d", -1) >= 0.0

