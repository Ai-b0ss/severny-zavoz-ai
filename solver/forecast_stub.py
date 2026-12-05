from __future__ import annotations

import csv
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any


POINTS_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_cache" / "points"
# ASSUMPTION: ширина окна для исторической климатологии GloFAS.
CLIMATOLOGY_WINDOW_DAYS = 15
# ASSUMPTION: показатель кривой расхода и глубины для тестового прогноза.
RATING_EXPONENT = 0.40
# ASSUMPTION: половодье приходится на конец мая, затем глубина снижается.
FLOOD_PEAK_DAY = 145
FLOOD_RECESSION_DAYS = 100
FLOOD_PEAK_MULTIPLIER = 1.65
LOW_WATER_MULTIPLIER = 0.55


@lru_cache(maxsize=32)
def _point_history(point_id: str) -> tuple[tuple[date, float], ...]:
    path = POINTS_DIR / f"{point_id}.csv"
    if not path.is_file():
        return ()
    values: list[tuple[date, float]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = row.get("river_discharge_m3s", "")
            if raw and float(raw) > 0:
                values.append((date.fromisoformat(row["date"]), float(raw)))
    return tuple(values)


def _climatology_ratio(point_id: str, target: date, issued: date) -> float:
    values: list[float] = []
    reference: list[float] = []
    for observed, discharge in _point_history(point_id):
        if observed >= issued:
            continue
        if abs(observed.timetuple().tm_yday - target.timetuple().tm_yday) <= CLIMATOLOGY_WINDOW_DAYS:
            values.append(discharge)
        if abs(observed.timetuple().tm_yday - issued.timetuple().tm_yday) <= CLIMATOLOGY_WINDOW_DAYS:
            reference.append(discharge)
    if not values or not reference:
        return 1.0
    return max(0.1, (sum(values) / len(values)) / (sum(reference) / len(reference)))


def _seasonal_depth(normal_depth: float, target: date) -> float:
    elapsed = max(0, target.timetuple().tm_yday - FLOOD_PEAK_DAY)
    share = min(1.0, elapsed / FLOOD_RECESSION_DAYS)
    return normal_depth * (FLOOD_PEAK_MULTIPLIER * (1.0 - share) + LOW_WATER_MULTIPLIER * share)


def build_stub_forecast(
    region: dict[str, Any], water_drop_cm: int = 0, as_of_date: str | None = None
) -> dict[str, Any]:
    history = region["historical_2026"]
    issued = date.fromisoformat(as_of_date) if as_of_date else date.fromisoformat(history["disruption_date"]) - timedelta(days=14)
    freeze = date.fromisoformat(history["freeze_up_date"])
    nodes: list[dict[str, Any]] = []
    for node in region["nodes"]:
        route: list[dict[str, Any]] = []
        for segment in node["route"]:
            series: list[dict[str, Any]] = []
            for horizon in range(1, max(61, (freeze - issued).days + 1)):
                target = issued + timedelta(days=horizon)
                climatology_ratio = _climatology_ratio(segment["point_id"], target, issued) if horizon in (1, 15, 35, 61) else 1.0
                center = max(0.0, _seasonal_depth(float(segment["normal_depth_cm"]), target) * climatology_ratio ** RATING_EXPONENT - water_drop_cm)
                # ASSUMPTION: неопределённость тестовой кривой растёт с горизонтом.
                uncertainty = min(45.0, 8.0 + 0.35 * horizon)
                series.append({"date": target.isoformat(), "h": horizon, "depth_p50_cm": round(center, 2),
                               "depth_p10_cm": round(max(0.0, center - uncertainty * 0.7), 2),
                               "depth_p05_cm": round(max(0.0, center - uncertainty), 2),
                               "depth_p02_cm": round(max(0.0, center - uncertainty * 1.2), 2),
                               "depth_p01_cm": round(max(0.0, center - uncertainty * 1.4), 2),
                               "p_below_std_draft": 0.5 if center < node["normal_depth_cm"] else 0.1,
                               "p_below_lgt_draft": 0.2 if center < node["normal_depth_cm"] else 0.05})
            decades = []
            for start_h in (15, 25, 35, 45, 55):
                subset = series[start_h - 1:min(start_h + 9, len(series))]
                decades.append({"start": subset[0]["date"], "end": subset[-1]["date"], "h_from": start_h,
                                "h_to": min(start_h + 9, len(series)),
                                "min_depth_p05_cm": min(item["depth_p05_cm"] for item in subset),
                                "min_depth_p50_cm": min(item["depth_p50_cm"] for item in subset),
                                "p_below_std_draft": max(item["p_below_std_draft"] for item in subset),
                                "p_below_lgt_draft": max(item["p_below_lgt_draft"] for item in subset),
                                "source": "CLIMATOLOGY"})
            route.append({"segment_id": segment["segment_id"], "name_ru": segment["name_ru"],
                          "kind": segment["kind"], "transit_offset_days": segment["transit_offset_days"],
                          "bulletin_section": segment.get("bulletin_section"), "days": series[:14],
                          "decades": decades, "season_curve": [{"date": item["date"],
                          "depth_p05_cm": item["depth_p05_cm"], "depth_p50_cm": item["depth_p50_cm"],
                          "source": "CLIMATOLOGY_ANCHORED"} for item in series[60:]]})
        nodes.append({"node_id": node["id"], "route": route})
    return {"region_id": region["region_id"], "as_of_date": issued.isoformat(),
            "freeze_up_forecast": {"p10": freeze.isoformat(), "p50": freeze.isoformat(),
                                   "p90": freeze.isoformat(), "provenance": "ASSUMPTION"},
            "nodes": nodes, "model_version": "solver-stub-v3"}
