"""Справочник региона и наблюдения для Forecast Chart (Sprint 4B)."""
from __future__ import annotations

import csv
import json
import math
from datetime import date, timedelta
from functools import lru_cache
from typing import Any

from backend.ops.common import (
    ROOT_DIR,
    OpsError,
    data_version,
    display_profile,
    file_sha256,
    parse_date,
    region_rivers,
)

MAX_OBSERVATION_POINTS = 400

PROVENANCE_LEGEND_RU = {
    "FACT_2026": "Факт 2026 (бюллетени РЕЧ-22, МинГОЧС, отчётность)",
    "MODEL": "Модельный расчёт (ML v3 / LP / rolling-симуляция)",
    "ASSUMPTION": "Допущение (документированный сценарный параметр)",
    "REANALYSIS_GLOFAS_V4": "Реанализ GloFAS v4 (модельный расход, не измерение)",
}


def _points_manifest() -> dict[str, Any]:
    from ml.config import POINTS_DIR

    path = POINTS_DIR / "manifest.json"
    sha = file_sha256(path)
    return _manifest_cached(str(path), sha)


@lru_cache(maxsize=4)
def _manifest_cached(path: str, _sha: str | None) -> dict[str, Any]:
    try:
        return json.loads(open(path, encoding="utf-8").read()).get("points", {})
    except (OSError, json.JSONDecodeError):
        return {}


def _level_posts() -> dict[str, list[tuple[date, float, str]]]:
    from ml.config import BULLETIN_DIR

    path = BULLETIN_DIR / "levels_2026.csv"
    return _level_posts_cached(str(path), file_sha256(path))


@lru_cache(maxsize=4)
def _level_posts_cached(path: str, _sha: str | None) -> dict[str, list[tuple[date, float, str]]]:
    out: dict[str, list[tuple[date, float, str]]] = {}
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if not row.get("level_cm") or row.get("qc_flag"):
                    continue
                try:
                    lvl = float(row["level_cm"])
                    dt = date.fromisoformat(row["date"])
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(lvl):
                    continue
                key = f"post:{row['river']}:{row['post']}"
                out.setdefault(key, []).append((dt, lvl, row.get("source_file") or ""))
    except OSError:
        return {}
    return {k: sorted(v) for k, v in out.items()}


def _segments(region: dict[str, Any]) -> list[dict[str, Any]]:
    manifest = _points_manifest()
    from ml.forecast_model import _get_bulletin_censored, _get_bulletin_depths

    depths = _get_bulletin_depths()
    censored = _get_bulletin_censored()
    out: dict[str, dict[str, Any]] = {}
    for node in region.get("nodes", []):
        for seg in node.get("route", []) or []:
            sid = str(seg["segment_id"])
            if sid in out:
                out[sid]["node_ids"].append(str(node["id"]))
                continue
            pid = seg.get("point_id")
            meta = manifest.get(str(pid), {}) if pid else {}
            key = (str(seg.get("bulletin_river") or node.get("river")), str(seg.get("bulletin_section") or ""))
            out[sid] = {
                "segment_id": sid,
                "name_ru": str(seg.get("name_ru") or sid),
                "river": str(node.get("river")),
                "kind": str(seg.get("kind", "shoal")),
                "node_ids": [str(node["id"])],
                "point_id": pid,
                "lat": meta.get("requested_lat"),
                "lon": meta.get("requested_lon"),
                "coordinates_source": "hydro_point_manifest.requested_lat_lon" if meta else None,
                "normal_depth_cm": seg.get("normal_depth_cm"),
                "bulletin_river": seg.get("bulletin_river"),
                "bulletin_section": seg.get("bulletin_section"),
                "transit_offset_days": seg.get("transit_offset_days"),
                "depth_observations_available": bool(seg.get("bulletin_section")) and (key in depths or key in censored),
                "provenance": str(seg.get("provenance", "ASSUMPTION")),
            }
    return list(out.values())


def _stations(region: dict[str, Any], segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    manifest = _points_manifest()
    rivers = set(region_rivers(region))
    stations: list[dict[str, Any]] = []
    seg_by_point: dict[str, list[str]] = {}
    for seg in segments:
        if seg.get("point_id"):
            seg_by_point.setdefault(str(seg["point_id"]), []).append(seg["segment_id"])
    for pid, meta in sorted(manifest.items()):
        if meta.get("river") not in rivers or meta.get("role") not in ("segment", "gauge"):
            continue
        stations.append(
            {
                "station_id": pid,
                "name": pid,
                "river": meta["river"],
                "kind": "discharge_point",
                "variables": ["discharge_m3s"],
                "lat": meta.get("requested_lat"),
                "lon": meta.get("requested_lon"),
                "segment_ids": seg_by_point.get(pid, []),
                "source": "GloFAS v4 consolidated (Open-Meteo flood API, локальная копия data/inputs/points)",
                "provenance": "REANALYSIS_GLOFAS_V4",
            }
        )
    for key in sorted(_level_posts()):
        _, river, post = key.split(":", 2)
        if river not in rivers:
            continue
        stations.append(
            {
                "station_id": key,
                "name": post,
                "river": river,
                "kind": "water_level_post",
                "variables": ["water_level_cm"],
                "lat": None,
                "lon": None,
                "segment_ids": [],
                "source": "Бюллетень РЕЧ-22 (уровни воды, data/inputs/lena_bulletins/levels_2026.csv)",
                "provenance": "FACT_2026",
            }
        )
    return stations


def _fleet(region: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for f in region.get("fleet", []):
        constraints = []
        if f.get("draft_loaded_cm"):
            constraints.append(f"Проходная осадка гружёным {f['draft_loaded_cm']} см (вкл. УКЦ), порожним {f.get('draft_empty_cm')} см")
        if f.get("max_seasonal_capacity_tons") is not None:
            constraints.append(f"Сезонный лимит {f['max_seasonal_capacity_tons']} т")
        if f.get("max_daily_flights") is not None:
            constraints.append(f"Не более {f['max_daily_flights']} рейсов в сутки")
        out.append(
            {
                "type": f["type"],
                "name": f.get("name", f["type"]),
                "display_profile": display_profile(f),
                "capacity_tons": float(f["capacity_tons"]),
                "draft_loaded_cm": f.get("draft_loaded_cm") or None,
                "draft_empty_cm": f.get("draft_empty_cm") or None,
                "draft_hull_cm": f.get("draft_hull_cm"),
                "vessels_count": f.get("vessels_count"),
                "max_seasonal_capacity_tons": f.get("max_seasonal_capacity_tons"),
                "max_daily_flights": f.get("max_daily_flights"),
                "loading_days": f.get("loading_days"),
                "tariff_rub_per_ton": f.get("tariff_rub_per_ton"),
                "cost_per_flight_rub": f.get("cost_per_flight_rub"),
                "constraints_ru": constraints,
                "notes_ru": f.get("notes_ru"),
                "provenance": str(f.get("provenance", "ASSUMPTION")),
            }
        )
    return out


def build_reference(region: dict[str, Any]) -> dict[str, Any]:
    from solver.optimizer import plan_capabilities

    segments = _segments(region)
    nodes = []
    for n in region.get("nodes", []):
        facts = [k for k in ("delivered_fact_tons", "delivered_fact_cat1_tons", "delivered_fact_cat2_tons",
                             "fact_2026_min_depth_cm", "population") if n.get(k) is not None]
        nodes.append(
            {
                "node_id": n["id"],
                "name": n["name"],
                "river": n["river"],
                "lat": float(n["lat"]),
                "lon": float(n["lon"]),
                "population": n.get("population"),
                "demand_cat1_tons": float(n["demand_cat1_tons"]),
                "demand_cat2_tons": float(n["demand_cat2_tons"]),
                "delivered_fact_tons": n.get("delivered_fact_tons"),
                "delivered_fact_cat1_tons": n.get("delivered_fact_cat1_tons"),
                "delivered_fact_cat2_tons": n.get("delivered_fact_cat2_tons"),
                "available_facts": facts,
                "segment_ids": [str(s["segment_id"]) for s in n.get("route", []) or []],
                "hydropost_status": n.get("hydropost_status"),
                "cargo_ready_date": n.get("cargo_ready_date"),
                "river_transit_days": n.get("river_transit_days"),
                "lighterage_transit_days": n.get("lighterage_transit_days"),
                "field_provenance": n.get("field_provenance") or {},
                "provenance": str(n.get("provenance", region.get("provenance", "ASSUMPTION"))),
            }
        )
    return {
        "region_id": region["region_id"],
        "name": region["name"],
        "short_name": region.get("short_name"),
        "is_dynamic": bool(region.get("is_dynamic")),
        "rivers": region_rivers(region),
        "center": region.get("center"),
        "planned_tons": region.get("planned_tons"),
        "delivered_fact_tons": region.get("delivered_fact_tons"),
        "historical_2026": region.get("historical_2026") or {},
        "navigation_constraints": region.get("navigation_constraints") or {},
        "carrier": region.get("carrier") or {},
        "nodes": nodes,
        "segments": segments,
        "stations": _stations(region, segments),
        "fleet": _fleet(region),
        "capabilities": plan_capabilities(),
        "data_version": data_version(region),
        "provenance_legend_ru": PROVENANCE_LEGEND_RU,
    }


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

def build_observations(
    region: dict[str, Any],
    *,
    variable: str,
    station_id: str | None,
    segment_id: str | None,
    date_from: str | None,
    date_to: str | None,
    as_of_date: str | None,
    purpose: str,
) -> dict[str, Any]:
    rid = region["region_id"]
    as_of = parse_date(as_of_date, "as_of_date")
    d_from = parse_date(date_from, "from")
    d_to = parse_date(date_to, "to")
    if purpose == "operational" and as_of is None:
        raise OpsError(422, "as_of_date_required", "В операционном режиме обязателен as_of_date (наблюдения только до даты выпуска)")
    if d_to is None:
        d_to = as_of or date(2026, 12, 31)
    if d_from is None:
        d_from = d_to - timedelta(days=60)
    if d_from > d_to:
        raise OpsError(422, "invalid_range", "from позже to")
    cutoff = d_to
    notes: list[str] = []
    if purpose == "operational" and as_of is not None and as_of < d_to:
        cutoff = as_of
        notes.append(f"Операционный режим: наблюдения после даты выпуска {as_of.isoformat()} скрыты")

    segments = {s["segment_id"]: s for s in _segments(region)}
    stations = {s["station_id"]: s for s in _stations(region, list(segments.values()))}
    points: list[dict[str, Any]] = []
    unit = {"depth_cm": "cm", "water_level_cm": "cm", "discharge_m3s": "m3/s"}[variable]

    if variable == "depth_cm":
        if segment_id is None:
            raise OpsError(422, "segment_required", "Для depth_cm нужен segment_id (гарантированная глубина участка)")
        seg = segments.get(segment_id)
        if seg is None:
            raise OpsError(422, "invalid_scope", f"Участок '{segment_id[:64]}' не относится к региону '{rid}'")
        if station_id is not None:
            raise OpsError(422, "invalid_scope", "depth_cm задаётся участком (segment_id), а не станцией")
        from ml.forecast_model import _get_bulletin_censored, _get_bulletin_depths

        key = (str(seg.get("bulletin_river") or seg["river"]), str(seg.get("bulletin_section") or ""))
        for d, v in _get_bulletin_depths().get(key, ()):
            fv = float(v)
            if d_from <= d <= cutoff and math.isfinite(fv):
                points.append({"date": d.isoformat(), "value": fv, "source": "РЕЧ-22 (мин. точный замер перекатов участка)",
                               "provenance": "FACT_2026", "quality": "measured", "observed_at": None})
        for d, v in _get_bulletin_censored().get(key, ()):
            fv = float(v)
            if d_from <= d <= cutoff and math.isfinite(fv):
                points.append({"date": d.isoformat(), "value": fv, "source": "РЕЧ-22 (только «глубже N см»)",
                               "provenance": "FACT_2026", "quality": "lower_bound", "observed_at": None})
        if not seg.get("bulletin_section"):
            notes.append("Для участка нет раздела бюллетеня РЕЧ-22: прямые замеры глубины отсутствуют")
        notes.append("Глубина участка = минимум точных замеров перекатов раздела за день (как якорь ML v3); "
                     "«глубже N см» — нестрогая нижняя граница (quality=lower_bound), не точное измерение")
    elif variable == "water_level_cm":
        if station_id is None or not station_id.startswith("post:"):
            raise OpsError(422, "station_required", "Для water_level_cm нужен station_id уровнемерного поста (post:...)")
        if station_id not in stations:
            raise OpsError(422, "invalid_scope", f"Пост '{station_id[:80]}' не относится к региону '{rid}'")
        for d, v, src in _level_posts().get(station_id, []):
            if d_from <= d <= cutoff:
                points.append({"date": d.isoformat(), "value": v, "source": "РЕЧ-22 (уровень воды над нулём поста)",
                               "provenance": "FACT_2026", "quality": "measured", "observed_at": None, "source_file": src})
        notes.append("Уровень воды (см над нулём поста) не равен гарантированной глубине участка")
    else:
        pid = station_id
        if pid is None and segment_id is not None:
            seg = segments.get(segment_id)
            if seg is None:
                raise OpsError(422, "invalid_scope", f"Участок '{segment_id[:64]}' не относится к региону '{rid}'")
            pid = seg.get("point_id")
        if pid is None or pid not in stations or stations[pid]["kind"] != "discharge_point":
            raise OpsError(422, "invalid_scope", "Для discharge_m3s нужен station_id расходной точки региона или segment_id")
        from ml.config import POINTS_DIR

        try:
            with open(POINTS_DIR / f"{pid}.csv", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    d = date.fromisoformat(row["date"])
                    if d < d_from or d > cutoff or not row.get("river_discharge_m3s"):
                        continue
                    try:
                        val = float(row["river_discharge_m3s"])
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(val):
                        continue
                    points.append({"date": d.isoformat(), "value": val,
                                   "source": "GloFAS v4 consolidated", "provenance": "REANALYSIS_GLOFAS_V4",
                                   "quality": "model_reanalysis", "observed_at": None})
        except OSError:
            pass
        station_id = pid
        notes.append("Расход — реанализ GloFAS v4 (модель), не измерение гидропоста")

    points.sort(key=lambda p: (p["date"], p["quality"]))
    truncated = len(points) > MAX_OBSERVATION_POINTS
    if truncated:
        points = points[-MAX_OBSERVATION_POINTS:]
        notes.append(f"Выборка ограничена последними {MAX_OBSERVATION_POINTS} точками; сузьте from/to")
    coverage = "available" if points else "no_data"
    return {
        "region_id": rid,
        "variable": variable,
        "unit": unit,
        "station_id": station_id,
        "segment_id": segment_id,
        "purpose": purpose,
        "as_of_date": as_of.isoformat() if as_of else None,
        "date_from": d_from.isoformat(),
        "date_to": d_to.isoformat(),
        "coverage": coverage,
        "reason_ru": None if points else "Нет наблюдений в выбранном окне",
        "truncated": truncated,
        "points": points,
        "notes_ru": notes,
    }


_ = ROOT_DIR
