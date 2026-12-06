"""Материализованный дневной индекс сезона 2026 (Sprint 4B) — ``data/ops_materialized_2026.json``.

Строится офлайн ``python scripts/build_ops_materialized.py`` (тот же ML v3 прогноз и тот же rolling LP,
что ретроспектива /compare-2026). Витрины snapshot/timeline/logistics читают только этот файл и БД:
движение слайдера не запускает прогноз или солвер.

Содержимое по региону:
- ``segments[date][segment_id]`` — риск участка по выпуску прогноза на дату (max p_below_std_draft на 1–14 сут,
  min p10 глубины), только в домене скраббера;
- ``season.status_quo|scenario[date]`` — накопленное модельное состояние на начало дня (доставлено по узлу,
  категории и виду флота, в пути, остаток спроса, срывы, простой, фрахт);
- ``trips.scenario`` — модельные рейсы ML v3 симуляции (отправление/прибытие/срыв) для логистики.
"""
from __future__ import annotations

import json
import threading
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from backend.ops.common import ROOT_DIR, active_model_version, data_version, file_sha256

MATERIALIZED_PATH = ROOT_DIR / "data" / "ops_materialized_2026.json"
SCHEMA_VERSION = "1.0"

_LOCK = threading.Lock()
_CACHE: tuple[tuple[str, int, int], dict[str, Any]] | None = None


def risk_level_from_probability(prob: float | None) -> str:
    """Те же пороги, что ml.forecast_model._risk_level (ALERT_THRESHOLD=0.45)."""
    if prob is None:
        return "UNKNOWN"
    from ml.forecast_model import _risk_level

    return _risk_level(float(prob))


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_materialized() -> dict[str, Any] | None:
    global _CACHE
    try:
        st = MATERIALIZED_PATH.stat()
    except OSError:
        return None
    key = (str(MATERIALIZED_PATH), st.st_mtime_ns, st.st_size)
    cached = _CACHE
    if cached is not None and cached[0] == key:
        return cached[1]
    with _LOCK:
        cached = _CACHE
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            payload = json.loads(MATERIALIZED_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        _CACHE = (key, payload)
        return payload


def region_materialized(region: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Возвращает (данные региона | None, статус свежести)."""
    payload = load_materialized()
    rid = str(region["region_id"])
    status: dict[str, Any] = {"available": False, "stale": False, "reason_ru": None}
    if payload is None:
        status["reason_ru"] = "Нет data/ops_materialized_2026.json — запустите scripts/build_ops_materialized.py"
        return None, status
    entry = (payload.get("regions") or {}).get(rid)
    if entry is None:
        status["reason_ru"] = f"Регион '{rid}' не материализован (drop-in/новый регион): дневная динамика недоступна"
        return None, status
    status["available"] = True
    mv = active_model_version()
    dv = data_version(region)
    stale_reasons = []
    if entry.get("model_version") != mv:
        stale_reasons.append(f"версия модели {entry.get('model_version')} ≠ активной {mv}")
    if entry.get("data_version") != dv:
        stale_reasons.append(f"версия данных {entry.get('data_version')} ≠ текущей {dv}")
    if stale_reasons:
        status["stale"] = True
        status["reason_ru"] = "Материализация устарела: " + "; ".join(stale_reasons) + ". Пересоберите предрасчёт."
    status["model_version"] = entry.get("model_version")
    status["data_version"] = entry.get("data_version")
    return entry, status


# ---------------------------------------------------------------------------
# Builder (offline only)
# ---------------------------------------------------------------------------

def _state_block(region: dict[str, Any], state: Any, ctx: Any) -> dict[str, Any]:
    delivered: dict[str, float] = defaultdict(float)
    delivered_cat: dict[str, float] = defaultdict(float)
    voyages: dict[str, float] = defaultdict(float)
    freight = 0.0
    fleet = {f["type"]: f for f in region["fleet"]}
    for sh in state.delivered:
        delivered[f"{sh.node_id}|{sh.category}|{sh.mode}"] += sh.tons
        delivered_cat[f"{sh.node_id}|{sh.category}"] += sh.tons
        cap = max(1.0, float(fleet[sh.mode]["capacity_tons"])) * max(0.01, sh.load_fraction)
        voyages[sh.mode] += sh.tons / cap
        freight += sh.tons * float(fleet[sh.mode]["tariff_rub_per_ton"]) / max(0.01, sh.load_fraction)
    in_transit: dict[str, float] = defaultdict(float)
    for trip in state.pending:
        if not trip.delivered:
            in_transit[f"{trip.shipment.node_id}|{trip.shipment.category}|{trip.shipment.mode}"] += trip.shipment.tons
    returning: dict[str, float] = defaultdict(float)
    for _avail, (nid, cat), tons in state.returning:
        returning[f"{nid}|{cat}"] += tons
    rate = float((region.get("carrier") or {}).get("demurrage_rate_rub_per_day", 220_000.0))
    return {
        "delivered_tons": {k: round(v, 3) for k, v in sorted(delivered.items())},
        "in_transit_tons": {k: round(v, 3) for k, v in sorted(in_transit.items())},
        "returning_tons": {k: round(v, 3) for k, v in sorted(returning.items())},
        "remaining_demand_tons": {f"{n}|{c}": round(v, 3) for (n, c), v in sorted(state.demand.items())},
        "voyages_equivalent": {k: round(v, 3) for k, v in sorted(voyages.items())},
        "failed_trips_loaded": int(state.failed_outbound),
        "failed_trips_empty_return": int(state.failed_return),
        "idle_vessel_days": round(float(state.idle_vessel_days), 3),
        "freight_mln_rub": round(freight / 1e6, 4),
        "demurrage_mln_rub": round(float(state.idle_vessel_days) * rate / 1e6, 4),
        "lighterage_used_tons": round(float(state.lgt_used_tons), 3),
    }


def _segment_states_for_forecast(fc: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for node in fc.get("nodes", []):
        for seg in node.get("route", []) or []:
            sid = str(seg["segment_id"])
            days = seg.get("days") or []
            if not days:
                continue
            p_max = max(float(d.get("p_below_std_draft", 0.0)) for d in days)
            worst = max(days, key=lambda d: float(d.get("p_below_std_draft", 0.0)))
            entry = {
                "p_below_std_draft_max": round(p_max, 3),
                "p_below_lgt_draft_max": round(max(float(d.get("p_below_lgt_draft", 0.0)) for d in days), 3),
                "depth_p10_min_cm": round(min(float(d["depth_p10_cm"]) for d in days), 1),
                "worst_date": worst.get("date"),
                "anchor_source": (seg.get("anchor") or {}).get("source"),
                "node_ids": [str(node["node_id"])],
            }
            if sid in out:
                prev = out[sid]
                prev["node_ids"] = sorted(set(prev["node_ids"]) | {str(node["node_id"])})
                if entry["p_below_std_draft_max"] > prev["p_below_std_draft_max"]:
                    entry["node_ids"] = prev["node_ids"]
                    out[sid] = entry
            else:
                out[sid] = entry
    return out


def build_region_materialized(region: dict[str, Any], scrubber_dates: list[str]) -> dict[str, Any]:
    from solver.rolling import cached_region_forecast, season_daily_snapshots

    daily = season_daily_snapshots(region)
    ctx = daily["context"]
    season: dict[str, dict[str, Any]] = {"status_quo": {}, "scenario": {}}
    for name in ("status_quo", "scenario"):
        for iso, st in sorted(daily[name].items()):
            season[name][iso] = _state_block(region, st, ctx)
    segments: dict[str, Any] = {}
    for iso in scrubber_dates:
        segments[iso] = _segment_states_for_forecast(cached_region_forecast(region, iso))
    # Модельные рейсы ML v3 симуляции: из финального снимка (доставленные) + журнал срывов.
    final_key = max(daily["scenario"]) if daily["scenario"] else None
    trips: list[dict[str, Any]] = []
    if final_key is not None:
        final_state = daily["scenario"][final_key]
        fleet = {f["type"]: f for f in region["fleet"]}
        for sh in final_state.delivered:
            cap = max(1.0, float(fleet[sh.mode]["capacity_tons"]))
            trips.append(
                {
                    "node_id": sh.node_id,
                    "cargo_category": sh.category,
                    "fleet_type": sh.mode,
                    "tons": round(sh.tons, 3),
                    "load_fraction": round(sh.load_fraction, 4),
                    "voyages_count": max(1, int(-(-(sh.tons - 1e-8) // (cap * max(0.01, sh.load_fraction))))),
                    "departure_date": sh.departure_date.isoformat() if sh.departure_date else None,
                    "arrival_date": sh.arrival_date.isoformat() if sh.arrival_date else None,
                    "outcome": "delivered",
                    "failed_on_date": None,
                }
            )
        for f in final_state.failure_log:
            if f.get("leg") != "LOADED":
                continue
            trips.append(
                {
                    "node_id": f["node_id"],
                    "cargo_category": None,
                    "fleet_type": f["mode"],
                    "tons": f["tons"],
                    "load_fraction": None,
                    "voyages_count": None,
                    "departure_date": f.get("departure_date"),
                    "arrival_date": None,
                    "outcome": "failed_loaded",
                    "failed_on_date": f["date"],
                    "segment_id": f.get("segment_id"),
                }
            )
        trips.sort(key=lambda t: (t["departure_date"] or "", t["node_id"], t["fleet_type"], t["outcome"]))
    return {
        "region_id": region["region_id"],
        "model_version": active_model_version(),
        "data_version": data_version(region),
        "risk_quantile": round(float(daily["risk_quantile"]), 4),
        "season_start": ctx.start.isoformat(),
        "freeze_date": ctx.freeze.isoformat(),
        "season": season,
        "segments": segments,
        "trips": {"scenario": trips},
    }


def build_materialized(regions: dict[str, dict[str, Any]], scrubber: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rid, region in regions.items():
        sc = (scrubber.get("regions") or {}).get(rid) or {}
        dates = [row["as_of_date"] for row in sc.get("dates", [])]
        out[rid] = build_region_materialized(region, dates)
    from ml.forecast_model import BUNDLE_PATH

    return {
        "schema_version": SCHEMA_VERSION,
        "model_bundle_sha256": file_sha256(BUNDLE_PATH),
        "regions": out,
    }


def season_state_on(entry: dict[str, Any], scenario: str, day: date) -> tuple[dict[str, Any] | None, str]:
    """Состояние на начало дня. До старта навигации — пустое (ничего не доставлено), после ледостава —
    последний речной снимок (сезон закрыт; зимник/авиация дневной динамики не имеют)."""
    states = (entry.get("season") or {}).get(scenario) or {}
    if not states:
        return None, "no_data"
    keys = sorted(states)
    iso = day.isoformat()
    if iso in states:
        return states[iso], "available"
    if iso < keys[0]:
        return None, "before_season"
    return states[keys[-1]], "after_river_season"


def day_iter(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


__all__ = [
    "MATERIALIZED_PATH",
    "build_materialized",
    "load_materialized",
    "region_materialized",
    "risk_level_from_probability",
    "season_state_on",
]
_ = Path  # keep import for type tooling
