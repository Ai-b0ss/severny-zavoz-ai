from __future__ import annotations

import csv
import json
import math
import os
import threading
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from ml import forecast_model as _ml_forecast_model
from ml.bundle import rating_for_date
from ml.config import ANCHOR_CARRY_MAX_AGE_DAYS, BULLETIN_DIR
from ml.forecast_model import BUNDLE_PATH, build_region_forecast, load_v3_bundle
from ml.rating import compute_synthetic_bias_ratio
from solver.forecast_stub import (
    POINTS_DIR,
    RATING_EXPONENT,
    _seasonal_depth,
    build_stub_forecast,
    synthesize_default_route,
)
from solver.lp_engine import (
    CAT1_UNMET_PENALTY_RUB_PER_TON,
    DAILY_HORIZON_DAYS,
    LPResult,
    Shipment,
    calibrated_rolling_risk_quantile,
    optimize,
)
from solver.models import CorporateFleetMetrics, ReroutePlan, RerouteRequest, to_dict


ROOT = Path(__file__).resolve().parent.parent
# ASSUMPTION: измерение бюллетеня старше трёх суток не представляет дату прохода.
MAX_BULLETIN_AGE_DAYS = 3


def _file_sig(path: Path) -> tuple[str, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=4)
def _load_bulletin_depths_cached(
    sig: tuple[str, int, int],
) -> dict[tuple[str, str], tuple[tuple[date, float], ...]]:
    observations: dict[tuple[str, str], list[tuple[date, float]]] = defaultdict(list)
    with Path(sig[0]).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("depth_cm") and row.get("censored") != "gt" and not row.get("qc_flag"):
                try:
                    depth_val = float(row["depth_cm"])
                    dt_val = date.fromisoformat(row["date"])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(depth_val):
                    observations[(row["river"], row["section"])].append((dt_val, depth_val))
    return {key: tuple(sorted(values)) for key, values in observations.items()}


def _bulletin_depths() -> dict[tuple[str, str], tuple[tuple[date, float], ...]]:
    path = BULLETIN_DIR / "depths_2026.csv"
    sig = _file_sig(path)
    if sig is None:
        return {}
    return _load_bulletin_depths_cached(sig)


@lru_cache(maxsize=64)
def _point_discharge_cached(signature: tuple[str, int, int]) -> dict[date, float]:
    values: dict[date, float] = {}
    with Path(signature[0]).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = row.get("river_discharge_m3s")
            if raw:
                try:
                    q_val = float(raw)
                    dt_val = date.fromisoformat(row["date"])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(q_val):
                    values[dt_val] = q_val
    return values


def _point_discharge(point_id: str) -> dict[date, float]:
    signature = _file_sig(POINTS_DIR / f"{point_id}.csv")
    return _point_discharge_cached(signature) if signature else {}


@lru_cache(maxsize=64)
def _point_open_water_median_cached(signature: tuple[str, int, int], target_year: int) -> float | None:
    """Open-water (May-Oct) median discharge strictly before target_year (rating curve reference)."""
    values = _point_discharge_cached(signature)
    if not values:
        return None
    ow = sorted(
        val for observed, val in values.items()
        if observed.year < target_year and 5 <= observed.month <= 10 and val > 0
    )
    if not ow:
        return None
    mid = len(ow) // 2
    return ow[mid] if len(ow) % 2 == 1 else 0.5 * (ow[mid - 1] + ow[mid])


def _point_open_water_median(point_id: str, target_year: int) -> float | None:
    signature = _file_sig(POINTS_DIR / f"{point_id}.csv")
    return _point_open_water_median_cached(signature, target_year) if signature else None


def _segment_carry_exponent(segment_id: str | None, passage_date: date) -> float:
    """Return RATING_EXPONENT for discharge-driven segments, or 0.0 for b=0 bar segments after calibration."""
    if segment_id:
        try:
            bundle, _ = load_v3_bundle()
            ratings = bundle.get("ratings") or {}
            if segment_id in ratings:
                rt = rating_for_date(bundle, segment_id, passage_date.isoformat())
                return 0.0 if float(rt.get("b", RATING_EXPONENT)) <= 1e-9 else RATING_EXPONENT
        except (FileNotFoundError, KeyError, ValueError):
            pass
    return RATING_EXPONENT


def _region_segment_specs(
    region: dict[str, Any], target_year: int
) -> tuple[tuple[str, str | None, str | None, str, float, float], ...]:
    specs: list[tuple[str, str | None, str | None, str, float, float]] = []
    seen: set[str] = set()
    for node in region.get("nodes", []):
        for seg in synthesize_default_route(node):
            seg_id = str(seg["segment_id"])
            if seg_id in seen:
                continue
            seen.add(seg_id)
            pid = str(seg.get("point_id", ""))
            q_ref = _point_open_water_median(pid, target_year) if pid else None
            if q_ref and q_ref > 0:
                specs.append(
                    (
                        seg_id,
                        seg.get("bulletin_river"),
                        seg.get("bulletin_section"),
                        pid,
                        float(seg["normal_depth_cm"]),
                        float(q_ref),
                    )
                )
    return tuple(specs)


def _discharge_at(point_id: str, obs_d: date) -> float | None:
    return _point_discharge(point_id).get(obs_d)


def _actual_depth(
    segment: dict[str, Any],
    passage_date: date,
    bulletin: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    max_bulletin_age_days: int,
    *,
    region_specs: tuple[tuple[str, str | None, str | None, str, float, float], ...] | None = None,
) -> tuple[float, str]:
    """Depth on ``passage_date``: fresh bulletin (<=3d), carried same-year bulletin (<=45d) with Q^b,
    bias-corrected GloFAS synthetic depth, or climatology.
    """
    section = segment.get("bulletin_section")
    point_id = str(segment.get("point_id", ""))
    if section:
        values = bulletin.get((segment.get("bulletin_river", ""), section), ())
        latest_fresh: tuple[date, float] | None = None
        latest_carried: tuple[date, float] | None = None
        for observed, depth in values:
            if observed > passage_date:
                break
            age = (passage_date - observed).days
            if age <= max_bulletin_age_days:
                if latest_fresh is None or observed > latest_fresh[0]:
                    latest_fresh = (observed, depth)
                elif observed == latest_fresh[0]:
                    latest_fresh = (observed, min(depth, latest_fresh[1]))
            elif observed.year == passage_date.year and age <= ANCHOR_CARRY_MAX_AGE_DAYS:
                if latest_carried is None or observed > latest_carried[0]:
                    latest_carried = (observed, depth)
                elif observed == latest_carried[0]:
                    latest_carried = (observed, min(depth, latest_carried[1]))
        if latest_fresh is not None:
            return latest_fresh[1], "FACT_2026"
        if latest_carried is not None:
            carried_depth = latest_carried[1]
            b_val = _segment_carry_exponent(segment.get("segment_id"), passage_date)
            if b_val > 1e-9 and point_id:
                q_map = _point_discharge(point_id)
                q_now = q_map.get(passage_date)
                q_fact = q_map.get(latest_carried[0])
                if q_now and q_now > 0 and q_fact and q_fact > 0:
                    carried_depth = carried_depth * ((q_now / q_fact) ** b_val)
            return carried_depth, "FACT_2026_CARRIED"
    if point_id:
        values = _point_discharge(point_id)
        discharge = values.get(passage_date)
        if discharge and discharge > 0:
            reference = _point_open_water_median(point_id, passage_date.year)
            if reference and reference > 0:
                synth_bias = 1.0
                if region_specs:
                    synth_bias, _ = compute_synthetic_bias_ratio(
                        list(region_specs), bulletin, _discharge_at, passage_date
                    )
                return (
                    float(segment["normal_depth_cm"]) * ((discharge / reference) ** RATING_EXPONENT) * synth_bias,
                    "ASSUMPTION_GLOFAS",
                )
    return _seasonal_depth(float(segment["normal_depth_cm"]), passage_date), "ASSUMPTION_CLIMATOLOGY"


_DEFAULT_ACTUAL_DEPTH = _actual_depth


def _resolve_actual_depth(
    segment: dict[str, Any],
    passage_date: date,
    bulletin: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    max_bulletin_age_days: int,
    region_specs: tuple[tuple[str, str | None, str | None, str, float, float], ...] | None = None,
) -> tuple[float, str]:
    if _actual_depth is _DEFAULT_ACTUAL_DEPTH:
        return _actual_depth(
            segment, passage_date, bulletin, max_bulletin_age_days, region_specs=region_specs
        )
    return _actual_depth(segment, passage_date, bulletin, max_bulletin_age_days)


def _pre_decision_cache_key(region: dict[str, Any]) -> str:
    """Canonical structural fingerprint for pre-decision historical rolling trajectory.

    Excludes post-decision tariff, dead-gap, and freeze-up perturbations so robustness
    and live stress-test probes reuse the cached historical delivery trajectory in O(1) time.
    """
    hist = region.get("historical_2026") or {}
    constraints = region.get("navigation_constraints") or {}
    carrier = region.get("carrier") or {}
    payload = {
        "region_id": str(region.get("region_id", "")),
        "nav_start": str(hist.get("navigation_start_date", "2026-06-05")),
        "ukc": int(constraints.get("under_keel_clearance_cm", 15)),
        "min_f": float(constraints.get("minimum_load_fraction", 0.35)),
        "season_risk": float(constraints.get("seasonal_risk_probability", 0.25)),
        "max_age": int(constraints.get("max_bulletin_age_days", MAX_BULLETIN_AGE_DAYS)),
        "affected_vessels": carrier.get("affected_vessels_count"),
        "nodes": [
            {
                "id": str(n["id"]),
                "c1": float(n["demand_cat1_tons"]),
                "c2": float(n["demand_cat2_tons"]),
                "rt": int(n.get("river_transit_days", 8)),
                "lt": int(n.get("lighterage_transit_days", 12)),
                "ready": str(n.get("cargo_ready_date", hist.get("navigation_start_date", "2026-06-05"))),
                "normal": float(n.get("normal_depth_cm", 240)),
                "route": [
                    {
                        "id": s["segment_id"],
                        "pt": s.get("point_id"),
                        "br": s.get("bulletin_river"),
                        "bs": s.get("bulletin_section"),
                        "off": int(s.get("transit_offset_days", 1)),
                        "nd": float(s.get("normal_depth_cm", n.get("normal_depth_cm", 240))),
                    }
                    for s in synthesize_default_route(n)
                ],
            }
            for n in region.get("nodes", [])
        ],
        "fleet": [
            {
                "type": f["type"],
                "cap": float(f["capacity_tons"]),
                "de": float(f.get("draft_empty_cm", 0)),
                "dh": f.get("draft_hull_cm"),
                "dl": float(f.get("draft_loaded_cm", 0)),
                "vc": f.get("vessels_count"),
                "ld": f.get("loading_days"),
            }
            for f in region.get("fleet", [])
            if f["type"] in ("RIVER_STANDARD", "LIGHTERAGE_BARGE")
        ],
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


# ASSUMPTION: судо-сутки простоя (ожидание воды, возврат с грузом после срыва) оцениваются ставкой
# carrier.demurrage_rate_rub_per_day; одна ставка для судна и баржи.
DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY = 220_000.0


def _forecast_region_key(region: dict[str, Any]) -> str:
    """Canonical fingerprint of fields consumed by ``build_region_forecast(region, water_drop_cm=0, as_of_date=...)``."""
    hist = region.get("historical_2026") or {}
    constraints = region.get("navigation_constraints") or {}
    payload = {
        "region_id": str(region.get("region_id", "")),
        "nav_start": str(hist.get("navigation_start_date", "2026-06-05")),
        "freeze": str(hist.get("freeze_up_date", "2026-10-10")),
        "disruption": str(hist.get("disruption_date", "")),
        "ukc": int(constraints.get("under_keel_clearance_cm", 15)),
        "nodes": [
            {
                "id": str(n["id"]),
                "name": str(n.get("name", "")),
                "river": str(n.get("river", "")),
                "lat": n.get("lat"),
                "lon": n.get("lon"),
                "shoal": str(n.get("limiting_shoal", "")),
                "status": str(n.get("hydropost_status", "")),
                "fact_min": n.get("fact_min_depth_cm"),
                "storm": n.get("storm_surge_cm"),
                "normal": float(n.get("normal_depth_cm", 240)),
                "route": [
                    {
                        "id": s["segment_id"],
                        "pt": s.get("point_id"),
                        "br": s.get("bulletin_river"),
                        "bs": s.get("bulletin_section"),
                        "off": int(s.get("transit_offset_days", 1)),
                        "nd": float(s.get("normal_depth_cm", n.get("normal_depth_cm", 240))),
                    }
                    for s in synthesize_default_route(n)
                ],
            }
            for n in region.get("nodes", [])
        ],
        "fleet": [
            {
                "type": f["type"],
                "de": float(f.get("draft_empty_cm", 0)),
                "dh": f.get("draft_hull_cm"),
                "dl": float(f.get("draft_loaded_cm", 0)),
            }
            for f in region.get("fleet", [])
            if f["type"] in ("RIVER_STANDARD", "LIGHTERAGE_BARGE")
        ],
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _forecast_input_signatures(region: dict[str, Any] | None = None) -> tuple[tuple[str, int, int] | None, ...]:
    """File-stat signatures across active bulletin, bundle, and discharge point CSVs."""
    paths: list[Path] = [BULLETIN_DIR / "depths_2026.csv"]
    if _ml_forecast_model.BULLETIN_DIR != BULLETIN_DIR:
        paths.append(_ml_forecast_model.BULLETIN_DIR / "depths_2026.csv")
    paths.append(BUNDLE_PATH)
    if _ml_forecast_model.BUNDLE_PATH != BUNDLE_PATH:
        paths.append(_ml_forecast_model.BUNDLE_PATH)
    if region is not None:
        point_ids = sorted(
            {
                str(seg["point_id"])
                for node in region.get("nodes", [])
                for seg in (node.get("route") or synthesize_default_route(node))
                if seg.get("point_id")
            }
        )
        for pid in point_ids:
            paths.append(POINTS_DIR / f"{pid}.csv")
            if _ml_forecast_model.POINTS_DIR != POINTS_DIR:
                paths.append(_ml_forecast_model.POINTS_DIR / f"{pid}.csv")
    else:
        paths.extend(sorted(POINTS_DIR.glob("*.csv")))
        if _ml_forecast_model.POINTS_DIR != POINTS_DIR:
            paths.extend(sorted(_ml_forecast_model.POINTS_DIR.glob("*.csv")))
    return tuple(_file_sig(path) for path in paths)


def cached_region_forecast(region: dict[str, Any], as_of_iso: str) -> dict[str, Any]:
    """Read-only cached causal ML v3 forecast for ``(region, as_of_iso)`` (``water_drop_cm=0``)."""
    key = (_forecast_region_key(region), as_of_iso, _forecast_input_signatures(region))
    with _ROLLING_LOCK:
        cached = _ROLLING_FORECAST_CACHE.get(key)
    if cached is not None:
        return cached
    fc = _ml_forecast_model.build_region_forecast(region, water_drop_cm=0, as_of_date=as_of_iso)
    with _ROLLING_LOCK:
        if len(_ROLLING_FORECAST_CACHE) >= _MAX_FORECAST_CACHE_ENTRIES:
            _ROLLING_FORECAST_CACHE.clear()
        _ROLLING_FORECAST_CACHE[key] = fc
    return fc


def _rolling_forecast(region: dict[str, Any], as_of_iso: str) -> dict[str, Any]:
    """Строит причинный прогноз ML v3 на дату ретроспективы (fallback в stub только вне диапазона рядов)."""
    try:
        fc = cached_region_forecast(region, as_of_iso)
        if fc.get("nodes") and all(isinstance(n, dict) and n.get("route") for n in fc["nodes"]):
            return fc
    except (FileNotFoundError, ValueError):
        pass
    return build_stub_forecast(region, water_drop_cm=0, as_of_date=as_of_iso)


_DEPTH_KEYS_DAY = ("depth_p50_cm", "depth_p10_cm", "depth_p05_cm", "depth_p02_cm", "depth_p01_cm")
_RISK_KEYS = ("p_below_std_draft", "p_below_lgt_draft")


def _status_quo_forecast(
    region: dict[str, Any],
    as_of_iso: str,
    bulletin: dict[tuple[str, str], tuple[tuple[date, float], ...]],
    max_bulletin_age_days: int,
) -> dict[str, Any]:
    """Status quo without a depth forecast: every future day of every segment = depth measured today.

    Same route structure, freeze-up deadline and risk quantile as the ML v3 forecast, so the only
    difference between status quo and plan is the depth information («как сегодня» vs. ML v3). Risk
    probabilities are zero: a reactive dispatcher does not price depth risk.
    """
    as_of = date.fromisoformat(as_of_iso)
    hist = region.get("historical_2026") or {}
    region_rivers = [str(n.get("river", "")) for n in region.get("nodes", [])]
    try:
        bundle, _ = load_v3_bundle()
        freeze_by_river = _ml_forecast_model._freeze_up_by_river(bundle, region_rivers, as_of_iso)
        freeze_fc = _ml_forecast_model._aggregate_freeze_up(bundle, region_rivers, as_of_iso, hist)
    except (FileNotFoundError, ValueError, KeyError):
        base = _rolling_forecast(region, as_of_iso)
        freeze_by_river = base.get("freeze_up_by_river") or {}
        freeze_fc = base["freeze_up_forecast"]

    region_specs = _region_segment_specs(region, as_of.year)
    day_dates = [(h, (as_of + timedelta(days=h)).isoformat()) for h in range(1, DAILY_HORIZON_DAYS + 1)]
    nodes_out = []
    for node in region.get("nodes", []):
        route_out = []
        for seg in synthesize_default_route(node):
            observed, _ = _resolve_actual_depth(seg, as_of, bulletin, max_bulletin_age_days, region_specs)
            obs_fields = {k: observed for k in _DEPTH_KEYS_DAY}
            risk_fields = {k: 0.0 for k in _RISK_KEYS}
            route_out.append(
                {
                    "segment_id": seg["segment_id"],
                    "name_ru": seg.get("name_ru", seg["segment_id"]),
                    "point_id": seg.get("point_id"),
                    "transit_offset_days": int(seg.get("transit_offset_days", 1)),
                    "bulletin_section": seg.get("bulletin_section"),
                    "days": [{"date": d_iso, "h": h, **obs_fields, **risk_fields} for h, d_iso in day_dates],
                }
            )
        nodes_out.append({"node_id": str(node["id"]), "route": route_out})

    return {
        "region_id": str(region.get("region_id", "")),
        "as_of_date": as_of_iso,
        "freeze_up_forecast": freeze_fc,
        "freeze_up_by_river": freeze_by_river,
        "nodes": nodes_out,
        "forecast_basis": "STATUS_QUO_PERSISTENCE",
    }


@dataclass
class _Trip:
    shipment: Shipment
    voyages: float
    out_idx: int = 0
    ret_idx: int = 0
    delivered: bool = False


@dataclass
class _SeasonState:
    demand: dict[tuple[str, int], float]
    returning: list[tuple[date, tuple[str, int], float]] = field(default_factory=list)
    pending: list[_Trip] = field(default_factory=list)
    delivered: list[Shipment] = field(default_factory=list)
    lgt_used_tons: float = 0.0
    failed_outbound: int = 0
    failed_return: int = 0
    idle_vessel_days: float = 0.0
    source_counts: dict[str, int] = field(default_factory=dict)
    failure_log: list[dict[str, Any]] = field(default_factory=list)

    def copy(self) -> "_SeasonState":
        return _SeasonState(
            demand=dict(self.demand),
            returning=list(self.returning),
            pending=[replace(t) for t in self.pending],
            delivered=list(self.delivered),
            lgt_used_tons=self.lgt_used_tons,
            failed_outbound=self.failed_outbound,
            failed_return=self.failed_return,
            idle_vessel_days=self.idle_vessel_days,
            source_counts=dict(self.source_counts),
            failure_log=list(self.failure_log),
        )


@dataclass
class _SeasonContext:
    region: dict[str, Any]
    start: date
    freeze: date
    bulletin: dict[tuple[str, str], tuple[tuple[date, float], ...]]
    routes: dict[str, dict[str, dict[str, Any]]]
    max_age: int
    fleet: dict[str, dict[str, Any]]
    lgt_cap: float
    region_specs: tuple[tuple[str, str | None, str | None, str, float, float], ...] = ()
    input_signatures: tuple[tuple[str, int, int] | None, ...] = ()


def _season_context(region: dict[str, Any]) -> _SeasonContext:
    history = region.get("historical_2026") or {}
    constraints = region.get("navigation_constraints") or {}
    fleet = {item["type"]: item for item in region["fleet"]}
    start = date.fromisoformat(str(history.get("navigation_start_date", "2026-06-05")))
    return _SeasonContext(
        region=region,
        start=start,
        freeze=date.fromisoformat(str(history.get("freeze_up_date", "2026-10-10"))),
        bulletin=_bulletin_depths(),
        routes={
            node["id"]: {segment["segment_id"]: segment for segment in synthesize_default_route(node)}
            for node in region["nodes"]
        },
        max_age=int(constraints.get("max_bulletin_age_days", MAX_BULLETIN_AGE_DAYS)),
        fleet=fleet,
        lgt_cap=float(fleet.get("LIGHTERAGE_BARGE", {}).get("max_seasonal_capacity_tons", 0.0) or 0.0),
        region_specs=_region_segment_specs(region, start.year),
        input_signatures=_forecast_input_signatures(region),
    )


def _trip_voyages(ctx: _SeasonContext, shipment: Shipment) -> float:
    vessel = ctx.fleet[shipment.mode]
    return shipment.tons / (max(1.0, float(vessel["capacity_tons"])) * max(0.01, shipment.load_fraction))


def _wait_days_for_depth(
    ctx: _SeasonContext, segment: dict[str, Any], from_date: date, required_cm: float
) -> tuple[int, bool]:
    """Days an empty vessel waits at a shoal until the actual depth reaches ``required_cm``.

    Returns (days, recovered). Without recovery before freeze-up the vessel winters at the shoal and the
    idle time is counted up to the freeze-up date.
    """
    probe = from_date
    while probe < ctx.freeze:
        probe += timedelta(days=1)
        depth, _ = _resolve_actual_depth(segment, probe, ctx.bulletin, ctx.max_age, ctx.region_specs)
        if depth + 1e-8 >= required_cm:
            return (probe - from_date).days, True
    return max(0, (ctx.freeze - from_date).days), False


def _advance_trips(ctx: _SeasonContext, state: _SeasonState, current: date, end_of_season: bool = False) -> None:
    """Check every pending trip on the actual depth of each passage date that has come.

    - Loaded leg fails on segment s: the trip is aborted, cargo goes back to the origin and re-enters the
      pool after ``offset_s`` days; idle time ``voyages·(2·offset_s + loading)`` vessel-days, no freight.
    - All loaded checks passed: cargo is delivered (freight is paid once).
    - Empty return fails: cargo stays delivered; the vessel waits for water (idle vessel-days).
    At ``end_of_season`` all remaining loaded checks are evaluated; return legs after freeze-up are not
    evaluated (the vessel winters at the destination).
    """
    still: list[_Trip] = []
    for trip in state.pending:
        sh = trip.shipment
        segments = ctx.routes[sh.node_id]
        aborted = False
        while trip.out_idx < len(sh.passage_checks):
            check = sh.passage_checks[trip.out_idx]
            check_date = date.fromisoformat(str(check["date"]))
            if check_date > current and not end_of_season:
                break
            segment = segments[str(check["segment_id"])]
            actual, source = _resolve_actual_depth(segment, check_date, ctx.bulletin, ctx.max_age, ctx.region_specs)
            state.source_counts[source] = state.source_counts.get(source, 0) + 1
            if actual + 1e-8 < float(check["required_cm"]):
                offset = int(segment.get("transit_offset_days", 1))
                loading = float(ctx.fleet[sh.mode].get("loading_days") or 2)
                state.failed_outbound += 1
                state.idle_vessel_days += trip.voyages * (2 * offset + loading)
                state.returning.append((check_date + timedelta(days=offset), (sh.node_id, sh.category), sh.tons))
                state.failure_log.append(
                    {
                        "leg": "LOADED",
                        "node_id": sh.node_id,
                        "mode": sh.mode,
                        "departure_date": sh.departure_date.isoformat() if sh.departure_date else None,
                        "segment_id": str(check["segment_id"]),
                        "date": check_date.isoformat(),
                        "actual_cm": round(actual, 1),
                        "required_cm": round(float(check["required_cm"]), 1),
                        "tons": round(sh.tons, 3),
                        "back_in_pool_date": (check_date + timedelta(days=offset)).isoformat(),
                    }
                )
                aborted = True
                break
            trip.out_idx += 1
        if aborted:
            continue
        if trip.out_idx < len(sh.passage_checks):
            still.append(trip)
            continue
        if not trip.delivered:
            trip.delivered = True
            state.delivered.append(sh)
        while trip.ret_idx < len(sh.return_passage_checks):
            check = sh.return_passage_checks[trip.ret_idx]
            check_date = date.fromisoformat(str(check["date"]))
            if end_of_season or check_date > ctx.freeze:
                trip.ret_idx = len(sh.return_passage_checks)
                break
            if check_date > current:
                break
            segment = segments[str(check["segment_id"])]
            actual, source = _resolve_actual_depth(segment, check_date, ctx.bulletin, ctx.max_age, ctx.region_specs)
            state.source_counts[source] = state.source_counts.get(source, 0) + 1
            if actual + 1e-8 < float(check["required_cm"]):
                wait, recovered = _wait_days_for_depth(ctx, segment, check_date, float(check["required_cm"]))
                state.failed_return += 1
                state.idle_vessel_days += trip.voyages * wait
                state.failure_log.append(
                    {
                        "leg": "EMPTY_RETURN",
                        "node_id": sh.node_id,
                        "mode": sh.mode,
                        "departure_date": sh.departure_date.isoformat() if sh.departure_date else None,
                        "segment_id": str(check["segment_id"]),
                        "date": check_date.isoformat(),
                        "actual_cm": round(actual, 1),
                        "required_cm": round(float(check["required_cm"]), 1),
                        "tons": round(sh.tons, 3),
                        "wait_days": wait,
                        "recovered_before_freeze": recovered,
                    }
                )
                # After waiting for water the vessel completes the return leg.
                trip.ret_idx = len(sh.return_passage_checks)
                break
            trip.ret_idx += 1
        if trip.ret_idx < len(sh.return_passage_checks):
            still.append(trip)
    state.pending = still


def _release_returning(state: _SeasonState, current: date | None) -> None:
    keep: list[tuple[date, tuple[str, int], float]] = []
    for avail, key, tons in state.returning:
        if current is None or avail <= current:
            state.demand[key] += tons
        else:
            keep.append((avail, key, tons))
    state.returning = keep


def _dispatch_day(
    ctx: _SeasonContext,
    state: _SeasonState,
    current: date,
    forecast: dict[str, Any],
    risk_quantile: float | None = None,
) -> None:
    if sum(state.demand.values()) <= 1e-6:
        return
    remaining_lgt = max(0.0, ctx.lgt_cap - state.lgt_used_tons)
    result = optimize(
        ctx.region,
        forecast,
        current,
        demand_override=state.demand,
        lighterage_cap_override=remaining_lgt,
        allow_defer=False,
        risk_quantile=risk_quantile,
    )
    for shipment in result.shipments:
        if shipment.mode not in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
            continue
        if shipment.departure_date != current:
            continue
        key = (shipment.node_id, shipment.category)
        amount = min(shipment.tons, state.demand[key])
        if amount <= 1e-6:
            continue
        state.demand[key] -= amount
        if shipment.mode == "LIGHTERAGE_BARGE":
            state.lgt_used_tons += amount
        if abs(amount - shipment.tons) > 1e-9:
            shipment = replace(shipment, tons=amount, cost_rub=shipment.cost_rub * amount / shipment.tons)
        state.pending.append(_Trip(shipment=shipment, voyages=_trip_voyages(ctx, shipment)))


def _run_days(
    ctx: _SeasonContext,
    state: _SeasonState,
    first_day: date,
    forecast_fn: Callable[[date], dict[str, Any]],
    snapshots: dict[str, _SeasonState] | None = None,
    risk_quantile: float | None = None,
) -> _SeasonState:
    current = first_day
    while current <= ctx.freeze:
        if snapshots is not None:
            snapshots[current.isoformat()] = state.copy()
        _release_returning(state, current)
        _advance_trips(ctx, state, current)
        if sum(state.demand.values()) > 1e-6:
            _dispatch_day(ctx, state, current, forecast_fn(current), risk_quantile=risk_quantile)
        current += timedelta(days=1)
    if snapshots is not None:
        snapshots[(ctx.freeze + timedelta(days=1)).isoformat()] = state.copy()
    return state


@dataclass
class SeasonOutcome:
    result: LPResult
    final_n_vars: int
    failed_outbound: int
    failed_return: int
    idle_vessel_days: float
    demurrage_rub: float
    freight_rub: float
    source_counts: dict[str, int]
    failure_log: tuple[dict[str, Any], ...]
    switch_date: date | None


def _finish_season(
    ctx: _SeasonContext,
    state: _SeasonState,
    switch_date: date | None,
    risk_quantile: float | None = None,
) -> SeasonOutcome:
    """Close the river season (remaining loaded legs), then winter road and aviation for the remainder."""
    region = ctx.region
    history = region.get("historical_2026") or {}
    constraints = region.get("navigation_constraints") or {}
    winter_open = date.fromisoformat(str(history.get("winter_road_open_date", "2027-01-15")))
    _advance_trips(ctx, state, ctx.freeze, end_of_season=True)
    _release_returning(state, None)
    demand = state.demand
    successful: list[Shipment] = list(state.delivered)

    air_fleet = ctx.fleet["AVIATION_AN26"]
    air_cap = max(0.1, float(air_fleet["capacity_tons"]))
    air_flight_cost = float(air_fleet.get("cost_per_flight_rub", float(air_fleet["tariff_rub_per_ton"]) * air_cap))
    daily_air_tons = air_cap * int(air_fleet.get("max_daily_flights", 4))

    working_hist = dict(history)
    working_region = dict(region)
    working_region["historical_2026"] = working_hist
    final_forecast = (
        _status_quo_forecast(working_region, ctx.freeze.isoformat(), ctx.bulletin, ctx.max_age)
        if switch_date is None
        else _rolling_forecast(working_region, ctx.freeze.isoformat())
    )
    final_result = optimize(
        working_region,
        final_forecast,
        ctx.freeze,
        demand_override=demand,
        allow_defer=False,
        risk_quantile=risk_quantile,
    )

    air_dispatch_date = ctx.freeze + timedelta(days=1)
    air_daily_remaining = daily_air_tons
    for shipment in final_result.shipments:
        if shipment.mode == "WINTER_ROAD":
            amt = min(shipment.tons, demand[(shipment.node_id, shipment.category)])
            if amt > 1e-6:
                demand[(shipment.node_id, shipment.category)] -= amt
                successful.append(
                    Shipment(shipment.node_id, shipment.category, shipment.mode, amt,
                             shipment.cost_rub * amt / shipment.tons, shipment.departure_date,
                             shipment.arrival_date, 1.0)
                )
        elif shipment.mode == "AVIATION_AN26":
            remaining_air = min(shipment.tons, demand[(shipment.node_id, shipment.category)])
            while remaining_air > 1e-6:
                if air_daily_remaining < 1e-6:
                    air_dispatch_date += timedelta(days=1)
                    air_daily_remaining = daily_air_tons
                if air_dispatch_date > winter_open:
                    break
                amount = min(remaining_air, air_daily_remaining)
                successful.append(
                    Shipment(shipment.node_id, shipment.category, shipment.mode, amount,
                             shipment.cost_rub * amount / shipment.tons, air_dispatch_date,
                             air_dispatch_date, 1.0)
                )
                demand[(shipment.node_id, shipment.category)] -= amount
                remaining_air -= amount
                air_daily_remaining -= amount

    unmet_shipments = [
        Shipment(node_id, category, "UNMET_DEMAND", amount, 0.0, None, None, 1.0)
        for (node_id, category), amount in demand.items()
        if amount > 1e-6
    ]
    rate = float((region.get("carrier") or {}).get("demurrage_rate_rub_per_day", DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY))
    demurrage = state.idle_vessel_days * rate
    freight = sum(item.cost_rub for item in successful)
    transport = freight + demurrage
    for node in region["nodes"]:
        node_air = sum(
            item.tons for item in successful if item.mode == "AVIATION_AN26" and item.node_id == node["id"]
        )
        if node_air > 1e-8:
            transport += math.ceil((node_air - 1e-8) / air_cap) * air_flight_cost - node_air / air_cap * air_flight_cost
    cat2_penalty = float(constraints.get("unmet_cat2_penalty_rub_per_ton", 120_000.0))
    cat1_penalty = float(constraints.get("unmet_cat1_penalty_rub_per_ton", CAT1_UNMET_PENALTY_RUB_PER_TON))
    penalty = sum(
        item.tons * (cat1_penalty if item.category == 1 else cat2_penalty) for item in unmet_shipments
    )
    result = LPResult(
        shipments=tuple(successful + unmet_shipments),
        objective_rub=transport + penalty,
        transport_rub=transport,
        penalty_rub=penalty,
        n_vars=final_result.n_vars,
        n_constraints=final_result.n_constraints,
    )
    return SeasonOutcome(
        result=result,
        final_n_vars=final_result.n_vars,
        failed_outbound=state.failed_outbound,
        failed_return=state.failed_return,
        idle_vessel_days=state.idle_vessel_days,
        demurrage_rub=demurrage,
        freight_rub=freight,
        source_counts=dict(sorted(state.source_counts.items())),
        failure_log=tuple(state.failure_log),
        switch_date=switch_date,
    )


@dataclass
class _StatusQuoRun:
    snapshots: dict[str, _SeasonState]


_ROLLING_LOCK = threading.RLock()
_STATUS_QUO_CACHE: dict[tuple, tuple[_SeasonContext, _StatusQuoRun]] = {}
_SCENARIO_CACHE: dict[tuple, SeasonOutcome] = {}
_ROLLING_FORECAST_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_MAX_ROLLING_CACHE_ENTRIES = 64
_MAX_FORECAST_CACHE_ENTRIES = 512


def _initial_state(region: dict[str, Any]) -> _SeasonState:
    return _SeasonState(
        demand={
            (node["id"], category): float(node[f"demand_cat{category}_tons"])
            for node in region["nodes"]
            for category in (1, 2)
        }
    )


def _status_quo_run(region: dict[str, Any]) -> tuple[_SeasonContext, _StatusQuoRun]:
    """Daily status-quo season (no depth forecast, same LP, fleet, tariffs and failure accounting).

    Cached per structural region key; every day's state is snapshotted so that F19 can read what
    had been dispatched before any decision date.
    """
    sigs = _forecast_input_signatures(region)
    key = (_pre_decision_cache_key(region), sigs)
    with _ROLLING_LOCK:
        cached = _STATUS_QUO_CACHE.get(key)
    if cached is not None:
        return cached
    ctx = _season_context(region)
    tau = calibrated_rolling_risk_quantile(region)
    state = _initial_state(region)
    snapshots: dict[str, _SeasonState] = {}
    _run_days(
        ctx,
        state,
        ctx.start,
        lambda day: _status_quo_forecast(region, day.isoformat(), ctx.bulletin, ctx.max_age),
        snapshots=snapshots,
        risk_quantile=tau,
    )
    run = _StatusQuoRun(snapshots=snapshots)
    with _ROLLING_LOCK:
        if len(_STATUS_QUO_CACHE) >= _MAX_ROLLING_CACHE_ENTRIES:
            _STATUS_QUO_CACHE.clear()
            _SCENARIO_CACHE.clear()
        _STATUS_QUO_CACHE[key] = (ctx, run)
    return ctx, run


def _full_region_key(region: dict[str, Any]) -> str:
    """Key over the whole config: season closing and costs depend on tariffs, winter road and aviation."""
    return json.dumps(region, sort_keys=True, ensure_ascii=False, default=str)


def status_quo_outcome(region: dict[str, Any]) -> SeasonOutcome:
    ctx, run = _status_quo_run(region)
    tau = calibrated_rolling_risk_quantile(region)
    full_key = (_full_region_key(region), ctx.input_signatures, "status_quo", round(tau, 6))
    with _ROLLING_LOCK:
        cached = _SCENARIO_CACHE.get(full_key)
    if cached is None:
        final_state = run.snapshots[(ctx.freeze + timedelta(days=1)).isoformat()].copy()
        cached = _finish_season(ctx, final_state, None, risk_quantile=tau)
        with _ROLLING_LOCK:
            _SCENARIO_CACHE[full_key] = cached
    return cached


def scenario_switch_date(region: dict[str, Any], warning_days: int = DAILY_HORIZON_DAYS) -> date:
    """Strictly causal start date of daily ML v3 planning: ``navigation_start_date``.

    Does not peek at the future ``disruption_date``: both status quo and ML v3 (14-day operational
    forecast horizon) operate symmetrically across the entire navigation season.
    """
    horizon = int(warning_days)
    if horizon < 1 or horizon > DAILY_HORIZON_DAYS:
        raise ValueError(
            f"Поддерживается только операционный горизонт прогноза 1..{DAILY_HORIZON_DAYS} сут "
            f"(получено {horizon})."
        )
    history = region.get("historical_2026") or {}
    return date.fromisoformat(str(history.get("navigation_start_date", "2026-06-05")))


def scenario_outcome(
    region: dict[str, Any],
    warning_days: int = DAILY_HORIZON_DAYS,
    *,
    risk_quantile_override: float | None = None,
) -> SeasonOutcome:
    horizon = int(warning_days)
    switch = scenario_switch_date(region, horizon)
    ctx = _season_context(region)
    tau = (
        float(risk_quantile_override)
        if risk_quantile_override is not None
        else calibrated_rolling_risk_quantile(region)
    )
    cache_key = (_full_region_key(region), ctx.input_signatures, switch.isoformat(), horizon, round(tau, 6))
    with _ROLLING_LOCK:
        cached = _SCENARIO_CACHE.get(cache_key)
    if cached is not None:
        return cached
    state = _initial_state(region)
    if switch <= ctx.freeze:
        _run_days(
            ctx,
            state,
            switch,
            lambda day: _rolling_forecast(region, day.isoformat()),
            risk_quantile=tau,
        )
    outcome = _finish_season(ctx, state, switch, risk_quantile=tau)
    with _ROLLING_LOCK:
        if len(_SCENARIO_CACHE) >= _MAX_ROLLING_CACHE_ENTRIES:
            _SCENARIO_CACHE.clear()
        _SCENARIO_CACHE[cache_key] = outcome
    return outcome


def season_daily_snapshots(region: dict[str, Any]) -> dict[str, Any]:
    """Дневные накопленные состояния обеих модельных симуляций (Sprint 4B, материализация витрин).

    - ``status_quo``: снимки уже кэшируемого прогона статус-кво (без прогноза глубины);
    - ``scenario``: тот же ежедневный прогон ML v3, что ``scenario_outcome``, с сохранением снимков.
    Снимок на дату D — состояние в начале дня D (до диспетчеризации D), т.е. без будущей информации.
    Не кэшируется: вызывается только офлайн-скриптом предрасчёта.
    """
    ctx, sq_run = _status_quo_run(region)
    tau = calibrated_rolling_risk_quantile(region)
    switch = scenario_switch_date(region, DAILY_HORIZON_DAYS)
    state = _initial_state(region)
    snapshots: dict[str, _SeasonState] = {}
    if switch <= ctx.freeze:
        _run_days(
            ctx,
            state,
            switch,
            lambda day: _rolling_forecast(region, day.isoformat()),
            snapshots=snapshots,
            risk_quantile=tau,
        )
    return {
        "context": ctx,
        "risk_quantile": tau,
        "status_quo": dict(sq_run.snapshots),
        "scenario": snapshots,
    }


def get_already_delivered_and_lighterage(
    region: dict[str, Any],
    as_of_date: date,
) -> tuple[dict[tuple[str, int], float], float, float]:
    """Single-lookup F19 + R4 #8 helper: pre-decision delivered tonnage, cost, and lighterage used."""
    history = region.get("historical_2026") or {}
    nav_start_str = history.get("navigation_start_date")
    zero_map = {
        (node["id"], category): 0.0
        for node in region.get("nodes", [])
        for category in (1, 2)
    }
    if not nav_start_str:
        return zero_map, 0.0, 0.0
    nav_start = date.fromisoformat(str(nav_start_str))
    if as_of_date <= nav_start:
        return zero_map, 0.0, 0.0

    _ctx, run = _status_quo_run(region)
    iso = as_of_date.isoformat()
    snapshot = run.snapshots.get(iso) or run.snapshots[max(run.snapshots.keys())]
    orig = {
        (node["id"], category): float(node[f"demand_cat{category}_tons"])
        for node in region["nodes"]
        for category in (1, 2)
    }
    returning: dict[tuple[str, int], float] = defaultdict(float)
    for _, key, tons in snapshot.returning:
        returning[key] += tons
    delivered = {
        key: round(max(0.0, orig[key] - snapshot.demand.get(key, orig[key]) - returning.get(key, 0.0)), 6)
        for key in orig
    }
    fleet = {f["type"]: f for f in (region.get("_already_cost_fleet") or region.get("fleet", []))}
    cost_rub = 0.0
    in_transit = [trip.shipment for trip in snapshot.pending if not trip.delivered]
    for sh in list(snapshot.delivered) + in_transit:
        tariff = float(fleet.get(sh.mode, {}).get("tariff_rub_per_ton", 0.0))
        cost_rub += sh.tons * tariff / max(0.01, sh.load_fraction)
    rate = float((region.get("carrier") or {}).get("demurrage_rate_rub_per_day", DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY))
    cost_rub += snapshot.idle_vessel_days * rate
    return delivered, cost_rub, round(max(0.0, float(snapshot.lgt_used_tons)), 6)


def get_already_delivered(
    region: dict[str, Any],
    as_of_date: date,
) -> tuple[dict[tuple[str, int], float], float]:
    """(F19) Cargo dispatched and not failed before ``as_of_date`` in the status-quo season + its cost.

    Before the decision date the fleet works without the forecast (status quo), exactly as in the
    retrospective scenarios. Cargo of a trip aborted on a shoal is back in the pool. The cost contains
    the freight of that cargo at current tariffs and the idle vessel-days accumulated before the date.
    If ``as_of_date <= navigation_start_date``, the full seasonal demand is planned.
    """
    delivered, cost_rub, _ = get_already_delivered_and_lighterage(region, as_of_date)
    return delivered, cost_rub


def get_already_used_lighterage_tons(region: dict[str, Any], as_of_date: date) -> float:
    """(R4 #8) Тоннаж лихтеровки, уже израсходованный до ``as_of_date`` в статус-кво."""
    history = region.get("historical_2026") or {}
    nav_start_str = history.get("navigation_start_date")
    if not nav_start_str:
        return 0.0
    nav_start = date.fromisoformat(str(nav_start_str))
    if as_of_date <= nav_start:
        return 0.0
    _, run = _status_quo_run(region)
    iso = as_of_date.isoformat()
    snapshot = run.snapshots.get(iso) or run.snapshots[max(run.snapshots.keys())]
    return round(max(0.0, float(snapshot.lgt_used_tons)), 6)


def clear_rolling_cache() -> None:
    with _ROLLING_LOCK:
        _STATUS_QUO_CACHE.clear()
        _SCENARIO_CACHE.clear()
        _ROLLING_FORECAST_CACHE.clear()
    _load_bulletin_depths_cached.cache_clear()


def _outcome_fleet_metrics(
    region: dict[str, Any],
    outcome: SeasonOutcome,
    status_quo: SeasonOutcome,
    label: str,
) -> CorporateFleetMetrics:
    carrier = region.get("carrier") or {}
    rate = int(carrier.get("demurrage_rate_rub_per_day", DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY))
    fleet = {item["type"]: item for item in region["fleet"]}
    nodes = {n["id"]: n for n in region["nodes"]}
    vessel_days = loaded_days = 0.0
    for sh in outcome.result.shipments:
        if sh.mode not in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
            continue
        node = nodes[sh.node_id]
        transit = float(node.get("river_transit_days", 10) if sh.mode == "RIVER_STANDARD" else node.get("lighterage_transit_days", 14))
        vessel = fleet[sh.mode]
        days = (2 * transit + float(vessel.get("loading_days") or 2)) * sh.tons / (
            max(1.0, float(vessel["capacity_tons"])) * max(0.01, sh.load_fraction)
        )
        vessel_days += days
        loaded_days += days * sh.load_fraction
    saved = status_quo.idle_vessel_days - outcome.idle_vessel_days
    return CorporateFleetMetrics(
        carrier_name=str(carrier.get("name", "Региональный речной перевозчик")),
        demurrage_rate_rub_per_day=rate,
        saved_vessel_days=round(saved, 2),
        demurrage_saving_mln_rub=round(saved * rate / 1e6, 3),
        fleet_load_factor_pct=round(min(100.0, 100.0 * loaded_days / vessel_days), 2) if vessel_days > 0 else 0.0,
        cost_basis_ru=(
            f"Простой судов (ожидание воды после срыва, возврат с грузом) по фактическим глубинам 2026: "
            f"статус-кво {status_quo.idle_vessel_days:.1f} судо-сут, {label} {outcome.idle_vessel_days:.1f} судо-сут; "
            f"ставка {rate:,} ₽/сут (ASSUMPTION). Отрицательное значение — план простаивает больше статус-кво."
        ).replace(",", " "),
        provenance="MODEL",
    )


def _outcome_plan(
    region: dict[str, Any],
    outcome: SeasonOutcome,
    status_quo: SeasonOutcome,
    warning_days: int | None,
) -> ReroutePlan:
    from solver.optimizer import (
        _action,
        _build_diagnostics,
        _compute_plan_core,
        _decision_date,
        _scenario_label_ru,
        _summary,
    )

    ctx = _season_context(region)
    if warning_days is None:
        req = RerouteRequest(early_warning_days=14, scenario="baseline")
        label_ru = "Статус-кво 2026 (без прогноза глубины, та же модель флота)"
        rep_plan = None
    else:
        req = RerouteRequest(early_warning_days=warning_days)
        label_ru = _scenario_label_ru(warning_days)
        # Representative decision-point explain layer (robustness, shadow prices, risk profile)
        rep_plan = _compute_plan_core(region, req, forecast=None, include_explain=True)

    actions = [_action(region, item, ctx.start) for item in outcome.result.shipments]
    summary = _summary(region, outcome.result, already_delivered=None, already_cost_rub=0.0)
    diagnostics = _build_diagnostics(region, outcome.result, summary, actions)
    if diagnostics.groundings_count > 0:
        summary = summary.model_copy(update={"groundings_count": diagnostics.groundings_count})
    fleet_metrics = _outcome_fleet_metrics(
        region, outcome, status_quo, "план" if warning_days is not None else "статус-кво"
    )
    return ReroutePlan(
        region_id=region["region_id"],
        region_name=region["name"],
        scenario=req.scenario,
        scenario_label_ru=label_ru,
        scenario_uplift_provenance="MODEL",
        forecast_coupled=warning_days is not None,
        solver_backend="scipy_highs_milp",
        solver_status=diagnostics.status,
        request=req,
        summary=summary,
        fleet_metrics=fleet_metrics,
        counterfactuals=list(rep_plan.counterfactuals) if rep_plan else [],
        shadow_prices=list(rep_plan.shadow_prices) if rep_plan else [],
        rejected_measures=list(rep_plan.rejected_measures) if rep_plan else [],
        risk_profile=list(rep_plan.risk_profile) if rep_plan else [],
        robustness=rep_plan.robustness if rep_plan else None,
        explain_basis="decision_point_plan" if rep_plan else None,
        explain_as_of_date=_decision_date(region, req).isoformat() if rep_plan else None,
        explain_base_cost_mln_rub=float(rep_plan.summary.total_cost_mln_rub) if rep_plan else None,
        solver_diagnostics=diagnostics,
        actions=actions,
    )


def _rolling_plan(region: dict[str, Any], warning_days: int = DAILY_HORIZON_DAYS) -> tuple[ReroutePlan, int, int, str]:
    """Full-season causal retrospective 2026 on the 14-day operational ML v3 forecast horizon."""
    status_quo = status_quo_outcome(region)
    outcome = scenario_outcome(region, warning_days)
    plan = _outcome_plan(region, outcome, status_quo, warning_days)
    ctx = _season_context(region)
    source_label = ",".join(outcome.source_counts) if outcome.source_counts else "ASSUMPTION_CLIMATOLOGY"
    failed = outcome.failed_outbound + outcome.failed_return
    return plan, (ctx.freeze - ctx.start).days + 1, failed, source_label


def _outcome_block(
    outcome: SeasonOutcome,
    plan: ReroutePlan,
    *,
    risk_quantile: float | None = None,
) -> dict[str, Any]:
    s = plan.summary
    river = sum(a.tons for a in plan.actions if a.measure_type in ("ACCELERATE_RIVER", "PARTIAL_LOAD"))
    block: dict[str, Any] = {
        "switch_date": outcome.switch_date.isoformat() if outcome.switch_date else None,
        "total_cost_mln_rub": round(s.total_cost_mln_rub, 3),
        "freight_cost_mln_rub": round(outcome.freight_rub / 1e6, 3),
        "demurrage_cost_mln_rub": round(outcome.demurrage_rub / 1e6, 3),
        "unmet_penalty_mln_rub": round(s.unmet_penalty_mln_rub, 3),
        "river_tons": round(river, 1),
        "lighterage_tons": round(s.lighterage_tons, 1),
        "winter_road_tons": round(s.winter_road_tons, 1),
        "aviation_tons": round(s.aviation_tons, 1),
        "aviation_flights": s.aviation_flights_count,
        "unmet_tons": round(s.unmet_tons, 1),
        "failed_trips_loaded": outcome.failed_outbound,
        "failed_trips_empty_return": outcome.failed_return,
        "idle_vessel_days": round(outcome.idle_vessel_days, 2),
        "actual_depth_source_counts": outcome.source_counts,
        "cat1_timely_pre_freeze_pct": s.cat1_timely_pre_freeze_pct,
    }
    if risk_quantile is not None:
        block["risk_quantile"] = round(risk_quantile, 4)
    return block


COST_COMPARISON_BASIS_RU = (
    "Одна методика для плана и базы сравнения: оба прогона — полная ежедневная причинно-следственная симуляция "
    "сезона 2026 с даты открытия навигации тем же симметричным LP с оценкой продолжения (ADP), тем же флотом, "
    "тарифами и квантилем риска τ* (правило Ньюсвендора c_u / (2.5·c_u + c_dem) поверх откалиброванных по участкам "
    "квантилей p01–p25 и p50, без подглядывания в будущее), проверка каждого прохода по фактической глубине на дату (бюллетени РЕЧ-22, "
    "GloFAS-синтетика), одинаковый учёт срывов (простой судов по ставке демереджа, груз возвращается в "
    "спрос, фрахт платится один раз за доставленную тонну), зимник и авиация на остаток, одинаковый штраф "
    "недовоза. База — «статус-кво»: диспетчер без прогноза глубины (глубина «как сегодня»). Основной сценарий — "
    "ежедневный прогноз ML v3 на операционном горизонте 1–14 сут. Экономия = стоимость статус-кво − стоимость "
    "плана ML v3; К1 (перевозчик) — сэкономленный простой судов, К2 (бюджет) — остальная разница (фрахт, "
    "зимник, авиация, штраф недовоза). Блок as_was_2026 — справочная оценка факта по плоским тарифам; "
    "с планом напрямую не сравнивается."
)


def compare_region_rolling(region: dict[str, Any]) -> dict[str, Any]:
    history = region.get("historical_2026") or {}
    fleet = {item["type"]: item for item in region["fleet"]}
    river_tariff = float(fleet["RIVER_STANDARD"]["tariff_rub_per_ton"])
    winter_tariff = float(fleet["WINTER_ROAD"]["tariff_rub_per_ton"])
    avia_cap = max(0.1, float(fleet["AVIATION_AN26"]["capacity_tons"]))
    avia_flight_cost = float(
        fleet["AVIATION_AN26"].get(
            "cost_per_flight_rub",
            float(fleet["AVIATION_AN26"]["tariff_rub_per_ton"]) * avia_cap,
        )
    )

    river_cost = float(region["delivered_fact_tons"]) * river_tariff / 1e6
    fact_flights = int(
        history.get("fact_emergency_aviation_flights")
        if history.get("fact_emergency_aviation_flights") is not None
        else math.ceil(float(history.get("fact_emergency_aviation_tons") or 0.0) / max(0.5, avia_cap))
    )
    if history.get("fact_emergency_aviation_cost_mln_rub") is not None:
        aviation_cost = float(history["fact_emergency_aviation_cost_mln_rub"])
    else:
        aviation_cost = float(fact_flights) * avia_flight_cost / 1e6
    winter_cost = float(history.get("fact_emergency_winter_road_tons") or 0.0) * winter_tariff / 1e6
    fact_cost = river_cost + aviation_cost + winter_cost

    factual_final_unmet = max(
        0.0,
        float(region["planned_tons"])
        - float(region["delivered_fact_tons"])
        - float(history.get("fact_emergency_aviation_tons") or 0.0)
        - float(history.get("fact_emergency_winter_road_tons") or 0.0),
    )
    # ASSUMPTION: категория остаточного недовоза не дана, применяем меньший штраф второй категории.
    cat2_pen = float((region.get("navigation_constraints") or {}).get("unmet_cat2_penalty_rub_per_ton", 120_000.0))
    factual_penalty = factual_final_unmet * cat2_pen / 1e6
    factual_generalized_cost = fact_cost + factual_penalty

    tau = calibrated_rolling_risk_quantile(region)
    sq_outcome = status_quo_outcome(region)
    sq_plan = _outcome_plan(region, sq_outcome, sq_outcome, None)
    baseline, days, failed, source = _rolling_plan(region, DAILY_HORIZON_DAYS)
    base_outcome = scenario_outcome(region, DAILY_HORIZON_DAYS)

    sq_total = sq_plan.summary.total_cost_mln_rub
    sq_flights = sq_plan.summary.aviation_flights_count
    rate = float((region.get("carrier") or {}).get("demurrage_rate_rub_per_day", DEFAULT_DEMURRAGE_RATE_RUB_PER_DAY))

    def _split(plan: ReroutePlan, outcome: SeasonOutcome) -> tuple[float, float, float]:
        total = sq_total - plan.summary.total_cost_mln_rub
        k1 = (sq_outcome.idle_vessel_days - outcome.idle_vessel_days) * rate / 1e6
        return round(total, 3), round(k1, 3), round(total - k1, 3)

    base_total, base_k1, base_k2 = _split(baseline, base_outcome)

    field_prov = history.get(
        "field_provenance",
        {
            "planned_tons": region.get("provenance", "ASSUMPTION"),
            "river_delivered_tons": region.get("provenance", "ASSUMPTION"),
            "river_completion_pct": region.get("provenance", "ASSUMPTION"),
            "shortfall_tons": region.get("provenance", "ASSUMPTION"),
            "emergency_aviation_tons": "ASSUMPTION",
            "emergency_aviation_flights": "ASSUMPTION",
            "emergency_winter_road_tons": "ASSUMPTION",
            "estimated_total_cost_mln_rub": "MODEL",
            "extra_emergency_cost_mln_rub": "MODEL",
        },
    )

    sq_block = _outcome_block(sq_outcome, sq_plan, risk_quantile=tau)
    base_block = _outcome_block(base_outcome, baseline, risk_quantile=tau)
    return {
        "region_id": region["region_id"],
        "region_name": region["name"],
        "primary_horizon_days": DAILY_HORIZON_DAYS,
        "rolling_risk_quantile": round(tau, 4),
        "scenario_labels_ru": {
            "baseline": baseline.scenario_label_ru,
        },
        "as_was_2026": {
            "summary_ru": history.get("summary", ""),
            "planned_tons": region["planned_tons"],
            "river_delivered_tons": region["delivered_fact_tons"],
            "river_completion_pct": region["fact_completion_pct"],
            "shortfall_tons": history.get("fact_shortfall_tons", 0.0),
            "emergency_aviation_tons": history.get("fact_emergency_aviation_tons", 0.0),
            "emergency_aviation_flights": fact_flights,
            "emergency_aviation_cost_mln_rub": round(aviation_cost, 3),
            "estimated_total_cost_mln_rub": round(fact_cost, 3),
            "generalized_total_cost_mln_rub": round(factual_generalized_cost, 3),
            "unmet_penalty_mln_rub": round(factual_penalty, 3),
            "extra_emergency_cost_mln_rub": round(aviation_cost + winter_cost, 3),
            "climate_dead_gap_days": history.get("climate_dead_gap_days", history.get("dead_gap_days", 90)),
            "logistics_cutoff_gap_days": history.get("logistics_cutoff_gap_days", history.get("dead_gap_days", 90)),
            "field_provenance": field_prov,
            "provenance": "MODEL",
            "provenance_notes": history.get("provenance_notes", ""),
        },
        "status_quo_2026": {
            **sq_block,
            "label_ru": sq_plan.scenario_label_ru,
            "calibration_vs_fact_ru": (
                f"Статус-кво модели: рекой {sq_block['river_tons'] + sq_block['lighterage_tons']:,.0f} т, "
                f"зимник {sq_block['winter_road_tons']:,.0f} т, авиа {sq_block['aviation_flights']} рейс.; "
                f"факт 2026: рекой {float(region['delivered_fact_tons']):,.0f} т, "
                f"зимник {float(history.get('fact_emergency_winter_road_tons', 0.0)):,.0f} т, "
                f"авиа {fact_flights} рейс. Расхождение показывает погрешность модели флота и физики, "
                f"одинаковую для статус-кво и плана."
            ).replace(",", " "),
            "provenance": "MODEL",
        },
        "baseline_scenario": to_dict(baseline),
        "scenario_runs": {
            "baseline": base_block,
        },
        "deltas": {
            "baseline_cost_saving_mln_rub": base_total,
            "cost_comparison_basis_ru": COST_COMPARISON_BASIS_RU,
            "status_quo_total_cost_mln_rub": round(sq_total, 3),
            "carrier_k1_saving_baseline_mln_rub": base_k1,
            "budget_k2_saving_baseline_mln_rub": base_k2,
            "baseline_aviation_cost_saving_mln_rub": round(
                (sq_flights - baseline.summary.aviation_flights_count) * avia_flight_cost / 1e6, 3
            ),
            "baseline_avia_flights_avoided": fact_flights - baseline.summary.aviation_flights_count,
            "baseline_avia_flights_avoided_vs_status_quo": sq_flights - baseline.summary.aviation_flights_count,
            "cat1_completion_baseline_pct": baseline.summary.cat1_completion_pct,
            "cat1_timely_baseline_pct": baseline.summary.cat1_timely_pre_freeze_pct,
            "demurrage_saving_baseline_mln_rub": baseline.fleet_metrics.demurrage_saving_mln_rub,
            "provenance": "MODEL",
        },
        "rolling_days": days,
        "failed_trips": failed,
        "actual_depth_source": source,
    }
