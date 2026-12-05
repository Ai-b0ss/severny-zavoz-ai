from __future__ import annotations

import csv
import math
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any


POINTS_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_cache" / "points"
BULLETIN_DEPTHS_PATH = Path(__file__).resolve().parent.parent / "data" / "raw_cache" / "lena_bulletins" / "depths_2026.csv"
# ASSUMPTION: ширина окна для исторической климатологии GloFAS.
CLIMATOLOGY_WINDOW_DAYS = 15
# ASSUMPTION: показатель кривой расхода и глубины для тестового прогноза.
RATING_EXPONENT = 0.40
# ASSUMPTION: половодье приходится на конец мая, затем глубина снижается.
FLOOD_PEAK_DAY = 145
FLOOD_RECESSION_DAYS = 100
FLOOD_PEAK_MULTIPLIER = 1.65
LOW_WATER_MULTIPLIER = 0.55
# ASSUMPTION: запас дней после ледостава для проверки обратного порожнего прохода.
RETURN_HORIZON_BUFFER_DAYS = 45
# ASSUMPTION: стандартная доля восстановления глубины к норме при спокойной навигации.
DEFAULT_CALM_RECOVERY_SHARE = 0.65
# ASSUMPTION: максимальный возраст измерения бюллетеня для якорения.
DEFAULT_MAX_BULLETIN_AGE_DAYS = 3


@lru_cache(maxsize=1)
def _stub_bulletin_depths() -> dict[tuple[str, str], tuple[tuple[date, float], ...]]:
    if not BULLETIN_DEPTHS_PATH.is_file():
        return {}
    by_sec: dict[tuple[str, str], list[tuple[date, float]]] = {}
    with BULLETIN_DEPTHS_PATH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("depth_cm") and row.get("censored") != "gt":
                by_sec.setdefault((row["river"], row["section"]), []).append(
                    (date.fromisoformat(row["date"]), float(row["depth_cm"]))
                )
    return {k: tuple(sorted(v)) for k, v in by_sec.items()}


@lru_cache(maxsize=64)
def _point_discharge_map(point_id: str) -> dict[date, float]:
    return {obs: val for obs, val in _point_history(point_id)}


@lru_cache(maxsize=64)
def _point_open_water_median(point_id: str, cutoff_year: int) -> float | None:
    """Open-water (May-Oct) median discharge strictly before cutoff_year (no leakage)."""
    values = [
        q for obs, q in _point_history(point_id)
        if obs.year < cutoff_year and 5 <= obs.month <= 10
    ]
    if not values:
        return None
    values.sort()
    mid = len(values) // 2
    return values[mid] if len(values) % 2 == 1 else 0.5 * (values[mid - 1] + values[mid])


def _causal_anchor_depth(
    segment: dict[str, Any],
    issued: date,
    seg_normal: float,
    max_age_days: int,
) -> tuple[float, bool]:
    """Return strictly causal (<= issued) anchor depth and whether point history exists."""
    section = segment.get("bulletin_section")
    river = segment.get("bulletin_river")
    point_id = str(segment.get("point_id", ""))
    has_point = bool(_point_history(point_id))
    if section and river:
        obs_list = _stub_bulletin_depths().get((str(river), str(section)), ())
        recent = [
            depth for obs_d, depth in obs_list
            if 0 <= (issued - obs_d).days <= max_age_days
        ]
        if recent:
            return min(recent), has_point
    if has_point:
        pmap = _point_discharge_map(point_id)
        q_now = pmap.get(issued)
        if q_now is None:
            for back in range(1, 4):
                q_now = pmap.get(issued - timedelta(days=back))
                if q_now is not None:
                    break
        q_med = _point_open_water_median(point_id, issued.year)
        if q_now is not None and q_now > 0 and q_med is not None and q_med > 0:
            return seg_normal * ((q_now / q_med) ** RATING_EXPONENT), True
    return _seasonal_depth(seg_normal, issued), False


@lru_cache(maxsize=64)
def _point_history(point_id: str) -> tuple[tuple[date, float], ...]:
    path = POINTS_DIR / f"{point_id}.csv"
    if not path.is_file():
        return ()
    values: list[tuple[date, float]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = row.get("river_discharge_m3s", "")
            if raw:
                val = float(raw)
                if val > 0:
                    values.append((date.fromisoformat(row["date"]), val))
    return tuple(values)


@lru_cache(maxsize=64)
def _point_doy_table(point_id: str) -> dict[int, tuple[tuple[int, float], ...]]:
    """Pre-index point history by day-of-year -> sorted (ordinal, discharge) for O(log n) lookup."""
    by_doy: dict[int, list[tuple[int, float]]] = {}
    for observed, discharge in _point_history(point_id):
        doy = observed.timetuple().tm_yday
        by_doy.setdefault(doy, []).append((observed.toordinal(), discharge))
    return {doy: tuple(sorted(items)) for doy, items in by_doy.items()}


@lru_cache(maxsize=2048)
def _window_mean_before(point_id: str, center_doy: int, cutoff_year: int) -> float | None:
    """Mean discharge in [center_doy - window, center_doy + window] for years < cutoff_year."""
    table = _point_doy_table(point_id)
    if not table:
        return None
    cutoff_ord = date(cutoff_year, 1, 1).toordinal()
    total = 0.0
    count = 0
    for doy in range(max(1, center_doy - CLIMATOLOGY_WINDOW_DAYS), min(366, center_doy + CLIMATOLOGY_WINDOW_DAYS) + 1):
        entries = table.get(doy)
        if not entries:
            continue
        for obs_ord, discharge in entries:
            if obs_ord < cutoff_ord:
                total += discharge
                count += 1
            else:
                break
    return (total / count) if count > 0 else None


def _climatology_ratio(point_id: str, target: date, issued: date) -> float:
    target_mean = _window_mean_before(point_id, target.timetuple().tm_yday, issued.year)
    issued_mean = _window_mean_before(point_id, issued.timetuple().tm_yday, issued.year)
    if target_mean is None or issued_mean is None or issued_mean <= 0:
        return 1.0
    return max(0.1, target_mean / issued_mean)


def _seasonal_depth(normal_depth: float, target: date) -> float:
    elapsed = max(0, target.timetuple().tm_yday - FLOOD_PEAK_DAY)
    share = min(1.0, elapsed / FLOOD_RECESSION_DAYS)
    return normal_depth * (FLOOD_PEAK_MULTIPLIER * (1.0 - share) + LOW_WATER_MULTIPLIER * share)


def synthesize_default_route(node: dict[str, Any]) -> list[dict[str, Any]]:
    """Return node['route'] if present, else synthesize a 1-segment route for unseen/drop-in regions."""
    existing = node.get("route")
    if isinstance(existing, list) and len(existing) > 0:
        return existing
    transit = max(1, int(node.get("river_transit_days", 8)))
    shoal = str(node.get("limiting_shoal") or node.get("name") or node["id"])
    is_bar = bool(node.get("is_estuary_bar", False)) or ("бар" in shoal.lower())
    return [
        {
            "segment_id": f"{node['id']}_main",
            "name_ru": shoal,
            "point_id": str(node["id"]),
            "bulletin_river": str(node.get("river", "")),
            "bulletin_section": None,
            "kind": "bar" if is_bar else "shoal",
            "transit_offset_days": max(1, transit // 2),
            "normal_depth_cm": float(node.get("normal_depth_cm", 240)),
            "provenance": "ASSUMPTION",
        }
    ]


def _fleet_drafts(region: dict[str, Any]) -> tuple[int, int]:
    fleet = {f["type"]: f for f in region.get("fleet", [])}
    std = int(fleet.get("RIVER_STANDARD", {}).get("draft_loaded_cm", 250))
    lgt = int(fleet.get("LIGHTERAGE_BARGE", {}).get("draft_loaded_cm", 160))
    return std, lgt


def _apply_calm_recovery(depth: float, normal_depth: float, recovery_share: float) -> float:
    if depth >= normal_depth:
        return depth
    return depth + recovery_share * (normal_depth - depth)


def _anchor_series_to_legacy(
    series: list[dict[str, Any]],
    legacy_node: dict[str, Any],
    std_draft: int,
    lgt_draft: int,
) -> None:
    """Shift a stub segment series so its 14-day minimum aligns with a legacy scalar forecast node.

    Preserves daily variation and enforces p01 <= p02 <= p05 <= p10 <= p50 everywhere.
    """
    op_days = series[:14]
    if not op_days:
        return

    raw_p50 = legacy_node.get("forecast_min_depth_cm")
    raw_p10 = legacy_node.get("forecast_depth_p10_cm")
    raw_p05 = legacy_node.get("forecast_depth_p05_cm", legacy_node.get("depth_p05_cm"))
    raw_p02 = legacy_node.get("forecast_depth_p02_cm", legacy_node.get("depth_p02_cm"))
    if raw_p50 is None and raw_p05 is None:
        return

    target_p50 = float(raw_p50) if raw_p50 is not None else float(raw_p05) + 30.0
    target_p10 = float(raw_p10) if raw_p10 is not None else max(0.0, target_p50 - 15.0)
    target_p10 = min(target_p50, max(0.0, target_p10))
    target_p05 = float(raw_p05) if raw_p05 is not None else max(0.0, target_p10 - 12.0)
    target_p05 = min(target_p10, max(0.0, target_p05))
    target_p02 = float(raw_p02) if raw_p02 is not None else max(0.0, target_p05 - 12.0)
    target_p02 = min(target_p05, max(0.0, target_p02))

    stub_min_p50 = min(item["depth_p50_cm"] for item in op_days)
    stub_min_p10 = min(item["depth_p10_cm"] for item in op_days)
    stub_min_p05 = min(item["depth_p05_cm"] for item in op_days)
    stub_min_p02 = min(item["depth_p02_cm"] for item in op_days)

    delta_p50 = target_p50 - stub_min_p50
    delta_p10 = target_p10 - stub_min_p10
    delta_p05 = target_p05 - stub_min_p05
    delta_p02 = target_p02 - stub_min_p02
    spread_p01 = max(2.0, target_p05 - target_p02)

    for item in series:
        p50 = max(0.0, item["depth_p50_cm"] + delta_p50)
        p10 = min(p50, max(0.0, item["depth_p10_cm"] + delta_p10))
        p05 = min(p10, max(0.0, item["depth_p05_cm"] + delta_p05))
        p02 = min(p05, max(0.0, item["depth_p02_cm"] + delta_p02))
        p01 = min(p02, max(0.0, p02 - spread_p01 * 0.5))
        item["depth_p50_cm"] = round(p50, 2)
        item["depth_p10_cm"] = round(p10, 2)
        item["depth_p05_cm"] = round(p05, 2)
        item["depth_p02_cm"] = round(p02, 2)
        item["depth_p01_cm"] = round(p01, 2)
        item["p_below_std_draft"] = 0.85 if p50 < std_draft else (0.35 if p05 < std_draft else 0.05)
        item["p_below_lgt_draft"] = 0.85 if p50 < lgt_draft else (0.35 if p05 < lgt_draft else 0.02)


def build_stub_forecast(
    region: dict[str, Any],
    water_drop_cm: int = 0,
    as_of_date: str | None = None,
    *,
    legacy_forecast: dict[str, Any] | None = None,
    storm_disruption: bool = True,
) -> dict[str, Any]:
    history = region.get("historical_2026") or {}
    disruption_str = history.get("disruption_date") or history.get("freeze_up_date") or "2026-08-15"
    issued = (
        date.fromisoformat(as_of_date)
        if as_of_date
        else date.fromisoformat(str(disruption_str)) - timedelta(days=14)
    )
    freeze_str = (
        (legacy_forecast or {}).get("freeze_up_forecast", {}).get("p10")
        or (legacy_forecast or {}).get("freeze_up_date")
        or history.get("freeze_up_date")
        or "2026-10-10"
    )
    freeze = date.fromisoformat(str(freeze_str))
    std_draft, lgt_draft = _fleet_drafts(region)
    recovery_share = float(
        (region.get("navigation_constraints") or {}).get(
            "calm_navigation_recovery_share", DEFAULT_CALM_RECOVERY_SHARE
        )
    )
    max_age_days = int(
        (region.get("navigation_constraints") or {}).get(
            "max_bulletin_age_days", DEFAULT_MAX_BULLETIN_AGE_DAYS
        )
    )
    legacy_nodes = {
        str(n["node_id"]): n for n in (legacy_forecast or {}).get("nodes", []) if isinstance(n, dict)
    }
    max_horizon = max(61, (freeze - issued).days + RETURN_HORIZON_BUFFER_DAYS)

    nodes: list[dict[str, Any]] = []
    for node in region["nodes"]:
        nid = str(node["id"])
        legacy_node = legacy_nodes.get(nid)
        route_spec = synthesize_default_route(node)
        route: list[dict[str, Any]] = []
        for segment in route_spec:
            seg_normal = float(segment.get("normal_depth_cm", node.get("normal_depth_cm", 240)))
            point_id = str(segment.get("point_id", nid))
            anchor_depth, has_point = _causal_anchor_depth(segment, issued, seg_normal, max_age_days)
            base_issued_seasonal = max(1.0, _seasonal_depth(seg_normal, issued))
            series: list[dict[str, Any]] = []
            # Compute smooth climatology ratio curve on weekly anchors (strictly years < issued.year)
            for horizon in range(1, max_horizon + 1):
                target = issued + timedelta(days=horizon)
                if has_point:
                    climatology_ratio = _climatology_ratio(point_id, target, issued)
                    base_center = anchor_depth * (climatology_ratio ** RATING_EXPONENT)
                else:
                    base_center = anchor_depth * (_seasonal_depth(seg_normal, target) / base_issued_seasonal)
                drop = 0 if legacy_node is not None else water_drop_cm
                center = max(0.0, base_center - drop)
                # ASSUMPTION: неопределённость тестовой кривой растёт с горизонтом.
                uncertainty = min(45.0, 8.0 + 0.35 * horizon)
                series.append(
                    {
                        "date": target.isoformat(),
                        "h": horizon,
                        "depth_p50_cm": round(center, 2),
                        "depth_p10_cm": round(max(0.0, center - uncertainty * 0.7), 2),
                        "depth_p05_cm": round(max(0.0, center - uncertainty), 2),
                        "depth_p02_cm": round(max(0.0, center - uncertainty * 1.2), 2),
                        "depth_p01_cm": round(max(0.0, center - uncertainty * 1.4), 2),
                        "p_below_std_draft": 0.5 if center < std_draft else 0.1,
                        "p_below_lgt_draft": 0.2 if center < lgt_draft else 0.05,
                    }
                )

            if legacy_node is not None:
                _anchor_series_to_legacy(series, legacy_node, std_draft, lgt_draft)

            if not storm_disruption:
                for item in series:
                    p50 = _apply_calm_recovery(item["depth_p50_cm"], seg_normal, recovery_share)
                    p10 = min(p50, _apply_calm_recovery(item["depth_p10_cm"], seg_normal, recovery_share))
                    p05 = min(p10, _apply_calm_recovery(item["depth_p05_cm"], seg_normal, recovery_share))
                    p02 = min(p05, _apply_calm_recovery(item["depth_p02_cm"], seg_normal, recovery_share))
                    p01 = min(p02, _apply_calm_recovery(item["depth_p01_cm"], seg_normal, recovery_share))
                    item["depth_p50_cm"] = round(p50, 2)
                    item["depth_p10_cm"] = round(p10, 2)
                    item["depth_p05_cm"] = round(p05, 2)
                    item["depth_p02_cm"] = round(p02, 2)
                    item["depth_p01_cm"] = round(p01, 2)
                    item["p_below_std_draft"] = 0.15 if p05 < std_draft else 0.02
                    item["p_below_lgt_draft"] = 0.05 if p05 < lgt_draft else 0.01

            decades = []
            for start_h in (15, 25, 35, 45, 55):
                subset = series[start_h - 1 : min(start_h + 9, len(series))]
                if not subset:
                    continue
                decades.append(
                    {
                        "start": subset[0]["date"],
                        "end": subset[-1]["date"],
                        "h_from": start_h,
                        "h_to": min(start_h + 9, len(series)),
                        "min_depth_p05_cm": min(item["depth_p05_cm"] for item in subset),
                        "min_depth_p10_cm": min(item["depth_p10_cm"] for item in subset),
                        "min_depth_p50_cm": min(item["depth_p50_cm"] for item in subset),
                        "p_below_std_draft": max(item["p_below_std_draft"] for item in subset),
                        "p_below_lgt_draft": max(item["p_below_lgt_draft"] for item in subset),
                        "source": "CLIMATOLOGY",
                    }
                )
            route.append(
                {
                    "segment_id": segment["segment_id"],
                    "name_ru": segment["name_ru"],
                    "kind": segment.get("kind", "shoal"),
                    "transit_offset_days": int(segment.get("transit_offset_days", 1)),
                    "bulletin_section": segment.get("bulletin_section"),
                    "days": series[:14],
                    "decades": decades,
                    "season_curve": [
                        {
                            "date": item["date"],
                            "depth_p05_cm": item["depth_p05_cm"],
                            "depth_p10_cm": item["depth_p10_cm"],
                            "depth_p50_cm": item["depth_p50_cm"],
                            "depth_p02_cm": item["depth_p02_cm"],
                            "source": "CLIMATOLOGY_ANCHORED",
                        }
                        for item in series[60:]
                    ],
                }
            )

        min_p50 = int(round(min(d["depth_p50_cm"] for s in route for d in s["days"])))
        min_p10 = int(round(min(d["depth_p10_cm"] for s in route for d in s["days"])))
        min_p05 = int(round(min(d["depth_p05_cm"] for s in route for d in s["days"])))
        min_p02 = int(round(min(d["depth_p02_cm"] for s in route for d in s["days"])))
        node_out: dict[str, Any] = dict(legacy_node) if legacy_node is not None else {}
        node_out.update(
            {
                "node_id": nid,
                "node_name": str(node.get("name", nid)),
                "river": str(node.get("river", "")),
                "limiting_shoal": str(node.get("limiting_shoal", node.get("name", nid))),
                "normal_depth_cm": int(node.get("normal_depth_cm", min_p50)),
                "forecast_min_depth_cm": min_p50,
                "forecast_depth_p10_cm": min_p10,
                "forecast_depth_p05_cm": min_p05,
                "forecast_depth_p02_cm": min_p02,
                "depth_p05_cm": min_p05,
                "depth_p02_cm": min_p02,
                "required_loaded_draft_cm": std_draft,
                "lighterage_draft_cm": lgt_draft,
                "depth_deficit_cm": max(0, std_draft - min_p05),
                "route": route,
            }
        )
        if "navigable_window_days" not in node_out:
            nav_days = 0
            for idx in range(14):
                if all(s["days"][idx]["depth_p05_cm"] >= std_draft for s in route):
                    nav_days += 1
                else:
                    break
            node_out["navigable_window_days"] = nav_days
        nodes.append(node_out)

    out: dict[str, Any] = dict(legacy_forecast) if legacy_forecast is not None else {}
    out.update(
        {
            "region_id": region["region_id"],
            "as_of_date": issued.isoformat(),
            "freeze_up_date": freeze.isoformat(),
            "freeze_up_forecast": {
                "p10": freeze.isoformat(),
                "p50": freeze.isoformat(),
                "p90": freeze.isoformat(),
                "provenance": "ASSUMPTION",
            },
            "nodes": nodes,
            "model_version": (legacy_forecast or {}).get("model_version", "solver-stub-v3"),
        }
    )
    return out
